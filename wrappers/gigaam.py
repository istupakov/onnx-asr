"""Wrapper for GigaAM models."""
# mypy: allow-subclassing-any, allow-untyped-decorators
# ruff: noqa: ANN401

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import gigaam
import numpy as np
import numpy.typing as npt
import onnx
import torch

from onnx_asr.asr import TimestampedResult
from wrappers.gigaam_onnx import optimize_encoder
from wrappers.transducer import transducer_config


class GigaamASR:
    """Wrapper model for GigaAM ASR."""

    def __init__(self, model: str, device: str = "cpu", head: str | None = None, *, fp16_encoder: bool = False):
        """Load a model by its GigaAM name, e.g. v3_e2e_ctc or v4_ctc."""
        self.device = device
        self.model: Any = gigaam.load_model(model, device=device, fp16_encoder=fp16_encoder)
        if hasattr(self.model, "heads"):
            self.heads = self.model.heads
            self.decodings = self.model.decodings
        else:
            self.heads = {"default": self.model.head}
            self.decodings = {"default": self.model.decoding}
        self.head = head or next(iter(self.heads))
        if self.head not in self.heads:
            msg = f"Unknown head {self.head!r}; available heads: {list(self.heads)}"
            raise ValueError(msg)

    @staticmethod
    def _get_sample_rate() -> Literal[8_000, 16_000]:
        return 16_000

    @torch.inference_mode()
    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Recognize waveforms batch."""
        head = kwargs.get("head", self.head)
        if not isinstance(head, str) or head not in self.heads:
            msg = f"Unknown head {head!r}; available heads: {list(self.heads)}"
            raise ValueError(msg)
        encoded, lengths = self.model.forward(
            torch.from_numpy(waveforms).to(self.device),
            torch.from_numpy(waveforms_len).to(self.device),
            language=kwargs.get("language"),
        )
        results = self.decodings[head].decode(self.heads[head], encoded, lengths)
        return (TimestampedResult(result if isinstance(result, str) else result[0]) for result in results)

    @property
    def max_audio_samples(self) -> int:
        """Largest waveform that fits the encoder's positional embeddings."""
        encoder = self.model.encoder
        preprocessor = self.model.preprocessor
        positions = encoder.max_seq_len if hasattr(encoder, "max_seq_len") else encoder.pos_emb_max_len
        frames = positions * encoder.subsampling_factor
        window = 0 if preprocessor.center else preprocessor.win_length
        return int(frames * preprocessor.hop_length + window) - 1

    @torch.no_grad()
    def export(self, path: str | Path) -> None:
        """Export models and vocabularies; v4 and Multilingual-v2 use Dynamo with opset 20."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        model = self.model
        cfg = model.cfg
        v4_ctc = cfg.model_name == "v4_ctc"
        dual_rnnt = cfg.model_name in ("v4_rnnt", "multilingual_v2_rnnt")
        if v4_ctc or dual_rnnt:
            self.model.cpu().float().eval()
            self.device = "cpu"
        if v4_ctc:
            _export_encoder(_GigaamDualCtc(model), path / f"{cfg.model_name}.onnx")
        elif dual_rnnt:
            _export_encoder(_GigaamRnntEncoder(model), path / f"{cfg.model_name}_encoder.onnx")
            _export_rnnt_heads(model, path)
        else:
            model.to_onnx(str(path))
            for filename in path.glob(f"{cfg.model_name}*.onnx"):
                if "." not in filename.stem:
                    onnx.checker.check_model(str(filename), full_check=True)

        self._export_config(path)
        for name, decoding in self.decodings.items():
            suffix = "" if name in ("default", "raw") else f"_{name}"
            with (path / f"{cfg.model_name}{suffix}_vocab.txt").open("w", encoding="utf-8") as f:
                tokenizer = decoding.tokenizer
                for i in range(len(tokenizer)):
                    token = tokenizer.id_to_str(i).replace(" ", "\u2581")
                    f.write(f"{token} {i}\n")
                f.write(f"<blk> {decoding.blank_id}\n")

    def _export_config(self, path: Path) -> None:
        model = self.model
        cfg = model.cfg
        config = {
            "model_type": f"gigaam-{cfg.model_name.replace('_', '-')}",
            "version": cfg.model_name.split("_", 1)[0],
            "max_audio_samples": self.max_audio_samples,
            "features_size": cfg.preprocessor.features,
            "subsampling_factor": model.encoder.subsampling_factor,
        }
        if cfg.model_name.endswith("rnnt"):
            config.update(
                transducer_config(path / f"{cfg.model_name}_decoder.onnx", path / f"{cfg.model_name}_joint.onnx")
            )
        decoding = next(iter(self.decodings.values()))
        if hasattr(decoding, "max_symbols"):
            config["max_tokens_per_step"] = decoding.max_symbols
        language_embedding = getattr(model, "language_embedding", None)
        if language_embedding is not None:
            config.update(
                version="v4",
                language_slots=language_embedding.slots | {"kz": language_embedding.slots["kk"]},
                default_language=model.default_language or language_embedding.default,
            )
        (path / "config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")


class _GigaamRnntEncoder(torch.nn.Module):
    def __init__(self, model: Any):
        super().__init__()
        self.encoder = model.encoder
        self.language_embedding = getattr(model, "language_embedding", None)
        self.language_fusion = getattr(model, "language_fusion", None)

    def forward(
        self, audio_signal: torch.Tensor, length: torch.Tensor, language_vector: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.language_embedding is None:
            encoded, lengths = self.encoder(audio_signal, length)
        else:
            embedding = self.language_embedding.forward_for_export(language_vector)
            encoded, lengths = self.encoder(audio_signal, length, lang_embedding=embedding)
            if self.language_fusion is not None:
                encoded = self.language_fusion(encoded, embedding)
        return encoded, lengths.to(torch.int32)


class _GigaamDualCtc(torch.nn.Module):
    def __init__(self, model: Any):
        super().__init__()
        self.encoder = model.encoder
        self.names = list(model.heads)
        self.heads = torch.nn.ModuleList(model.heads.values())

    def forward(self, features: torch.Tensor, feature_lengths: torch.Tensor) -> tuple[torch.Tensor, ...]:
        encoded, lengths = self.encoder(features, feature_lengths)
        return *(head(encoded) for head in self.heads), lengths


def _export_encoder(module: _GigaamDualCtc | _GigaamRnntEncoder, filename: Path) -> None:
    batch = torch.export.Dim("batch", min=1)
    inputs: tuple[torch.Tensor, ...] = (
        torch.randn(2, module.encoder.feat_in, 96),
        torch.tensor([96, 80], dtype=torch.int64),
    )
    if isinstance(module, _GigaamDualCtc):
        names = ["features", "feature_lengths"]
        outputs = [f"{name}_log_probs" for name in module.names] + ["encoded_lengths"]
    else:
        names = ["audio_signal", "length"]
        outputs = ["encoded", "encoded_len"]
        if module.language_embedding is not None:
            inputs = (*inputs, torch.eye(module.language_embedding.weight.shape[0])[:2])
            names.append("language_vector")

    shapes = {name: {0: batch} for name in names}
    shapes[names[0]][2] = torch.export.Dim.AUTO
    torch.onnx.export(
        module.eval(),
        inputs,
        filename,
        input_names=names,
        output_names=outputs,
        dynamic_shapes=shapes,
        opset_version=20,
        dynamo=True,
        external_data=False,
    )
    optimize_encoder(filename)


def _export_rnnt_heads(model: Any, path: Path) -> None:
    # Preserve the state I/O expected by the existing RNNT adapter.
    names = {"hi": "h.1", "ci": "c.1", "ho": "h", "co": "c"}
    for head_name, head in model.heads.items():
        prefix = model.cfg.model_name if head_name == "raw" else f"{model.cfg.model_name}_{head_name}"
        for part in ("decoder", "joint"):
            module = getattr(head, part)
            batch = torch.export.Dim("batch", min=1)
            shapes = ({0: batch}, {1: batch}, {1: batch}) if part == "decoder" else ({0: batch}, {0: batch})
            filename = path / f"{prefix}_{part}.onnx"
            torch.onnx.export(
                module,
                module.input_example(2),
                filename,
                input_names=[names.get(name, name) for name in module.input_names()],
                output_names=[names.get(name, name) for name in module.output_names()],
                dynamic_shapes=shapes,
                opset_version=20,
                dynamo=True,
                external_data=False,
            )
            onnx.checker.check_model(str(filename), full_check=True)
