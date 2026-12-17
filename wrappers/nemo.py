"""Wrapper for NeMo models."""
# mypy: allow-subclassing-any, allow-untyped-decorators
# ruff: noqa: ANN401

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, cast

import nemo.collections.asr as nemo_asr
import numpy as np
import numpy.typing as npt
import onnx
import torch
from nemo.utils.nemo_logging import Logger

from onnx_asr.asr import TimestampedResult
from wrappers.canary_onnx import export_canary_decoder
from wrappers.transducer import transducer_config


class NemoASR:
    """Wrapper model for NeMo Toolkit ASR."""

    def __init__(self, model_name: str, device: str = "cpu", decoder_type: str | None = None):
        """Create wrapper."""
        self.logger = Logger()
        self.logger.setLevel(Logger.ERROR)
        self.device = device
        cls = nemo_asr.models.ASRModel
        self.model: Any = (
            cls.restore_from(model_name, map_location=device)
            if Path(model_name).is_file()
            else cls.from_pretrained(model_name=model_name, map_location=device)
        )
        self.multitask = isinstance(self.model, nemo_asr.models.EncDecMultiTaskModel)
        self.decoder_type = decoder_type
        if decoder_type:
            self.model.change_decoding_strategy(decoder_type=decoder_type)
        self.model.eval()

    def decoding(self) -> dict[str, Any]:
        """Return the active checkpoint decoding settings."""
        cfg = self.model.ctc_decoding.cfg if self.decoder_type == "ctc" else self.model.cfg.decoding
        result = {"strategy": cfg.strategy}
        if cfg.strategy == "beam":
            result["beam_size"] = cfg.beam.beam_size
        return result

    def greedy_batch(self) -> None:
        """Switch a CTC or transducer model to batched greedy decoding."""
        options = {"decoder_type": self.decoder_type} if self.decoder_type else {}
        self.model.change_decoding_strategy({"strategy": "greedy_batch"}, **options)

    @staticmethod
    def _get_sample_rate() -> Literal[8_000, 16_000]:
        return 16_000

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Recognize waveforms batch."""
        language = kwargs.get("language")
        target_language = kwargs.get("target_language") or language
        pnc = kwargs.get("pnc")
        if pnc is not None:
            pnc = "yes" if pnc is True or pnc == "pnc" else "no"

        audio = [x[:length] for x, length in zip(waveforms, waveforms_len, strict=True)]
        prompt = {"source_lang": language, "target_lang": target_language, "pnc": pnc} if self.multitask else {}
        results = self.model.transcribe(audio=audio, batch_size=len(audio), verbose=False, **prompt)
        for result in results:
            yield TimestampedResult(result if isinstance(result, str) else result.text)

    @property
    def max_audio_samples(self) -> int:
        """Largest waveform that fits the encoder's positional embeddings."""
        frames = self.model.encoder.pos_emb_max_len * self.model.encoder.subsampling_factor
        return int(frames * self.model.preprocessor.hop_length) - 1

    def export(self, path: str | Path) -> None:
        """Export model to ONNX."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        model = self.model.cpu().float().eval()
        self.device = "cpu"
        vocab = model.tokenizer.vocab
        if self.multitask:
            _export_encoder(_CanaryEncoder(model), path / "encoder-model.onnx", ["encoder_embeddings", "encoder_mask"])
            config = export_canary_decoder(model, path)
        else:
            config = _export_conformer(model, path, self.decoder_type)
            vocab = [*vocab, "<blk>"]

        config["features_size"] = model.cfg.preprocessor.features
        config["max_audio_samples"] = self.max_audio_samples
        (path / "config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")

        with (path / "vocab.txt").open("w", encoding="utf-8") as f:
            for i, token in enumerate(vocab):
                f.write(f"{token} {i}\n")


class MarbleNetVad(torch.nn.Module):
    """Export the frame classifier without disabling convolution masks."""

    def __init__(self, model: nemo_asr.models.EncDecFrameClassificationModel):
        """Wrap an evaluated NeMo frame classification model."""
        super().__init__()
        self.encoder = model.encoder
        self.decoder = model.decoder

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Compute frame logits from mel features."""
        encoded, _ = self.encoder(audio_signal=features, length=lengths)
        return cast(torch.Tensor, self.decoder(encoded.transpose(1, 2)))

    @torch.no_grad()
    def export(self, path: str | Path) -> None:
        """Export dynamic batch and time dimensions, preserving padding masks."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.cpu().eval()
        features = torch.randn(2, 80, 1000)
        lengths = torch.tensor([1000, 800])
        self(features, lengths)
        torch.onnx.export(
            self,
            (features, lengths),
            path / "model.onnx",
            input_names=["features", "lengths"],
            output_names=["logits"],
            dynamic_axes={
                "features": {0: "batch", 2: "frames"},
                "lengths": {0: "batch"},
                "logits": {0: "batch", 1: "frames_out"},
            },
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(str(path / "model.onnx"), full_check=True)
        (path / "config.json").write_text(json.dumps({"model_type": "nemo-marblenet-vad"}, indent=4), encoding="utf-8")


class _Encoder(torch.nn.Module):
    def __init__(self, model: Any, *, ctc: bool):
        super().__init__()
        self.encoder = model.encoder
        self.decoder = getattr(model, "ctc_decoder", model.decoder) if ctc else None

    def forward(self, audio_signal: torch.Tensor, length: torch.Tensor) -> Any:
        encoded, lengths = self.encoder(audio_signal=audio_signal, length=length)
        if self.decoder is not None:
            return self.decoder(encoder_output=encoded)
        return encoded, lengths.long()


class _CanaryEncoder(torch.nn.Module):
    def __init__(self, model: nemo_asr.models.EncDecMultiTaskModel):
        super().__init__()
        self.encoder = model.encoder
        self.proj = model.encoder_decoder_proj
        self.cross_kv = torch.nn.ModuleList(
            proj
            for layer in model.transf_decoder.decoder.layers
            for proj in (layer.second_sub_layer.key_net, layer.second_sub_layer.value_net)
        )

    def forward(self, audio_signal: torch.Tensor, length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded, encoded_len = self.encoder(audio_signal=audio_signal, length=length)
        x = self.proj(encoded.transpose(1, 2))
        mask = torch.arange(x.shape[1], device=x.device) < encoded_len[:, None]
        # Pack cross-attention keys and values into the existing batch-first output.
        return torch.cat([proj(x) for proj in self.cross_kv], dim=-1), mask.long()


def _export_encoder(module: _Encoder | _CanaryEncoder, path: Path, outputs: list[str]) -> None:
    batch = torch.export.Dim("batch", min=1)
    program = torch.onnx.export(
        module.eval(),
        module.encoder.input_example(2),
        input_names=["audio_signal", "length"],
        output_names=outputs,
        dynamic_shapes=({0: batch, 2: torch.export.Dim("frames", min=9)}, {0: batch}),
        dynamo=True,
        opset_version=20,
    )
    assert program is not None
    _remove_repeated_relu_masks(program.model.graph)
    program.model.ir_version = 10
    program.save(path)
    onnx.checker.check_model(str(path), full_check=True)


def _export_conformer(model: Any, path: Path, decoder_type: str | None) -> dict[str, Any]:
    transducer = hasattr(model, "joint") and decoder_type != "ctc"
    ctc = not transducer or (hasattr(model, "ctc_decoder") and decoder_type is None)
    config = {"subsampling_factor": model.encoder.subsampling_factor}
    if ctc:
        _export_encoder(_Encoder(model, ctc=True), path / "model.onnx", ["logprobs"])
    if transducer:
        _export_encoder(_Encoder(model, ctc=False), path / "encoder-model.onnx", ["outputs", "encoded_lengths"])
        decoder = path / "decoder_joint-model.onnx"
        model.decoder_joint.export(str(decoder), onnx_opset_version=20)
        onnx.checker.check_model(str(decoder), full_check=True)
        config.update(transducer_config(decoder))
        decoding = model.cfg.decoding
        kind = "tdt" if decoding.get("model_type") == "tdt" else "rnnt"
        config["max_tokens_per_step"] = decoding.get("greedy", {}).get("max_symbols") or 10
        config["model_type"] = "nemo-conformer" if ctc else f"nemo-conformer-{kind}"
    else:
        config["model_type"] = "nemo-conformer-ctc"
    return config


def _remove_repeated_relu_masks(graph: Any) -> None:
    # TensorRT miscompiles NeMo's repeated subsampling mask around ReLU.
    # For a binary mask m, relu(x * m) * m == relu(x) * m.
    for relu in list(graph):
        if relu.op_type != "Relu":
            continue
        before = relu.inputs[0].producer()
        users = relu.outputs[0].consumers()
        if before is None or before.op_type != "Mul" or len(users) != 1:
            continue
        after = next(iter(users))
        if after.op_type == "Mul" and before.inputs[1] is after.inputs[1]:
            relu.replace_input_with(0, before.inputs[0])
            if not before.outputs[0].uses():
                graph.remove(before)
