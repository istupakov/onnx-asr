"""Wrapper for NeMo models."""

import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, cast

import nemo.collections.asr as nemo_asr
import numpy as np
import numpy.typing as npt
import onnx
import torch
from nemo.utils.nemo_logging import Logger

from onnx_asr.asr import TimestampedResult


class NemoASR:
    """Wrapper model for NeMo Toolkit ASR."""

    def __init__(self, model_name: str, device: str = "cpu", decoder_type: str | None = None):
        """Create wrapper."""
        self.logger = Logger()
        self.logger.setLevel(Logger.ERROR)
        self.device = device
        self.model: Any = nemo_asr.models.ASRModel.from_pretrained(model_name=model_name).to(self.device)
        if decoder_type:
            self.model.change_decoding_strategy({"strategy": "greedy_batch"}, decoder_type=decoder_type)
        elif not isinstance(self.model, nemo_asr.models.EncDecMultiTaskModel):
            self.model.change_decoding_strategy({"strategy": "greedy_batch"})
        self.model.eval()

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

        for waveform, waveform_len in zip(waveforms, waveforms_len, strict=True):
            if isinstance(self.model, nemo_asr.models.EncDecMultiTaskModel):
                hypot = self.model.transcribe(
                    waveform[:waveform_len], verbose=False, source_lang=language, target_lang=target_language, pnc=pnc
                )
            else:
                hypot = self.model.transcribe(waveform[:waveform_len], verbose=False)
            yield TimestampedResult(hypot[0].text)

    def export(self, path: str | Path) -> None:
        """Export model to ONNX."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        cfg = self.model.cfg
        vocab = self.model.tokenizer.vocab
        if isinstance(self.model, nemo_asr.models.EncDecMultiTaskModel):
            self.model.to("cpu")
            _CanaryEncoder(self.model).export(path / "encoder-model.onnx")
            decoder = _CanaryDecoder(self.model)
            decoder.export(path / "decoder-model.onnx")
            if self.model.timestamps_asr_model is not None:
                _export_alignment(self.model.timestamps_asr_model, path / "alignment-model.onnx")
            hop = round(cfg.preprocessor.window_stride * cfg.sample_rate)
            config = {
                "model_type": "nemo-conformer-aed",
                "max_audio_samples": cfg.encoder.pos_emb_max_len * cfg.encoder.subsampling_factor * hop - 1,
                "max_sequence_length": decoder.max_sequence_length,
                "decoder_layers": len(decoder.decoder.layers),
                "decoder_hidden_size": decoder.hidden_size,
            }
        else:
            self.model.export(str(path / "model.onnx"))
            config = {"model_type": "nemo-conformer"}
            vocab = [*vocab, "<blk>"]

        with (path / "config.json").open("w") as f:
            json.dump({**config, "features_size": cfg.preprocessor.features}, f, indent=4)

        with (path / "vocab.txt").open("wt") as f:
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
        with (path / "config.json").open("w") as f:
            json.dump({"model_type": "nemo-marblenet-vad"}, f, indent=4)


def _export_alignment(model: nemo_asr.models.ASRModel, filename: Path) -> None:
    # Consolidate NeMo's external weights into one file for the model resolver.
    with TemporaryDirectory(dir=filename.parent) as temp:
        graph = Path(temp) / "native.onnx"
        model.cpu().eval().export(str(graph), onnx_opset_version=20)
        data = filename.with_suffix(".onnx.data")
        output = Path(temp) / filename.name
        onnx.save_model(onnx.load(graph), output, save_as_external_data=True, location=data.name, size_threshold=1024)
        output.with_suffix(".onnx.data").replace(data)
        output.replace(filename)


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

    def export(self, filename: Path) -> None:
        batch = torch.export.Dim("batch", min=1)
        program = torch.onnx.export(
            self.eval(),
            self.encoder.input_example(2),
            input_names=["audio_signal", "length"],
            output_names=["encoder_embeddings", "encoder_mask"],
            dynamic_shapes=({0: batch, 2: torch.export.Dim("seq_len", min=9)}, {0: batch}),
            dynamo=True,
            opset_version=20,
        )
        program = cast(torch.onnx.ONNXProgram, program)
        _remove_repeated_relu_masks(program.model.graph)
        program.save(filename)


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


def _attention(attn: Any, x: torch.Tensor, key: torch.Tensor, value: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    q = attn.transpose_for_scores(attn.query_net(x)) / attn.attn_scale
    k = attn.transpose_for_scores(key) / attn.attn_scale
    v = attn.transpose_for_scores(value)
    weights = torch.softmax(q @ k.transpose(-1, -2) + bias, dim=-1)
    return cast(torch.Tensor, attn.out_projection((weights @ v).transpose(1, 2).reshape(x.shape)))


class _CanaryDecoder(torch.nn.Module):
    def __init__(self, model: nemo_asr.models.EncDecMultiTaskModel):
        super().__init__()
        self.embedding = model.transf_decoder.embedding
        self.decoder = model.transf_decoder.decoder
        self.classifier = model.log_softmax
        self.pad = model.tokenizer.pad_id
        self.flash = model.cfg.tokenizer.type == "agg"
        cfg = model.cfg
        self.hidden_size = cfg.transf_decoder.config_dict.hidden_size
        self.max_sequence_length = cfg.transf_decoder.config_dict.max_sequence_length
        self.frames_per_second = round(1 / cfg.preprocessor.window_stride) // cfg.encoder.subsampling_factor

    def forward(
        self,
        input_ids: torch.Tensor,
        encoder_embeddings: torch.Tensor,
        encoder_mask: torch.Tensor,
        decoder_mems: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.flash:
            # Drop the v2 space for 10-token prompts. Keep 9-token prompts and single steps intact.
            # A fixed -9 slice makes Dynamo specialize the sequence length.
            input_ids = input_ids[:, input_ids.shape[1] // 10 :]
        past = decoder_mems.shape[2]
        x = self.embedding(input_ids=input_ids, start_pos=past)
        positions = torch.arange(past + input_ids.shape[1], device=x.device)
        valid = torch.cat([torch.ones_like(decoder_mems[0, :, :, 0], dtype=torch.bool), input_ids != self.pad], dim=1)
        causal = positions[None, :] <= positions[past:, None]
        bias = (1 - (causal & valid[:, None, :]).float()).unsqueeze(1) * -10000.0
        cross_bias = (1 - encoder_mask.float())[:, None, None, :] * -10000.0
        cross = torch.split(encoder_embeddings, self.hidden_size, dim=-1)
        present = []
        for i, layer in enumerate(self.decoder.layers):
            attn = layer.first_sub_layer
            z = layer.layer_norm_1(x)
            key = torch.cat([decoder_mems[2 * i], attn.key_net(z)], dim=1)
            value = torch.cat([decoder_mems[2 * i + 1], attn.value_net(z)], dim=1)
            present.extend([key, value])
            x = x + _attention(attn, z, key, value, bias)
            x = x + _attention(
                layer.second_sub_layer, layer.layer_norm_2(x), cross[2 * i], cross[2 * i + 1], cross_bias
            )
            x = x + layer.third_sub_layer(layer.layer_norm_3(x))

        logits = self.classifier(hidden_states=self.decoder.final_layer_norm(x[:, -1:]))
        return logits, torch.stack(present)

    def export(self, filename: Path) -> None:
        batch = torch.export.Dim("batch", min=1)
        history = torch.export.Dim("mems_len", min=0, max=self.max_sequence_length - 1)
        length = torch.export.Dim.AUTO
        slots = 2 * len(self.decoder.layers)
        torch.onnx.export(
            self.eval(),
            (
                torch.ones(2, 10, dtype=torch.long),
                torch.zeros(2, self.frames_per_second, slots * self.hidden_size),
                torch.ones(2, self.frames_per_second, dtype=torch.long),
                torch.zeros(slots, 2, 2, self.hidden_size),
            ),
            filename,
            input_names=["input_ids", "encoder_embeddings", "encoder_mask", "decoder_mems"],
            output_names=["logits", "decoder_hidden_states"],
            dynamic_shapes=(
                {0: batch, 1: length},
                {0: batch, 1: length},
                {0: batch, 1: length},
                {1: batch, 2: history},
            ),
            dynamo=True,
            opset_version=20,
            external_data=False,
        )
