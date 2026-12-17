"""ONNX export for Canary decoding and timestamp alignment."""
# mypy: allow-subclassing-any
# ruff: noqa: ANN401

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import nemo.collections.asr as nemo_asr
import onnx
import torch


def _export_alignment(model: nemo_asr.models.ASRModel, filename: Path) -> None:
    # Consolidate NeMo's external weights into one file for the model resolver.
    with TemporaryDirectory(dir=filename.parent) as temp:
        graph = Path(temp) / "native.onnx"
        model.cpu().eval().export(str(graph), onnx_opset_version=20)
        data = filename.with_suffix(".onnx.data")
        output = Path(temp) / filename.name
        onnx.save_model(onnx.load(graph), output, save_as_external_data=True, location=data.name, size_threshold=1024)
        onnx.checker.check_model(str(output), full_check=True)
        output.with_suffix(".onnx.data").replace(data)
        output.replace(filename)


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
        onnx.checker.check_model(str(filename), full_check=True)


def export_canary_decoder(model: nemo_asr.models.EncDecMultiTaskModel, path: Path) -> dict[str, Any]:
    """Export the decoder and optional alignment model and return the decoder configuration."""
    decoder = _CanaryDecoder(model)
    decoder.export(path / "decoder-model.onnx")
    if model.timestamps_asr_model is not None:
        _export_alignment(model.timestamps_asr_model, path / "alignment-model.onnx")
    return {
        "model_type": "nemo-conformer-aed",
        "max_sequence_length": decoder.max_sequence_length,
        "decoder_layers": len(decoder.decoder.layers),
        "decoder_hidden_size": decoder.hidden_size,
    }
