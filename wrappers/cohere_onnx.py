"""Export Cohere Transcribe 2 with packed attention caches and both timing heads."""
# mypy: allow-subclassing-any

from collections import defaultdict
from pathlib import Path
from typing import cast

import numpy as np
import onnx
import onnx_ir as ir
import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention
from transformers import CohereAsrV2ForConditionalGeneration
from transformers.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2AlignmentHeadConfig,
    CohereAsrV2DecoderConfig,
    CohereAsrV2EncoderConfig,
)
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
    CohereAsrV2Attention,
    CohereAsrV2CrossAttention,
    CohereAsrV2RMSNorm,
    apply_rotary_pos_emb,
)


class _CohereEncoder(nn.Module):
    def __init__(self, source: CohereAsrV2ForConditionalGeneration):
        super().__init__()
        self.encoder = source.model.encoder
        self.projector = source.model.multi_modal_projector
        self.alignment = source.alignment_head
        cfg = source.config.alignment_head_config
        assert isinstance(cfg, CohereAsrV2AlignmentHeadConfig)
        # Index zero is the subsampler output.
        self.taps = [cfg.word_timestamp_layer + 1, cfg.word_boundary_layer + 1]
        self.cross_kv = nn.ModuleList(
            nn.ModuleList([a.k_proj, a.k_norm, a.v_proj])
            for a in (layer.encoder_attn for layer in source.model.decoder.layers)
        )
        self.head_dim = source.model.decoder.layers[0].encoder_attn.head_dim

    def forward(
        self, audio_signal: torch.Tensor, length: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = audio_signal.transpose(1, 2)
        mask = torch.arange(features.shape[1], device=features.device)[None, :] < length[:, None]
        encoded = self.encoder(features, attention_mask=mask.long(), output_hidden_states=self.taps)
        x = self.projector(encoded.last_hidden_state)
        kv: list[torch.Tensor] = []
        for projections in self.cross_kv:
            k_proj, k_norm, v_proj = cast(nn.ModuleList, projections)
            keys = k_proj(x).unflatten(-1, (-1, self.head_dim))
            kv.extend((k_norm(keys).flatten(2), v_proj(x)))
        timing = self.alignment(encoded.hidden_states, features, mask.long())
        return (
            torch.cat(kv, dim=-1),
            encoded.attention_mask.long(),
            timing.word_timestamp_logits,
            timing.word_boundary_logits,
        )


class _CohereDecoder(nn.Module):
    def __init__(self, source: CohereAsrV2ForConditionalGeneration):
        super().__init__()
        self.decoder = source.model.decoder
        self.classifier = source.proj_out
        cfg = source.config.decoder_config
        assert isinstance(cfg, CohereAsrV2DecoderConfig)
        self.width = cfg.hidden_size
        self.kv_width = cfg.num_key_value_heads * cfg.head_dim

    @staticmethod
    def _heads(x: torch.Tensor, attn: CohereAsrV2Attention | CohereAsrV2CrossAttention) -> torch.Tensor:
        return x.reshape(x.shape[0], x.shape[1], -1, attn.head_dim).transpose(1, 2)

    @staticmethod
    def _attention(
        attn: CohereAsrV2Attention | CohereAsrV2CrossAttention,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # Expand grouped keys and values only for attention, keeping the cache compact.
        if attn.num_key_value_groups > 1:
            k = k.repeat_interleave(attn.num_key_value_groups, dim=1)
            v = v.repeat_interleave(attn.num_key_value_groups, dim=1)
        y = scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=attn.scaling)
        return cast(torch.Tensor, attn.o_proj(y.transpose(1, 2).flatten(2)))

    def forward(
        self,
        input_ids: torch.Tensor,
        encoder_embeddings: torch.Tensor,
        encoder_mask: torch.Tensor,
        decoder_mems: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.decoder.embed_tokens(input_ids)
        past = decoder_mems.size(2)
        positions = torch.arange(input_ids.size(1), device=x.device) + past
        cos, sin = self.decoder.rotary_emb(x, position_ids=positions[None])
        causal = torch.arange(past + input_ids.size(1), device=x.device)[None, :] <= positions[:, None]
        valid = encoder_mask[:, None, None, :].bool()
        cross = torch.split(encoder_embeddings, self.width, dim=-1)
        present: list[torch.Tensor] = []
        for i, layer in enumerate(self.decoder.layers):
            a = layer.self_attn
            z = layer.input_layernorm(x)
            q = a.q_norm(self._heads(a.q_proj(z), a))
            k = a.k_norm(self._heads(a.k_proj(z), a))
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            key = torch.cat((decoder_mems[2 * i], k.transpose(1, 2).flatten(2)), dim=1)
            value = torch.cat((decoder_mems[2 * i + 1], a.v_proj(z)), dim=1)
            present.extend((key, value))
            x = x + self._attention(a, q, self._heads(key, a), self._heads(value, a), causal)

            a = layer.encoder_attn
            z = layer.post_attention_layernorm(x)
            q = a.q_norm(self._heads(a.q_proj(z), a))
            k, v = self._heads(cross[2 * i], a), self._heads(cross[2 * i + 1], a)
            x = x + self._attention(a, q, k, v, valid)
            x = x + layer.mlp(layer.final_layernorm(x))

        logits = self.classifier(self.decoder.norm(x[:, -1:]))
        # The Canary-compatible logits output contains log probabilities.
        return logits.log_softmax(-1), torch.stack(present)


def _pack_qkv(graph: ir.Graph, layers: int) -> None:
    """Combine the three self-attention projections, keeping their original output order."""
    groups: dict[ir.Value, list[ir.Node]] = defaultdict(list)
    for node in graph:
        if node.op_type != "MatMul" or (x := node.inputs[0]) is None:
            continue
        namespace = node.metadata_props.get("namespace", "")
        if any(f".self_attn.{part}_proj:" in namespace for part in "qkv"):
            groups[x].append(node)

    if len(groups) != layers:
        msg = f"Expected {layers} Cohere QKV projections, found {len(groups)}"
        raise ValueError(msg)
    for packed, (x, nodes) in enumerate(groups.items()):
        weights = [n.inputs[1] for n in nodes]
        arrays = [w.const_value.numpy() for w in weights if w is not None and w.const_value is not None]
        if len(arrays) != 3:
            msg = "Missing Cohere QKV weights"
            raise ValueError(msg)
        name = f"qkv_{packed}"
        weight = ir.val(name + "_weight", const_value=ir.tensor(np.concatenate(arrays, axis=1)))
        widths = ir.val(name + "_widths", const_value=ir.tensor([a.shape[1] for a in arrays], dtype=ir.DataType.INT64))
        graph.register_initializer(weight)
        graph.register_initializer(widths)
        projection = ir.node("MatMul", [x, weight], name=name)
        projection.outputs[0].type = x.type
        split = ir.node("Split", [projection.outputs[0], widths], {"axis": -1}, num_outputs=3, name=name + "_split")
        graph.insert_before(nodes[0], [projection, split])
        for node, output in zip(nodes, split.outputs, strict=True):
            original = node.outputs[0]
            output.type, output.shape = original.type, original.shape
            original.replace_all_uses_with(output)
        graph.remove(nodes, safe=True)
        for w in weights:
            assert w is not None
            assert w.name is not None
            if not w.consumers():
                del graph.initializers[w.name]


def _fuse_rms_norms(graph: ir.Graph, module: nn.Module) -> None:
    """Expose the standard Div pattern for ORT's SimplifiedLayerNormalization fusion."""
    # The encoder graph also contains key norms from the decoder's cross-attention.
    eps = {
        f"{name}.weight": norm.variance_epsilon
        for name, norm in module.named_modules()
        if isinstance(norm, CohereAsrV2RMSNorm)
    }
    constants: dict[float, ir.Value] = {}
    for node in list(graph):
        if node.op_type != "Reciprocal" or (root := node.inputs[0]) is None:
            continue
        sqrt = root.producer()
        if sqrt is None or sqrt.op_type != "Sqrt" or (variance := sqrt.inputs[0]) is None:
            continue
        (mul,) = node.outputs[0].consumers()
        (scale,) = mul.outputs[0].consumers()
        if mul.op_type != "Mul" or scale.op_type != "Mul":
            msg = "Unexpected Cohere RMSNorm graph"
            raise ValueError(msg)
        if scale.inputs[0] is not mul.outputs[0]:
            scale.replace_input_with(1, scale.inputs[0])
            scale.replace_input_with(0, mul.outputs[0])
        # Dynamo can simplify away the very small epsilon in the original checkpoint.
        if (producer := variance.producer()) is not None and producer.op_type == "ReduceMean":
            weight = scale.inputs[1]
            assert weight is not None
            assert weight.name is not None
            value = eps[weight.name]
            if value not in constants:
                epsilon = ir.val(f"rms_eps_{len(constants)}", const_value=ir.tensor(np.float32(value)))
                graph.register_initializer(epsilon)
                constants[value] = epsilon
            add = ir.node("Add", [variance, constants[value]])
            add.outputs[0].type, add.outputs[0].shape = variance.type, variance.shape
            graph.insert_before(sqrt, add)
            sqrt.replace_input_with(0, add.outputs[0])
        x = mul.inputs[0] if mul.inputs[1] is node.outputs[0] else mul.inputs[1]
        mul.op_type = "Div"
        mul.replace_input_with(0, x)
        mul.replace_input_with(1, root)
        graph.remove(node, safe=True)


def _fix_count_types(graph: ir.Graph) -> None:
    # Dynamo can divide FP32 sums by INT64 counts in the masked group norms.
    # Reuse the FP32 cast already emitted for the mean of the same group.
    casts = {}
    for node in graph:
        if node.op_type == "Cast" and node.outputs[0].dtype == ir.DataType.FLOAT:
            casts[node.inputs[0]] = node.outputs[0]
        if node.op_type == "Div":
            numerator, count = node.inputs
            if (
                numerator is not None
                and numerator.dtype == ir.DataType.FLOAT
                and count is not None
                and count.dtype == ir.DataType.INT64
                and count in casts
            ):
                node.replace_input_with(1, casts[count])


def export_cohere(model: CohereAsrV2ForConditionalGeneration, path: Path) -> None:
    """Export FP32 encoder and decoder with dynamic batch, frame and history lengths."""
    batch = torch.export.Dim("batch", min=1)
    frames = torch.export.Dim("frames", min=1)
    history = torch.export.Dim("past", min=0, max=model.generation_config.max_length - 1)
    encoder_config = model.config.encoder_config
    assert isinstance(encoder_config, CohereAsrV2EncoderConfig)
    encoder_path = path / "encoder-model.onnx"
    encoder = _CohereEncoder(model).eval()
    program = torch.onnx.export(
        encoder,
        (torch.zeros(2, encoder_config.num_mel_bins, 401), torch.tensor([400, 273])),
        input_names=["audio_signal", "length"],
        output_names=["encoder_embeddings", "encoder_mask", "alignment_logits", "word_boundary_logits"],
        dynamic_shapes=({0: batch, 2: torch.export.Dim.AUTO}, {0: batch}),
        dynamo=True,
        opset_version=20,
    )
    assert program is not None
    _fix_count_types(program.model.graph)
    _pack_qkv(program.model.graph, encoder_config.num_hidden_layers)
    _fuse_rms_norms(program.model.graph, encoder)
    program.save(encoder_path)
    onnx.checker.check_model(str(encoder_path), full_check=True)

    decoder = _CohereDecoder(model).eval()
    slots = 2 * len(decoder.decoder.layers)
    decoder_path = path / "decoder-model.onnx"
    program = torch.onnx.export(
        decoder,
        (
            torch.ones(2, 6, dtype=torch.long),
            torch.zeros(2, 19, slots * decoder.width),
            torch.ones(2, 19, dtype=torch.long),
            torch.zeros(slots, 2, 3, decoder.kv_width),
        ),
        input_names=["input_ids", "encoder_embeddings", "encoder_mask", "decoder_mems"],
        output_names=["logits", "decoder_hidden_states"],
        dynamic_shapes=(
            {0: batch, 1: torch.export.Dim.AUTO},
            {0: batch, 1: frames},
            {0: batch, 1: frames},
            {1: batch, 2: history},
        ),
        dynamo=True,
        opset_version=20,
    )
    assert program is not None
    _pack_qkv(program.model.graph, len(decoder.decoder.layers))
    _fuse_rms_norms(program.model.graph, decoder)
    program.save(decoder_path)
    onnx.checker.check_model(str(decoder_path), full_check=True)
