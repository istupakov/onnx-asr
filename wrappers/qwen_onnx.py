"""PyTorch wrappers and ONNX export for Qwen3-ASR and Qwen3-ForcedAligner."""
# mypy: allow-subclassing-any

from pathlib import Path
from typing import TypeAlias

import onnx
import torch
from torch import nn
from torch.nn.functional import gelu
from transformers import Qwen3ASRForConditionalGeneration, Qwen3ASRForTokenClassification
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm
from transformers.models.qwen3_asr.modeling_qwen3_asr import Qwen3ASRAudioEncoderLayer

_QwenSource: TypeAlias = Qwen3ASRForConditionalGeneration | Qwen3ASRForTokenClassification


class _QwenEncoderLayer(nn.Module):
    def __init__(self, layer: Qwen3ASRAudioEncoderLayer):
        super().__init__()
        attn = layer.self_attn
        self.heads = attn.num_heads
        self.head_dim = attn.head_dim
        self.scale = attn.scaling
        self.attn_norm = layer.self_attn_layer_norm
        projections = (attn.q_proj, attn.k_proj, attn.v_proj)
        self.qkv = nn.Linear(attn.embed_dim, 3 * attn.embed_dim, device="meta")
        self.qkv.weight = nn.Parameter(torch.cat([p.weight for p in projections]), requires_grad=False)
        self.qkv.bias = nn.Parameter(torch.cat([p.bias for p in projections]), requires_grad=False)
        self.out_proj = attn.out_proj
        self.ffn_norm = layer.final_layer_norm
        self.fc1 = layer.fc1
        self.activation = layer.activation_fn
        self.fc2 = layer.fc2

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        q, k, v = (
            projection.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
            for projection in self.qkv(self.attn_norm(x)).chunk(3, dim=-1)
        )
        scores = (q @ k.transpose(-2, -1)) * self.scale + bias
        context = torch.softmax(scores, dim=-1) @ v
        x = x + self.out_proj(context.transpose(1, 2).flatten(2))
        output: torch.Tensor = x + self.fc2(self.activation(self.fc1(self.ffn_norm(x))))
        return output


def _divide_lengths(lengths: torch.Tensor, divisor: int) -> torch.Tensor:
    # Lengths are nonnegative, so ONNX integer Div is exact. Dynamo's floor
    # correction otherwise adds CPU/GPU transfers for boolean Equal in ORT 1.23.
    if torch.onnx.is_in_onnx_export():
        return torch.onnx.ops.symbolic(
            "::Div", (lengths, lengths.new_tensor(divisor)), dtype=lengths.dtype, shape=lengths.shape, version=20
        )
    return lengths // divisor


class QwenEncoder(nn.Module):
    """Project dense log-Mel batches into independent windows of audio tokens."""

    def __init__(self, source: _QwenSource):
        """Reuse the source layers and pack each set of QKV weights once."""
        super().__init__()
        tower = source.model.audio_tower
        self.mel_bins = tower.config.num_mel_bins
        self.frames = 2 * tower.n_window
        self.tokens = (self.frames + 7) // 8
        self.window = self.tokens * (tower.n_window_infer // self.frames)
        self.convs = nn.ModuleList([tower.conv2d1, tower.conv2d2, tower.conv2d3])
        self.conv_out = tower.conv_out
        self.register_buffer("positions", tower.positional_embedding.positional_embedding[: self.tokens])
        self.layers = nn.ModuleList(_QwenEncoderLayer(layer) for layer in tower.layers)
        self.norm = tower.ln_post
        self.projector = source.model.multi_modal_projector

    def forward(self, features: torch.Tensor, features_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Accept zero-padded full CNN chunks and return embeddings with valid token counts."""
        batch, bins, frames = features.shape
        chunks = frames // self.frames
        size = chunks * self.tokens
        # Three stride-two convolutions round each chunk up independently.
        full = _divide_lengths(features_lens, self.frames)
        tail = _divide_lengths(features_lens % self.frames + 7, 8)
        audio_lens = full * self.tokens + tail

        # Each CNN chunk starts at position zero, even inside a longer attention window.
        x = features.reshape(batch, bins, chunks, self.frames).transpose(1, 2).reshape(-1, 1, bins, self.frames)
        for conv in self.convs:
            x = gelu(conv(x))
        x = self.conv_out(x.permute(0, 3, 1, 2).flatten(2)) + self.positions
        x = x.reshape(batch, size, self.conv_out.out_features)

        width = torch.sym_min(size, self.window)
        padded = (size + width - 1) // width * width
        x = nn.functional.pad(x, (0, 0, 0, padded - size)).reshape(-1, width, self.conv_out.out_features)
        valid = torch.arange(padded, device=x.device)[None, :] < audio_lens[:, None]
        # A finite bias keeps fully padded windows in mixed batches numerically safe.
        bias = (~valid).reshape(-1, 1, 1, width).to(x.dtype) * -10000.0
        for layer in self.layers:
            x = layer(x, bias)
        x = x.reshape(batch, padded, self.conv_out.out_features)[:, :size]
        return self.projector(self.norm(x)), audio_lens


def _example_features(encoder: QwenEncoder) -> tuple[torch.Tensor, torch.Tensor]:
    window_frames = encoder.window // encoder.tokens * encoder.frames
    mel = torch.zeros(2, encoder.mel_bins, window_frames + encoder.frames)
    lengths = torch.tensor([window_frames + 1, window_frames // 2])
    return mel, lengths


def export_qwen_encoder(model: Qwen3ASRForConditionalGeneration, path: Path) -> Path:
    """Export a dynamic FP32 encoder with the projector included."""
    encoder = QwenEncoder(model).eval()
    if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in encoder.parameters()):
        message = "Load Qwen3-ASR on CPU with dtype=torch.float32 before export"
        raise ValueError(message)
    batch = torch.export.Dim("batch", min=1)
    chunks = torch.export.Dim("chunks", min=1)
    path.mkdir(parents=True, exist_ok=True)
    target = path / "encoder-model.onnx"
    program = torch.onnx.export(
        encoder,
        _example_features(encoder),
        input_names=["features", "features_lens"],
        output_names=["audio_embeds", "audio_lens"],
        dynamic_shapes=({0: batch, 2: chunks * encoder.frames}, {0: batch}),
        dynamo=True,
        verbose=False,
        opset_version=20,
    )
    assert program is not None
    program.save(target, external_data=False)
    onnx.checker.check_model(str(target), full_check=True)
    return target


_KV = tuple[torch.Tensor, torch.Tensor]


_Rotary = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class _QwenRMSNorm(nn.Module):
    def __init__(self, norm: Qwen3RMSNorm):
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.variance_epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Div by Sqrt lets ORT fuse RMSNorm without a provider-specific ONNX op.
        y = x.float()
        y = y / torch.sqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        output: torch.Tensor = y.to(x.dtype) * self.weight
        return output


class _QwenDecoderLayer(nn.Module):
    def __init__(self, layer: Qwen3DecoderLayer):
        super().__init__()
        attn = layer.self_attn
        self.head_dim = attn.head_dim
        self.groups = attn.num_key_value_groups
        self.scale = attn.scaling
        self.norm = _QwenRMSNorm(layer.input_layernorm)
        projections = (attn.q_proj, attn.k_proj, attn.v_proj)
        self.widths = tuple(p.out_features for p in projections)
        self.qkv = nn.Linear(attn.q_proj.in_features, sum(self.widths), bias=False, device="meta")
        self.qkv.weight = nn.Parameter(torch.cat([p.weight for p in projections]), requires_grad=False)
        self.q_norm = _QwenRMSNorm(attn.q_norm)
        self.k_norm = _QwenRMSNorm(attn.k_norm)
        self.out_proj = attn.o_proj
        self.ffn_norm = _QwenRMSNorm(layer.post_attention_layernorm)
        self.mlp = layer.mlp

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, rotary: _Rotary, past: _KV | None = None
    ) -> tuple[torch.Tensor, _KV]:
        shape = (*x.shape[:2], -1, self.head_dim)
        q, k, v = self.qkv(self.norm(x)).split(self.widths, dim=-1)
        q = self.q_norm(q.view(shape)).transpose(1, 2)
        k = self.k_norm(k.view(shape)).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        cos, sin, order = rotary
        q = q * cos + q.index_select(-1, order) * sin
        k = k * cos + k.index_select(-1, order) * sin
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        if torch.onnx.is_in_onnx_export():
            # Broadcast KV heads across their query groups without repeating the cache.
            grouped = q.unflatten(1, (-1, self.groups))
            scores = (grouped @ k.transpose(-2, -1).unsqueeze(2)) * self.scale
            scores = scores.masked_fill(~mask.unsqueeze(2), torch.finfo(q.dtype).min)
            context = (scores.softmax(-1) @ v.unsqueeze(2)).flatten(1, 2)
        else:
            context = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        x = x + self.out_proj(context.transpose(1, 2).flatten(2))
        return x + self.mlp(self.ffn_norm(x)), (k, v)


class _QwenTextModel(nn.Module):
    def __init__(self, source: _QwenSource):
        super().__init__()
        lm = source.model.language_model
        self.embed_tokens = lm.embed_tokens
        self.rotary = lm.rotary_emb
        dim = lm.config.head_dim
        order = torch.arange(dim, device=lm.embed_tokens.weight.device).roll(dim // 2)
        self.register_buffer("rotate_half", order)
        self.layers = nn.ModuleList(_QwenDecoderLayer(layer) for layer in lm.layers)
        self.norm = _QwenRMSNorm(lm.norm)

    def _forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: tuple[_KV, ...] | None = None,
    ) -> tuple[torch.Tensor, tuple[_KV, ...]]:
        # Causality follows physical slots. RoPE positions exclude padding.
        slots = torch.arange(attention_mask.shape[1], device=x.device)
        causal = slots[None, :] <= slots[-x.shape[1] :, None]
        mask = attention_mask[:, None, None, :] & causal
        # Move the sign into the shared sine so each half rotation is one Gather.
        cos, sin = self.rotary(x, position_ids)
        half = sin[..., : sin.shape[-1] // 2]
        rotary = (cos.unsqueeze(1), torch.cat((-half, half), dim=-1).unsqueeze(1), self.rotate_half)
        present = []
        cache = past_key_values if past_key_values is not None else (None,) * len(self.layers)
        for layer, past in zip(self.layers, cache, strict=True):
            x, kv = layer(x, mask, rotary, past)
            if past_key_values is not None:
                present.append(kv)
        return x, tuple(present)


class QwenDecoder(_QwenTextModel):
    """Run left-padded prefill or cached decoding and score the next token."""

    def __init__(self, source: Qwen3ASRForConditionalGeneration):
        """Share the language model weights, including the tied output projection."""
        super().__init__(source)
        self.lm_head = source.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        audio_embeds: torch.Tensor,
        audio_indices: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: tuple[_KV, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[_KV, ...]]:
        """Use -1 for text and padding, and supply at least one audio slot even during decode."""
        text = self.embed_tokens(input_ids)
        indices = audio_indices.clamp_min(0).unsqueeze(-1).expand_as(text)
        audio = audio_embeds.gather(1, indices)
        x = torch.where(audio_indices.unsqueeze(-1) >= 0, audio, text)

        x, present = self._forward(x, attention_mask, position_ids, past_key_values)
        hidden = self.norm(x[:, -1])
        if torch.onnx.is_in_onnx_export():
            # Keep a single initializer for embedding lookup and projection.
            logits = torch.onnx.ops.symbolic(
                "::Gemm",
                (hidden, self.lm_head.weight),
                {"transB": 1},
                dtype=hidden.dtype,
                shape=(hidden.shape[0], self.lm_head.out_features),
                version=20,
            )
        else:
            logits = self.lm_head(hidden)
        logprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
        values, ids = torch.topk(logprobs, k=1, dim=-1)
        return logprobs, ids, values, present


def export_qwen_decoder(model: Qwen3ASRForConditionalGeneration, path: Path) -> Path:
    """Export a dynamic FP32 prefill and decode graph with external weights."""
    if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in model.model.language_model.parameters()):
        message = "Load Qwen3-ASR on CPU with dtype=torch.float32 before export"
        raise ValueError(message)
    path.mkdir(parents=True, exist_ok=True)
    target = path / "decoder-model.onnx"
    decoder = QwenDecoder(model).eval()
    config = model.model.language_model.config
    layers = len(decoder.layers)
    batch, seq, audio, past = (torch.export.Dim(name) for name in ("batch", "seq", "audio", "past"))
    ids = torch.zeros(2, 5, dtype=torch.long)
    embeds = torch.zeros(2, 4, config.hidden_size)
    mask = torch.ones(2, 8, dtype=torch.bool)
    shape = (2, config.num_key_value_heads, 3, config.head_dim)
    cache = tuple((torch.zeros(shape), torch.zeros(shape)) for _ in range(layers))
    kv = {0: batch, 2: past}
    tokens = {0: batch, 1: seq}
    names = [f"{kind}.{i}" for i in range(layers) for kind in ("key", "value")]
    program = torch.onnx.export(
        decoder,
        (ids, embeds, ids.clone(), mask, ids.clone(), cache),
        input_names=["input_ids", "audio_embeds", "audio_indices", "attention_mask", "position_ids"]
        + ["past_" + n for n in names],
        output_names=["logprobs", "token_ids", "token_logprobs"] + ["present_" + n for n in names],
        dynamic_shapes=(
            tokens,
            {0: batch, 1: audio},
            tokens,
            {0: batch, 1: torch.export.Dim.AUTO},
            tokens,
            ((kv, kv),) * layers,
        ),
        opset_version=20,
        dynamo=True,
        verbose=False,
    )
    assert program is not None
    program.save(target, external_data=True)
    onnx.checker.check_model(str(target), full_check=True)
    return target


class QwenAligner(_QwenTextModel):
    """Predict time classes for a right-padded transcript in one causal pass."""

    def __init__(self, source: Qwen3ASRForTokenClassification):
        """Reuse the aligner's audio tower, text layers and classification head."""
        super().__init__(source)
        self.encoder = QwenEncoder(source)
        self.score = source.score
        self.pad_token_id = source.config.pad_token_id

    def forward(self, features: torch.Tensor, features_lens: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Insert audio between the first two IDs (audio start/end) and score input_ids[:, 2:]."""
        audio, audio_lens = self.encoder(features, features_lens)
        text = self.embed_tokens(input_ids)
        x = torch.cat((text[:, :1], audio, text[:, 1:]), dim=1)

        # Mask the gap before audio_end so shorter recordings keep contiguous RoPE positions.
        audio_mask = torch.arange(audio.shape[1], device=x.device) < audio_lens[:, None]
        text_mask = input_ids != self.pad_token_id
        mask = torch.cat((text_mask[:, :1], audio_mask, text_mask[:, 1:]), dim=1)
        positions = (mask.long().cumsum(dim=1) - 1).clamp_min(0)
        x, _ = self._forward(x, mask, positions)

        hidden = self.norm(x[:, audio.shape[1] + 2 :])
        logits: torch.Tensor = self.score(hidden)
        return logits.argmax(dim=-1)


def export_qwen_aligner(model: Qwen3ASRForTokenClassification, path: Path) -> Path:
    """Export the combined FP32 forced aligner with external weights."""
    if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in model.parameters()):
        message = "Load Qwen3-ForcedAligner on CPU with dtype=torch.float32 before export"
        raise ValueError(message)
    aligner = QwenAligner(model).eval()
    batch = torch.export.Dim("batch", min=1)
    chunks = torch.export.Dim("chunks", min=1)
    seq = torch.export.Dim("seq", min=4)
    ids = torch.zeros(2, 5, dtype=torch.long)
    ids[:, -2:] = model.config.timestamp_token_id
    path.mkdir(parents=True, exist_ok=True)
    target = path / "alignment-model.onnx"
    program = torch.onnx.export(
        aligner,
        (*_example_features(aligner.encoder), ids),
        input_names=["features", "features_lens", "input_ids"],
        output_names=["timestamp_ids"],
        dynamic_shapes=({0: batch, 2: chunks * aligner.encoder.frames}, {0: batch}, {0: batch, 1: seq}),
        opset_version=20,
        dynamo=True,
        verbose=False,
    )
    assert program is not None
    program.save(target, external_data=True)
    onnx.checker.check_model(str(target), full_check=True)
    return target
