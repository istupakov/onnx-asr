"""SenseVoiceSmall wrapper for batched CTC inference and ONNX export."""
# mypy: allow-subclassing-any, allow-untyped-decorators

import json
import re
from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
import torch
from funasr import AutoModel  # type: ignore[import-not-found]
from funasr.models.sense_voice.model import EncoderLayerSANM  # type: ignore[import-not-found]
from huggingface_hub import snapshot_download


class SenseVoiceASR:
    """Original FunASR model and deterministic reference frontend."""

    def __init__(self, model: str | Path, device: str = "cpu"):
        """Load a local SenseVoiceSmall checkpoint directory or a Hugging Face model ID."""
        if not Path(model).is_dir():
            model = snapshot_download(
                str(model),
                allow_patterns=["configuration.json", "config.yaml", "model.pt", "am.mvn", "*.bpe.model"],
            )
        self.model, config = AutoModel.build_model(
            model=str(model),
            hub="hf",
            device=device,
            ncpu=torch.get_num_threads(),
            trust_remote_code=False,
            ignore_init_mismatch=False,
        )
        self.device = device
        self.frontend = config["frontend"]
        self.frontend.dither = 0.0
        self.tokenizer = config["tokenizer"]
        self.lfr_cmvn = _LfrCmvn(self.frontend.cmvn, self.frontend.lfr_m, self.frontend.lfr_n).to(device)

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray, *, language: str, itn: bool = True) -> str:
        """Decode one 16 kHz waveform with FunASR and strip the leading control tokens."""
        results, _ = self.model.inference(
            data_in=[audio],
            key=["audio"],
            tokenizer=self.tokenizer,
            frontend=self.frontend,
            device=self.device,
            language=language,
            use_itn=itn,
        )
        return re.sub(r"^(?:<\|[^|]+\|>)+", "", results[0]["text"]).lstrip()

    @torch.no_grad()
    def export(self, path: str | Path) -> None:
        """Export the FP32 graph, SentencePiece vocabulary and prompt IDs."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        device = self.model.embed.weight.device
        languages = self.model.lid_dict
        textnorm = self.model.textnorm_dict
        inputs = (
            torch.randn(2, 100, self.frontend.n_mels, device=device),
            torch.tensor([100, 79], device=device),
            torch.tensor([languages["auto"], languages["en"]], device=device),
            torch.tensor([textnorm["withitn"], textnorm["woitn"]], device=device),
        )
        batch = torch.export.Dim("batch", min=1)
        frames = torch.export.Dim("frames", min=1)
        program = torch.onnx.export(
            _SenseVoiceCtc(self).for_export(),
            inputs,
            input_names=["features", "features_lens", "language", "textnorm"],
            output_names=["logprobs", "logprobs_lens", "token_ids", "token_logprobs"],
            dynamic_shapes=({0: batch, 1: frames}, {0: batch}, {0: batch}, {0: batch}),
            opset_version=20,
            dynamo=True,
        )
        assert program is not None
        program.model.ir_version = 10
        filename = path / "model.onnx"
        program.save(filename, external_data=False)
        onnx.checker.check_model(str(filename), full_check=True)

        sp = self.tokenizer.sp
        with (path / "vocab.txt").open("w", encoding="utf-8") as vocab:
            for i in range(sp.vocab_size()):
                piece = "<blk>" if i == self.model.blank_id else sp.id_to_piece(i)
                vocab.write(f"{piece} {i}\n")
        config = {
            "model_type": "sensevoice",
            "features_size": self.frontend.n_mels,
            "subsampling_factor": self.frontend.lfr_n,
            "language_slots": languages,
            "default_language": "auto",
            "textnorm": textnorm,
        }
        (path / "config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")


class _LfrCmvn(torch.nn.Module):
    """Stack neighboring FBank frames and apply the checkpoint's CMVN statistics."""

    neg_mean: torch.Tensor
    inv_stddev: torch.Tensor

    def __init__(self, cmvn: torch.Tensor, window: int, stride: int):
        super().__init__()
        self.window = window
        self.stride = stride
        self.register_buffer("neg_mean", cmvn[0])
        self.register_buffer("inv_stddev", cmvn[1])

    def forward(self, features: torch.Tensor, features_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert [B, T, 80] to [B, ceil(T / 6), 560] with zero padding after CMVN."""
        batch, frames, _ = features.shape
        centers = torch.arange(0, frames, self.stride, device=features.device)
        offsets = torch.arange(self.window, device=features.device) - (self.window - 1) // 2
        # Repeat each recording's edge frames, never the padding of a shorter batch item.
        indices = torch.minimum(centers[:, None] + offsets, features_lens[:, None, None] - 1).clamp_min(0)
        # Gather whole frames without expanding the indices across mel bins.
        indices = indices + torch.arange(batch, device=features.device)[:, None, None] * frames
        stacked = features.flatten(0, 1).index_select(0, indices.flatten())
        stacked = stacked.reshape(batch, centers.shape[0], self.window * features.shape[2])
        normalized = (stacked + self.neg_mean) * self.inv_stddev
        valid = centers[None, :] < features_lens[:, None]
        lengths = (features_lens + self.stride - 1) // self.stride
        return normalized.masked_fill(~valid[:, :, None], 0.0), lengths


class _ScaledEncoderLayer(torch.nn.Module):
    """Scale the final SANM residual before it can overflow in FP16."""

    scale = 0.25

    def __init__(self, layer: EncoderLayerSANM):
        super().__init__()
        if not layer.normalize_before or layer.concat_after or layer.in_size != layer.size:
            msg = "Unsupported final SenseVoice encoder layer"
            raise ValueError(msg)
        self.layer = layer
        projection = deepcopy(layer.feed_forward.w_2)
        projection.weight.mul_(self.scale)
        projection.bias.mul_(self.scale)
        layer.feed_forward.w_2 = projection

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the inference path with both branches scaled by the same factor."""
        layer = self.layer
        x = x + layer.self_attn(layer.norm1(x), mask)
        return x * self.scale + layer.feed_forward(layer.norm2(x)), mask


class _SenseVoiceCtc(torch.nn.Module):
    """Run SenseVoiceSmall from FBank features with independent prompts per recording."""

    def __init__(self, source: SenseVoiceASR):
        super().__init__()
        self.lfr_cmvn = source.lfr_cmvn
        self.embed = source.model.embed
        self.encoder = source.model.encoder
        self.ctc_lo = source.model.ctc.ctc_lo

    @torch.no_grad()
    def for_export(self) -> "_SenseVoiceCtc":
        """Copy the module structure while sharing unchanged weights with FunASR."""
        model = deepcopy(self, {id(p): p for p in self.parameters()})
        layers = model.encoder.encoders
        layers[-1] = _ScaledEncoderLayer(layers[-1])
        # LayerNorm(s*x, s²*epsilon) = LayerNorm(x, epsilon) for positive s.
        model.encoder.after_norm.eps *= _ScaledEncoderLayer.scale**2
        model.eval()
        return model

    def forward(
        self, features: torch.Tensor, features_lens: torch.Tensor, language: torch.Tensor, textnorm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return full log probabilities, lengths and per-frame top-1 IDs and scores, including the four prompts."""
        speech, lengths = self.lfr_cmvn(features, features_lens)
        # FunASR reserves embedding IDs 1 and 2 for the two fixed emotion/event queries.
        prompt_ids = torch.stack((language, torch.ones_like(language), torch.full_like(language, 2), textnorm), dim=1)
        prompts = self.embed(prompt_ids)
        encoded, encoded_lens = self.encoder(torch.cat((prompts, speech), dim=1), lengths + prompts.shape[1])
        logprobs = torch.log_softmax(self.ctc_lo(encoded), dim=-1)
        values, indices = torch.topk(logprobs, k=1, dim=-1)
        return logprobs, encoded_lens.to(torch.int64), indices.squeeze(-1), values.squeeze(-1)
