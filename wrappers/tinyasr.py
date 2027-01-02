"""Full-context PyTorch inference and ONNX export for Telegram TinyASR."""
# mypy: allow-subclassing-any, allow-untyped-decorators

import json
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file  # type: ignore[import-not-found, unused-ignore]
from torch import nn

from onnx_asr.models.tinyasr import _language_masks, _TinyAsrConfig, _token_context
from onnx_asr.preprocessors.numpy_preprocessor import KaldiPreprocessorNumpy

REVISION = "688bb321efd4609a4ff1378647faba0a6ce4e48e"
_ARCHITECTURES = {
    "zipformer": (
        "zipformer_v9a",
        ("scaling", "encoder_interface", "subsampling", "zipformer", "decoder", "joiner", "scaling_converter"),
    ),
    "zapformer": (
        "zapformer_v10",
        (
            "scaling",
            "encoder_interface",
            "zapformer_modules",
            "zapformer_utils",
            "zap_subsampling",
            "zapformer",
            "decoder",
            "joiner",
        ),
    ),
}


@contextmanager
def _load_modules(source: Path, architecture: str, *, for_export: bool = False) -> Iterator[ModuleType]:
    """Import the pinned training code with PyTorch equivalents for Icefall and k2 inference calls."""
    _, names = _ARCHITECTURES[architecture]
    with TemporaryDirectory(prefix="tinyasr_") as tmp:
        package = ModuleType(Path(tmp).name)
        package.__path__ = [tmp]
        for name in names:
            code = (source / f"{name}.py").read_text(encoding="utf-8")
            for dependency in names:
                code = code.replace(f"from {dependency} import", f"from .{dependency} import")
            # Skip unused streaming state methods when TorchScript traces the offline encoder.
            code = (
                code.replace("@torch.jit.export", "")
                .replace("from icefall.utils import make_pad_mask", "")
                .replace("from icefall.utils import torch_autocast", "")
                .replace("torch_autocast(", 'torch.amp.autocast("cuda", ')
                .replace("from torch.cuda.amp import custom_bwd, custom_fwd", "")
                .replace("@custom_fwd", '@torch.amp.custom_fwd(device_type="cuda")')
                .replace("@custom_bwd", '@torch.amp.custom_bwd(device_type="cuda")')
                .replace("import k2\n", "")
                .replace("k2.swoosh_l_forward(", "SwooshLForward(")
                .replace("k2.swoosh_r_forward(", "SwooshRForward(")
            )
            # Pad then slice instead of exporting If nodes for dynamic TensorRT profiles.
            if for_export and name == "scaling_converter":
                start = code.index("        if seq_len < self.kernel_size:")
                end = code.index("        chunk_scale =", start)
                scale = """
        pad = left_edge.new_zeros((num_channels, seq_len))
        left_edge = torch.cat((left_edge, pad), dim=1)[:, :seq_len]
        right_edge = torch.cat((pad, right_edge), dim=1)[:, self.kernel_size:]
"""
                code = code[:start] + scale + code[end:]
            if for_export and name == "zipformer":
                start = code.index("        pad = d_seq_len * ds - seq_len")
                end = code.index("        src = src.reshape(d_seq_len", start)
                padding = """
        extra = src[-1:].expand(ds - 1, batch_size, in_channels)
        src = torch.cat((src, extra), dim=0)[:d_seq_len * ds]
"""
                code = code[:start] + padding + code[end:]
            (Path(tmp) / f"{name}.py").write_text(code, encoding="utf-8")

        sys.modules[package.__name__] = package
        try:
            for name in names:
                import_module(f"{package.__name__}.{name}")
            yield package
        finally:
            for name in names:
                sys.modules.pop(f"{package.__name__}.{name}", None)
            del sys.modules[package.__name__]


def _load_checkpoint(model: str) -> tuple[Path, dict[str, Any], list[str], dict[str, torch.Tensor]]:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", model):
        msg = f"Invalid TinyASR checkpoint name: {model}"
        raise ValueError(msg)
    repo = "TelegramMessenger/TinyASR"
    checkpoint = f"checkpoints/float32/{model}"
    config_path = hf_hub_download(repo, f"{checkpoint}/config.json", revision=REVISION)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if config["architecture"] not in _ARCHITECTURES:
        msg = f"Unsupported TinyASR architecture for {model}: {config['architecture']}"
        raise ValueError(msg)

    directory, names = _ARCHITECTURES[config["architecture"]]
    filenames = ("model.safetensors", "model.dequantized.safetensors")
    root = Path(
        snapshot_download(
            repo,
            revision=REVISION,
            allow_patterns=[f"train/{directory}/{name}.py" for name in names]
            + [f"{checkpoint}/{name}" for name in ("tokens.json", *filenames)],
        )
    )
    path = root / checkpoint
    for filename in filenames:
        if (path / filename).is_file():
            weights = load_file(path / filename)
            break
    else:
        msg = f"No TinyASR weights found for {model}"
        raise FileNotFoundError(msg)

    if model == "uz":
        # Telegram exports uz with DROP_LANGS=ru. Only the FP32 weights retain the second language block.
        # https://huggingface.co/TelegramMessenger/TinyASR/blob/688bb321efd4609a4ff1378647faba0a6ce4e48e/train/support/export_tzf2.py#L103
        cfg = config["runtime_config"]
        start = cfg["shared"] + cfg["lang_size"]
        end = start + cfg["lang_size"]
        weights["lang_embed.weight"] = weights["lang_embed.weight"][[0, 2, 3, 4]]
        for key in ("decoder.embedding.weight", "joiner.output_linear.weight", "joiner.output_linear.bias"):
            tensor = weights[key]
            weights[key] = torch.cat((tensor[:start], tensor[end:]))

    # Some checkpoints omit unused language blocks from the embedding and output layers.
    vocab = weights["decoder.embedding.weight"].shape[0]
    tokens = json.loads((path / "tokens.json").read_text(encoding="utf-8"))
    if len(tokens) < vocab or any(token != "<unused>" for token in tokens[vocab:]):
        msg = f"Incompatible TinyASR vocabulary for {model}: {len(tokens)} tokens for {vocab} embeddings"
        raise ValueError(msg)
    return root / "train" / directory, config, tokens[:vocab], weights


class TinyAsr(nn.Module):
    """TinyASR Zipformer or Zapformer with greedy RNN-T or TDT decoding."""

    masks: torch.Tensor

    def __init__(self, model: str = "en-ru-uk", device: str = "cpu", *, _for_export: bool = False):
        """Load the float32 checkpoint and its matching model code."""
        super().__init__()
        source, config, self.tokens, weights = _load_checkpoint(model)
        cfg = config["runtime_config"]
        stacks = {
            key[:-2]: tuple(cfg[f"{key[:-2]}.{i}"] for i in range(cfg["n_stacks"])) for key in cfg if key.endswith(".0")
        }
        lstm_hidden = weights["decoder.lstm.weight_hh_l0"].shape[1] if "decoder.lstm.weight_hh_l0" in weights else 0
        durations = (
            weights["joiner.duration_linear.weight"].shape[0] if "joiner.duration_linear.weight" in weights else 0
        )
        self.tdt = bool(durations)
        self.architecture = config["architecture"]
        blank = cfg.get("blank", 0)
        decoder_dim = weights["decoder.embedding.weight"].shape[1]
        joiner_dim = weights["joiner.output_linear.weight"].shape[1]
        with _load_modules(source, self.architecture, for_export=_for_export) as modules:
            self.lang_embed = nn.Embedding(*weights["lang_embed.weight"].shape)
            self.lang_dec = nn.Embedding(*weights["lang_dec.weight"].shape) if "lang_dec.weight" in weights else None
            if self.architecture == "zapformer":
                self.encoder_embed = modules.zap_subsampling.Conv2dSubsampling(80, self.lang_embed.embedding_dim)
                self.encoder = modules.zapformer.Zapformer(
                    input_dim=self.lang_embed.embedding_dim,
                    output_downsampling_factor=cfg["output_downsampling_factor"],
                    conv_params=stacks.pop("cnn_module_kernel"),
                    feedforward_multiple=tuple(
                        weights[f"encoder.encoders.{i}.layers.0.feed_forward1.in_proj.weight"].shape[0] // dim
                        for i, dim in enumerate(stacks["encoder_dim"])
                    ),
                    causal=True,
                    chunk_size=(-1,),
                    **stacks,
                )
                decoder_options = {"dec_conv2_k": cfg["dec_conv2_k"]}
            else:
                self.encoder_embed = modules.subsampling.Conv2dSubsampling(80, self.lang_embed.embedding_dim)
                self.encoder = modules.zipformer.Zipformer2(
                    **stacks,
                    encoder_unmasked_dim=stacks["encoder_dim"],
                    pos_dim=cfg["pos_dim"],
                    causal=True,
                    chunk_size=(-1,),
                )
                decoder_options = {"lstm_hidden": lstm_hidden}
            self.decoder = modules.decoder.Decoder(
                len(self.tokens), decoder_dim, blank, cfg["context"], **decoder_options
            )
            self.joiner = modules.joiner.Joiner(
                max(stacks["encoder_dim"]),
                decoder_dim,
                joiner_dim,
                len(self.tokens),
                num_durations=durations,
            )
            self.load_state_dict({key: weights[key] for key in self.state_dict()})
            self.to(device).eval()

            if _for_export:
                if self.architecture == "zapformer":
                    self.encoder.warmup_angular_freq_bases(2000, 0, torch.device(device))
                else:
                    modules.scaling_converter.convert_scaled_to_non_scaled(self, inplace=True, is_onnx=True)

        text = config["text_config"]
        languages = [text[f"lang.{i}"].lower() for i in range(cfg["n_langs"])]
        self.config: _TinyAsrConfig = {
            "model_type": "tinyasr",
            # The exported encoder has a fixed positional table for 2,000 frames at 50 Hz.
            "max_audio_samples": 40 * 16_000,
            "language_slots": {code: i for i, code in enumerate(languages)},
            "shared_vocab_size": cfg["shared"],
            "language_vocab_size": cfg["lang_size"],
            "context_size": cfg["context"],
            "joiner_hidden_size": joiner_dim,
            "decoder_hidden_size": lstm_hidden,
            "blank_idx": blank,
            "eou_idx": 12,
            "subsampling_factor": 4,
            "max_tokens_per_step": 5 if self.tdt else 3,
            "first_block_all": bool(cfg.get("first_block_all", 1)),
            "language_characters": {
                code: chars for i, code in enumerate(languages) if (chars := text.get(f"lang.{i}.own"))
            },
        }
        self.preprocessor = KaldiPreprocessorNumpy("kaldi_vosk")
        masks = _language_masks(self.tokens, self.config)
        self.register_buffer("masks", torch.from_numpy(masks).to(device), persistent=False)

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray, language: str) -> str:
        """Transcribe one mono 16 kHz waveform in the selected language."""
        languages = self.config["language_slots"]
        language = language.strip().lower()
        if language not in languages:
            msg = f"Unsupported TinyASR language: {language}"
            raise ValueError(msg)
        lang = languages[language]
        if len(audio) < 1360:  # Subsampling needs at least nine filterbank frames.
            return ""
        device = self.lang_embed.weight.device
        features, lengths = self.preprocessor(audio[None], np.array([len(audio)], dtype=np.int64))
        x, lens = self.encoder_embed(torch.from_numpy(features).to(device), torch.from_numpy(lengths).to(device))
        padding = torch.arange(x.size(1), device=device) >= lens[:, None]
        x, _ = self.encoder((x + self.lang_embed.weight[lang]).transpose(0, 1), lens, src_key_padding_mask=padding)
        frames = self.joiner.encoder_proj(x[:, 0])
        blank = self.config["blank_idx"]
        size = self.config["context_size"]
        history = [blank]
        frame = emitted = 0
        prediction = None
        while frame < len(frames):
            if prediction is None:
                context = torch.tensor([_token_context(history[1:], size, blank)], device=device)
                pred = self.decoder(context, need_pad=False, hist=[history])
                if self.lang_dec is not None:
                    pred = pred + self.lang_dec.weight[lang]
                prediction = self.joiner.decoder_proj(pred[0, 0])
            if self.tdt:
                logits, durations = self.joiner.forward_tdt(frames[frame], prediction, project_input=False)
            else:
                logits = self.joiner(frames[frame], prediction, project_input=False)
                durations = None
            token = int(logits.masked_fill(self.masks[lang], -torch.inf).argmax())
            if token != blank:
                history.append(token)
                prediction = None
                emitted += 1
                advance = int(durations.argmax()) if durations is not None else 0
                if emitted == self.config["max_tokens_per_step"]:
                    advance = max(advance, 1)
            else:
                advance = 1 + int(durations[1:].argmax()) if durations is not None else 1
            if advance:
                emitted = 0
            frame += advance
        return "".join(self.tokens[t] for t in history[1:] if t != self.config["eou_idx"]).replace("▁", " ").strip()


class Encoder(nn.Module):
    """Project full-context encoder frames for a padded batch."""

    language_offset: torch.Tensor | None

    def __init__(self, model: TinyAsr):
        """Reuse the language embedding, subsampling, encoder and projection."""
        super().__init__()
        self.embed = model.encoder_embed
        self.language = model.lang_embed
        self.encoder = model.encoder
        self.proj = model.joiner.encoder_proj
        # Move the decoder's additive language term to the encoder, which already receives language_id.
        # The decoder graph applies the projection bias once.
        offset = None
        if model.lang_dec is not None:
            offset = nn.functional.linear(model.lang_dec.weight, model.joiner.decoder_proj.weight).detach()
        self.register_buffer("language_offset", offset)

    def forward(
        self, features: torch.Tensor, features_lens: torch.Tensor, language_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return batch-major frames and valid output lengths."""
        x, lengths = self.embed(features, features_lens)
        padding = torch.arange(x.size(1), device=x.device) >= lengths[:, None]
        x = x + self.language(language_id)[:, None]
        x, lengths = self.encoder(x.transpose(0, 1), lengths, src_key_padding_mask=padding)
        frames = self.proj(x.transpose(0, 1))
        if self.language_offset is not None:
            frames = frames + self.language_offset[language_id][:, None]
        return frames, lengths


class Decoder(nn.Module):
    """Advance the prediction network once per emitted token."""

    def __init__(self, model: TinyAsr):
        """Reuse the prediction network and its projection."""
        super().__init__()
        self.decoder = model.decoder
        self.proj = model.joiner.decoder_proj

    def forward(
        self, tokens: torch.Tensor, h: torch.Tensor | None = None, c: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Combine the two-token context with the incremental LSTM output."""
        d = self.decoder
        if h is None or c is None:
            output: torch.Tensor = self.proj(d(tokens, need_pad=False)[:, 0])
            return output
        z, (h, c) = d.lstm(d.embedding(tokens[:, -1:]), (h, c))
        prediction = d(tokens, need_pad=False) + d.lstm_gate * d.lstm_proj(z)
        return self.proj(prediction[:, 0]), h, c


class Joiner(nn.Module):
    """Compute unmasked token and duration logits from projected inputs."""

    def __init__(self, model: TinyAsr):
        """Reuse the token head and optional duration head."""
        super().__init__()
        self.joiner = model.joiner
        self.tdt = model.tdt

    def forward(
        self, encoder_out: torch.Tensor, decoder_out: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Score one frame per hypothesis."""
        join = self.joiner.forward_tdt if self.tdt else self.joiner
        output: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = join(encoder_out, decoder_out, project_input=False)
        return output


def _fix_zipformer_reshapes(filename: Path, expected: int) -> None:
    import onnx  # noqa: PLC0415

    # Attention restores explicit dimensions after gather. TensorRT must not interpret zeros
    # as placeholders for dimensions of the flattened input on short utterances.
    encoder = onnx.load(filename)
    nodes = encoder.graph.node
    gathered = {n.output[0] for n in nodes if n.op_type == "GatherElements" and "/self_attn_weights/" in n.name}
    updated = 0
    for node in nodes:
        if node.op_type == "Reshape" and node.input[0] in gathered:
            for attr in node.attribute:
                if attr.name == "allowzero":
                    attr.i = 1
                    updated += 1
    if updated != expected:
        msg = f"Expected to set allowzero on {expected} TinyASR attention reshapes, updated {updated}"
        raise ValueError(msg)
    onnx.save(encoder, filename)


def export(path: str | Path, model: str = "en-ru-uk") -> None:
    """Export three FP32 graphs, the matching tokens and the onnx-asr configuration.

    The upstream Zipformer scaling converter requires torch.jit.script (PyTorch < 2.16).
    """
    import onnx  # noqa: PLC0415

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    asr = TinyAsr(model, _for_export=True)

    def export_graph(
        name: str,
        module: nn.Module,
        args: tuple[torch.Tensor, ...],
        inputs: list[str],
        outputs: list[str],
    ) -> None:
        axes = {key: {1 if key in ("h", "c", "h_out", "c_out") else 0: "batch"} for key in inputs + outputs}
        module.eval()
        if isinstance(module, Encoder):
            axes["features"][1] = "frames"
            axes["encoder_out"][1] = "encoded_frames"
            if asr.architecture == "zipformer":
                module = torch.jit.trace(module, args, check_trace=False)  # type: ignore[no-untyped-call, unused-ignore]
        filename = path / f"{name}.onnx"
        torch.onnx.export(
            module,
            args,
            filename,
            input_names=inputs,
            output_names=outputs,
            dynamic_axes=axes,
            opset_version=18,
            dynamo=False,
        )
        if name == "encoder" and asr.architecture == "zipformer":
            _fix_zipformer_reshapes(filename, sum(asr.encoder.num_encoder_layers))
        onnx.checker.check_model(str(filename), full_check=True)

    export_graph(
        "encoder",
        Encoder(asr),
        (torch.randn(1, 512, 80), torch.tensor([512]), torch.tensor([0])),
        ["features", "features_lens", "language_id"],
        ["encoder_out", "encoder_out_lens"],
    )
    tokens = torch.zeros(1, asr.config["context_size"], dtype=torch.long)
    if hidden := asr.config["decoder_hidden_size"]:
        state = torch.zeros(1, 1, hidden)
        export_graph(
            "decoder",
            Decoder(asr),
            (tokens, state, state.clone()),
            ["tokens", "h", "c"],
            ["decoder_out", "h_out", "c_out"],
        )
    else:
        export_graph("decoder", Decoder(asr), (tokens,), ["tokens"], ["decoder_out"])

    projected = torch.zeros(1, asr.config["joiner_hidden_size"])
    export_graph(
        "joiner",
        Joiner(asr),
        (projected, projected.clone()),
        ["encoder_out", "decoder_out"],
        ["logits", "durations"] if asr.tdt else ["logits"],
    )
    (path / "tokens.json").write_text(json.dumps(asr.tokens, ensure_ascii=False) + "\n", encoding="utf-8")
    (path / "config.json").write_text(json.dumps(asr.config, indent=2) + "\n", encoding="utf-8")
