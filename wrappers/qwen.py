"""Export Qwen3-ASR and Qwen3-ForcedAligner graphs and runtime configurations."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration, Qwen3ASRForTokenClassification
from transformers.models.qwen3_asr.processing_qwen3_asr import LANGUAGE_CODE_TO_NAME


def _resolve_model_path(model_name: str | Path) -> Path:
    root = Path(model_name)
    if root.is_dir():
        return root
    return Path(
        snapshot_download(
            str(model_name),
            allow_patterns=["*.json", "*.jinja", "model.safetensors", "model-*.safetensors"],
        )
    )


class QwenASR:
    """Qwen3-ASR from a Transformers checkpoint directory or Hugging Face model ID."""

    def __init__(self, model_name: str | Path, device: str = "cpu"):
        """Load the processor and FP32 model from the same snapshot."""
        root = _resolve_model_path(model_name)
        self.processor = AutoProcessor.from_pretrained(root)  # type: ignore[no-untyped-call, unused-ignore]
        self.model = (
            Qwen3ASRForConditionalGeneration.from_pretrained(
                root, dtype=torch.float32, attn_implementation="sdpa", use_kernels=False
            )
            .to(device)
            .eval()
        )

    def transcribe(self, audio: np.ndarray, language: str, *, max_new_tokens: int) -> str:
        """Decode only the continuation of the language-specific prompt."""
        inputs = self.processor.apply_transcription_request(audio, language=language, return_tensors="pt")
        with torch.inference_mode():
            ids = self.model.generate(
                **inputs.to(self.model.device), do_sample=False, num_beams=1, max_new_tokens=max_new_tokens
            )
        return str(self.processor.decode(ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))

    def _prompt_ids(self, language: str | None = None) -> list[int]:
        # With tokenize=False the processor renders a single audio placeholder without reading audio.
        (prompt,) = self.processor.apply_transcription_request(audio="audio.wav", language=language, tokenize=False)
        ids: list[int] = self.processor.tokenizer.encode(prompt, add_special_tokens=False)
        return ids

    def _config(self) -> dict[str, object]:
        config = self.model.config
        decoder = self.model.model.language_model.config
        generation = self.model.generation_config
        prompt = self._prompt_ids()
        if prompt.count(config.audio_token_id) != 1:
            msg = "Expected one audio placeholder in the Qwen3-ASR prompt"
            raise ValueError(msg)
        audio = prompt.index(config.audio_token_id)
        marker = self.processor.tokenizer.get_vocab()["<asr_text>"]
        languages = {}
        for code in LANGUAGE_CODE_TO_NAME:
            ids = self._prompt_ids(code)
            if ids[: len(prompt)] != prompt or ids[-1] != marker:
                msg = f"Unexpected Qwen3-ASR transcription prompt for {code}"
                raise ValueError(msg)
            languages[code] = ids[len(prompt) :]

        return {
            "model_type": "qwen3-asr",
            "features_size": self.model.model.audio_tower.config.num_mel_bins,
            "max_audio_samples": 1200 * 16_000,
            "max_sequence_length": decoder.max_position_embeddings,
            "decoder_layers": decoder.num_hidden_layers,
            "decoder_hidden_size": decoder.hidden_size,
            "decoder_kv_heads": decoder.num_key_value_heads,
            "decoder_head_dim": decoder.head_dim,
            "audio_token_id": config.audio_token_id,
            "eos_token_id": generation.eos_token_id,
            "pad_token_id": generation.pad_token_id,
            "asr_text_token_id": marker,
            "prompt_prefix": prompt[:audio],
            "prompt_suffix": prompt[audio + 1 :],
            "language_slots": languages,
        }

    def export(self, path: str | Path) -> None:
        """Write the FP32 encoder and decoder, base BPE vocabulary and runtime configuration."""
        from wrappers.qwen_onnx import export_qwen_decoder, export_qwen_encoder  # noqa: PLC0415

        path = Path(path)
        config = self._config()
        vocab = self.processor.tokenizer.backend_tokenizer.get_vocab(with_added_tokens=False)
        path.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            export_qwen_encoder(self.model, path)
            export_qwen_decoder(self.model, path)
        with (path / "vocab.txt").open("w", encoding="utf-8") as f:
            for token, index in sorted(vocab.items(), key=lambda item: item[1]):
                f.write(f"{token} {index}\n")
        (path / "config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")


class QwenForcedAligner:
    """Export a standalone Qwen3 forced aligner for either ASR model size."""

    def __init__(self, model_name: str | Path = "Qwen/Qwen3-ForcedAligner-0.6B-hf"):
        """Load the processor and FP32 token classifier from the same snapshot."""
        root = _resolve_model_path(model_name)
        self.processor = AutoProcessor.from_pretrained(root)  # type: ignore[no-untyped-call, unused-ignore]
        self.model = Qwen3ASRForTokenClassification.from_pretrained(
            root, dtype=torch.float32, attn_implementation="sdpa", use_kernels=False
        )

    def _config(self) -> dict[str, object]:
        config = self.model.config
        return {
            "model_type": "qwen3-forced-aligner",
            "audio_start_token_id": self.processor.audio_bos_token_id,
            "audio_end_token_id": self.processor.audio_eos_token_id,
            "timestamp_token_id": config.timestamp_token_id,
            "timestamp_segment_time": self.processor.timestamp_segment_time,
            "max_audio_samples": int(config.num_labels * self.processor.timestamp_segment_time * 16),
            "pad_token_id": config.pad_token_id,
            "max_sequence_length": self.model.model.language_model.config.max_position_embeddings,
        }

    def export(self, path: str | Path) -> None:
        """Write the combined FP32 graph, external weights and alignment configuration."""
        from wrappers.qwen_onnx import export_qwen_aligner  # noqa: PLC0415

        path = Path(path)
        config = self._config()
        with torch.no_grad():
            export_qwen_aligner(self.model, path)
        (path / "alignment.json").write_text(json.dumps(config, indent=4), encoding="utf-8")
