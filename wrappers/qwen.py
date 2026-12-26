"""Export Qwen3-ASR graphs and pretokenized transcription prompts."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
from transformers.models.qwen3_asr.processing_qwen3_asr import LANGUAGE_CODE_TO_NAME

from wrappers.qwen_onnx import export_qwen_decoder, export_qwen_encoder


class QwenASR:
    """Qwen3-ASR from a Transformers checkpoint directory or Hugging Face model ID."""

    def __init__(self, model_name: str | Path):
        """Load the processor and FP32 model from the same snapshot."""
        root = Path(model_name)
        if not root.is_dir():
            root = Path(
                snapshot_download(
                    str(model_name),
                    allow_patterns=["*.json", "*.jinja", "model.safetensors", "model-*.safetensors"],
                )
            )
        self.processor = AutoProcessor.from_pretrained(root)  # type: ignore[no-untyped-call, unused-ignore]
        self.model = Qwen3ASRForConditionalGeneration.from_pretrained(
            root, dtype=torch.float32, attn_implementation="sdpa", use_kernels=False
        )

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
            "language_prompts": languages,
        }

    def export(self, path: str | Path) -> None:
        """Write the FP32 encoder and decoder, base BPE vocabulary and runtime configuration."""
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
