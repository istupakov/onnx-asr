"""Reference inference and export for Cohere Transcribe 2."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

from onnx_asr.asr import TimestampedResult
from wrappers.cohere_onnx import export_cohere


class CohereASR:
    """Cohere Transcribe 2 and Nano from a Hugging Face repository or local directory."""

    def __init__(self, model_name: str | Path, device: str = "cpu"):
        """Load the processor and FP32 weights from the same snapshot."""
        self.root = Path(model_name)
        if not self.root.is_dir():
            self.root = Path(
                snapshot_download(
                    str(model_name),
                    allow_patterns=["*.json", "*.jinja", "model.safetensors", "alignment_tokenizer/*.json"],
                    ignore_patterns=["tests/*"],
                )
            )
        self.processor = AutoProcessor.from_pretrained(self.root)  # type: ignore[no-untyped-call, unused-ignore]
        # Match the deterministic nemo128 preprocessor used for ONNX inference.
        self.processor.feature_extractor.dither = 0.0
        self.model = (
            CohereAsrV2ForConditionalGeneration.from_pretrained(
                self.root, dtype=torch.float32, attn_implementation="sdpa"
            )
            .to(device)
            .eval()
        )

    @staticmethod
    def _get_sample_rate() -> Literal[8_000, 16_000]:
        return 16_000

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Run greedy transcription and reassemble long recordings."""
        audio = [x[:length] for x, length in zip(waveforms, waveforms_len, strict=True)]
        inputs = self.processor.apply_transcription_request(
            audio,
            language=kwargs.get("language"),
            transcript_mode="verbatim" if kwargs.get("verbatim") is not False else "clean",
            return_tensors="pt",
        )
        chunks = inputs.pop("audio_chunk_index")
        with torch.inference_mode():
            ids = self.model.generate(**inputs.to(self.model.device), do_sample=False, num_beams=1)
        for text in self.processor.decode(ids, skip_special_tokens=True, audio_chunk_index=chunks):
            yield TimestampedResult(text)

    def export(self, path: str | Path) -> None:
        """Write both ONNX graphs, model configuration and alignment tables."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        cfg = self.model.config
        encoder = cfg.encoder_config
        decoder = cfg.decoder_config
        processor = json.loads((self.root / "processor_config.json").read_text(encoding="utf-8"))
        vocab = self.processor.tokenizer.get_vocab()
        languages = processor["prompt_slots"]["language"]["values"]
        config = {
            "model_type": "cohere-transcribe-2",
            "language_slots": {code: vocab[f"<|{code}|>"] for code in languages},
            "features_size": encoder.num_mel_bins,
            "subsampling_factor": encoder.subsampling_factor,
            "max_sequence_length": self.model.generation_config.max_length,
            "decoder_layers": decoder.num_hidden_layers,
            "decoder_hidden_size": decoder.hidden_size,
            "decoder_kv_size": decoder.num_key_value_heads * decoder.head_dim,
        }
        ctc = json.loads((self.root / "alignment_tokenizer/tokenizer.json").read_text(encoding="utf-8"))["model"]
        blank = ctc["vocab"][self.processor.word_start_token]
        if blank != cfg.alignment_head_config.vocab_size - 1:
            msg = "Alignment vocabulary does not match the CTC head"
            raise ValueError(msg)
        alignment = {
            "vocab": ctc["vocab"],
            "merges": ctc["merges"],
            "blank_id": blank,
            "word_boundary_window_frames": self.processor.word_boundary_window_frames,
            "word_boundary_penalty": self.processor.word_boundary_penalty,
            "word_boundary_min_duration_frames": self.processor.word_boundary_min_duration_frames,
        }
        with torch.no_grad():
            export_cohere(self.model.cpu(), path)
        with (path / "vocab.txt").open("w", encoding="utf-8") as f:
            for token, index in sorted(vocab.items(), key=lambda item: item[1]):
                f.write(f"{token} {index}\n")
        (path / "alignment.json").write_text(
            json.dumps(alignment, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        (path / "config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")
