"""Wrapper for Whisper models."""

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from transformers import AutoModel, AutoProcessor, GenerationConfig, WhisperForConditionalGeneration

from onnx_asr.asr import TimestampedResult


class WhisperASR:
    """Wrapper model for Whisper ASR."""

    def __init__(self, name: str, device: str = "cpu", *, fp16: bool = False, revision: str | None = None):
        """Create wrapper."""
        self.device = device
        dtype = torch.float16 if fp16 else torch.float32
        self.is_lite = bool(
            revision and name == "efficient-speech/lite-whisper-large-v3-turbo" and not Path(name).exists()
        )
        if self.is_lite:
            base = "openai/whisper-large-v3-turbo"
            self.processor = AutoProcessor.from_pretrained(base)  # type: ignore[no-untyped-call, unused-ignore]
            model = AutoModel.from_pretrained(
                name,
                revision=revision,
                trust_remote_code=True,
                generation_config=GenerationConfig.from_pretrained(base),
                dtype=dtype,
            )
        else:
            self.processor = AutoProcessor.from_pretrained(name, revision=revision)  # type: ignore[no-untyped-call, unused-ignore]
            model = WhisperForConditionalGeneration.from_pretrained(name, revision=revision or "main", dtype=dtype)
        self.model = model.to(device).eval()

    @staticmethod
    def _get_sample_rate() -> Literal[8_000, 16_000]:
        return 16_000

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Recognize waveforms batch."""
        audio = [waveform[:length] for waveform, length in zip(waveforms, waveforms_len, strict=True)]
        inputs = self.processor(
            audio, sampling_rate=16_000, return_tensors="pt", return_attention_mask=True, do_normalize=self.is_lite
        )
        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs.to(self.device, dtype=self.model.dtype),
                task="transcribe",
                language=kwargs.get("language"),
                **({"num_beams": 1, "do_sample": False} if kwargs.get("greedy", True) else {}),
                return_timestamps=False,
                max_length=448,
            )
        texts = self.processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for text in texts:
            yield TimestampedResult(text.strip())
