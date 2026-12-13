"""Wrapper for Whisper models."""

from collections.abc import Iterator
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from transformers import AutoProcessor, WhisperForConditionalGeneration

from onnx_asr.asr import TimestampedResult


class WhisperASR:
    """Wrapper model for Whisper ASR."""

    def __init__(self, name: str, device: str = "cpu"):
        """Create wrapper."""
        self.device = device
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float32).to(device).eval()

    @staticmethod
    def _get_sample_rate() -> Literal[8_000, 16_000]:
        return 16_000

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Recognize waveforms batch."""
        audio = [waveform[:length] for waveform, length in zip(waveforms, waveforms_len, strict=True)]
        inputs = self.processor(audio, sampling_rate=16_000, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs.to(self.device),
                task="transcribe",
                language=kwargs.get("language"),
                num_beams=1,
                do_sample=False,
                return_timestamps=False,
                max_length=448,
            )
        texts = self.processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for text in texts:
            yield TimestampedResult(text.strip())
