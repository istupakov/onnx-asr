"""GigaAM VAD implementation."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import numpy as np

from onnx_asr.asr import Preprocessor
from onnx_asr.onnx import OnnxSessionOptions, Provider, create_onnx_session
from onnx_asr.utils import is_float32_array
from onnx_asr.vad import AudioStream, ProbabilityChunk, Vad


class GigaamVad(Vad):
    """GigaAM VAD with independent windows of 1000 feature frames."""

    def __init__(
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
    ):
        """Create model with the GigaAM v3/v4 preprocessor."""
        self._model = create_onnx_session(model_files["model"], onnx_options, transform_shapes=self._encoder_shapes)
        self._preprocessor = preprocessor_factory("gigaam_v4")

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return []

    @staticmethod
    def _encoder_shapes(batch: int, waveform_len_ms: int) -> str:
        frames = min(1000, max(1, waveform_len_ms // 10))
        return f"features:{batch}x64x{frames},lengths:{batch}"

    def iter_probabilities(
        self, stream: AudioStream, sample_rate: Literal[8_000, 16_000]
    ) -> Iterator[ProbabilityChunk]:
        """Yield speech probabilities for successive model windows."""
        hop = 160
        window_frames = 1000
        window_size = (window_frames - 1) * hop + 320
        step = window_frames * hop
        for start, window in stream.windows(window_size, step):
            remaining = np.maximum(stream.lengths - start, 0)
            frames = np.maximum((remaining - 320) // hop + 1, 0)
            last_chunk = stream.ended & (frames <= window_frames)
            lengths = np.minimum(frames, window_frames)
            if lengths.max() == 0:
                yield ProbabilityChunk(start, 640, np.empty((len(lengths), 0), np.float32), lengths, last_chunk)
                continue
            features, _ = self._preprocessor(window, np.minimum(remaining, window_size))
            # Keep partial windows at their natural width, as in the original.
            features = features[:, :, : int(lengths.max())]
            (logits,) = self._model.run(["logits"], {"features": features, "lengths": lengths})
            assert is_float32_array(logits)
            probabilities = np.reciprocal(np.float32(1) + np.exp(-logits))
            yield ProbabilityChunk(start, 640, probabilities, (lengths + 3) // 4, last_chunk)
