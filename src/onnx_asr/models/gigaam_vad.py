"""GigaAM VAD implementation."""

from collections.abc import Iterator
from typing import ClassVar, Literal

import numpy as np

from onnx_asr.onnx import OnnxSessionOptions, Provider, create_onnx_session
from onnx_asr.preprocessors.preprocessor import PreprocessorFactory
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import is_float32_array
from onnx_asr.vad import AudioStream, ProbabilityChunk, Vad


class GigaamVad(Vad):
    """GigaAM VAD with independent windows of 1000 feature frames."""

    _feature_hop: ClassVar[int] = 160
    _window_frames: ClassVar[int] = 1000
    _window_size: ClassVar[int] = (_window_frames - 1) * _feature_hop + 320

    def __init__(
        self,
        model_files: ModelFiles,
        preprocessor_factory: PreprocessorFactory,
        onnx_options: OnnxSessionOptions,
    ):
        """Create model with the GigaAM v3/v4 preprocessor."""
        self.model_info = self.get_model_info(model_files)
        self._model = create_onnx_session(
            model_files.paths["model"], onnx_options, transform_shapes=self._encoder_shapes
        )
        self._preprocessor = preprocessor_factory("gigaam_v4", waveform_samples=(self._window_size, self._window_size))

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return []

    @classmethod
    def _encoder_shapes(cls, batch: int, waveform_len_ms: int) -> str:
        frames = min(cls._window_frames, max(1, waveform_len_ms // 10))
        return f"features:{batch}x64x{frames},lengths:{batch}"

    def iter_probabilities(
        self, stream: AudioStream, sample_rate: Literal[8_000, 16_000]
    ) -> Iterator[ProbabilityChunk]:
        """Yield speech probabilities for successive model windows."""
        hop = self._feature_hop
        window_frames = self._window_frames
        window_size = self._window_size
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
