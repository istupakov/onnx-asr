"""Offline FireRed VAD implementation."""

from typing import ClassVar

import numpy as np
import numpy.typing as npt

from onnx_asr.onnx import OnnxSessionOptions, Provider, create_onnx_session
from onnx_asr.preprocessors.preprocessor import PreprocessorFactory, ScaledPreprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import is_float32_array
from onnx_asr.vad import WindowedVad


class FireRedVad(WindowedVad):
    """Voice detection with context-trimmed DFSMN windows."""

    _step_samples: ClassVar[int] = 160
    # Eight memory blocks use up to 152 past and 160 future feature frames.
    _context_frames: ClassVar[int] = 170
    _minimum_samples: ClassVar[int] = 400
    _window_padding: ClassVar[int] = _minimum_samples - _step_samples

    def __init__(
        self,
        model_files: ModelFiles,
        preprocessor_factory: PreprocessorFactory,
        onnx_options: OnnxSessionOptions,
    ):
        """Load the model with embedded CMVN and the Kaldi-compatible frontend."""
        super().__init__(model_files)
        waveform_samples = (self._minimum_samples, self._window_size)
        self._model = create_onnx_session(
            model_files.paths["model"],
            onnx_options,
            transform_shapes=self._encoder_shapes,
            waveform_samples=waveform_samples,
        )
        self._preprocessor = ScaledPreprocessor(
            preprocessor_factory("kaldi_povey", waveform_samples=waveform_samples), 32768.0
        )

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return []

    @classmethod
    def _encoder_shapes(cls, batch: int, waveform_len_ms: int) -> str:
        frames = (waveform_len_ms * 16 - cls._window_padding) // cls._step_samples
        return f"features:{batch}x{frames}x80,lengths:{batch}"

    @classmethod
    def _frame_lengths(cls, samples: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        return np.maximum((samples - cls._window_padding) // cls._step_samples, 0)

    def _predict(self, waveforms: npt.NDArray[np.float32], lengths: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        features, lengths = self._preprocessor(waveforms, lengths)
        lengths = np.maximum(lengths, 0)
        (probabilities,) = self._model.run(["probabilities"], {"features": features, "lengths": lengths})
        assert is_float32_array(probabilities)
        return probabilities
