"""Offline FireRed VAD implementation."""

from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import numpy as np
import numpy.typing as npt
import onnxruntime as rt

from onnx_asr.asr import Preprocessor
from onnx_asr.onnx import OnnxSessionOptions, Provider, TensorRtOptions
from onnx_asr.utils import is_float32_array
from onnx_asr.vad import _WindowedVad


class FireRedVad(_WindowedVad):
    """Voice detection with context-trimmed DFSMN windows."""

    _step_samples: ClassVar[int] = 160
    _window_size: ClassVar[int] = 160240
    _window_frames: ClassVar[int] = 1000
    # Eight memory blocks use up to 152 past and 160 future feature frames.
    _context_frames: ClassVar[int] = 170
    _minimum_samples: ClassVar[int] = 400

    def __init__(
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
    ):
        """Load the model with embedded CMVN and the Kaldi-compatible frontend."""
        self._model = rt.InferenceSession(
            model_files["model"], **TensorRtOptions.add_profile(onnx_options, self._encoder_shapes)
        )
        self._preprocessor = preprocessor_factory("firered")

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return []

    @staticmethod
    def _encoder_shapes(batch: int, waveform_len_ms: int) -> str:
        return f"features:{batch}x{min(1000, max(1, waveform_len_ms // 10))}x80,lengths:{batch}"

    @staticmethod
    def _frame_lengths(samples: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        return np.maximum((samples - 400) // 160 + 1, 0)

    def _predict(self, waveforms: npt.NDArray[np.float32], lengths: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        features, lengths = self._preprocessor(waveforms, lengths)
        lengths = np.maximum(lengths, 0)
        (probabilities,) = self._model.run(["probabilities"], {"features": features, "lengths": lengths})
        assert is_float32_array(probabilities)
        return probabilities
