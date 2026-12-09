"""NeMo MarbleNet VAD implementation."""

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


class MarbleNetVad(_WindowedVad):
    """Frame VAD with overlapping windows and context trimming."""

    _step_samples: ClassVar[int] = 320
    _window_size: ClassVar[int] = 160000
    _window_frames: ClassVar[int] = 500
    # 1.6s covers the 291-feature receptive field and the STFT window.
    _context_frames: ClassVar[int] = 80
    _minimum_samples: ClassVar[int] = 160

    def __init__(
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
    ):
        """Create model with unnormalized NeMo mel features."""
        self._model = rt.InferenceSession(
            model_files["model"], **TensorRtOptions.add_profile(onnx_options, self._encoder_shapes)
        )
        self._preprocessor = preprocessor_factory("nemo80_vad")

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return []

    @staticmethod
    def _encoder_shapes(batch: int, waveform_len_ms: int) -> str:
        frames = (min(1000, max(1, waveform_len_ms // 10)) + 2) // 2 * 2
        return f"features:{batch}x80x{frames},lengths:{batch}"

    @staticmethod
    def _frame_lengths(samples: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        return (samples // 160 + 1) // 2

    def _predict(self, waveforms: npt.NDArray[np.float32], lengths: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        features, lengths = self._preprocessor(waveforms, lengths)
        (logits,) = self._model.run(["logits"], {"features": features, "lengths": lengths})
        assert is_float32_array(logits)
        logits = logits - logits.max(axis=-1, keepdims=True)
        scores = np.exp(logits)
        probabilities = scores[:, :, 1] / scores.sum(axis=-1)
        assert is_float32_array(probabilities)
        return probabilities
