"""NeMo MarbleNet VAD implementation."""

from typing import ClassVar

import numpy as np
import numpy.typing as npt

from onnx_asr.onnx import OnnxSessionOptions, Provider, create_onnx_session
from onnx_asr.preprocessors.preprocessor import PreprocessorFactory
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import is_float32_array
from onnx_asr.vad import WindowedVad


class MarbleNetVad(WindowedVad):
    """Frame VAD with overlapping windows and context trimming."""

    _step_samples: ClassVar[int] = 320
    # 1.6s covers the 291-feature receptive field and the STFT window.
    _context_frames: ClassVar[int] = 80
    _minimum_samples: ClassVar[int] = 160
    # The current ONNX export contains a convolution mask with 2000 positions.
    _max_feature_frames: ClassVar[int] = 2000

    def __init__(
        self,
        model_files: ModelFiles,
        preprocessor_factory: PreprocessorFactory,
        onnx_options: OnnxSessionOptions,
    ):
        """Create model with unnormalized NeMo mel features."""
        super().__init__(model_files)
        if self._feature_width(self._window_size) > self._max_feature_frames:
            msg = f"window_duration_ms exceeds the MarbleNet export limit of {self._max_feature_frames} mel frames."
            raise ValueError(msg)
        waveform_samples = (self._minimum_samples, self._window_size)
        self._model = create_onnx_session(
            model_files.paths["model"],
            onnx_options,
            transform_shapes=self._encoder_shapes,
            waveform_samples=waveform_samples,
        )
        self._preprocessor = preprocessor_factory("nemo80_vad", waveform_samples=waveform_samples)

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return []

    @staticmethod
    def _feature_width(samples: int) -> int:
        # Centered STFT adds a frame; the front end pads to an even width.
        return (samples // 160 + 2) // 2 * 2

    @classmethod
    def _encoder_shapes(cls, batch: int, waveform_len_ms: int) -> str:
        frames = cls._feature_width(waveform_len_ms * 16)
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
