"""Preprocessor protocols and implementations."""

from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

import onnx_asr.preprocessors
from onnx_asr.onnx import OnnxSessionOptions, create_onnx_session
from onnx_asr.utils import is_float32_array, is_int64_array


class Preprocessor(Protocol):
    """Audio preprocessor protocol."""

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        ...


class PreprocessorFactory(Protocol):
    """Factory supporting explicit waveform widths."""

    def __call__(self, name: str, /, *, waveform_samples: tuple[int, int]) -> Preprocessor:
        """Create a preprocessor with the given input width limits."""
        ...


class IdentityPreprocessor:
    """Identity preprocessor implementation."""

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        return waveforms, waveforms_lens


class OnnxPreprocessor:
    """ONNX preprocessor implementation."""

    def __init__(self, name: str, onnx_options: OnnxSessionOptions, *, waveform_samples: tuple[int, int] | None = None):
        """Create preprocessor.

        Args:
            name: Preprocessor name.
            onnx_options: Options for onnxruntime InferenceSession.
            waveform_samples: Minimum and maximum input widths in samples, if known.

        """
        filename = str(Path(name).with_suffix(".onnx"))
        # Kaldi Hamming needs a complete 25 ms window without edge padding.
        self._min_samples = 400 if name in ("kaldi_hamming", "kaldi_hamming_conv") else 0
        self._preprocessor = create_onnx_session(
            files(onnx_asr.preprocessors).joinpath("data").joinpath(filename).read_bytes(),
            onnx_options,
            transform_shapes=self._preprocessor_shapes,
            waveform_samples=waveform_samples,
        )

    def _preprocessor_shapes(self, waveform_len_ms: int, **kwargs: int) -> str:
        samples = max(self._min_samples, waveform_len_ms * 16)
        return "waveforms:{batch}x{len},waveforms_lens:{batch}".format(len=samples, **kwargs)

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        features, features_lens = self._preprocessor.run(
            ["features", "features_lens"], {"waveforms": waveforms, "waveforms_lens": waveforms_lens}
        )
        assert is_float32_array(features)
        assert is_int64_array(features_lens)
        return features, features_lens


class PaddedPreprocessor:
    """Round the waveform width up to a multiple in samples without changing valid lengths."""

    def __init__(self, preprocessor: Preprocessor, multiple: int, maximum: int | None):
        """Limit added padding to the model and profile capacity."""
        if multiple <= 0:
            msg = "Waveform padding multiple must be positive."
            raise ValueError(msg)
        self.preprocessor = preprocessor
        self._multiple = multiple
        self._maximum = maximum

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Pad the batch on the right before feature extraction."""
        width = waveforms.shape[1]
        target = width + (-width) % self._multiple
        if self._maximum is not None:
            target = min(target, self._maximum)
        if target > width:
            padded = np.zeros((len(waveforms), target), dtype=waveforms.dtype)
            padded[:, :width] = waveforms
            waveforms = padded
        return self.preprocessor(waveforms, waveforms_lens)


class ScaledPreprocessor:
    """Scale input samples before extracting features."""

    def __init__(self, preprocessor: Preprocessor, scale: float):
        """Wrap a preprocessor with a fixed waveform multiplier."""
        self.preprocessor = preprocessor
        self._scale = scale

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert scaled waveforms to model features."""
        return self.preprocessor(waveforms * self._scale, waveforms_lens)


class ConcurrentPreprocessor:
    """Concurrent preprocessor implementation."""

    def __init__(self, preprocessor: Preprocessor, max_concurrent_workers: int | None = None):
        """Create preprocessor.

        Args:
            preprocessor: sequential preprocessor.
            max_concurrent_workers: Max concurrent workers for batch processing.

        """
        self.preprocessor = preprocessor
        self._max_concurrent_workers = max_concurrent_workers

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        if waveforms.shape[0] == 1 or self._max_concurrent_workers == 1:
            return self.preprocessor(waveforms, waveforms_lens)

        with ThreadPoolExecutor(max_workers=self._max_concurrent_workers) as executor:
            features, features_lens = zip(
                *executor.map(self.preprocessor, waveforms[:, None], waveforms_lens[:, None]), strict=True
            )
        return np.concatenate(features, axis=0), np.concatenate(features_lens, axis=0)
