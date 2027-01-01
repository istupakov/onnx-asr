"""PyAnnote VAD implementation."""

from collections.abc import Callable, Iterator
from typing import Literal

import numpy as np
import numpy.typing as npt

from onnx_asr.onnx import OnnxSessionOptions, Provider, TensorRtOptions, create_onnx_session
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import is_float32_array
from onnx_asr.vad import AudioStream, BaseVad, ProbabilityChunk


class PyAnnoteVad(BaseVad):
    """Windowed, batched PyAnnote segmentation-3.0 used for speech detection."""

    RECEPTIVE_FIELD = 991
    STRIDE = 270

    def __init__(
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
    ):
        """Load the model; overlapping predictions are local to each iterator."""
        self.model_info = self.get_model_info(model_files)
        self._model = create_onnx_session(model_files.paths["model"], onnx_options)

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return TensorRtOptions.get_provider_names()

    def iter_probabilities(
        self, stream: AudioStream, sample_rate: Literal[8_000, 16_000]
    ) -> Iterator[ProbabilityChunk]:
        """Yield speech probabilities for successive model windows."""
        window_size = 10 * sample_rate
        # Keep adjacent windows on the same prediction grid (approximately 5s).
        hop_frames = 5 * sample_rate // self.STRIDE
        hop_size = hop_frames * self.STRIDE
        offset = self.RECEPTIVE_FIELD // 2
        model_frames = (window_size - self.RECEPTIVE_FIELD) // self.STRIDE + 1
        frames = (window_size - offset + self.STRIDE - 1) // self.STRIDE
        tail_frames = frames - model_frames
        overlap = frames - hop_frames
        # Extended tail predictions have no weight when a real prediction
        # from the next window is available.
        weights = np.pad(np.hamming(model_frames), (0, tail_frames))
        blend = weights[:overlap] / (weights[hop_frames:] + weights[:overlap])
        pending: npt.NDArray[np.float32] | None = None
        pending_start = 0
        previous_end = 0
        for start, window in stream.windows(window_size, hop_size):
            (logits,) = self._model.run(["logits"], {"input_values": window[:, None, :]})
            assert is_float32_array(logits)
            # Powerset class 0 is no speech. Speaker identities are irrelevant
            # for VAD, so reduce before merging overlapping windows.
            probabilities = 1 - np.exp(logits[:, :, 0])
            # The receptive field leaves a short uncovered tail. Extend the
            # last prediction to the window edge so a completed row has the
            # same probability grid in a long batch as when processed alone.
            probabilities = np.pad(probabilities, ((0, 0), (0, tail_frames)), mode="edge")
            if pending is not None:
                valid = stream.lengths > previous_end
                probabilities[:, :overlap] = np.where(
                    valid[:, None],
                    pending * (1 - blend) + probabilities[:, :overlap] * blend,
                    pending,
                )
            yield ProbabilityChunk(start + offset, self.STRIDE, probabilities[:, :hop_frames])
            pending = probabilities[:, hop_frames:]
            pending_start = start + hop_size + offset
            previous_end = start + window_size
        if pending is not None:
            yield ProbabilityChunk(pending_start, self.STRIDE, pending)
