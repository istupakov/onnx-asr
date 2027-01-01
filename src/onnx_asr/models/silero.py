"""Silero VAD implementation."""

from collections.abc import Callable, Iterator
from typing import Literal

import numpy as np

from onnx_asr.onnx import OnnxSessionOptions, Provider, TensorRtOptions, create_onnx_session
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import is_float32_array
from onnx_asr.vad import AudioStream, BaseVad, ProbabilityChunk, VadModelInfo


class SileroVad(BaseVad):
    """Silero VAD with batched, call-local recurrent state."""

    default_model_info = VadModelInfo(supported_sample_rates=(16_000, 8_000))

    def __init__(
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
    ):
        """Load the model; inference state is created separately for each iterator."""
        self.model_info = self.get_model_info(model_files)
        self._model = create_onnx_session(model_files.paths["model"], onnx_options)

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return TensorRtOptions.get_provider_names()

    def iter_probabilities(
        self, stream: AudioStream, sample_rate: Literal[8_000, 16_000]
    ) -> Iterator[ProbabilityChunk]:
        """Yield speech probabilities for successive model windows."""
        hop_size = sample_rate * 32 // 1000
        context_size = hop_size // 8
        state = np.zeros((2, len(stream.lengths), 128), dtype=np.float32)
        context = np.zeros((len(stream.lengths), context_size), dtype=np.float32)
        for start, frame in stream.windows(hop_size, hop_size):
            output, new_state = self._model.run(
                ["output", "stateN"],
                {"input": np.concatenate((context, frame), axis=1), "state": state, "sr": [sample_rate]},
            )
            assert is_float32_array(output)
            assert is_float32_array(new_state)
            state = new_state
            context = frame[:, -context_size:].copy()
            yield ProbabilityChunk(start, hop_size, output)
