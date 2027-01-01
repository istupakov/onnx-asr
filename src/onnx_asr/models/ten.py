"""TEN VAD with zero pitch and call-local streaming state."""

from collections.abc import Iterator
from typing import ClassVar, Literal

import numpy as np
import numpy.typing as npt

from onnx_asr.onnx import OnnxSessionOptions, Provider, TensorRtOptions, create_onnx_session
from onnx_asr.preprocessors.preprocessor import PreprocessorFactory
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import is_float32_array
from onnx_asr.vad import AudioStream, BaseVad, ProbabilityChunk


class TenVad(BaseVad):
    """Recurrent TEN VAD using 16ms frames without pitch estimation."""

    _step_samples: ClassVar[int] = 256
    _history_samples: ClassVar[int] = 768
    _window_size: ClassVar[int] = _history_samples + _step_samples

    def __init__(
        self,
        model_files: ModelFiles,
        preprocessor_factory: PreprocessorFactory,
        onnx_options: OnnxSessionOptions,
    ):
        """Load a model with embedded normalization and feature context."""
        self.model_info = self.get_model_info(model_files)
        self._model = create_onnx_session(model_files.paths["model"], onnx_options)
        self._preprocessor = preprocessor_factory("ten", waveform_samples=(self._window_size, self._window_size))

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return TensorRtOptions.get_provider_names()

    def iter_probabilities(
        self, stream: AudioStream, sample_rate: Literal[8_000, 16_000]
    ) -> Iterator[ProbabilityChunk]:
        """Yield speech probabilities for successive model windows."""
        batch = len(stream.lengths)
        context: npt.NDArray[np.float32] = np.zeros((batch, 2, 41), dtype=np.float32)
        states: list[npt.NDArray[np.float32]] = [np.zeros((batch, 64), dtype=np.float32) for _ in range(4)]
        # Retain a hop-aligned history including the sample needed by preemphasis.
        history = np.zeros((batch, self._history_samples), dtype=np.float32)
        lengths = np.full(batch, self._window_size, dtype=np.int64)
        for start, frame in stream.windows(self._step_samples, self._step_samples):
            waveforms = np.concatenate((history, frame), axis=1)
            features, _ = self._preprocessor(waveforms, lengths)
            output, *next_states, next_context = self._model.run(
                ["probabilities", "h1_out", "c1_out", "h2_out", "c2_out", "context_out"],
                dict(zip(("h1", "c1", "h2", "c2"), states, strict=True))
                | {"features": features[:, :, -1], "context": context},
            )
            assert is_float32_array(output)
            assert is_float32_array(next_context)
            context = next_context
            states = []
            for state in next_states:
                assert is_float32_array(state)
                states.append(state)
            history = waveforms[:, -self._history_samples :]
            yield ProbabilityChunk(start, self._step_samples, output.reshape(batch, 1))
