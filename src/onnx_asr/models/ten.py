"""TEN VAD with zero pitch and call-local streaming state."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import Preprocessor
from onnx_asr.onnx import OnnxSessionOptions, Provider, TensorRtOptions, create_onnx_session
from onnx_asr.utils import is_float32_array
from onnx_asr.vad import AudioStream, ProbabilityChunk, Vad


class TenVad(Vad):
    """Recurrent TEN VAD using 16ms frames without pitch estimation."""

    def __init__(
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
    ):
        """Load a model with embedded normalization and feature context."""
        self._model = create_onnx_session(model_files["model"], onnx_options)
        self._preprocessor = preprocessor_factory("ten")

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
        history = np.zeros((batch, 768), dtype=np.float32)
        lengths = np.full(batch, 1024, dtype=np.int64)
        for start, frame in stream.windows(256, 256):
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
            history = waveforms[:, -768:]
            yield ProbabilityChunk(start, 256, output.reshape(batch, 1))
