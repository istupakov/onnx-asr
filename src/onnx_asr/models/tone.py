"""T-one model implementations."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import AsrConfig, _AsrWithCtcDecoding
from onnx_asr.onnx import OnnxSessionOptions, Provider, create_onnx_session
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.utils import is_float16_array, is_float32_array


class _EncoderParams(TypedDict):
    reduction_kernel_size: int


class _DecoderParams(TypedDict):
    vocabulary: list[str]


class _TOneConfig(AsrConfig):
    encoder_params: _EncoderParams
    decoder_params: _DecoderParams
    pad_token_id: int


class TOneCtc(_AsrWithCtcDecoding):
    """T-one CTC model implementation."""

    config: _TOneConfig

    def __init__(  # noqa: D107
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._model = create_onnx_session(model_files["model"], onnx_options, transform_shapes=self._encoder_shapes)

        shapes = {x.name: x.shape for x in self._model.get_inputs()}
        self._chunk_size = shapes["signal"][1]
        self._state_size = shapes["state"][1]

        self._vocab: dict[int, str] = dict(enumerate(self.config["decoder_params"]["vocabulary"]))
        self._vocab_size = len(self._vocab) + 1
        self._blank_idx = int(self.config["pad_token_id"])

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return ["CoreMLExecutionProvider"]

    @staticmethod
    def _get_sample_rate() -> Literal[8_000, 16_000]:
        return 8_000

    @property
    def _preprocessor_name(self) -> str:
        return "identity"

    @property
    def _subsampling_factor(self) -> int:
        return int(self.config["encoder_params"]["reduction_kernel_size"])

    def _encoder_shapes(self, **kwargs: int) -> str:
        return "signal:{batch}x2400x1,state:{batch}x219729".format(**kwargs)

    def _encode_chunk(
        self, waveforms: npt.NDArray[np.float32], state: npt.NDArray[np.float16]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float16]]:
        pcm = np.rint(waveforms * 32768).clip(-32768, 32767).astype(np.int32)
        (logprobs, new_state) = self._model.run(
            ["logprobs", "state_next"],
            {"signal": pcm[..., None], "state": state},
        )
        assert is_float32_array(logprobs)
        assert is_float16_array(new_state)
        return logprobs, new_state

    def _encode(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        waveforms = np.pad(
            waveforms, ((0, 0), (self._chunk_size, self._chunk_size + (-waveforms.shape[1]) % self._chunk_size))
        )

        res = []
        state = np.zeros((waveforms.shape[0], self._state_size), dtype=np.float16)
        for chunk in np.split(waveforms, waveforms.shape[1] // self._chunk_size, axis=1):
            logprobs, state = self._encode_chunk(chunk, state)
            res.append(logprobs)

        return np.hstack(res[1:]), res[0].shape[1] * ((waveforms_len + self._chunk_size - 1) // self._chunk_size + 1)
