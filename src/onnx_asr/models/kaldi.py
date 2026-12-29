"""Kaldi model implementations."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import AsrConfig, _AsrWithTransducerDecoding, _concat_batch
from onnx_asr.onnx import OnnxSessionOptions, Provider, TensorRtOptions, create_onnx_session
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import is_float32_array, is_int64_array

_STATE_TYPE = dict[tuple[int, ...], npt.NDArray[np.float32]]


class _KaldiConfig(AsrConfig, total=False):
    features_size: int
    subsampling_factor: int
    max_tokens_per_step: int


class KaldiTransducer(_AsrWithTransducerDecoding[_STATE_TYPE]):
    """Kaldi Transducer model implementation."""

    config: _KaldiConfig

    CONTEXT_SIZE = 2

    def __init__(  # noqa: D107
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._encoder = create_onnx_session(
            model_files.paths["encoder"], onnx_options, transform_shapes=self._encoder_shapes
        )
        self._decoder = create_onnx_session(model_files.paths["decoder"], self.decoder_config)
        self._joiner = create_onnx_session(model_files.paths["joiner"], self.decoder_config)

        # Vosk Small RU 0.52 has a fixed positional table for up to 2008 input frames.
        if (
            self.model_info.max_audio_samples is None
            and self._encoder.get_modelmeta().custom_metadata_map.get("model_type") == "zipformer"
        ):
            self.model_info = replace(self.model_info, max_audio_samples=321_359)

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return TensorRtOptions.get_provider_names()

    @property
    def _preprocessor_name(self) -> str:
        assert self.config.get("features_size", 80) == 80
        return "kaldi_vosk"

    @property
    def _subsampling_factor(self) -> int:
        return self.config.get("subsampling_factor", 4)

    @property
    def _max_tokens_per_step(self) -> int:
        return self.config.get("max_tokens_per_step", 1)

    def _encoder_shapes(self, waveform_len_ms: int, **kwargs: int) -> str:
        return "x:{batch}x{len}x80,x_lens:{batch}".format(len=waveform_len_ms // 10, **kwargs)

    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        encoder_out, encoder_out_lens = self._encoder.run(
            ["encoder_out", "encoder_out_lens"], {"x": features, "x_lens": features_lens}
        )
        assert is_float32_array(encoder_out)
        assert is_int64_array(encoder_out_lens)
        return encoder_out, encoder_out_lens

    def _create_state(self, **kwargs: object | None) -> _STATE_TYPE:
        return {}

    def _decode(
        self, tokens: list[list[int]], states: list[_STATE_TYPE], encoder_out: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], list[int] | None, list[_STATE_TYPE]]:
        contexts = [(-1, self._blank_idx, *ids[-self.CONTEXT_SIZE :])[-self.CONTEXT_SIZE :] for ids in tokens]
        pending = [i for i, context in enumerate(contexts) if context not in states[i]]
        if pending:
            (outputs,) = self._decoder.run(["decoder_out"], {"y": [contexts[i] for i in pending]})
            assert is_float32_array(outputs)
            for row, i in enumerate(pending):
                states[i][contexts[i]] = outputs[row : row + 1]

        decoder_out = _concat_batch([states[i][context] for i, context in enumerate(contexts)])
        (logit,) = self._joiner.run(["logit"], {"encoder_out": encoder_out, "decoder_out": decoder_out})
        assert is_float32_array(logit)
        return logit.reshape(len(states), -1), None, states
