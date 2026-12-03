"""GigaAM v2+ model implementations."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as rt

from onnx_asr.asr import Preprocessor, _AsrWithCtcDecoding, _AsrWithDecoding, _AsrWithTransducerDecoding
from onnx_asr.onnx import OnnxSessionOptions, TensorRtOptions
from onnx_asr.utils import LanguageNotSupportedError, is_float32_array, is_int32_array, is_int64_array


class _GigaamV2(_AsrWithDecoding):
    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        return {"vocab": "v?_vocab.txt"}

    @property
    def _preprocessor_name(self) -> str:
        assert self.config.get("features_size", 64) == 64
        version = self.config.get("version", "v2")
        return f"gigaam_{version}" if version != "v3" else "gigaam_v4"

    @property
    def _subsampling_factor(self) -> int:
        return self.config.get("subsampling_factor", 4)


class GigaamV2Ctc(_AsrWithCtcDecoding, _GigaamV2):
    """GigaAM v2+ CTC model implementation."""

    def __init__(  # noqa: D107
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options)
        self._model = rt.InferenceSession(
            model_files["model"], **TensorRtOptions.add_profile(onnx_options, self._encoder_shapes)
        )

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return {"model": f"v?_ctc{suffix}.onnx"} | _GigaamV2._get_model_files(quantization)

    def _encoder_shapes(self, waveform_len_ms: int, **kwargs: int) -> str:
        return "features:{batch}x64x{len},feature_lengths:{batch}".format(len=waveform_len_ms // 10, **kwargs)

    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        (log_probs,) = self._model.run(["log_probs"], {"features": features, "feature_lengths": features_lens})
        assert is_float32_array(log_probs)
        return log_probs, (features_lens - 1) // self._subsampling_factor + 1


class GigaamV4Ctc(GigaamV2Ctc):
    """GigaAM v4 CTC with the raw head."""

    _head = "raw"

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return {"model": f"v4_ctc{suffix}.onnx", "vocab": "v4_ctc_vocab.txt"}

    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        log_probs, lengths = self._model.run(
            [f"{self._head}_log_probs", "encoded_lengths"],
            {"features": features, "feature_lengths": features_lens},
        )
        assert is_float32_array(log_probs)
        assert is_int64_array(lengths)
        return log_probs, lengths


_STATE_TYPE = list[npt.NDArray[np.float32]]


class GigaamV2Rnnt(_AsrWithTransducerDecoding[_STATE_TYPE], _GigaamV2):
    """GigaAM v2+ RNN-T model implementation."""

    PRED_HIDDEN = 320

    def __init__(  # noqa: D107
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options)
        self._encoder = rt.InferenceSession(
            model_files["encoder"], **TensorRtOptions.add_profile(onnx_options, self._encoder_shapes)
        )
        self._decoder = rt.InferenceSession(model_files["decoder"], **onnx_options)
        self._joiner = rt.InferenceSession(model_files["joint"], **onnx_options)

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return {
            "encoder": f"v?_rnnt_encoder{suffix}.onnx",
            "decoder": f"v?_rnnt_decoder{suffix}.onnx",
            "joint": f"v?_rnnt_joint{suffix}.onnx",
        } | _GigaamV2._get_model_files(quantization)

    @property
    def _max_tokens_per_step(self) -> int:
        return self.config.get("max_tokens_per_step", 3)

    def _encoder_shapes(self, waveform_len_ms: int, **kwargs: int) -> str:
        return "audio_signal:{batch}x64x{len},length:{batch}".format(len=waveform_len_ms // 10, **kwargs)

    def _encoder_inputs(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> dict[str, npt.NDArray[np.float32] | npt.NDArray[np.int64]]:
        return {"audio_signal": features, "length": features_lens}

    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        encoder_out, encoder_out_lens = self._encoder.run(
            ["encoded", "encoded_len"], self._encoder_inputs(features, features_lens, **kwargs)
        )
        assert is_float32_array(encoder_out)
        assert is_int32_array(encoder_out_lens)
        return encoder_out.transpose(0, 2, 1), encoder_out_lens.astype(np.int64)

    def _create_state(self) -> _STATE_TYPE:
        return [
            np.zeros(shape=(1, 1, self.PRED_HIDDEN), dtype=np.float32),
            np.zeros(shape=(1, 1, self.PRED_HIDDEN), dtype=np.float32),
        ]

    def _decode(
        self, prev_tokens: list[int], prev_state: _STATE_TYPE, encoder_out: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], int, _STATE_TYPE]:
        if len(prev_state) == 2:
            decoder_out, state1, state2 = self._decoder.run(
                ["dec", "h", "c"],
                {
                    "x": [[prev_tokens[-1] if prev_tokens else self._blank_idx]],
                    "h.1": prev_state[0],
                    "c.1": prev_state[1],
                },
            )
            assert is_float32_array(decoder_out)
            assert is_float32_array(state1)
            assert is_float32_array(state2)
            prev_state[:] = (decoder_out, state1, state2)
        else:
            decoder_out, state1, state2 = prev_state

        (joint,) = self._joiner.run(
            ["joint"], {"enc": encoder_out[None, :, None], "dec": decoder_out.transpose(0, 2, 1)}
        )
        assert is_float32_array(joint)
        return np.squeeze(joint), -1, [state1, state2]


class GigaamV3E2eCtc(GigaamV2Ctc):
    """GigaAM v3 E2E CTC model implementation."""

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return {"model": f"v3_e2e_ctc{suffix}.onnx", "vocab": "v3_e2e_ctc_vocab.txt"}


class GigaamV3E2eRnnt(GigaamV2Rnnt):
    """GigaAM v3 E2E RNN-T model implementation."""

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return {
            "encoder": f"v3_e2e_rnnt_encoder{suffix}.onnx",
            "decoder": f"v3_e2e_rnnt_decoder{suffix}.onnx",
            "joint": f"v3_e2e_rnnt_joint{suffix}.onnx",
            "vocab": "v3_e2e_rnnt_vocab.txt",
        }


class GigaamV4E2eCtc(GigaamV4Ctc):
    """GigaAM v4 CTC with the e2e head."""

    _head = "e2e"

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        return GigaamV4Ctc._get_model_files(quantization) | {"vocab": "v4_ctc_e2e_vocab.txt"}


class GigaamV4Rnnt(GigaamV2Rnnt):
    """GigaAM v4 RNN-T with the raw head."""

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        return GigaamV2Rnnt._get_model_files(quantization) | {"vocab": "v4_rnnt_vocab.txt"}


class GigaamV4E2eRnnt(GigaamV4Rnnt):
    """GigaAM v4 RNN-T with the e2e head."""

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return GigaamV4Rnnt._get_model_files(quantization) | {
            "decoder": f"v4_rnnt_e2e_decoder{suffix}.onnx",
            "joint": f"v4_rnnt_e2e_joint{suffix}.onnx",
            "vocab": "v4_rnnt_e2e_vocab.txt",
        }


class GigaamMultilingualCtc(GigaamV2Ctc):
    """GigaAM Multilingual CTC model implementation."""

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return {"model": f"multilingual*_ctc{suffix}.onnx", "vocab": "multilingual_vocab.txt"}


class GigaamMultilingualV2Rnnt(GigaamV2Rnnt):
    """GigaAM Multilingual v2 RNN-T with the raw head."""

    LANGUAGE_VECTOR_SIZE = 32

    def __init__(  # noqa: D107
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options)
        assert "language_slots" in self.config
        vectors = np.eye(self.LANGUAGE_VECTOR_SIZE, dtype=np.float32)
        self._language_vectors = {code: vectors[slot] for code, slot in self.config["language_slots"].items()}
        self._default_language = self.config.get("default_language", "auto")

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return {
            "encoder": f"multilingual_v2_rnnt_encoder{suffix}.onnx",
            "decoder": f"multilingual_v2_rnnt_decoder{suffix}.onnx",
            "joint": f"multilingual_v2_rnnt_joint{suffix}.onnx",
            "vocab": "multilingual_v2_rnnt_vocab.txt",
        }

    def _encoder_shapes(self, waveform_len_ms: int, **kwargs: int) -> str:
        return super()._encoder_shapes(waveform_len_ms, **kwargs) + ",language_vector:{batch}x{size}".format(
            size=self.LANGUAGE_VECTOR_SIZE, **kwargs
        )

    def _encoder_inputs(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> dict[str, npt.NDArray[np.float32] | npt.NDArray[np.int64]]:
        language = kwargs.get("language")
        if language is None:
            language = self._default_language
        assert isinstance(language, str)
        codes = {code.strip().lower() for code in language.split("-")}
        if unsupported_codes := codes - self._language_vectors.keys():
            raise LanguageNotSupportedError(sorted(unsupported_codes), sorted(self._language_vectors))
        vector = np.mean([self._language_vectors[code] for code in codes], axis=0, keepdims=True)
        inputs = super()._encoder_inputs(features, features_lens, **kwargs)
        inputs["language_vector"] = np.repeat(vector, features.shape[0], axis=0)
        return inputs


class GigaamMultilingualV2E2eRnnt(GigaamMultilingualV2Rnnt):
    """GigaAM Multilingual v2 RNN-T with the e2e head."""

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return GigaamMultilingualV2Rnnt._get_model_files(quantization) | {
            "decoder": f"multilingual_v2_rnnt_e2e_decoder{suffix}.onnx",
            "joint": f"multilingual_v2_rnnt_e2e_joint{suffix}.onnx",
            "vocab": "multilingual_v2_rnnt_e2e_vocab.txt",
        }
