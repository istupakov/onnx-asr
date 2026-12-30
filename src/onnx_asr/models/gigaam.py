"""GigaAM v2+ model implementations."""

from collections.abc import Callable, Iterator

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import (
    AsrConfig,
    TimestampedResult,
    _AsrWithCtcDecoding,
    _AsrWithDecoding,
    _AsrWithTransducerDecoding,
    _concat_batch,
)
from onnx_asr.onnx import OnnxSessionOptions, create_onnx_session
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import LanguageNotSupportedError, is_float32_array, is_int32_array, is_int64_array


class _GigaamConfig(AsrConfig, total=False):
    version: str
    features_size: int
    subsampling_factor: int
    max_tokens_per_step: int
    encoder_hidden_size: int
    decoder_layers: int
    decoder_hidden_size: int
    language_slots: dict[str, int]
    default_language: str


class _GigaamV2(_AsrWithDecoding):
    config: _GigaamConfig

    @property
    def _preprocessor_name(self) -> str:
        assert self.config.get("features_size", 64) == 64
        version = self.config.get("version", "v2")
        return f"gigaam_{version}" if version != "v3" else "gigaam_v4"

    def _feature_frames(self, waveform_len_ms: int) -> int:
        # v2 centers the STFT. v3/v4 keep only complete 20 ms windows with a 10 ms hop.
        hops = waveform_len_ms // 10
        # The 100 ms ASR minimum gives nine frames and avoids ambiguous zero dimensions in TensorRT.
        return hops + 1 if self._preprocessor_name == "gigaam_v2" else max(9, hops - 1)

    @property
    def _subsampling_factor(self) -> int:
        return self.config.get("subsampling_factor", 4)


class GigaamV2Ctc(_AsrWithCtcDecoding, _GigaamV2):
    """GigaAM v2+ CTC model implementation."""

    def __init__(  # noqa: D107
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._model = create_onnx_session(
            model_files.paths["model"], onnx_options, transform_shapes=self._encoder_shapes
        )

    def _encoder_shapes(self, batch: int, waveform_len_ms: int) -> str:
        return f"features:{batch}x64x{self._feature_frames(waveform_len_ms)},feature_lengths:{batch}"

    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        (log_probs,) = self._model.run(["log_probs"], {"features": features, "feature_lengths": features_lens})
        assert is_float32_array(log_probs)
        return log_probs, (features_lens - 1) // self._subsampling_factor + 1


class GigaamV4Ctc(GigaamV2Ctc):
    """GigaAM v4 CTC with the raw head."""

    _head = "raw"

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


class GigaamV4E2eCtc(GigaamV4Ctc):
    """GigaAM v4 CTC with the e2e head."""

    _head = "e2e"


_STATE_TYPE = list[npt.NDArray[np.float32]]


class GigaamV2Rnnt(_AsrWithTransducerDecoding[_STATE_TYPE], _GigaamV2):
    """GigaAM v2+ RNN-T model implementation."""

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
        self._decoder = create_onnx_session(
            model_files.paths["decoder"],
            self.decoder_config,
            transform_shapes=self._decoder_shapes if self._has_decoder_shapes else None,
        )
        self._joiner = create_onnx_session(
            model_files.paths["joint"],
            self.decoder_config,
            transform_shapes=self._joiner_shapes if self._has_decoder_shapes else None,
        )

        # Legacy GigaAM v2/v3 exports only support one recording per decoding step.
        self._single_decoder_batch = any(
            session.get_inputs()[0].shape[0] == 1 for session in (self._decoder, self._joiner)
        )

    def _decoder_shapes(self, batch: int, point: str, **_kwargs: int) -> str:
        batch = 1 if point == "min" else batch
        state = f"{self.config['decoder_layers']}x{batch}x{self.config['decoder_hidden_size']}"
        return f"x:{batch}x1,h.1:{state},c.1:{state}"

    def _joiner_shapes(self, batch: int, point: str, **_kwargs: int) -> str:
        batch = 1 if point == "min" else batch
        return f"enc:{batch}x{self.config['encoder_hidden_size']}x1,dec:{batch}x{self.config['decoder_hidden_size']}x1"

    @property
    def _max_tokens_per_step(self) -> int:
        return self.config.get("max_tokens_per_step", 3)

    def _encoder_shapes(self, batch: int, waveform_len_ms: int) -> str:
        return f"audio_signal:{batch}x64x{self._feature_frames(waveform_len_ms)},length:{batch}"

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

    def _create_state(self, **kwargs: object | None) -> _STATE_TYPE:
        shape = (self.config.get("decoder_layers", 1), 1, self.config.get("decoder_hidden_size", 320))
        return [np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)]

    def _decode(
        self, tokens: list[list[int]], states: list[_STATE_TYPE], encoder_out: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], list[int] | None, list[_STATE_TYPE]]:
        # A blank keeps the cached predictor output until the next token.
        pending = [i for i, state in enumerate(states) if len(state) == 2]
        if pending:
            h, c = (_concat_batch([states[i][k] for i in pending], axis=1) for k in range(2))
            decoder_out, state1, state2 = self._decoder.run(
                ["dec", "h", "c"],
                {
                    "x": [[tokens[i][-1] if tokens[i] else self._blank_idx] for i in pending],
                    "h.1": h,
                    "c.1": c,
                },
            )
            assert is_float32_array(decoder_out)
            assert is_float32_array(state1)
            assert is_float32_array(state2)
            for row, i in enumerate(pending):
                states[i][:] = [state1[:, row : row + 1], state2[:, row : row + 1], decoder_out[row : row + 1]]

        dec = _concat_batch([state[2] for state in states])
        (joint,) = self._joiner.run(["joint"], {"enc": encoder_out[:, :, None], "dec": dec.transpose(0, 2, 1)})
        assert is_float32_array(joint)
        return joint.reshape(len(states), -1), None, [state[:2] for state in states]


class GigaamMultilingualV2Rnnt(GigaamV2Rnnt):
    """GigaAM Multilingual v2 RNN-T model implementation."""

    LANGUAGE_VECTOR_SIZE = 32

    def __init__(  # noqa: D107
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        assert "language_slots" in self.config
        vectors = np.eye(self.LANGUAGE_VECTOR_SIZE, dtype=np.float32)
        self._language_vectors = {code: vectors[slot] for code, slot in self.config["language_slots"].items()}
        self._default_language = self.config.get("default_language", "auto")

    def _encoder_shapes(self, batch: int, waveform_len_ms: int) -> str:
        shapes = super()._encoder_shapes(batch, waveform_len_ms)
        return f"{shapes},language_vector:{batch}x{self.LANGUAGE_VECTOR_SIZE}"

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Report a single explicitly selected language."""
        code = kwargs.get("language")
        language = code.strip().lower() if isinstance(code, str) else None
        for result in super().recognize_batch(waveforms, waveforms_len, **kwargs):
            if language and language != "auto" and "-" not in language:
                result.metadata = {"language": language}
            yield result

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
