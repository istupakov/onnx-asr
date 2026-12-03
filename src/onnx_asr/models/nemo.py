"""NeMo model implementations."""

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as rt

from onnx_asr.asr import Preprocessor, _AsrWithCtcDecoding, _AsrWithDecoding, _AsrWithTransducerDecoding
from onnx_asr.onnx import OnnxSessionOptions, Provider, TensorRtOptions
from onnx_asr.utils import LanguageNotSupportedError, is_float32_array, is_int64_array


class _NemoConformer(_AsrWithDecoding):
    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        return {"vocab": "vocab.txt"}

    @property
    def _features_size(self) -> int:
        return self.config.get("features_size", 80)

    @property
    def _preprocessor_name(self) -> str:
        return f"nemo{self._features_size}"

    @property
    def _subsampling_factor(self) -> int:
        return self.config.get("subsampling_factor", 8)

    def _encoder_shapes(self, waveform_len_ms: int, **kwargs: int) -> str:
        return "audio_signal:{batch}x{features_size}x{len},length:{batch}".format(
            len=waveform_len_ms // 10, features_size=self._features_size, **kwargs
        )


class NemoConformerCtc(_AsrWithCtcDecoding, _NemoConformer):
    """NeMo CTC model implementation."""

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
        # Some convolutional CTC exports omit the length input.
        self._model_has_length = any(i.name == "length" for i in self._model.get_inputs())

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return {"model": f"model{suffix}.onnx"} | _NemoConformer._get_model_files(quantization)

    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        (logprobs,) = self._model.run(
            ["logprobs"], {"audio_signal": features} | ({"length": features_lens} if self._model_has_length else {})
        )
        assert is_float32_array(logprobs)
        return logprobs, (features_lens - 1) // self._subsampling_factor + 1


_STATE_TYPE = tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]


class NemoConformerRnnt(_AsrWithTransducerDecoding[_STATE_TYPE], _NemoConformer):
    """NeMo Conformer RNN-T model implementations."""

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
        self._decoder_joint = rt.InferenceSession(model_files["decoder_joint"], **onnx_options)

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return {
            "encoder": f"encoder-model{suffix}.onnx",
            "decoder_joint": f"decoder_joint-model{suffix}.onnx",
        } | _NemoConformer._get_model_files(quantization)

    @property
    def _max_tokens_per_step(self) -> int:
        return self.config.get("max_tokens_per_step", 10)

    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        encoder_out, encoder_out_lens = self._encoder.run(
            ["outputs", "encoded_lengths"], {"audio_signal": features, "length": features_lens}
        )
        assert is_float32_array(encoder_out)
        assert is_int64_array(encoder_out_lens)
        return encoder_out.transpose(0, 2, 1), encoder_out_lens

    def _create_state(self) -> _STATE_TYPE:
        shapes = {x.name: x.shape for x in self._decoder_joint.get_inputs()}
        return (
            np.zeros(shape=(shapes["input_states_1"][0], 1, shapes["input_states_1"][2]), dtype=np.float32),
            np.zeros(shape=(shapes["input_states_2"][0], 1, shapes["input_states_2"][2]), dtype=np.float32),
        )

    def _decode(
        self, prev_tokens: list[int], prev_state: _STATE_TYPE, encoder_out: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], int, _STATE_TYPE]:
        outputs, state1, state2 = self._decoder_joint.run(
            ["outputs", "output_states_1", "output_states_2"],
            {
                "encoder_outputs": encoder_out[None, :, None],
                "targets": [[prev_tokens[-1] if prev_tokens else self._blank_idx]],
                "target_length": [1],
                "input_states_1": prev_state[0],
                "input_states_2": prev_state[1],
            },
        )
        assert is_float32_array(outputs)
        assert is_float32_array(state1)
        assert is_float32_array(state2)
        return np.squeeze(outputs), -1, (state1, state2)


class NemoConformerTdt(NemoConformerRnnt):
    """NeMo Conformer TDT model implementations."""

    def _decode(
        self, prev_tokens: list[int], prev_state: _STATE_TYPE, encoder_out: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], int, _STATE_TYPE]:
        output, _, state = super()._decode(prev_tokens, prev_state, encoder_out)
        return output[: self._vocab_size], int(output[self._vocab_size :].argmax()), state


class NemoConformerAED(_NemoConformer):
    """NeMo Conformer AED model implementations."""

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

        self._tokens = {token: id for id, token in self._vocab.items()}
        self._eos_token_id = self._tokens["<|endoftext|>"]
        self._transcribe_input = np.array(
            [
                [
                    self._tokens[" "],
                    self._tokens["<|startofcontext|>"],
                    self._tokens["<|startoftranscript|>"],
                    self._tokens["<|emo:undefined|>"],
                    self._tokens["<|en|>"],
                    self._tokens["<|en|>"],
                    self._tokens["<|pnc|>"],
                    self._tokens["<|noitn|>"],
                    self._tokens["<|notimestamp|>"],
                    self._tokens["<|nodiarize|>"],
                ]
            ],
            dtype=np.int64,
        )

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return [*TensorRtOptions.get_provider_names(), "CoreMLExecutionProvider"]

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        suffix = "?" + quantization if quantization else ""
        return {
            "encoder": f"encoder-model{suffix}.onnx",
            "decoder": f"decoder-model{suffix}.onnx",
        } | _NemoConformer._get_model_files(quantization)

    @property
    def _max_sequence_length(self) -> int:
        return self.config.get("max_sequence_length", 1024)

    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        encoder_embeddings, encoder_mask = self._encoder.run(
            ["encoder_embeddings", "encoder_mask"], {"audio_signal": features, "length": features_lens}
        )
        assert is_float32_array(encoder_embeddings)
        assert is_int64_array(encoder_mask)
        return encoder_embeddings, encoder_mask

    def _decode(
        self,
        input_ids: npt.NDArray[np.int64],
        encoder_embeddings: npt.NDArray[np.float32],
        encoder_mask: npt.NDArray[np.int64],
        decoder_mems: npt.NDArray[np.float32],
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        logits, decoder_hidden_states = self._decoder.run(
            ["logits", "decoder_hidden_states"],
            {
                "input_ids": input_ids if decoder_mems.shape[2] == 0 else input_ids[:, -1:],
                "encoder_embeddings": encoder_embeddings,
                "encoder_mask": encoder_mask,
                "decoder_mems": decoder_mems,
            },
        )
        assert is_float32_array(logits)
        assert is_float32_array(decoder_hidden_states)
        return logits, decoder_hidden_states

    def _decoding(
        self,
        encoder_embeddings: npt.NDArray[np.float32],
        encoder_mask: npt.NDArray[np.int64],
        /,
        **kwargs: object | None,
    ) -> Iterator[tuple[Iterable[int], None, Iterable[float], None]]:
        batch_size = encoder_embeddings.shape[0]
        batch_tokens = np.repeat(self._transcribe_input, batch_size, axis=0)

        language = kwargs.get("language")
        if language:
            code = str(language)
            if (token := self._tokens.get(f"<|{code}|>")) is None:
                raise LanguageNotSupportedError(code)
            batch_tokens[:, 4] = token

        target_language = kwargs.get("target_language") or language
        if target_language:
            code = str(target_language)
            if (token := self._tokens.get(f"<|{code}|>")) is None:
                raise LanguageNotSupportedError(code)
            batch_tokens[:, 5] = token

        pnc = kwargs.get("pnc")
        if pnc is not None:
            if isinstance(pnc, bool):
                pnc = "pnc" if pnc else "nopnc"
            batch_tokens[:, 6] = self._tokens[f"<|{pnc}|>"]

        prefix_len = batch_tokens.shape[1]
        shapes = {x.name: x.shape for x in self._decoder.get_inputs()}
        decoder_mems = np.empty((shapes["decoder_mems"][0], batch_size, 0, shapes["decoder_mems"][3]), dtype=np.float32)
        batch_logprobs = np.zeros((batch_size, 0), dtype=np.float32)
        while batch_tokens.shape[1] < self._max_sequence_length:
            logits, decoder_mems = self._decode(batch_tokens, encoder_embeddings, encoder_mask, decoder_mems)

            next_tokens = np.argmax(logits[:, -1], axis=-1)
            if (next_tokens == self._eos_token_id).all():
                break

            next_logprobs = np.take_along_axis(logits[:, -1], next_tokens[:, None], axis=-1).squeeze(axis=-1)
            batch_tokens = np.concatenate((batch_tokens, next_tokens[:, None]), axis=-1)
            batch_logprobs = np.concatenate((batch_logprobs, next_logprobs[:, None]), axis=-1)

        for tokens, logprobs in zip(batch_tokens[:, prefix_len:], batch_logprobs, strict=True):
            yield (
                [id for id in tokens if not self._vocab[id].startswith("<|")],
                None,
                logprobs[tokens != self._eos_token_id],
                None,
            )
