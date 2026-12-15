"""NeMo model implementations."""

from collections.abc import Callable, Iterator
from math import ceil
from pathlib import Path

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import TimestampedResult, _AsrWithCtcDecoding, _AsrWithDecoding, _AsrWithTransducerDecoding
from onnx_asr.models.ctc_alignment import align_tokens
from onnx_asr.onnx import OnnxSessionOptions, Provider, create_onnx_session
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.utils import LanguageNotSupportedError, is_float32_array, is_int64_array


class _NemoConformer(_AsrWithDecoding):
    @property
    def _features_size(self) -> int:
        return self.config.get("features_size", 80)

    @property
    def _preprocessor_name(self) -> str:
        return f"nemo{self._features_size}"

    @property
    def _subsampling_factor(self) -> int:
        return self.config.get("subsampling_factor", 8)

    @staticmethod
    def _feature_frames(waveform_len_ms: int) -> int:
        # Centered STFT includes one extra frame even though NeMo masks it.
        return waveform_len_ms // 10 + 1

    def _encoder_shapes(self, batch: int, waveform_len_ms: int) -> str:
        frames = self._feature_frames(waveform_len_ms)
        return f"audio_signal:{batch}x{self._features_size}x{frames},length:{batch}"


class NemoConformerCtc(_AsrWithCtcDecoding, _NemoConformer):
    """NeMo CTC model implementation."""

    def __init__(  # noqa: D107
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options)
        self._model = create_onnx_session(model_files["model"], onnx_options, transform_shapes=self._encoder_shapes)
        # Some convolutional CTC exports omit the length input.
        self._model_has_length = any(i.name == "length" for i in self._model.get_inputs())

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
        self._encoder = create_onnx_session(model_files["encoder"], onnx_options, transform_shapes=self._encoder_shapes)
        self._decoder_joint = create_onnx_session(model_files["decoder_joint"], onnx_options)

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
        self._encoder = create_onnx_session(model_files["encoder"], onnx_options, transform_shapes=self._encoder_shapes)
        self._decoder = create_onnx_session(model_files["decoder"], onnx_options, transform_shapes=self._decoder_shapes)

        self._alignment = (
            create_onnx_session(model_files["alignment"], onnx_options, transform_shapes=self._encoder_shapes)
            if "alignment" in model_files
            else None
        )
        self._tokens = {token: id for id, token in self._vocab.items()}
        self._eos_token_id = self._tokens["<|endoftext|>"]
        # Flash has a separate space token per tokenizer. Only v2 prefixes the prompt with a space.
        self._prefix = [self._tokens[" "]] if list(self._vocab.values()).count(" ") == 1 else []
        mems = next(x for x in self._decoder.get_inputs() if x.name == "decoder_mems")
        self._cache_slots, self._hidden_size = mems.shape[0], mems.shape[3]

    def _decoder_shapes(self, batch: int, waveform_len_ms: int, point: str) -> str:
        slots = 2 * self.config["decoder_layers"]
        hidden = self.config["decoder_hidden_size"]
        frames = ceil(self._feature_frames(waveform_len_ms) / self._subsampling_factor)
        tokens, history = {
            "min": (1, 0),
            "opt": (1, 32),
            "max": (10, self._max_sequence_length - 1),
        }[point]
        return (
            f"input_ids:{batch}x{tokens},encoder_embeddings:{batch}x{frames}x{slots * hidden},"
            f"encoder_mask:{batch}x{frames},decoder_mems:{slots}x{batch}x{history}x{hidden}"
        )

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        # CoreML rejects the empty decoder cache on the first step.
        return ["CoreMLExecutionProvider"]

    @property
    def _max_sequence_length(self) -> int:
        return self.config.get("max_sequence_length", 1024)

    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        for code in (kwargs.get("language"), kwargs.get("target_language")):
            if code is not None and (len(str(code)) != 2 or f"<|{code}|>" not in self._tokens):
                raise LanguageNotSupportedError(str(code))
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
                "input_ids": input_ids,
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
    ) -> Iterator[tuple[list[int], list[int] | None, list[float], list[int] | None]]:
        batch_size = encoder_embeddings.shape[0]
        language = kwargs.get("language") or "en"
        target = kwargs.get("target_language") or language
        pnc = kwargs.get("pnc")
        if isinstance(pnc, bool):
            pnc = "pnc" if pnc else "nopnc"

        timestamps = kwargs.get("need_timestamps") and not self._prefix and target == language
        prompt = [
            *self._prefix,
            self._tokens["<|startofcontext|>"],
            self._tokens["<|startoftranscript|>"],
            self._tokens["<|emo:undefined|>"],
            self._tokens[f"<|{language}|>"],
            self._tokens[f"<|{target}|>"],
            self._tokens[f"<|{pnc or 'pnc'}|>"],
            self._tokens["<|noitn|>"],
            self._tokens["<|timestamp|>" if timestamps else "<|notimestamp|>"],
            self._tokens["<|nodiarize|>"],
        ]
        input_ids = np.tile(np.asarray(prompt, dtype=np.int64), (batch_size, 1))
        decoder_mems = np.empty((self._cache_slots, batch_size, 0, self._hidden_size), dtype=np.float32)
        tokens: list[list[int]] = [[] for _ in range(batch_size)]
        logprobs: list[list[float]] = [[] for _ in range(batch_size)]
        markers: list[list[tuple[int, int]]] = [[] for _ in range(batch_size)]
        finished = np.zeros(batch_size, dtype=bool)
        for _ in range(self._max_sequence_length - len(prompt)):
            logits, decoder_mems = self._decode(input_ids, encoder_embeddings, encoder_mask, decoder_mems)
            scores = logits[:, -1]
            next_ids = scores.argmax(axis=-1)
            finished |= next_ids == self._eos_token_id
            if finished.all():
                break

            for i in np.flatnonzero(~finished):
                token = int(next_ids[i])
                piece = self._vocab[token]
                if not piece.startswith("<|"):
                    tokens[i].append(token)
                    logprobs[i].append(float(scores[i, token]))
                elif timestamps and piece[2:-2].isdecimal():
                    markers[i].append((len(tokens[i]), int(piece[2:-2])))
            next_ids[finished] = self._eos_token_id
            input_ids = next_ids[:, None]

        for ids, probs, offsets in zip(tokens, logprobs, markers, strict=True):
            starts, ends = self._word_timestamps(offsets, len(ids)) if timestamps else (None, None)
            yield ids, starts, probs, ends

    @staticmethod
    def _word_timestamps(markers: list[tuple[int, int]], size: int) -> tuple[list[int], list[int]] | tuple[None, None]:
        # Flash brackets each word with two frame numbers. Its pieces share the word interval.
        starts: list[int] = []
        ends: list[int] = []
        for (first, start), (last, end) in zip(markers[::2], markers[1::2], strict=False):
            if first != len(starts) or end < start:
                return None, None
            starts.extend([start] * (last - first))
            ends.extend([end] * (last - first))
        return (starts, ends) if len(starts) == size else (None, None)

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Align transcriptions against the same features used by the AED encoder."""
        language = kwargs.get("language") or "en"
        target = kwargs.get("target_language") or language
        if self._alignment is None or not kwargs.get("need_timestamps") or target != language:
            yield from super().recognize_batch(waveforms, waveforms_len, **kwargs)
            return

        self._check_audio_duration(waveforms_len)
        features, lengths = self._preprocessor(waveforms, waveforms_len)
        embeddings, mask = self._encode(features, lengths, **kwargs)
        decoded = self._decoding(embeddings, mask, **kwargs)
        (scores,) = self._alignment.run(["logprobs"], {"audio_signal": features, "length": lengths})
        assert is_float32_array(scores)
        for (ids, _, probs, _), frames, length in zip(decoded, scores, mask.sum(axis=1), strict=True):
            starts, ends = align_tokens(frames[:length], ids, scores.shape[-1] - 1)
            yield self._decode_tokens(ids, starts, probs, ends)
