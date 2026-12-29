"""NeMo model implementations."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterator
from functools import cached_property
from math import ceil
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import (
    AsrConfig,
    TimestampedResult,
    _AsrWithCtcDecoding,
    _AsrWithTransducerDecoding,
    _AsrWithVocab,
    _concat_batch,
)
from onnx_asr.models.ctc_alignment import align_tokens
from onnx_asr.onnx import OnnxSessionOptions, Provider, create_onnx_session, create_ort_value, get_onnx_device
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import LanguageNotSupportedError, is_float32_array, is_int64_array

if TYPE_CHECKING:
    from onnxruntime import OrtValue


class _NemoConfig(AsrConfig, total=False):
    features_size: int
    subsampling_factor: int
    max_tokens_per_step: int
    encoder_hidden_size: int
    decoder_layers: int
    decoder_hidden_size: int
    decoder_kv_size: int
    max_sequence_length: int


class _NemoConformer(_AsrWithVocab):
    config: _NemoConfig

    _strip_space_before_punct = True

    @cached_property
    def _space_before_punct(self) -> re.Pattern[str] | None:
        # NeMo excludes special tokens and word starts (▁ becomes a space at vocab load).
        special = re.compile(r"\[.*\]$|<.*>$|##| |\s*$")
        punctuation = {
            char
            for token in self._vocab.values()
            if not special.match(token)
            for char in token
            if unicodedata.category(char).startswith("P")
        }
        return re.compile(r"\s([" + re.escape("".join(sorted(punctuation))) + "])") if punctuation else None

    def _decode_text(self, tokens: list[str]) -> str:
        text = super()._decode_text(tokens)
        if self._strip_space_before_punct and self._space_before_punct:
            return self._space_before_punct.sub(r"\1", text)
        return text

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
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._model = create_onnx_session(
            model_files.paths["model"], onnx_options, transform_shapes=self._encoder_shapes
        )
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
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._encoder = create_onnx_session(
            model_files.paths["encoder"], onnx_options, transform_shapes=self._encoder_shapes
        )
        self._decoder_joint = create_onnx_session(
            model_files.paths["decoder_joint"],
            self.decoder_config,
            transform_shapes=self._decoder_shapes if self._has_decoder_shapes else None,
        )

    def _decoder_shapes(self, batch: int, point: str, **_kwargs: int) -> str:
        batch = 1 if point == "min" else batch
        state = f"{self.config['decoder_layers']}x{batch}x{self.config['decoder_hidden_size']}"
        return (
            f"encoder_outputs:{batch}x{self.config['encoder_hidden_size']}x1,targets:{batch}x1,target_length:{batch},"
            f"input_states_1:{state},input_states_2:{state}"
        )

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

    def _create_state(self, **kwargs: object | None) -> _STATE_TYPE:
        if self._has_decoder_shapes:
            shape = (self.config["decoder_layers"], 1, self.config["decoder_hidden_size"])
            return np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
        shapes = {x.name: x.shape for x in self._decoder_joint.get_inputs()}
        return (
            np.zeros(shape=(shapes["input_states_1"][0], 1, shapes["input_states_1"][2]), dtype=np.float32),
            np.zeros(shape=(shapes["input_states_2"][0], 1, shapes["input_states_2"][2]), dtype=np.float32),
        )

    def _decode(
        self, tokens: list[list[int]], states: list[_STATE_TYPE], encoder_out: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], list[int] | None, list[_STATE_TYPE]]:
        h, c = (_concat_batch(parts, axis=1) for parts in zip(*states, strict=True))
        outputs, state1, state2 = self._decoder_joint.run(
            ["outputs", "output_states_1", "output_states_2"],
            {
                "encoder_outputs": encoder_out[:, :, None],
                "targets": [[ids[-1] if ids else self._blank_idx] for ids in tokens],
                "target_length": [1] * len(states),
                "input_states_1": h,
                "input_states_2": c,
            },
        )
        assert is_float32_array(outputs)
        assert is_float32_array(state1)
        assert is_float32_array(state2)
        next_states = [(state1[:, i : i + 1], state2[:, i : i + 1]) for i in range(len(states))]
        return outputs.reshape(len(states), -1), None, next_states


class NemoConformerTdt(NemoConformerRnnt):
    """NeMo Conformer TDT model implementations."""

    def _decode(
        self, tokens: list[list[int]], states: list[_STATE_TYPE], encoder_out: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], list[int] | None, list[_STATE_TYPE]]:
        output, _, next_states = super()._decode(tokens, states, encoder_out)
        durations = output[:, self._vocab_size :].argmax(axis=-1)
        return output[:, : self._vocab_size], durations.tolist(), next_states


class _ConformerAED(_NemoConformer):
    """Conformer encoder and greedy decoder with packed cross-attention and self-attention caches."""

    _strip_space_before_punct = False

    def __init__(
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
            model_files.paths["decoder"], self.decoder_config, transform_shapes=self._decoder_shapes
        )

        self._tokens = {token: id for id, token in self._vocab.items()}
        self._eos_token_id = self._tokens["<|endoftext|>"]
        mems = next(x for x in self._decoder.get_inputs() if x.name == "decoder_mems")
        self._device_type, self._device_id = get_onnx_device(self._decoder)
        self._cache_dtype = np.float16 if mems.type == "tensor(float16)" else np.float32
        self._cache_slots, self._kv_size = mems.shape[0], mems.shape[3]

    def _decoder_shapes(self, batch: int, waveform_len_ms: int, point: str) -> str:
        slots = 2 * self.config["decoder_layers"]
        hidden = self.config["decoder_hidden_size"]
        kv_size = self.config.get("decoder_kv_size", hidden)
        frames = ceil(self._feature_frames(waveform_len_ms) / self._subsampling_factor)
        tokens, history = {
            "min": (1, 0),
            "opt": (1, 32),
            "max": (10, self._max_sequence_length - 1),
        }[point]
        return (
            f"input_ids:{batch}x{tokens},encoder_embeddings:{batch}x{frames}x{slots * hidden},"
            f"encoder_mask:{batch}x{frames},decoder_mems:{slots}x{batch}x{history}x{kv_size}"
        )

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        # CoreML rejects the empty decoder cache on the first step.
        return ["CoreMLExecutionProvider"]

    @property
    def _max_sequence_length(self) -> int:
        return self.config.get("max_sequence_length", 1024)

    def _encode(
        self,
        features: npt.NDArray[np.float32],
        features_lens: npt.NDArray[np.int64],
        extra_outputs: tuple[str, ...] = (),
    ) -> list[OrtValue]:
        binding = self._encoder.io_binding()
        binding.bind_cpu_input("audio_signal", features)
        binding.bind_cpu_input("length", features_lens)
        binding.bind_output("encoder_embeddings", self._device_type, self._device_id)
        binding.bind_output("encoder_mask", self._device_type, self._device_id)
        for name in extra_outputs:
            binding.bind_output(name)
        self._encoder.run_with_iobinding(binding)
        outputs: list[OrtValue] = binding.get_outputs()
        return outputs

    def _decode(
        self,
        input_ids: npt.NDArray[np.int64],
        encoder_embeddings: OrtValue,
        encoder_mask: OrtValue,
        decoder_mems: OrtValue,
    ) -> tuple[npt.NDArray[np.float32], OrtValue]:
        binding = self._decoder.io_binding()
        binding.bind_cpu_input("input_ids", input_ids)
        binding.bind_ortvalue_input("encoder_embeddings", encoder_embeddings)
        binding.bind_ortvalue_input("encoder_mask", encoder_mask)
        binding.bind_ortvalue_input("decoder_mems", decoder_mems)
        binding.bind_output("logits")
        binding.bind_output("decoder_hidden_states", self._device_type, self._device_id)
        self._decoder.run_with_iobinding(binding)
        scores, cache = binding.get_outputs()
        logits = scores.numpy()
        assert is_float32_array(logits)
        return logits, cache

    def _generate(
        self, encoder_embeddings: OrtValue, encoder_mask: OrtValue, prompt: list[int]
    ) -> Iterator[tuple[int, int, float]]:
        """Yield batch index, token ID and log probability for each active sequence until EOS."""
        batch_size = encoder_embeddings.shape()[0]
        input_ids = np.tile(np.asarray(prompt, dtype=np.int64), (batch_size, 1))
        decoder_mems = create_ort_value(
            np.empty((self._cache_slots, batch_size, 0, self._kv_size), dtype=self._cache_dtype)
        )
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
                yield int(i), token, float(scores[i, token])
            next_ids[finished] = self._eos_token_id
            input_ids = next_ids[:, None]


class NemoConformerAED(_ConformerAED):
    """NeMo Canary models with optional CTC or word timestamp alignment."""

    def __init__(  # noqa: D107
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._alignment = (
            create_onnx_session(model_files.paths["alignment"], onnx_options, transform_shapes=self._encoder_shapes)
            if "alignment" in model_files.paths
            else None
        )
        # Flash has a separate space token per tokenizer. Only v2 prefixes the prompt with a space.
        self._prefix = [self._tokens[" "]] if list(self._vocab.values()).count(" ") == 1 else []

    def _decoding(
        self,
        encoder_embeddings: OrtValue,
        encoder_mask: OrtValue,
        /,
        **kwargs: object | None,
    ) -> Iterator[tuple[list[int], list[int] | None, list[float], list[int] | None]]:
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
            self._tokens["<|itn|>" if kwargs.get("itn") else "<|noitn|>"],
            self._tokens["<|timestamp|>" if timestamps else "<|notimestamp|>"],
            self._tokens["<|nodiarize|>"],
        ]
        batch_size = encoder_embeddings.shape()[0]
        tokens: list[list[int]] = [[] for _ in range(batch_size)]
        logprobs: list[list[float]] = [[] for _ in range(batch_size)]
        markers: list[list[tuple[int, int]]] = [[] for _ in range(batch_size)]
        for i, token, logprob in self._generate(encoder_embeddings, encoder_mask, prompt):
            piece = self._vocab[token]
            if not piece.startswith("<|"):
                tokens[i].append(token)
                logprobs[i].append(logprob)
            elif timestamps and piece[2:-2].isdecimal():
                markers[i].append((len(tokens[i]), int(piece[2:-2])))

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
        for code in (kwargs.get("language"), kwargs.get("target_language")):
            if code is not None and (len(str(code)) != 2 or f"<|{code}|>" not in self._tokens):
                raise LanguageNotSupportedError(str(code))
        language = kwargs.get("language") or "en"
        target = kwargs.get("target_language") or language
        metadata = {"language": str(language)}
        if target != language:
            metadata["target_language"] = str(target)
        self._check_audio_duration(waveforms_len)
        features, lengths = self._preprocessor(waveforms, waveforms_len)
        embeddings, mask = self._encode(features, lengths)
        decoded = self._decoding(embeddings, mask, **kwargs)
        if self._alignment is None or not kwargs.get("need_timestamps") or target != language:
            for result in decoded:
                yield self._decode_tokens(*result, metadata=metadata.copy())
            return

        (scores,) = self._alignment.run(["logprobs"], {"audio_signal": features, "length": lengths})
        assert is_float32_array(scores)
        for (ids, _, probs, _), frames, length in zip(decoded, scores, mask.numpy().sum(axis=1), strict=True):
            starts, ends = align_tokens(frames[:length], ids, scores.shape[-1] - 1)
            yield self._decode_tokens(ids, starts, probs, ends, metadata=metadata.copy())
