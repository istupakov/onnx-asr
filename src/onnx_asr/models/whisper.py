"""Whisper model implementations."""

import json
import re
from abc import abstractmethod
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from onnxruntime import OrtValue

from onnx_asr.asr import AsrConfig, BaseAsr, TimestampedResult
from onnx_asr.models.whisper_alignment import align_tokens
from onnx_asr.onnx import OnnxSessionOptions, Provider, TensorRtOptions, create_onnx_session, get_onnx_device
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.utils import LanguageNotSupportedError, decode_utf8, is_float32_array, is_int32_array, log_softmax


def _create_byte_decoder() -> dict[str, int]:
    """Map GPT-2 byte-level BPE characters back to bytes."""
    codes = [*range(33, 127), *range(161, 173), *range(174, 256)]
    decoder = {chr(i): i for i in codes}
    missing = (i for i in range(256) if chr(i) not in decoder)
    decoder.update((chr(i), b) for i, b in enumerate(missing, 256))
    return decoder


class _DecodedBatch(NamedTuple):
    tokens: npt.NDArray[np.int64]
    logprobs: npt.NDArray[np.float32] | None = None
    attention: list[npt.NDArray[np.float32]] | None = None


class _WhisperConfig(AsrConfig, total=False):
    features_size: int
    num_mel_bins: int
    median_filter_width: int
    alignment_heads: list[list[int]]
    suppress_tokens: list[int] | None
    begin_suppress_tokens: list[int] | None


class _Whisper(BaseAsr):
    config: _WhisperConfig

    def __init__(
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)

        with model_files["vocab"].open("rt", encoding="utf-8") as f:
            self._tokens: dict[str, int] = json.load(f)

        with model_files["added_tokens"].open("rt", encoding="utf-8") as f:
            self._tokens |= json.load(f)

        self._language_tokens = {
            token[2:-2]: id for token, id in self._tokens.items() if re.fullmatch(r"<\|[a-z]{2,3}\|>", token)
        }
        self._language_token_ids = np.array(sorted(self._language_tokens.values()), dtype=np.int64)
        self._language_codes = {token_id: code for code, token_id in self._language_tokens.items()}
        byte_decoder = _create_byte_decoder()
        self._vocab = {
            id: bytes(byte_decoder[c] for c in token)
            for token, id in self._tokens.items()
            if not token.startswith("<|")
        }
        self._bos_token_id = self._tokens["<|startoftranscript|>"]
        self._eos_token_id = self._tokens["<|endoftext|>"]
        self._transcribe_input = np.array(
            [
                [
                    self._bos_token_id,
                    self._eos_token_id,
                    self._tokens["<|transcribe|>"],
                    self._tokens["<|notimestamps|>"],
                ]
            ],
            dtype=np.int64,
        )
        self._detect_lang_input = np.array([[self._bos_token_id]], dtype=np.int64)

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return TensorRtOptions.get_provider_names()

    def _encode(self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64]) -> OrtValue:
        input_features, _ = self._preprocessor(waveforms, waveforms_len)
        return OrtValue.ortvalue_from_numpy(input_features)

    @abstractmethod
    def _decoding(
        self,
        input_features: OrtValue,
        tokens: npt.NDArray[np.int64],
        max_length: int = 448,
        /,
        **kwargs: object | None,
    ) -> _DecodedBatch: ...

    @property
    def _max_audio_samples(self) -> int:
        return 30 * self._get_sample_rate()

    def _get_supported_languages(self) -> tuple[str, ...] | None:
        return super()._get_supported_languages() or tuple(sorted(self._language_tokens)) or None

    @abstractmethod
    def _detect_language(self, input_features: OrtValue, tokens: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]: ...

    def _decode_batch(
        self, batch: _DecodedBatch, waveforms_len: npt.NDArray[np.int64], languages: list[str | None]
    ) -> Iterator[TimestampedResult]:
        for index, (ids, samples, language) in enumerate(zip(batch.tokens, waveforms_len, languages, strict=True)):
            eos = np.flatnonzero(ids == self._eos_token_id)
            if eos.size:
                ids = ids[: eos[0]]
            positions = [i for i, token in enumerate(ids) if token in self._vocab]
            tokens = decode_utf8([self._vocab[ids[i]] for i in positions])
            logprobs = batch.logprobs[index, positions].tolist() if batch.logprobs is not None else None
            timestamps = None
            if batch.attention is not None:
                steps = [step[index] for step in batch.attention[: len(ids)]]
                starts = align_tokens(steps, int(samples), self.config.get("median_filter_width", 7))
                # At the generation limit the last token has not been fed back to the decoder.
                if len(starts) < len(ids):
                    starts.append(starts[-1] if starts else 0.0)
                timestamps = [starts[i] for i in positions]
            metadata = {"language": language} if language is not None else None
            yield TimestampedResult("".join(tokens).removeprefix(" "), timestamps, tokens, logprobs, metadata=metadata)

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        self._check_audio_duration(waveforms_len)
        language = kwargs.get("language")
        language_token_id = self._language_tokens.get(str(language)) if language is not None else None
        if language is not None and language_token_id is None:
            raise LanguageNotSupportedError(str(language), sorted(self._language_tokens))

        input_encoding = self._encode(waveforms, waveforms_len)
        input_tokens = np.repeat(self._transcribe_input, len(waveforms), axis=0)
        if language_token_id is not None:
            input_tokens[:, 1] = language_token_id
        else:
            input_tokens_detect_lang = np.repeat(self._detect_lang_input, len(waveforms), axis=0)
            input_tokens[:, 1] = self._detect_language(input_encoding, input_tokens_detect_lang)

        batch = self._decoding(input_encoding, input_tokens, **kwargs)
        languages = [self._language_codes.get(int(token_id)) for token_id in input_tokens[:, 1]]
        return self._decode_batch(batch, waveforms_len, languages)


class WhisperOrt(_Whisper):
    """Whisper (exported via onnxruntime) model implementation."""

    def __init__(  # noqa: D107
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._model = create_onnx_session(model_files["model"], onnx_options)
        self._language_mask = None
        self._vocab_mask = None
        self._begin_suppress_mask = None
        shapes = {x.name: x.shape for x in (*self._model.get_inputs(), *self._model.get_overridable_initializers())}
        if "vocab_mask" in shapes:
            (vocab_size,) = shapes["vocab_mask"]
            self._language_mask = np.zeros(vocab_size, dtype=np.int32)
            self._language_mask[self._language_token_ids] = 1
            self._vocab_mask = np.ones(vocab_size, dtype=np.int32)
            self._vocab_mask[np.asarray(self.config.get("suppress_tokens") or [], dtype=np.int64)] = 0
        if "prefix_vocab_mask" in shapes:
            _, vocab_size = shapes["prefix_vocab_mask"]
            self._begin_suppress_mask = np.ones(vocab_size, dtype=np.int32)
            self._begin_suppress_mask[np.asarray(self.config.get("begin_suppress_tokens") or [], dtype=np.int64)] = 0

    @property
    def _preprocessor_name(self) -> str:
        return f"whisper{self.config.get('features_size', 80)}"

    def _detect_language(self, input_features: OrtValue, tokens: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        prefix_mask = None if self._begin_suppress_mask is None else np.ones_like(self._begin_suppress_mask)
        return self._decoding(
            input_features, tokens, 3, vocab_mask=self._language_mask, prefix_vocab_mask=prefix_mask
        ).tokens[:, 0]

    def _decoding(
        self,
        input_features: OrtValue,
        tokens: npt.NDArray[np.int64],
        max_length: int = 448,
        /,
        **kwargs: object | None,
    ) -> _DecodedBatch:
        inputs = {
            "input_features": input_features,
            "max_length": [max_length],
            "min_length": [0],
            "num_beams": [1],
            "num_return_sequences": [1],
            "length_penalty": [1.0],
            "repetition_penalty": [1.0],
            "decoder_input_ids": tokens.astype(np.int32),
        }
        vocab_mask = kwargs.get("vocab_mask", self._vocab_mask)
        if vocab_mask is not None:
            inputs["vocab_mask"] = vocab_mask
        prefix_vocab_mask = kwargs.get("prefix_vocab_mask", self._begin_suppress_mask)
        if isinstance(prefix_vocab_mask, np.ndarray):
            inputs["prefix_vocab_mask"] = np.repeat(prefix_vocab_mask[None], len(tokens), axis=0)
        (sequences,) = self._model.run(["sequences"], inputs)
        assert is_int32_array(sequences)
        return _DecodedBatch(sequences[:, 0, tokens.shape[1] :].astype(np.int64))


class WhisperHf(_Whisper):
    """Whisper (exported via optimum) model implementation."""

    def __init__(  # noqa: D107
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._encoder = create_onnx_session(model_files["encoder"], onnx_options)
        self._decoder = create_onnx_session(model_files["decoder"], self.decoder_config)
        self._device_type, self._device_id = get_onnx_device(self._decoder)

        # CrisperWhisper 2.0 uses a complete pair of five-token prefixes.
        self._verbatim_prefix = self._get_prefix("verbatim")
        self._intended_prefix = self._get_prefix("intended")
        if self._verbatim_prefix is None or self._intended_prefix is None:
            self._verbatim_prefix = self._intended_prefix = None

        generation_config = self.config
        if (generation_file := model_files.get("generation_config")) is not None:
            with generation_file.open("rt", encoding="utf-8") as f:
                generation_config = json.load(f)
        self._suppress_tokens = np.asarray(generation_config.get("suppress_tokens") or [], dtype=np.int64)
        self._alignment_heads = self._get_alignment_heads(generation_config.get("alignment_heads"))
        # CrisperWhisper allows end-of-text on the first step to return empty text for silence.
        self._begin_suppress_tokens = np.asarray(
            (generation_config.get("begin_suppress_tokens") or []) if self._verbatim_prefix is None else [],
            dtype=np.int64,
        )

    def _get_prefix(self, mode: str) -> npt.NDArray[np.int64] | None:
        try:
            return np.array([self._tokens[f"[{mode}_{i}]"] for i in range(1, 6)], dtype=np.int64)
        except KeyError:
            return None

    def _get_alignment_heads(self, heads: list[list[int]] | None) -> dict[str, list[int]]:
        if not heads:
            return {}
        outputs = {output.name: output.shape for output in self._decoder.get_outputs()}
        selected: dict[str, list[int]] = {}
        for layer, head in heads:
            name = f"cross_attentions.{layer}"
            shape = outputs.get(name)
            if not shape or len(shape) != 4 or not isinstance(shape[1], int) or not 0 <= head < shape[1]:
                return {}
            selected.setdefault(name, []).append(head)
        return selected

    @property
    def _preprocessor_name(self) -> str:
        return f"whisper{self.config.get('num_mel_bins', 80)}"

    def _encode(self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64]) -> OrtValue:
        input_features = super()._encode(waveforms, waveforms_len)
        binding = self._encoder.io_binding()
        binding.bind_ortvalue_input("input_features", input_features)
        binding.bind_output("last_hidden_state", self._device_type, self._device_id)
        self._encoder.run_with_iobinding(binding)
        last_hidden_state: OrtValue = binding.get_outputs()[0]
        return last_hidden_state

    def _create_state(self) -> dict[str, OrtValue]:
        return {
            x.name: OrtValue.ortvalue_from_numpy(np.zeros((0, x.shape[1], 0, x.shape[3]), dtype=np.float32))
            for x in self._decoder.get_inputs()
            if x.name.startswith("past_key_values.")
        }

    def _decode(
        self,
        tokens: npt.NDArray[np.int64],
        prev_state: dict[str, OrtValue],
        encoder_out: OrtValue,
        attention: list[npt.NDArray[np.float32]] | None = None,
    ) -> tuple[npt.NDArray[np.float32], dict[str, OrtValue]]:
        use_cache = any(x.shape()[0] for x in prev_state.values())

        binding = self._decoder.io_binding()
        binding.bind_cpu_input("input_ids", tokens[:, -1:] if use_cache else tokens)
        binding.bind_ortvalue_input("encoder_hidden_states", encoder_out)
        binding.bind_output("logits")
        if prev_state:
            binding.bind_cpu_input("use_cache_branch", np.array([use_cache]))
            for key, value in prev_state.items():
                binding.bind_ortvalue_input(key, value)
                binding.bind_output(key.replace("past_key_values.", "present."), self._device_type, self._device_id)

        if attention is not None:
            for name in self._alignment_heads:
                binding.bind_output(name)
        self._decoder.run_with_iobinding(binding)
        outputs = binding.get_outputs()
        if attention is not None:
            split = 1 + len(prev_state)
            outputs, weights = outputs[:split], outputs[split:]
            selected = [
                value.numpy()[:, heads, -1, :]
                for value, heads in zip(weights, self._alignment_heads.values(), strict=True)
            ]
            attention.append(np.concatenate(selected, axis=1))
        logits = outputs[0].numpy()
        assert is_float32_array(logits)
        return logits, {
            key: next_value if next_value.shape()[0] else prev_value
            for (key, prev_value), next_value in zip(prev_state.items(), outputs[1:], strict=True)
        }

    def _detect_language(self, input_features: OrtValue, tokens: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        logits, _ = self._decode(tokens, self._create_state(), input_features)
        language_scores = logits[:, -1, self._language_token_ids]
        return self._language_token_ids[language_scores.argmax(axis=-1)]

    def _decoding(
        self,
        input_features: OrtValue,
        tokens: npt.NDArray[np.int64],
        max_length: int = 448,
        /,
        **kwargs: object | None,
    ) -> _DecodedBatch:
        prefix = self._intended_prefix if kwargs.get("verbatim") is False else self._verbatim_prefix
        if prefix is not None:
            tokens = np.hstack((np.tile(prefix, (len(tokens), 1)), tokens))

        state = self._create_state()
        prefix_length = tokens.shape[-1]
        max_tokens = max_length - prefix_length
        batch_indices = np.arange(len(tokens))
        attention: list[npt.NDArray[np.float32]] | None = (
            [] if kwargs.get("need_timestamps") and self._alignment_heads else None
        )
        logprobs = np.empty((len(tokens), max_tokens), dtype=np.float32) if kwargs.get("need_logprobs") else None
        for step in range(max_tokens):
            logits, state = self._decode(tokens, state, input_features, attention if step else None)
            scores = logits[:, -1]
            scores[:, self._suppress_tokens] = -np.inf
            if step == 0:
                scores[:, self._begin_suppress_tokens] = -np.inf
            next_tokens = scores.argmax(axis=-1)
            if logprobs is not None:
                logprobs[:, step] = log_softmax(scores, axis=-1)[batch_indices, next_tokens]
            next_tokens[tokens[:, -1] == self._eos_token_id] = self._eos_token_id
            tokens = np.hstack((tokens, next_tokens[:, None]))
            if (tokens[:, -1] == self._eos_token_id).all():
                break

        return _DecodedBatch(tokens[:, prefix_length:], logprobs, attention)
