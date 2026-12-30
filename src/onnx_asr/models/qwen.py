"""Qwen3-ASR transcription with a cached autoregressive decoder."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import AsrConfig, BaseAsr, TimestampedResult
from onnx_asr.models.qwen_alignment import QwenAlignment, QwenAlignmentConfig
from onnx_asr.onnx import OnnxSessionOptions, create_onnx_session, create_ort_value, get_onnx_device
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import AudioTooLongError, LanguageNotSupportedError, decode_byte_vocab, decode_utf8, read_vocab

if TYPE_CHECKING:
    from onnxruntime import OrtValue


class _QwenConfig(AsrConfig):
    features_size: int
    decoder_layers: int
    decoder_hidden_size: int
    decoder_kv_heads: int
    decoder_head_dim: int
    max_sequence_length: int
    audio_token_id: int
    eos_token_id: list[int]
    pad_token_id: int
    asr_text_token_id: int
    prompt_prefix: list[int]
    prompt_suffix: list[int]
    language_slots: dict[str, list[int]]


class Qwen3Asr(BaseAsr):
    """Qwen3-ASR with automatic language detection or a forced language."""

    config: _QwenConfig

    _min_decode_steps = 64

    def __init__(
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        """Load the base BPE vocabulary and the encoder and decoder sessions."""
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._vocab = decode_byte_vocab(read_vocab(model_files.paths["vocab"]))
        self._alignment_path = model_files.paths.get("alignment")
        if self._alignment_path is not None:
            self._alignment_config: QwenAlignmentConfig = json.loads(
                model_files.paths["alignment_config"].read_text(encoding="utf-8")
            )
        self._languages = {tuple(ids): code for code, ids in self.config["language_slots"].items()}

        self._kv_heads = self.config["decoder_kv_heads"]
        self._head_dim = self.config["decoder_head_dim"]
        self._cache_names = [
            (f"past_{kind}.{i}", f"present_{kind}.{i}")
            for i in range(self.config["decoder_layers"])
            for kind in ("key", "value")
        ]

        self._encoder = create_onnx_session(
            model_files.paths["encoder"], onnx_options, transform_shapes=self._encoder_shapes
        )
        self._decoder = create_onnx_session(
            model_files.paths["decoder"], self.decoder_config, transform_shapes=self._decoder_shapes
        )

        self._device = get_onnx_device(self._decoder)
        self._embed_device = self._device if get_onnx_device(self._encoder) == self._device else ("cpu", 0)
        past = next(x for x in self._decoder.get_inputs() if x.name == "past_key.0")
        self._cache_dtype = np.float16 if past.type == "tensor(float16)" else np.float32

    @cached_property
    def _alignment(self) -> QwenAlignment | None:
        if self._alignment_path is None:
            return None
        session = create_onnx_session(
            self._alignment_path, self.runtime_config, transform_shapes=self._alignment_shapes
        )
        return QwenAlignment(session, self._alignment_config, self._vocab)

    @staticmethod
    def _audio_chunks(waveform_len_ms: int) -> int:
        # The preprocessor pads whole 10 ms frames to at least one 100-frame CNN window.
        return max(1, (waveform_len_ms // 10 + 99) // 100)

    def _encoder_shapes(self, batch: int, waveform_len_ms: int) -> str:
        frames = self._audio_chunks(waveform_len_ms) * 100
        return f"features:{batch}x{self.config['features_size']}x{frames},features_lens:{batch}"

    def _alignment_shapes(self, batch: int, waveform_len_ms: int, point: str) -> str:
        # Two audio markers precede the text. Each word adds at least one BPE token and two timestamps.
        chunks = self._audio_chunks(waveform_len_ms)
        if point == "min":
            tokens = 5
        elif point == "opt":
            tokens = 2 + 8 * chunks  # Median prompt length per second on FLEURS EN/RU.
        else:
            # Budget one text token and two timestamps per ASR step before retokenization.
            tokens = 2 + 3 * max(13 * chunks, self._min_decode_steps)
        # Audio and text can reach their batch maxima in different recordings.
        max_sequence = self._alignment_config["max_sequence_length"]
        return f"{self._encoder_shapes(batch, waveform_len_ms)},input_ids:{batch}x{min(tokens, max_sequence)}"

    def _decoder_shapes(self, batch: int, waveform_len_ms: int, point: str) -> str:
        # Each 100-frame window produces 13 embeddings after three stride-two convolutions.
        audio = self._audio_chunks(waveform_len_ms) * 13
        prompt = audio + len(self.config["prompt_prefix"]) + len(self.config["prompt_suffix"])
        if point == "max":
            tokens = prompt + max(map(len, self.config["language_slots"].values()), default=0)
            # Prefill emits the first token. The last generated token never enters the cache.
            history = tokens + max(audio, self._min_decode_steps) - 2
        else:
            # Optimize for a single cached step with one dummy audio embedding.
            tokens = audio = 1
            history = prompt if point == "opt" else 0

        mask = history + tokens
        cache = f"{batch}x{self._kv_heads}x{history}x{self._head_dim}"
        return (
            f"input_ids:{batch}x{tokens},audio_embeds:{batch}x{audio}x{self.config['decoder_hidden_size']},"
            f"audio_indices:{batch}x{tokens},attention_mask:{batch}x{mask},position_ids:{batch}x{tokens},"
            + ",".join(f"{name}:{cache}" for name, _ in self._cache_names)
        )

    @property
    def _preprocessor_name(self) -> str:
        return "qwen"

    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64]
    ) -> tuple[OrtValue, npt.NDArray[np.int64]]:
        binding = self._encoder.io_binding()
        binding.bind_cpu_input("features", features)
        binding.bind_cpu_input("features_lens", features_lens)
        binding.bind_output("audio_embeds", *self._embed_device)
        binding.bind_output("audio_lens")
        self._encoder.run_with_iobinding(binding)

        embeds, lengths = binding.get_outputs()
        if self._embed_device != self._device:
            embeds = create_ort_value(embeds.numpy(), *self._device)
        return embeds, lengths.numpy()

    def _get_prompt(
        self, audio_lens: npt.NDArray[np.int64], language: str | None
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
        prefix = self.config["prompt_prefix"]
        suffix = self.config["prompt_suffix"]
        if language is not None:
            suffix = suffix + self.config["language_slots"][language]

        # Left padding puts the last prompt token in the same column for every recording.
        width = int(audio_lens.max()) + len(prefix) + len(suffix)
        ids = np.full((len(audio_lens), width), self.config["pad_token_id"], dtype=np.int64)
        indices = np.full_like(ids, -1)
        mask = np.zeros_like(ids, dtype=bool)

        end = width - len(suffix)
        ids[:, end:] = suffix
        for i, length in enumerate(audio_lens):
            start = end - int(length)
            ids[i, start - len(prefix) : start] = prefix
            ids[i, start:end] = self.config["audio_token_id"]
            indices[i, start:end] = np.arange(length)
            mask[i, start - len(prefix) :] = True
        return ids, indices, mask

    def _create_state(self, batch_size: int) -> list[OrtValue]:
        shape = (batch_size, self._kv_heads, 0, self._head_dim)
        empty = create_ort_value(np.empty(shape, dtype=self._cache_dtype), *self._device)
        return [empty] * len(self._cache_names)

    def _decode(
        self,
        ids: npt.NDArray[np.int64],
        embeds: OrtValue,
        indices: npt.NDArray[np.int64],
        mask: npt.NDArray[np.bool_],
        positions: npt.NDArray[np.int64],
        cache: list[OrtValue],
        *,
        need_logprobs: bool,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32] | None, list[OrtValue]]:
        binding = self._decoder.io_binding()
        binding.bind_cpu_input("input_ids", ids)
        binding.bind_ortvalue_input("audio_embeds", embeds)
        binding.bind_cpu_input("audio_indices", indices)
        binding.bind_cpu_input("attention_mask", mask)
        binding.bind_cpu_input("position_ids", positions)
        binding.bind_output("token_ids")
        if need_logprobs:
            binding.bind_output("token_logprobs")
        for (past, present), value in zip(self._cache_names, cache, strict=True):
            binding.bind_ortvalue_input(past, value)
            binding.bind_output(present, *self._device)

        self._decoder.run_with_iobinding(binding)
        outputs = binding.get_outputs()
        scores = outputs[1].numpy()[:, 0] if need_logprobs else None
        return outputs[0].numpy()[:, 0], scores, outputs[-len(self._cache_names) :]

    def _decoding(
        self, embeds: OrtValue, audio_lens: npt.NDArray[np.int64], language: str | None, *, need_logprobs: bool
    ) -> Iterator[tuple[list[int], list[float] | None]]:
        ids, indices, mask = self._get_prompt(audio_lens, language)
        positions = np.maximum(mask.cumsum(axis=1, dtype=np.int64) - 1, 0)
        # RoPE positions count real prompt tokens, excluding left padding.
        remaining = self.config["max_sequence_length"] - (positions[:, -1] + 1)
        if (remaining <= 0).any():
            msg = "Qwen3-ASR prompt fills the context window. Use with_vad() to split the recording."
            raise ValueError(msg)
        limits = np.minimum(np.maximum(audio_lens, self._min_decode_steps), remaining)

        batch, steps = len(audio_lens), int(limits.max())
        tokens = np.empty((batch, steps), dtype=np.int64)
        logprobs = np.empty((batch, steps), dtype=np.float32) if need_logprobs else None
        lengths = np.zeros(batch, dtype=np.int64)
        finished = np.zeros(batch, dtype=bool)
        cache = self._create_state(batch)

        # Cached steps have no audio tokens, but Gather still needs one valid slot.
        dummy = np.zeros((batch, 1, embeds.shape()[-1]), dtype=self._cache_dtype)
        text_embeds = create_ort_value(dummy, *self._device)
        text_indices = np.full((batch, 1), -1, dtype=np.int64)
        ones = np.ones((batch, 1), dtype=bool)

        for step in range(steps):
            next_ids, scores, cache = self._decode(
                ids, embeds, indices, mask, positions, cache, need_logprobs=need_logprobs
            )
            tokens[:, step] = next_ids
            if logprobs is not None and scores is not None:
                logprobs[:, step] = scores

            finished |= np.isin(next_ids, self.config["eos_token_id"])
            lengths += ~finished
            finished |= lengths >= limits
            if finished.all():
                break

            ids = np.where(finished, self.config["pad_token_id"], next_ids)[:, None]
            embeds, indices = text_embeds, text_indices
            mask = np.concatenate((mask, ones), axis=1)
            positions = np.where(finished[:, None], 0, positions[:, -1:] + 1)

        for i, length in enumerate(lengths):
            yield tokens[i, :length].tolist(), logprobs[i, :length].tolist() if logprobs is not None else None

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Transcribe a batch and keep only text tokens and their corresponding scores."""
        language = str(code) if (code := kwargs.get("language")) is not None else None
        languages = self.config["language_slots"]
        if language is not None and language not in languages:
            raise LanguageNotSupportedError(language, sorted(languages))

        self._check_audio_duration(waveforms_len)
        align = bool(kwargs.get("need_timestamps")) and self._alignment_path is not None
        if align:
            limit = self._alignment_config["max_audio_samples"]
            if (length := int(waveforms_len.max(initial=0))) > limit:
                raise AudioTooLongError(length, limit, self.model_info.sample_rate)

        features, features_lens = self._preprocessor(waveforms, waveforms_len)
        embeds, lengths = self._encode(features, features_lens)
        marker = self.config["asr_text_token_id"]
        results = []

        for ids, scores in self._decoding(embeds, lengths, language, need_logprobs=bool(kwargs.get("need_logprobs"))):
            detected = language
            start = 0
            if marker in ids:
                start = ids.index(marker) + 1
                if language is None:
                    prefix = tuple(i for i in ids[:start] if i in self._vocab or i == marker)
                    detected = self._languages.get(prefix)

            keep = [i for i in range(start, len(ids)) if ids[i] in self._vocab]
            tokens = decode_utf8([self._vocab[ids[i]] for i in keep])
            results.append(
                TimestampedResult(
                    "".join(tokens).strip(),
                    tokens=tokens,
                    logprobs=[scores[i] for i in keep] if scores is not None else None,
                    metadata={"language": detected} if detected is not None else None,
                )
            )

        if align and self._alignment is not None:
            times = self._alignment.align(features, features_lens, [result.tokens or [] for result in results])
            for result, (starts, ends) in zip(results, times, strict=True):
                result.timestamps = starts
                result.end_timestamps = ends
        yield from results
