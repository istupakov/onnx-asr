"""Base ASR classes."""

from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import ClassVar, Generic, Literal, Protocol, TypedDict, TypeVar, cast

import numpy as np
import numpy.typing as npt

from onnx_asr.onnx import OnnxSessionOptions, Provider
from onnx_asr.preprocessors.preprocessor import PaddedPreprocessor, Preprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import AudioTooLongError, AudioTooShortError, log_softmax, read_vocab

S = TypeVar("S")


@dataclass
class TimestampedResult:
    """Recognition result with optional token-level details.

    Tokens, start and end timestamps, and log probabilities can each be None
    when the model does not provide them.
    """

    text: str
    """Recognized text."""
    timestamps: list[float] | None = None
    """Tokens start timestamp list in seconds."""
    tokens: list[str] | None = None
    """Tokens list."""
    logprobs: list[float] | None = None
    """Tokens logprob list."""
    end_timestamps: list[float] | None = None
    """Tokens end timestamp list in seconds."""
    metadata: dict[str, str] | None = None
    """Model-specific information about this recording or segment."""

    @property
    def language(self) -> str | None:
        """Detected or configured speech language, if reported by the model."""
        return self.metadata.get("language") if self.metadata is not None else None


class AsrConfig(TypedDict, total=False):
    """Config for ASR model."""

    model_type: str
    max_audio_samples: int


@dataclass(frozen=True, kw_only=True)
class AsrModelInfo:
    """Input requirements and supported languages of a speech recognizer."""

    sample_rate: Literal[8_000, 16_000] = 16_000
    supported_languages: tuple[str, ...] | None = None
    max_audio_samples: int | None = None

    @property
    def max_audio_duration_s(self) -> float | None:
        """Maximum audio duration per segment in seconds, or None if unknown."""
        return self.max_audio_samples / self.sample_rate if self.max_audio_samples is not None else None


class Asr(Protocol):
    """ASR protocol."""

    default_model_info: ClassVar[AsrModelInfo] = AsrModelInfo()

    @classmethod
    def get_model_info(cls, model_files: ModelFiles) -> AsrModelInfo:
        """Describe the export using its configuration and model card."""
        info = cls.default_model_info
        limit = model_files.config.get("max_audio_samples")
        if info.max_audio_samples is None and isinstance(limit, int):
            info = replace(info, max_audio_samples=limit)
        languages: tuple[str, ...] = ()
        slots = model_files.config.get("language_slots")
        if isinstance(slots, dict):
            languages = tuple(sorted(slots.keys() - {"auto", "nospeech"}))
        if not languages:
            declared = model_files.metadata.get("language")
            if isinstance(declared, str):
                declared = [declared]
            if isinstance(declared, list):
                codes = {code.strip().lower() for code in declared if isinstance(code, str)}
                languages = tuple(sorted(codes - {""}))
        return replace(info, supported_languages=languages) if languages else info

    model_info: AsrModelInfo
    """Information about the loaded model."""

    @property
    def supported_languages(self) -> tuple[str, ...] | None:
        """Sorted input speech language codes, or None if unknown."""
        ...

    @property
    def max_audio_duration_s(self) -> float | None:
        """Maximum audio duration per ASR segment in seconds, or None if unknown."""
        ...

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Recognize waveforms batch."""
        ...


class BaseAsr(Asr):
    """Base ASR class."""

    def __init__(
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        """Create ASR.

        Args:
            model_files: Resolved files and configuration.
            preprocessor_factory: Factory for preprocessor creation.
            onnx_options: Options for onnxruntime InferenceSession.
            decoder_config: ONNX Runtime session options for decoding.

        """
        self.config = cast(AsrConfig, model_files.config)
        self.model_info = self.get_model_info(model_files)
        self.runtime_config = onnx_options
        self.decoder_config = onnx_options if decoder_config is None else decoder_config
        self.clamp_encoder_out_lens = False
        self._preprocessor = preprocessor_factory(self._preprocessor_name)

    def add_waveform_padding(self, multiple_ms: int, max_ms: int | None = None) -> None:
        """Pad waveforms after the model has resolved its input limits."""
        samples_per_ms = self.model_info.sample_rate // 1000
        maximum = self.model_info.max_audio_samples
        if max_ms is not None:
            limit = max_ms * samples_per_ms
            maximum = min(maximum, limit) if maximum is not None else limit
        self._preprocessor = PaddedPreprocessor(self._preprocessor, multiple_ms * samples_per_ms, maximum)

    @property
    def supported_languages(self) -> tuple[str, ...] | None:
        """Sorted input speech language codes, or None if unknown."""
        return self.model_info.supported_languages

    @property
    def max_audio_duration_s(self) -> float | None:
        """Maximum audio duration per ASR segment in seconds, or None if unknown."""
        return self.model_info.max_audio_duration_s

    def _check_audio_duration(self, waveforms_len: npt.NDArray[np.int64]) -> None:
        sample_rate = self.model_info.sample_rate
        minimum = sample_rate // 10  # 100 ms
        if (length := int(waveforms_len.min(initial=minimum))) < minimum:
            raise AudioTooShortError(length, minimum, sample_rate)

        limit = self.model_info.max_audio_samples
        if limit is not None and (length := int(waveforms_len.max(initial=0))) > limit:
            raise AudioTooLongError(length, limit, sample_rate)

    @staticmethod
    def _get_excluded_providers() -> Sequence[str | Provider]:
        return []

    @property
    @abstractmethod
    def _preprocessor_name(self) -> str: ...


class _AsrWithVocab(BaseAsr):
    window_step = 0.01

    def __init__(
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)

        if "vocab" in model_files.paths:
            self._vocab = {i: token.replace("\u2581", " ") for i, token in read_vocab(model_files.paths["vocab"])}
            self._vocab_size = len(self._vocab)
            if (blank_idx := next((id for id, token in self._vocab.items() if token == "<blk>"), None)) is not None:
                self._blank_idx = blank_idx

    @property
    @abstractmethod
    def _subsampling_factor(self) -> int: ...

    def _decode_text(self, tokens: list[str]) -> str:
        return "".join(tokens).lstrip(" ")

    def _decode_tokens(
        self,
        ids: Iterable[int],
        indices: Iterable[int] | None,
        logprobs: Iterable[float] | None,
        end_indices: Iterable[int] | None,
        *,
        metadata: dict[str, str] | None = None,
    ) -> TimestampedResult:
        tokens = [self._vocab[i] for i in ids]
        text = self._decode_text(tokens)
        timestamps = (
            None if indices is None else (self.window_step * self._subsampling_factor * np.asarray(indices)).tolist()
        )
        end_timestamps = (
            None
            if end_indices is None
            else (self.window_step * self._subsampling_factor * np.asarray(end_indices)).tolist()
        )
        return TimestampedResult(
            text,
            timestamps,
            tokens,
            None if logprobs is None else np.asarray(logprobs).tolist(),
            end_timestamps,
            metadata,
        )


class _AsrWithDecoding(_AsrWithVocab):
    @abstractmethod
    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]: ...

    @abstractmethod
    def _decoding(
        self, encoder_out: npt.NDArray[np.float32], encoder_out_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[tuple[Iterable[int], Iterable[int] | None, Iterable[float] | None, Iterable[int] | None]]: ...

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        self._check_audio_duration(waveforms_len)
        encoder_out, encoder_out_lens = self._encode(*self._preprocessor(waveforms, waveforms_len), **kwargs)
        return map(self._decode_tokens, *zip(*self._decoding(encoder_out, encoder_out_lens, **kwargs), strict=False))


class _AsrWithCtcDecoding(_AsrWithDecoding):
    def _decoding(
        self, encoder_out: npt.NDArray[np.float32], encoder_out_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[tuple[Iterable[int], Iterable[int], Iterable[float], Iterable[int]]]:
        assert encoder_out.shape[-1] <= self._vocab_size
        assert encoder_out.shape[1] >= max(encoder_out_lens)

        batch_tokens = encoder_out.argmax(axis=-1)
        batch_logprobs = np.take_along_axis(encoder_out, batch_tokens[:, :, None], axis=-1).squeeze(axis=-1)
        return _ctc_decode(batch_tokens, batch_logprobs, encoder_out_lens, self._blank_idx)


def _ctc_decode(
    batch_tokens: npt.NDArray[np.int64],
    batch_logprobs: npt.NDArray[np.float32],
    lengths: npt.NDArray[np.int64],
    blank_idx: int,
) -> Iterator[tuple[Iterable[int], Iterable[int], Iterable[float], Iterable[int]]]:
    """Collapse frame predictions and sum log probabilities over each nonblank run."""
    batch_mask = np.arange(batch_tokens.shape[1])[None, :] < lengths[:, None]
    batch_end_mask = np.arange(batch_tokens.shape[1])[None, :] + 1 == lengths[:, None]
    batch_mask &= batch_tokens != blank_idx
    batch_logprobs = np.where(batch_mask, batch_logprobs, 0.0)
    batch_end_mask |= np.diff(batch_tokens, axis=-1, append=blank_idx) != 0
    batch_end_mask &= batch_mask
    batch_mask &= np.diff(batch_tokens, axis=-1, prepend=blank_idx) != 0
    for i in range(batch_tokens.shape[0]):
        mask = batch_mask[i]
        idx = np.flatnonzero(mask)
        end_idx = np.flatnonzero(batch_end_mask[i]) + 1
        yield batch_tokens[i][mask], idx, np.add.reduceat(batch_logprobs[i], idx), end_idx


def _concat_batch(parts: Sequence[npt.NDArray[np.float32]], axis: int = 0) -> npt.NDArray[np.float32]:
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=axis)


class _AsrWithTransducerDecoding(_AsrWithDecoding, Generic[S]):
    _single_decoder_batch = False

    @property
    def _has_decoder_shapes(self) -> bool:
        return {"encoder_hidden_size", "decoder_layers", "decoder_hidden_size"} <= self.config.keys()

    @property
    @abstractmethod
    def _max_tokens_per_step(self) -> int: ...

    @abstractmethod
    def _create_state(self, **kwargs: object | None) -> S: ...

    @abstractmethod
    def _decode(
        self, tokens: list[list[int]], states: list[S], encoder_out: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], list[int] | None, list[S]]: ...

    def _decoding(
        self, encoder_out: npt.NDArray[np.float32], encoder_out_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[tuple[Iterable[int], Iterable[int], Iterable[float] | None, Iterable[int]]]:
        assert encoder_out_lens.shape == (len(encoder_out),)
        if self._single_decoder_batch and len(encoder_out) > 1:
            for i in range(len(encoder_out)):
                yield from self._decoding(encoder_out[i : i + 1], encoder_out_lens[i : i + 1], **kwargs)
            return

        need_logprobs = kwargs.get("need_logprobs")
        # Low-precision inference may overestimate encoder output lengths.
        max_frames = encoder_out.shape[1]
        encoder_out_lens = np.minimum(encoder_out_lens, max_frames) if self.clamp_encoder_out_lens else encoder_out_lens
        assert np.all(encoder_out_lens <= max_frames)
        lengths = encoder_out_lens.tolist()
        size = len(lengths)
        tokens: list[list[int]] = [[] for _ in lengths]
        starts: list[list[int]] = [[] for _ in lengths]
        ends: list[list[int]] = [[] for _ in lengths]
        logprobs: list[list[float]] = [[] for _ in lengths]
        positions = [0] * size
        emitted = [0] * size
        limit = self._max_tokens_per_step
        active = [i for i in range(size) if lengths[i] > 0]
        states = [self._create_state(**kwargs) for _ in lengths]

        # Each active recording contributes one frame, even when TDT durations differ.
        while active:
            if len(active) == 1:
                i = active[0]
                frames = encoder_out[i, positions[i]][None, :]
            else:
                frames = encoder_out[active, [positions[i] for i in active]]
            logits, durations, next_states = self._decode(
                [tokens[i] for i in active], [states[i] for i in active], frames
            )
            assert logits.shape[-1] <= self._vocab_size
            predictions = logits.argmax(axis=-1).tolist()
            for row, i in enumerate(active):
                token = predictions[row]
                step = durations[row] if durations is not None else 0
                if token != self._blank_idx:
                    states[i] = next_states[row]
                    tokens[i].append(token)
                    starts[i].append(positions[i])
                    ends[i].append(positions[i] + (step if durations is not None else 1))
                    emitted[i] += 1
                    if need_logprobs:
                        logprobs[i].append(log_softmax(logits[row])[token])

                if step or token == self._blank_idx or emitted[i] == limit:
                    positions[i] += step or 1
                    emitted[i] = 0

            active = [i for i in active if positions[i] < lengths[i]]

        for i in range(size):
            yield tokens[i], starts[i], logprobs[i] if need_logprobs else None, ends[i]
