"""Adapters for speech recognition, voice activity detection, and speaker embeddings."""

from __future__ import annotations

import wave  # noqa: F401 - Used in exception docstrings.
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import islice
from pathlib import Path
from typing import Generic, Literal, TypeAlias, TypedDict, TypeVar, Unpack, cast, overload

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import Asr, TimestampedResult
from onnx_asr.preprocessors.resampler import Resampler
from onnx_asr.se import SpeakerEmbedding
from onnx_asr.utils import SampleRates, pad_list, read_wav_files
from onnx_asr.vad import (
    AudioChunk,
    AudioStream,
    DetectedSpan,
    SegmentationOptions,
    Vad,
    VadFrameChunk,
    iter_vad_frames,
    segment_chunks,
)


@dataclass
class SegmentResult:
    """Segment recognition result."""

    start: float
    """Segment start in seconds from the start of the recording."""
    end: float
    """Segment end in seconds from the start of the recording."""
    text: str
    """Segment recognized text."""


@dataclass
class TimestampedSegmentResult(TimestampedResult, SegmentResult):
    """Segment recognition result with token timestamps in seconds from the start of the segment."""


R = TypeVar("R")
S = TypeVar("S", bound=SegmentResult)
TimeSpans: TypeAlias = Iterable[tuple[float, float]]
"""An iterable of half-open `[start, end)` intervals in seconds from the start of a recording."""
_AudioBatch = tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], SampleRates]
_Segment = tuple[DetectedSpan, npt.NDArray[np.float32]]


class RecognizeOptions(TypedDict, total=False):
    """Options for ASR recognition."""

    language: str | None
    """Speech language for models that support it. None uses the model default."""
    target_language: str | None
    """Output language for Canary. Defaults to the input language or the model default."""
    pnc: Literal["pnc", "nopnc"] | bool | None
    """Punctuation and capitalization for Canary.

    True ("pnc") enables both and False ("nopnc") disables both. None uses the model default.
    """
    verbatim: bool | None
    """Keep disfluencies (True) or request cleaned text (False) on Cohere Transcribe 2 and CrisperWhisper 2.0.

    None uses the model default, currently verbatim for both.
    """
    itn: bool | None
    """Inverse text normalization for models that support it. None uses the model default."""


def _sample_spans(spans: TimeSpans, rate: int, duration: float) -> Iterator[tuple[int, int]]:
    for start, end in spans:
        if not 0 <= start < end <= duration:
            msg = f"Invalid segment ({start}, {end}) for audio of duration {duration} seconds."
            raise ValueError(msg)
        first, stop = round(start * rate), round(end * rate)
        if first == stop:
            msg = f"Segment ({start}, {end}) contains no samples at {rate} Hz."
            raise ValueError(msg)
        yield first, stop


class AsrAdapter(ABC, Generic[R, S]):
    """Base ASR adapter class."""

    asr: Asr
    resampler: Resampler

    def __init__(self, asr: Asr, resampler: Resampler):
        """Create an ASR adapter.

        Args:
            asr: ASR backend.
            resampler: Resampler that converts audio to the ASR sample rate.

        """
        self.asr = asr
        self.resampler = resampler

    @property
    def supported_languages(self) -> tuple[str, ...] | None:
        """Sorted input speech language codes, or None if unknown."""
        return self.asr.supported_languages

    @property
    def max_audio_duration_s(self) -> float | None:
        """Maximum audio duration per ASR segment in seconds, or None if unknown."""
        return self.asr.max_audio_duration_s

    @abstractmethod
    def _recognize_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        /,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[R]: ...

    @overload
    def recognize(
        self,
        waveform: str | Path | npt.NDArray[np.float32],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: None = None,
        **kwargs: Unpack[RecognizeOptions],
    ) -> R: ...

    @overload
    def recognize(
        self,
        waveform: list[str | Path | npt.NDArray[np.float32]],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: None = None,
        **kwargs: Unpack[RecognizeOptions],
    ) -> list[R]: ...

    @overload
    def recognize(
        self,
        waveform: list[str | Path | npt.NDArray[np.float32]],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[R]: ...

    def recognize(
        self,
        waveform: str | Path | npt.NDArray[np.float32] | list[str | Path | npt.NDArray[np.float32]],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int | None = None,
        **kwargs: Unpack[RecognizeOptions],
    ) -> R | list[R] | Iterator[R]:
        """Recognize speech in one or more recordings.

        Args:
            waveform: A WAV path, a float32 NumPy waveform, or a list of these.
            sample_rate: Input sample rate for all NumPy waveforms. WAV files use their own rates.
            channel: Channel index, "mean" to average channels, or None to require mono audio.
            batch_size: For list input, a positive limit on recordings per ASR batch.
            **kwargs: ASR options.

        Returns:
            A result for one recording, or results in input order for a list of recordings.
                For list input, returns a list if batch_size is None and an iterator otherwise.
                When an iterator is returned, audio loading errors may be raised during iteration.

        Raises:
            TypeError: A batch size was supplied for a single recording.
            ValueError: The batch size is not positive.
            IndexError: The selected channel index is out of range.
            utils.AudioLoadingError: An audio input is invalid.
            utils.AudioTooShortError: An audio segment is shorter than 100 ms.
            utils.AudioTooLongError: An audio segment exceeds the model limit.
            utils.LanguageNotSupportedError: A language code is not supported by the model.
            FileNotFoundError: The WAV file does not exist.
            EOFError: The WAV file ends before its header can be read.
            wave.Error: The WAV file cannot be decoded.
            OSError: Another I/O error occurs.

        """
        if batch_size is not None and not isinstance(waveform, list):
            msg = "batch_size can only be used with a list of recordings."
            raise TypeError(msg)

        batches = read_wav_files(waveform, sample_rate, channel, batch_size=batch_size)

        def recognize_batches() -> Iterator[R]:
            for batch in batches:
                yield from self._recognize_batch(*self.resampler(*batch), **kwargs)

        results = recognize_batches()
        if batch_size is not None:
            return results
        return list(results) if isinstance(waveform, list) else next(results)

    @staticmethod
    @abstractmethod
    def _segment_result(start: float, end: float, result: R) -> S: ...

    def _recognize_segments(
        self,
        segments: Iterator[_Segment],
        *,
        rate: int,
        batch_size: int,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[tuple[int, S]]:
        while batch := tuple(islice(segments, batch_size)):
            audio = pad_list([waveform for _, waveform in batch])
            for (span, _), result in zip(batch, self._recognize_batch(*audio, **kwargs), strict=True):
                yield span.batch_index, self._segment_result(span.start_sample / rate, span.end_sample / rate, result)

    @overload
    def recognize_segments(
        self,
        waveform: str | Path | npt.NDArray[np.float32],
        segments: TimeSpans,
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int = 4,
        read_batch_size: int | None = 1,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[S]: ...

    @overload
    def recognize_segments(
        self,
        waveform: list[str | Path | npt.NDArray[np.float32]],
        segments: Sequence[TimeSpans],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int = 4,
        read_batch_size: int | None = 1,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[tuple[int, S]]: ...

    def recognize_segments(
        self,
        waveform: str | Path | npt.NDArray[np.float32] | list[str | Path | npt.NDArray[np.float32]],
        segments: TimeSpans | Sequence[TimeSpans],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int = 4,
        read_batch_size: int | None = 1,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[S] | Iterator[tuple[int, S]]:
        """Recognize supplied [start, end) intervals in seconds without running VAD.

        Intervals must fit within the original recording. They are kept in input order and are not merged.
        Returned boundaries are rounded to sample times.
        Audio loading errors may be raised while consuming the iterator.

        Args:
            waveform: A WAV path, a float32 NumPy waveform, or a list of these.
            segments: [start, end) intervals in seconds from the start of the recording.
                      For a batch, supply one iterable of intervals per recording, in input order.
            sample_rate: Input sample rate for all NumPy waveforms. WAV files use their own rates.
            channel: Channel index, "mean" to average channels, or None to require mono audio.
            batch_size: Maximum number of segments per ASR call, across recordings.
            read_batch_size: Maximum number of recordings per read and resampling batch. None means no size limit.
            **kwargs: ASR options.

        Returns:
            Iterator of segment results for one recording, or of (index, result) pairs for a batch.
                The index is the recording's zero-based position in the input list.
                Recordings without supplied intervals yield no results.

        Raises:
            ValueError: A batch size is not positive, the number of interval groups does not match the recordings,
                        or an interval is out of bounds or contains no samples.
            IndexError: The selected channel index is out of range.
            utils.AudioLoadingError: An audio input is invalid.
            utils.AudioTooShortError: An audio segment is shorter than 100 ms.
            utils.AudioTooLongError: An audio segment exceeds the model limit.
            utils.LanguageNotSupportedError: A language code is not supported by the model.
            FileNotFoundError: The WAV file does not exist.
            EOFError: The WAV file ends before its header can be read.
            wave.Error: The WAV file cannot be decoded.
            OSError: Another I/O error occurs.

        """
        if batch_size <= 0:
            msg = "The number of segments per batch must be positive."
            raise ValueError(msg)
        if isinstance(waveform, list):
            groups = cast(Sequence[TimeSpans], segments)
            if len(groups) != len(waveform):
                msg = f"Expected {len(waveform)} segment groups, got {len(groups)}."
                raise ValueError(msg)
        else:
            groups = (cast(TimeSpans, segments),)

        batches = read_wav_files(waveform, sample_rate, channel, batch_size=read_batch_size)
        if isinstance(waveform, list) and not waveform:
            return iter(())
        rate = self.asr.model_info.sample_rate

        def segment_waveforms() -> Iterator[_Segment]:
            indexed_groups = iter(enumerate(groups))
            for waveforms, input_lengths, input_rate in batches:
                audio, lengths = self.resampler(waveforms, input_lengths, input_rate)
                batch_groups = islice(indexed_groups, len(input_lengths))
                for (index, group), row, input_length, length in zip(
                    batch_groups, audio, input_lengths, lengths, strict=True
                ):
                    duration = min(int(input_length) / input_rate, int(length) / rate)
                    for start, end in _sample_spans(group, rate, duration):
                        yield DetectedSpan(index, start, end), row[start:end]

        results = self._recognize_segments(segment_waveforms(), rate=rate, batch_size=batch_size, **kwargs)
        return results if isinstance(waveform, list) else (result for _, result in results)


class TextResultsAsrAdapter(AsrAdapter[str, SegmentResult]):
    """ASR adapter (text results)."""

    def with_vad(
        self,
        vad: VadAdapter,
        **kwargs: Unpack[SegmentationOptions],
    ) -> SegmentResultsAsrAdapter:
        """Configure VAD-assisted speech recognition.

        Args:
            vad: Voice activity detector.
            **kwargs: Default segmentation options. These can be overridden per recognition call.

        Returns:
            A VAD-assisted adapter that returns text segments.

        Raises:
            TypeError: A batch size was supplied. Set batch sizes in recognize instead.
            ValueError: VAD does not support the ASR sample rate.

        """
        return SegmentResultsAsrAdapter(self.asr, vad.vad, self.resampler, **kwargs)

    @staticmethod
    def _segment_result(start: float, end: float, result: str) -> SegmentResult:
        return SegmentResult(start, end, result)

    def with_timestamps(self) -> TimestampedResultsAsrAdapter:
        """Return detailed recognition results with token timestamps when available.

        Returns:
            An adapter that returns timestamped recognition results.

        """
        return TimestampedResultsAsrAdapter(self.asr, self.resampler)

    def _recognize_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        /,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[str]:
        return (res.text for res in self.asr.recognize_batch(waveforms, waveforms_len, **kwargs))


class TimestampedResultsAsrAdapter(AsrAdapter[TimestampedResult, TimestampedSegmentResult]):
    """ASR adapter (timestamped results)."""

    def with_vad(
        self,
        vad: VadAdapter,
        **kwargs: Unpack[SegmentationOptions],
    ) -> TimestampedSegmentResultsAsrAdapter:
        """Configure VAD-assisted speech recognition.

        Args:
            vad: Voice activity detector.
            **kwargs: Default segmentation options. These can be overridden per recognition call.

        Returns:
            A VAD-assisted adapter that returns segments with token timestamps.

        Raises:
            TypeError: A batch size was supplied. Set batch sizes in recognize instead.
            ValueError: VAD does not support the ASR sample rate.

        """
        return TimestampedSegmentResultsAsrAdapter(self.asr, vad.vad, self.resampler, **kwargs)

    @staticmethod
    def _segment_result(start: float, end: float, result: TimestampedResult) -> TimestampedSegmentResult:
        return TimestampedSegmentResult(
            start,
            end,
            result.text,
            result.timestamps,
            result.tokens,
            result.logprobs,
            result.end_timestamps,
            metadata=result.metadata,
        )

    def _recognize_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        /,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[TimestampedResult]:
        return self.asr.recognize_batch(waveforms, waveforms_len, need_logprobs=True, need_timestamps=True, **kwargs)


@dataclass(frozen=True, eq=False)
class VadResult:
    """Speech probabilities for one recording.

    Experimental. This API may change in a future release.
    """

    probabilities: npt.NDArray[np.float32]
    """One-dimensional array of speech probabilities in frame order, empty if there are no frames."""

    duration: float
    """Duration of the original recording in seconds."""

    _sample_rate: Literal[8_000, 16_000]
    _first_sample: int
    _step_samples: int | None
    _end_sample: int

    @property
    def first_frame_time(self) -> float | None:
        """Time of the first frame in seconds from the recording start, or None if there are no frames."""
        return None if self._step_samples is None else self._first_sample / self._sample_rate

    @property
    def frame_step(self) -> float | None:
        """Time between frames in seconds, or None if there are no frames."""
        return None if self._step_samples is None else self._step_samples / self._sample_rate

    def segment(self, **kwargs: Unpack[SegmentationOptions]) -> Iterator[tuple[float, float]]:
        """Yield speech intervals [start, end) in seconds from the recording start.

        Each call uses the current values in `probabilities`, so you can apply
        different segmentation options to the same VAD result.

        Args:
            **kwargs: Segmentation options.

        """
        chunk = VadFrameChunk(
            self._first_sample,
            self._step_samples,
            self.probabilities[None, :],
            np.array([self.probabilities.size], dtype=np.int64),
            np.array([self._end_sample], dtype=np.int64),
        )
        for _, start, end in segment_chunks((chunk,), self._sample_rate, batch_size=1, **kwargs):
            yield start / self._sample_rate, min(end / self._sample_rate, self.duration)


def _collect_vad_results(
    chunks: Iterator[VadFrameChunk],
    sample_rate: Literal[8_000, 16_000],
    durations: list[float],
) -> Iterator[tuple[int, VadResult]]:
    parts: list[list[npt.NDArray[np.float32]]] = [[] for _ in durations]
    first_samples = [0] * len(durations)
    steps: list[int | None] = [None] * len(durations)
    for chunk in chunks:
        for index, (count, end) in enumerate(zip(chunk.valid_frames, chunk.end_samples, strict=True)):
            if count:
                if not parts[index]:
                    first_samples[index] = chunk.start_sample
                    steps[index] = chunk.step_samples
                parts[index].append(chunk.probabilities[index, :count].copy())
            if end >= 0:
                probabilities = np.concatenate(parts[index]) if parts[index] else np.empty(0, dtype=np.float32)
                parts[index].clear()
                yield (
                    index,
                    VadResult(
                        probabilities, durations[index], sample_rate, first_samples[index], steps[index], int(end)
                    ),
                )


class VadAdapter:
    """Voice activity detection for WAV files and NumPy waveforms."""

    def __init__(self, vad: Vad, resampler_factory: Callable[[Literal[8_000, 16_000]], Resampler]):
        """Create a voice activity detection adapter.

        Args:
            vad: VAD backend.
            resampler_factory: Callable that takes a target sample rate and returns a resampler.

        """
        self.vad = vad
        self._resampler_factory = resampler_factory

    @cached_property
    def _resampler(self) -> Resampler:
        return self._resampler_factory(self.vad.model_info.supported_sample_rates[0])

    def _prepare_batch(self, batch: _AudioBatch) -> tuple[AudioStream, Literal[8_000, 16_000], list[float]]:
        audio, input_lengths, input_rate = batch
        if input_rate in self.vad.model_info.supported_sample_rates:
            rate, lengths = input_rate, input_lengths
        else:
            rate = self.vad.model_info.supported_sample_rates[0]
            audio, lengths = self._resampler(audio, input_lengths, input_rate)
        durations = [int(length) / input_rate for length in input_lengths]
        return AudioStream((AudioChunk(audio, lengths),), batch_size=len(audio)), rate, durations

    @overload
    def process(
        self,
        waveform: str | Path | npt.NDArray[np.float32],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int | None = 1,
    ) -> VadResult: ...

    @overload
    def process(
        self,
        waveform: list[str | Path | npt.NDArray[np.float32]],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int | None = 1,
    ) -> Iterator[tuple[int, VadResult]]: ...

    def process(
        self,
        waveform: str | Path | npt.NDArray[np.float32] | list[str | Path | npt.NDArray[np.float32]],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int | None = 1,
    ) -> VadResult | Iterator[tuple[int, VadResult]]:
        """Collect speech probabilities for each recording.

        Experimental. This API may change in a future release.

        Args:
            waveform: A WAV path, a float32 NumPy waveform, or a list of these.
            sample_rate: Input sample rate for all NumPy waveforms. WAV files use their own rates.
            channel: Channel index, "mean" to average channels, or None to require mono audio.
            batch_size: Maximum number of recordings per VAD batch. None means no size limit.

        Returns:
            The result for one recording, or a lazy iterator of (index, result) pairs for a list.
                Results are yielded as recordings finish. The index is the recording's zero-based
                position in the input list. Recordings without any frames yield an empty result.

        """
        batches = read_wav_files(waveform, sample_rate, channel, batch_size=batch_size)

        def process_batches() -> Iterator[tuple[int, VadResult]]:
            offset = 0
            for batch in batches:
                stream, rate, durations = self._prepare_batch(batch)
                for index, result in _collect_vad_results(iter_vad_frames(self.vad, stream, rate), rate, durations):
                    yield offset + index, result
                offset += len(durations)

        results = process_batches()
        return results if isinstance(waveform, list) else next(results)[1]

    @overload
    def segment(
        self,
        waveform: str | Path | npt.NDArray[np.float32],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int | None = 1,
        **kwargs: Unpack[SegmentationOptions],
    ) -> Iterator[tuple[float, float]]: ...

    @overload
    def segment(
        self,
        waveform: list[str | Path | npt.NDArray[np.float32]],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int | None = 1,
        **kwargs: Unpack[SegmentationOptions],
    ) -> Iterator[tuple[int, tuple[float, float]]]: ...

    def segment(
        self,
        waveform: str | Path | npt.NDArray[np.float32] | list[str | Path | npt.NDArray[np.float32]],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int | None = 1,
        **kwargs: Unpack[SegmentationOptions],
    ) -> Iterator[tuple[float, float]] | Iterator[tuple[int, tuple[float, float]]]:
        """Return speech intervals [start, end) in seconds from the start of each recording.

        Intervals are ordered within a recording; results from different recordings may interleave.
        Audio loading errors may be raised while consuming the iterator.

        Args:
            waveform: A WAV path, a float32 NumPy waveform, or a list of these.
            sample_rate: Input sample rate for all NumPy waveforms. WAV files use their own rates.
            channel: Channel index, "mean" to average channels, or None to require mono audio.
            batch_size: Maximum number of recordings per VAD batch. None means no size limit.
            **kwargs: Segmentation options.

        Returns:
            Iterator of (start, end) pairs for one recording, or of (index, (start, end)) pairs for a batch.
                The index is the recording's zero-based position in the input list.
                Recordings without detected speech yield no intervals.

        Raises:
            ValueError: The batch size is not positive.
            IndexError: The selected channel index is out of range.
            utils.AudioLoadingError: An audio input is invalid.
            FileNotFoundError: The WAV file does not exist.
            EOFError: The WAV file ends before its header can be read.
            wave.Error: The WAV file cannot be decoded.
            OSError: Another I/O error occurs.

        """
        batches = read_wav_files(waveform, sample_rate, channel, batch_size=batch_size)

        def segment_batches() -> Iterator[tuple[int, tuple[float, float]]]:
            offset = 0
            for batch in batches:
                stream, rate, durations = self._prepare_batch(batch)
                for index, start, end in segment_chunks(
                    iter_vad_frames(self.vad, stream, rate), rate, batch_size=len(durations), **kwargs
                ):
                    yield offset + index, (start / rate, min(end / rate, durations[index]))
                offset += len(durations)

        intervals = segment_batches()
        return intervals if isinstance(waveform, list) else (interval for _, interval in intervals)


class VadRecognizeOptions(RecognizeOptions, SegmentationOptions):
    """ASR options and per-call overrides of the default VAD segmentation options."""


class _VadAsrAdapter(Generic[R, S]):
    _direct_type: type[AsrAdapter[R, S]]

    def __init__(
        self,
        asr: Asr,
        vad: Vad,
        resampler: Resampler,
        **kwargs: Unpack[SegmentationOptions],
    ):
        """Create a VAD-assisted ASR adapter.

        Args:
            asr: ASR backend.
            vad: VAD backend.
            resampler: Resampler that converts audio to the ASR sample rate.
            **kwargs: Default segmentation options. These can be overridden per recognition call.

        Raises:
            TypeError: A batch size was supplied. Set batch sizes in recognize instead.
            ValueError: VAD does not support the ASR sample rate.

        """
        if "batch_size" in kwargs or "vad_batch_size" in kwargs:
            msg = "Pass batch_size and vad_batch_size to recognize(), not with_vad()."
            raise TypeError(msg)

        self.asr = asr
        self.resampler = resampler
        rate = asr.model_info.sample_rate
        if rate not in vad.model_info.supported_sample_rates:
            msg = f"VAD does not support the ASR sample rate of {rate} Hz."
            raise ValueError(msg)
        self.vad = vad
        self._default_vad_options = kwargs

    @property
    def supported_languages(self) -> tuple[str, ...] | None:
        """Sorted input speech language codes, or None if unknown."""
        return self.asr.supported_languages

    @property
    def max_audio_duration_s(self) -> float | None:
        """Maximum audio duration per ASR segment in seconds, or None if unknown."""
        return self.asr.max_audio_duration_s

    @overload
    def recognize(
        self,
        waveform: str | Path | npt.NDArray[np.float32],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int = 4,
        vad_batch_size: int | None = 1,
        **kwargs: Unpack[VadRecognizeOptions],
    ) -> Iterator[S]: ...

    @overload
    def recognize(
        self,
        waveform: list[str | Path | npt.NDArray[np.float32]],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int = 4,
        vad_batch_size: int | None = 1,
        **kwargs: Unpack[VadRecognizeOptions],
    ) -> Iterator[tuple[int, S]]: ...

    def recognize(
        self,
        waveform: str | Path | npt.NDArray[np.float32] | list[str | Path | npt.NDArray[np.float32]],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
        batch_size: int = 4,
        vad_batch_size: int | None = 1,
        **kwargs: Unpack[VadRecognizeOptions],
    ) -> Iterator[S] | Iterator[tuple[int, S]]:
        """Recognize speech intervals detected by VAD.

        With the default vad_batch_size of 1, results follow the input recording order.
        Results can interleave when a VAD batch contains multiple recordings.
        Audio loading errors may be raised while consuming the iterator.

        Args:
            waveform: A WAV path, a float32 NumPy waveform, or a list of these.
            sample_rate: Input sample rate for all NumPy waveforms. WAV files use their own rates.
            channel: Channel index, "mean" to average channels, or None to require mono audio.
            batch_size: Maximum number of segments per ASR call, across recordings.
            vad_batch_size: Maximum number of recordings per VAD batch. None means no size limit.
            **kwargs: ASR options and per-call overrides of the default segmentation options.

        Returns:
            Iterator of segment results for one recording, or of (index, result) pairs for a batch.
                The index is the recording's zero-based position in the input list.
                Recordings without detected speech yield no results.

        Raises:
            ValueError: A batch size is not positive.
            IndexError: The selected channel index is out of range.
            utils.AudioLoadingError: An audio input is invalid.
            utils.AudioTooShortError: An audio segment is shorter than 100 ms.
            utils.AudioTooLongError: An audio segment exceeds the model limit.
            utils.LanguageNotSupportedError: A language code is not supported by the model.
            FileNotFoundError: The WAV file does not exist.
            EOFError: The WAV file ends before its header can be read.
            wave.Error: The WAV file cannot be decoded.
            OSError: Another I/O error occurs.

        """
        if batch_size <= 0:
            msg = "batch_size must be positive."
            raise ValueError(msg)

        batches = read_wav_files(waveform, sample_rate, channel, batch_size=vad_batch_size)

        batched = isinstance(waveform, list)
        if batched and not waveform:
            return iter(())

        results = self._recognize_batch(batches, batch_size=batch_size, **kwargs)
        return results if batched else (result for _, result in results)

    def _recognize_batch(
        self,
        batches: Iterator[_AudioBatch],
        /,
        *,
        batch_size: int,
        **kwargs: Unpack[VadRecognizeOptions],
    ) -> Iterator[tuple[int, S]]:
        overrides = cast(
            SegmentationOptions, {k: v for k, v in kwargs.items() if k in SegmentationOptions.__optional_keys__}
        )
        asr_options = cast(
            RecognizeOptions, {k: v for k, v in kwargs.items() if k not in SegmentationOptions.__optional_keys__}
        )
        vad_options: SegmentationOptions = {**self._default_vad_options, **overrides}
        rate = self.asr.model_info.sample_rate

        def segment_batches() -> Iterator[_Segment]:
            offset = 0
            for batch in batches:
                audio, lengths = self.resampler(*batch)
                stream = AudioStream((AudioChunk(audio, lengths),), batch_size=len(audio))
                for index, start, end in segment_chunks(
                    iter_vad_frames(self.vad, stream, rate), rate, batch_size=len(audio), **vad_options
                ):
                    yield DetectedSpan(offset + index, start, end), audio[index, start:end]
                offset += len(lengths)

        adapter = self._direct_type(self.asr, self.resampler)
        return adapter._recognize_segments(segment_batches(), rate=rate, batch_size=batch_size, **asr_options)


class SegmentResultsAsrAdapter(_VadAsrAdapter[str, SegmentResult]):
    """ASR with VAD adapter (text results)."""

    _direct_type = TextResultsAsrAdapter

    def with_timestamps(self) -> TimestampedSegmentResultsAsrAdapter:
        """Include token timestamps when available, keeping the current VAD settings.

        Returns:
            A VAD-assisted adapter that returns segments with token timestamps.

        """
        return TimestampedSegmentResultsAsrAdapter(
            self.asr,
            self.vad,
            self.resampler,
            **self._default_vad_options,
        )


class TimestampedSegmentResultsAsrAdapter(_VadAsrAdapter[TimestampedResult, TimestampedSegmentResult]):
    """ASR with VAD adapter (timestamped results)."""

    _direct_type = TimestampedResultsAsrAdapter


class SeAdapter:
    """Speaker Embedding adapter class."""

    se: SpeakerEmbedding
    resampler: Resampler

    def __init__(self, se: SpeakerEmbedding, resampler: Resampler):
        """Create a speaker embedding adapter.

        Args:
            se: Speaker embedding backend.
            resampler: Resampler that converts audio to the backend's sample rate.

        """
        self.se = se
        self.resampler = resampler

    def embedding(
        self,
        waveform: str | Path | npt.NDArray[np.float32] | list[str | Path | npt.NDArray[np.float32]],
        *,
        sample_rate: SampleRates = 16_000,
        channel: int | Literal["mean"] | None = None,
    ) -> npt.NDArray[np.float32]:
        """Compute a speaker embedding for each recording.

        Args:
            waveform: A WAV path, a float32 NumPy waveform, or a list of these.
            sample_rate: Input sample rate for all NumPy waveforms. WAV files use their own rates.
            channel: Channel index, "mean" to average channels, or None to require mono audio.

        Returns:
            A one-dimensional embedding for one recording, or a two-dimensional array with one row per
            recording in input order for a nonempty list. An empty list returns a zero-dimensional array containing NaN.

        Raises:
            utils.AudioLoadingError: An audio input is invalid.
            FileNotFoundError: The WAV file does not exist.
            wave.Error: The WAV file cannot be decoded.
            OSError: Another I/O error occurs.

        """
        if isinstance(waveform, list) and not waveform:
            return np.array(None, dtype=np.float32)

        results = (
            self.se.embedding(*self.resampler(*batch)) for batch in read_wav_files(waveform, sample_rate, channel)
        )
        if isinstance(waveform, list):
            return np.concatenate(list(results), axis=0)
        return next(results).squeeze(0)
