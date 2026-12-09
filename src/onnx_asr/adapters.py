"""ASR adapter classes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Generic, Literal, TypedDict, TypeVar, Unpack, overload

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import Asr, TimestampedResult
from onnx_asr.preprocessors.resampler import Resampler
from onnx_asr.se import SpeakerEmbedding
from onnx_asr.utils import SampleRates, read_wav_files
from onnx_asr.vad import SegmentResult, TimestampedSegmentResult, Vad

R = TypeVar("R")


class VadOptions(TypedDict, total=False):
    """Options for VAD."""

    batch_size: int
    """Number of parallel processed segments."""
    threshold: float
    """Speech detection threshold."""
    neg_threshold: float
    """Non-speech detection threshold."""
    min_speech_duration_ms: float
    """Minimum speech segment duration in milliseconds."""
    max_speech_duration_s: float
    """Maximum speech segment duration in seconds."""
    min_silence_duration_ms: float
    """Minimum silence duration in milliseconds to split speech segments."""
    speech_pad_ms: float
    """Padding for speech segments in milliseconds."""


class RecognizeOptions(TypedDict, total=False):
    """Options for ASR recognition."""

    language: str | None
    """Speech language (only for Whisper, Canary and GigaAM Multilingual v2 models)."""
    target_language: str | None
    """Output language (only for Canary models)."""
    pnc: Literal["pnc", "nopnc"] | bool
    """Output punctuation and capitalization (only for Canary models)."""


class AsrAdapter(ABC, Generic[R]):
    """Base ASR adapter class."""

    asr: Asr
    resampler: Resampler

    def __init__(self, asr: Asr, resampler: Resampler):
        """Create ASR adapter."""
        self.asr = asr
        self.resampler = resampler

    def with_vad(self, vad: Vad, **kwargs: Unpack[VadOptions]) -> SegmentResultsAsrAdapter:
        """Create ASR adapter with VAD.

        Args:
            vad: VAD model.
            **kwargs: VAD options.

        Returns:
            ASR with VAD adapter (text results).

        """
        return SegmentResultsAsrAdapter(self.asr, vad, self.resampler, **kwargs)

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
            waveform: A PCM WAV path, a float32 NumPy waveform, or a list of these.
            sample_rate: Input sample rate for all NumPy waveforms. WAV files use their own rates.
            channel: Channel index, "mean" to average channels, or None to require mono audio.
            batch_size: For list input, a positive limit on recordings per ASR batch.
            **kwargs: ASR options.

        Returns:
            A result for one recording, or results in input order for a list of recordings.
            For list input, returns a list if batch_size is None and an iterator otherwise.

        Raises:
            TypeError: A batch size was supplied for a single recording.
            ValueError: The batch size is not positive.
            utils.AudioLoadingError: An audio input is invalid.
            utils.LanguageNotSupportedError: A language code is not supported by the model.
            FileNotFoundError: A WAV file does not exist.
            wave.Error: A WAV file cannot be decoded by the WAV reader.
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


class TimestampedResultsAsrAdapter(AsrAdapter[TimestampedResult]):
    """ASR adapter (timestamped results)."""

    def _recognize_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        /,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[TimestampedResult]:
        return self.asr.recognize_batch(waveforms, waveforms_len, need_logprobs="yes", **kwargs)


class TextResultsAsrAdapter(AsrAdapter[str]):
    """ASR adapter (text results)."""

    def with_timestamps(self) -> TimestampedResultsAsrAdapter:
        """ASR adapter (timestamped results)."""
        return TimestampedResultsAsrAdapter(self.asr, self.resampler)

    def _recognize_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        /,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[str]:
        return (res.text for res in self.asr.recognize_batch(waveforms, waveforms_len, **kwargs))


class TimestampedSegmentResultsAsrAdapter(AsrAdapter[Iterator[TimestampedSegmentResult]]):
    """ASR with VAD adapter (timestamped results)."""

    vad: Vad

    def __init__(self, asr: Asr, vad: Vad, resampler: Resampler, **kwargs: Unpack[VadOptions]):
        """Create ASR adapter."""
        super().__init__(asr, resampler)
        self.vad = vad
        self._vadargs = kwargs

    def _recognize_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        /,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[Iterator[TimestampedSegmentResult]]:
        return self.vad.recognize_batch(
            self.asr,
            waveforms,
            waveforms_len,
            self.asr._get_sample_rate(),
            {**kwargs, "need_logprobs": True},
            **self._vadargs,
        )


class SegmentResultsAsrAdapter(AsrAdapter[Iterator[SegmentResult]]):
    """ASR with VAD adapter (text results)."""

    vad: Vad

    def __init__(self, asr: Asr, vad: Vad, resampler: Resampler, **kwargs: Unpack[VadOptions]):
        """Create ASR adapter."""
        super().__init__(asr, resampler)
        self.vad = vad
        self._vadargs = kwargs

    def with_timestamps(self) -> TimestampedSegmentResultsAsrAdapter:
        """ASR with VAD adapter (timestamped results)."""
        return TimestampedSegmentResultsAsrAdapter(self.asr, self.vad, self.resampler, **self._vadargs)

    def _recognize_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        /,
        **kwargs: Unpack[RecognizeOptions],
    ) -> Iterator[Iterator[SegmentResult]]:
        return (
            (SegmentResult(res.start, res.end, res.text) for res in results)
            for results in self.vad.recognize_batch(
                self.asr, waveforms, waveforms_len, self.asr._get_sample_rate(), {**kwargs}, **self._vadargs
            )
        )


class SeAdapter:
    """Speaker Embedding adapter class."""

    se: SpeakerEmbedding
    resampler: Resampler

    def __init__(self, se: SpeakerEmbedding, resampler: Resampler):
        """Create SE adapter."""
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
            waveform: A PCM WAV path, a float32 NumPy waveform, or a list of these.
            sample_rate: Input sample rate for all NumPy waveforms. WAV files use their own rates.
            channel: Channel index, "mean" to average channels, or None to require mono audio.

        Returns:
            A one-dimensional embedding for one recording, or a two-dimensional array with one row per
            recording in input order for a nonempty list. An empty list returns a zero-dimensional array containing NaN.

        Raises:
            utils.AudioLoadingError: An audio input is invalid.
            FileNotFoundError: A WAV file does not exist.
            wave.Error: A WAV file cannot be decoded by the WAV reader.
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
