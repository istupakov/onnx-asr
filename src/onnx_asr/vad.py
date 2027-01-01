"""Streaming, batched voice activity detection."""

from abc import abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import ClassVar, Literal, NamedTuple, Protocol, TypedDict, Unpack

import numpy as np
import numpy.typing as npt

from onnx_asr.resolver import ModelFiles


class SegmentationOptions(TypedDict, total=False):
    """Options for speech segmentation."""

    threshold: float
    """Speech detection threshold (default: 0.5)."""
    neg_threshold: float
    """Non-speech threshold (default: max(threshold - 0.15, 0.01))."""
    min_speech_duration_ms: float
    """Minimum unpadded speech duration in milliseconds (default: 250)."""
    max_speech_duration_s: float
    """Maximum padded speech duration in seconds (default: 20)."""
    min_silence_duration_ms: float
    """Silence required to end speech in milliseconds (default: 100)."""
    speech_pad_ms: float
    """Padding on each side in milliseconds (default: 30)."""


class AudioChunk(NamedTuple):
    """Audio chunk batch with valid sample counts.

    A length shorter than the chunk width ends that recording; subsequent
    lengths for that row must be zero. Samples after each valid length are
    ignored. Rows cannot be replaced or resumed.
    """

    waveforms: npt.NDArray[np.float32]
    """Audio samples with shape (batch, samples)."""
    lengths: npt.NDArray[np.int64]
    """Valid sample counts with shape (batch,)."""


class AudioStream(Iterator[AudioChunk]):
    """Batched audio stream.

    Iteration updates cumulative ``lengths`` and ``ended`` flags.
    Exhaustion ends all recordings. Use a separate stream for each VAD call.
    """

    def __init__(self, chunks: Iterable[AudioChunk], *, batch_size: int):
        """Create audio stream.

        Args:
            chunks: Successive audio chunk batches.
            batch_size: Number of recordings in each batch.

        """
        self._chunks = iter(chunks)
        self.lengths = np.zeros(batch_size, dtype=np.int64)
        self.ended = np.zeros(batch_size, dtype=np.bool_)

    def __next__(self) -> AudioChunk:
        """Read a chunk and update recording lengths and completion flags."""
        chunk = next(self._chunks, None)
        if chunk is None:
            self.ended[:] = True
            raise StopIteration
        self.lengths += chunk.lengths
        self.ended |= chunk.lengths < chunk.waveforms.shape[1]
        return chunk

    def windows(self, window_size: int, hop_size: int) -> Iterator[tuple[int, npt.NDArray[np.float32]]]:
        """Assemble model windows, padding incomplete tails with zeros.

        An overlap-only remainder does not create an extra window.
        Windows are views; consume them before advancing the iterator.
        """
        buffer = np.empty((len(self.lengths), window_size), dtype=np.float32)
        overlap = window_size - hop_size
        start = filled = last_end = 0
        for audio, lengths in self:
            width = int(lengths.max())
            position = 0
            while position < width:
                size = min(window_size - filled, width - position)
                for row, length in enumerate(np.clip(lengths - position, 0, size)):
                    buffer[row, filled : filled + length] = audio[row, position : position + length]
                    buffer[row, filled + length : filled + size] = 0
                filled += size
                position += size
                if filled == window_size:
                    yield start, buffer
                    last_end = start + window_size
                    start += hop_size
                    buffer[:, :overlap] = buffer[:, hop_size:]
                    filled = overlap
        if int(self.lengths.max()) > last_end:
            buffer[:, filled:] = 0
            yield start, buffer


class DetectedSpan(NamedTuple):
    """Final speech interval [start_sample, end_sample) from the start of one batch row."""

    batch_index: int
    start_sample: int
    end_sample: int


class VadFrameChunk(NamedTuple):
    """Speech probabilities and completed recording lengths for a batch."""

    start_sample: int
    step_samples: int | None
    probabilities: npt.NDArray[np.float32]
    valid_frames: npt.NDArray[np.int64]
    end_samples: npt.NDArray[np.int64]  # -1 for rows that do not end in this chunk.


class ProbabilityChunk(NamedTuple):
    """Speech probabilities [batch, frames] on an absolute sample grid."""

    start_sample: int
    step_samples: int
    probabilities: npt.NDArray[np.float32]
    valid_frames: npt.NDArray[np.int64] | None = None
    last_chunk: npt.NDArray[np.bool_] | None = None


@dataclass(frozen=True, kw_only=True)
class VadModelInfo:
    """Audio input requirements for voice activity detection."""

    supported_sample_rates: tuple[Literal[8_000, 16_000], ...] = (16_000,)
    """Accepted model rates, preferred rate first."""


class Vad(Protocol):
    """VAD consuming successive chunks of a fixed batch of recordings."""

    default_model_info: ClassVar[VadModelInfo] = VadModelInfo()

    @classmethod
    def get_model_info(cls, model_files: ModelFiles) -> VadModelInfo:  # noqa: ARG003
        """Return the input requirements of this model."""
        return cls.default_model_info

    model_info: VadModelInfo
    """Information about the loaded model."""

    @abstractmethod
    def iter_probabilities(
        self, stream: AudioStream, sample_rate: Literal[8_000, 16_000]
    ) -> Iterator[ProbabilityChunk]:
        """Yield model probabilities for successive chunks of the batch.

        For each recording, valid frames form one continuous grid with a fixed step.
        """
        ...


class BaseVad(Vad):
    """Common runtime settings for built-in voice activity detectors."""

    use_full_window: bool = False
    """Keep the padded width of partial windows while respecting valid lengths."""


class _Segmenter:
    """Incremental Silero-style hysteresis, pause-aware splitting and padding."""

    def __init__(
        self,
        sample_rate: int,
        *,
        threshold: float = 0.5,
        neg_threshold: float | None = None,
        min_speech_duration_ms: float = 250,
        max_speech_duration_s: float = 20,
        min_silence_duration_ms: float = 100,
        speech_pad_ms: float = 30,
    ):
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01) if neg_threshold is None else neg_threshold
        self.pad = speech_pad_ms * sample_rate / 1000
        self.min_speech = min_speech_duration_ms * sample_rate / 1000
        self.min_silence = min_silence_duration_ms * sample_rate / 1000
        self.max_speech = max_speech_duration_s * sample_rate - 2 * self.pad
        self.min_split_silence = 98 * sample_rate / 1000
        self.start: int | None = None
        self.silence_start: int | None = None
        self.best_pause: tuple[int, int] | None = None
        self.pending: tuple[int, int] | None = None
        self.last_end = 0

    def _accept(self, start: int, end: int) -> list[tuple[int, int]]:
        result = []
        padded_start = int(max(self.last_end, start - self.pad))
        if self.pending is not None:
            previous_start, previous_end = self.pending
            gap = start - previous_end
            end_pad = min(self.pad, gap // 2)
            self.last_end = int(previous_end + end_pad)
            result.append((previous_start, self.last_end))
            padded_start = int(start - end_pad)
        self.pending = padded_start, end
        return result

    def _drain(self, sample: int) -> list[tuple[int, int]]:
        if self.pending is None:
            return []
        start, end = self.pending
        padding = self.pad
        if self.start is not None and self.start < end + 2 * self.pad:
            # Once the next speech has passed the minimum duration, its
            # existence is certain; no need to wait for that speech to end.
            speech_end = self.silence_start if self.silence_start is not None else sample
            if speech_end - self.start <= self.min_speech:
                return []
            padding = min(padding, (self.start - end) // 2)
        elif sample < end + 2 * self.pad:
            return []
        self.pending = None
        self.last_end = int(end + padding)
        return [(start, self.last_end)]

    def _split(self, probability: float, sample: int, step: int) -> list[tuple[int, int]]:
        if self.start is None or sample - self.start <= self.max_speech - step:
            return []
        if self.best_pause is None:
            end = sample
            next_start = None if self.silence_start is not None or probability < self.neg_threshold else sample
            self.silence_start = None
        else:
            # An ongoing silence belongs to the segment after this earlier pause.
            end, next_start = self.best_pause
        result = self._accept(self.start, end)
        self.start = next_start
        self.best_pause = None
        return result

    def process(self, probability: float, sample: int, step: int) -> list[tuple[int, int]]:
        if probability >= self.threshold:
            if self.silence_start is not None:
                duration = sample - self.silence_start
                if duration > self.min_split_silence and (
                    self.best_pause is None or duration > self.best_pause[1] - self.best_pause[0]
                ):
                    self.best_pause = self.silence_start, sample
                self.silence_start = None
            if self.start is None:
                self.start = sample
        result = self._split(probability, sample, step)
        if self.start is not None and probability < self.neg_threshold:
            if self.silence_start is None:
                self.silence_start = sample
            if sample - self.silence_start >= self.min_silence:
                if self.silence_start - self.start > self.min_speech:
                    result.extend(self._accept(self.start, self.silence_start))
                self.start = self.silence_start = self.best_pause = None
        result.extend(self._drain(sample))
        return result

    def finish(self, length: int) -> list[tuple[int, int]]:
        """Close this row once, after its last probability has been processed."""
        result = []
        if self.start is not None and length - self.start > self.min_speech:
            result.extend(self._accept(self.start, length))
        if self.pending is not None:
            start, end = self.pending
            result.append((start, int(min(length, end + self.pad))))
        return result


def segment_chunks(
    chunks: Iterable[VadFrameChunk],
    sample_rate: Literal[8_000, 16_000],
    *,
    batch_size: int,
    **kwargs: Unpack[SegmentationOptions],
) -> Iterator[DetectedSpan]:
    """Yield speech spans from VAD probability chunks."""
    segmenters = [_Segmenter(sample_rate, **kwargs) for _ in range(batch_size)]
    for start, step, probabilities, valid_frames, end_samples in chunks:
        for index, (segmenter, count, end) in enumerate(zip(segmenters, valid_frames, end_samples, strict=True)):
            if step is not None:
                for frame, probability in enumerate(probabilities[index, :count]):
                    for begin, stop in segmenter.process(float(probability), start + frame * step, step):
                        yield DetectedSpan(index, begin, stop)
            if end >= 0:
                for begin, stop in segmenter.finish(int(end)):
                    yield DetectedSpan(index, begin, stop)


def iter_vad_frames(vad: Vad, stream: AudioStream, sample_rate: Literal[8_000, 16_000]) -> Iterator[VadFrameChunk]:
    """Yield model probabilities with valid frame counts and exact recording ends."""
    closed = np.zeros_like(stream.ended)
    for start, step, probabilities, model_valid_frames, last_chunk in vad.iter_probabilities(stream, sample_rate):
        frame_count = probabilities.shape[1]
        valid_frames = np.clip((stream.lengths - start + step - 1) // step, 0, frame_count)
        if model_valid_frames is not None:
            valid_frames = np.minimum(valid_frames, model_valid_frames)
        valid_frames[closed] = 0
        if last_chunk is None:
            last_chunk = stream.ended & (start + frame_count * step >= stream.lengths)
        done = last_chunk & ~closed
        closed |= done
        yield VadFrameChunk(start, step, probabilities, valid_frames, np.where(done, stream.lengths, -1))

    if not closed.all():
        yield VadFrameChunk(
            0,
            None,
            np.empty((len(closed), 0), dtype=np.float32),
            np.zeros_like(stream.lengths),
            np.where(closed, -1, stream.lengths),
        )


class WindowedVad(BaseVad):
    """Trim context from overlapping windows and retain incomplete tails."""

    _step_samples: ClassVar[int]
    _window_padding: ClassVar[int] = 0
    _context_frames: ClassVar[int]
    _minimum_samples: ClassVar[int]

    def __init__(self, model_files: ModelFiles):
        """Read the nominal window duration before creating inference sessions."""
        self.model_info = self.get_model_info(model_files)
        duration = model_files.config.get("window_duration_ms", 10_000)
        step_ms = self._step_samples // 16
        context_ms = 2 * self._context_frames * step_ms
        if type(duration) is not int or duration <= context_ms or duration % step_ms:
            msg = f"window_duration_ms must be an integer multiple of {step_ms} ms and must exceed {context_ms} ms."
            raise ValueError(msg)
        self._window_frames = duration // step_ms
        self._window_size = self._window_frames * self._step_samples + self._window_padding

    @staticmethod
    @abstractmethod
    def _frame_lengths(samples: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]: ...

    @abstractmethod
    def _predict(
        self, waveforms: npt.NDArray[np.float32], lengths: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.float32]: ...

    def iter_probabilities(
        self, stream: AudioStream, sample_rate: Literal[8_000, 16_000]
    ) -> Iterator[ProbabilityChunk]:
        """Predict probabilities and merge frames across overlapping windows."""
        step = self._step_samples
        window_size = self._window_size
        context = self._context_frames
        frames = self._window_frames
        hop = frames - 2 * context
        pending: npt.NDArray[np.float32] | None = None
        pending_start = previous_end = 0
        for start, window in stream.windows(window_size, hop * step):
            remaining = np.maximum(stream.lengths - start, 0)
            lengths = np.minimum(remaining, window_size)
            width = int(lengths.max())
            if width < self._minimum_samples:
                probabilities = np.empty((len(lengths), 0), dtype=np.float32)
            else:
                probabilities = self._predict(window if self.use_full_window else window[:, :width], lengths)
            left = 0 if pending is None else context
            right = min(frames - context, probabilities.shape[1])
            output = probabilities[:, left:right].copy()
            if pending is not None:
                count = min(pending.shape[1], output.shape[1])
                output[:, :count] = np.where(
                    (stream.lengths > previous_end)[:, None], output[:, :count], pending[:, :count]
                )
            remaining_frames = self._frame_lengths(remaining)
            valid_frames = np.clip(remaining_frames - left, 0, output.shape[1])
            last_chunk = stream.ended & (remaining_frames <= right)
            yield ProbabilityChunk(start + left * step, step, output, valid_frames, last_chunk)
            pending = probabilities[:, right:]
            pending_start = start + right * step
            previous_end = start + window_size
        if pending is not None:
            valid_frames = np.clip(self._frame_lengths(stream.lengths) - pending_start // step, 0, pending.shape[1])
            yield ProbabilityChunk(pending_start, step, pending, valid_frames)
