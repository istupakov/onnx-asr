from collections.abc import Iterator
from itertools import pairwise
from typing import Literal, Unpack
from unittest.mock import Mock

import numpy as np
import pytest

from onnx_asr.models.pyannote import PyAnnoteVad
from onnx_asr.vad import (
    AudioChunk,
    AudioStream,
    DetectedSpan,
    ProbabilityChunk,
    SegmentationOptions,
    Vad,
    _Segmenter,
    iter_vad_frames,
    segment_chunks,
)


class _ProbabilityVad(Vad):
    """Use constant 10ms audio frames as probabilities, without external models."""

    model_info = Vad.default_model_info

    def iter_probabilities(
        self, stream: AudioStream, sample_rate: Literal[8_000, 16_000]
    ) -> Iterator[ProbabilityChunk]:
        step = sample_rate // 100
        for start, frame in stream.windows(step, step):
            yield ProbabilityChunk(start, step, frame.mean(axis=1, keepdims=True))


def _chunk(probabilities: list[float] | list[list[float]]) -> AudioChunk:
    audio = np.repeat(np.asarray(probabilities, dtype=np.float32), 160, axis=-1)
    if audio.ndim == 1:
        audio = audio[None]
    return AudioChunk(audio, np.full(len(audio), audio.shape[1], dtype=np.int64))


def _segment_stream(
    vad: Vad, stream: AudioStream, sample_rate: Literal[8_000, 16_000], **kwargs: Unpack[SegmentationOptions]
) -> Iterator[DetectedSpan]:
    return segment_chunks(
        iter_vad_frames(vad, stream, sample_rate), sample_rate, batch_size=len(stream.lengths), **kwargs
    )


def test_stream_yields_before_consuming_next_input_for_entire_batch() -> None:
    consumed = []

    def chunks() -> Iterator[AudioChunk]:
        consumed.append(0)
        yield _chunk([[0.9] * 40 + [0.0] * 20] * 2)
        consumed.append(1)
        yield _chunk([[0.0] * 60] * 2)

    results = _segment_stream(_ProbabilityVad(), AudioStream(chunks(), batch_size=2), 16_000)
    assert consumed == []
    assert next(results) == DetectedSpan(0, 0, 6880)
    assert consumed == [0]
    assert next(results) == DetectedSpan(1, 0, 6880)
    assert consumed == [0]
    assert list(results) == []
    assert consumed == [0, 1]


def test_maximum_duration_prefers_a_pause() -> None:
    chunk = _chunk([0.9] * 30 + [0.0] * 15 + [0.9] * 75)
    assert list(
        _segment_stream(
            _ProbabilityVad(),
            AudioStream([chunk], batch_size=len(chunk.waveforms)),
            16_000,
            min_speech_duration_ms=0,
            min_silence_duration_ms=500,
            max_speech_duration_s=1,
            speech_pad_ms=0,
        )
    ) == [DetectedSpan(0, 0, 4800), DetectedSpan(0, 7200, 19200)]


def test_continuous_speech_is_split_without_waiting_for_silence() -> None:
    chunk = _chunk([0.9] * 300)
    spans = list(
        _segment_stream(
            _ProbabilityVad(),
            AudioStream([chunk], batch_size=len(chunk.waveforms)),
            16_000,
            max_speech_duration_s=1,
            min_speech_duration_ms=0,
        )
    )
    assert len(spans) > 1
    assert spans[0].start_sample == 0
    assert spans[-1].end_sample == 48000
    assert all(0 < span.end_sample - span.start_sample <= 16000 for span in spans)
    assert all(left.end_sample == right.start_sample for left, right in pairwise(spans))


def test_padding_is_split_at_midpoint_of_short_gap() -> None:
    chunk = _chunk([0.9] * 10 + [0.0] * 2 + [0.9] * 10 + [0.0] * 10)
    assert list(
        _segment_stream(
            _ProbabilityVad(),
            AudioStream([chunk], batch_size=len(chunk.waveforms)),
            16_000,
            min_speech_duration_ms=0,
            min_silence_duration_ms=10,
        )
    ) == [DetectedSpan(0, 0, 1760), DetectedSpan(0, 1760, 4000)]


def test_padding_does_not_make_short_speech_pass_minimum_duration() -> None:
    chunk = _chunk([0.9] * 10 + [0.0] * 50)
    assert (
        list(
            _segment_stream(
                _ProbabilityVad(),
                AudioStream([chunk], batch_size=len(chunk.waveforms)),
                16_000,
                min_speech_duration_ms=150,
                speech_pad_ms=100,
            )
        )
        == []
    )


@pytest.mark.parametrize("sample_rate", [8000, 16000])
@pytest.mark.parametrize(
    ("probabilities", "options", "expected"),
    [
        ([], {}, {8000: [], 16000: []}),
        (
            [0.9] * 13 + [0.0] * 5 + [0.9] * 6 + [0.0] * 20,
            {"speech_pad_ms": 110},
            {8000: [(0, 4208)], 16000: [(0, 8416)]},
        ),
        (
            [0.9] * 100,
            {"max_speech_duration_s": 1},
            {
                8000: [(0, 7424), (7424, 14848), (14848, 22272), (22272, 25600)],
                16000: [(0, 14848), (14848, 29696), (29696, 44544), (44544, 51200)],
            },
        ),
        (
            [0.9] * 10 + [0.0] * 5 + [0.9] * 35,
            {"min_silence_duration_ms": 500, "max_speech_duration_s": 1},
            {8000: [(0, 2800), (3600, 11504)], 16000: [(0, 5600), (7200, 23008)]},
        ),
        (
            [0.0] * 10 + [0.9] * 10 + [0.2] * 2 + [0.4] * 5 + [0.9] * 10 + [0.0] * 10,
            {},
            {8000: [(2320, 9712)], 16000: [(4640, 19424)]},
        ),
        (
            [0.0] * 10 + [0.9] * 10 + [0.0] * 10,
            {"speech_pad_ms": 0.1},
            {8000: [(2559, 5120)], 16000: [(5118, 10241)]},
        ),
    ],
    ids=["empty", "discarded-speech-padding", "continuous-speech", "longest-pause", "hysteresis", "fractional-padding"],
)
def test_segmenter_matches_silero_63(
    sample_rate: int,
    probabilities: list[float],
    options: SegmentationOptions,
    expected: dict[int, list[tuple[int, int]]],
) -> None:
    # Expected sample boundaries from v6.3 get_speech_timestamps_from_probs,
    # with max_speech_duration_s=20 unless explicitly overridden.
    segmenter = _Segmenter(sample_rate, **options)
    step = sample_rate * 32 // 1000
    actual = []
    for i, probability in enumerate(probabilities):
        actual.extend(segmenter.process(probability, i * step, step))
    actual.extend(segmenter.finish(len(probabilities) * step))
    assert actual == expected[sample_rate]


def test_hysteresis_keeps_ambiguous_frames_inside_speech() -> None:
    chunk = _chunk([0.4] * 10 + [0.8] * 10 + [0.4] * 10 + [0.0] * 20)
    assert list(
        _segment_stream(
            _ProbabilityVad(),
            AudioStream([chunk], batch_size=len(chunk.waveforms)),
            16_000,
            min_speech_duration_ms=0,
            speech_pad_ms=0,
        )
    ) == [DetectedSpan(0, 1600, 4800)]


def test_finishing_a_row_ignores_padding() -> None:
    audio = np.full((2, 1600), 0.9, dtype=np.float32)
    audio[1, 320:] = 0
    first = AudioChunk(audio, np.array([1600, 320], dtype=np.int64))
    tail = np.zeros_like(audio)
    tail[0, :320] = 0.9
    last = AudioChunk(tail, np.array([320, 0], dtype=np.int64))
    spans = list(
        _segment_stream(
            _ProbabilityVad(),
            AudioStream([first, last], batch_size=2),
            16_000,
            min_speech_duration_ms=0,
            speech_pad_ms=0,
        )
    )
    assert sorted(spans) == [DetectedSpan(0, 0, 1920), DetectedSpan(1, 0, 320)]


def test_empty_stream() -> None:
    assert list(_segment_stream(_ProbabilityVad(), AudioStream([], batch_size=2), 16_000)) == []


def test_producer_can_reuse_its_audio_buffer() -> None:
    original = np.arange(1000, dtype=np.float32)[None]
    buffer = np.empty((1, 73), dtype=np.float32)

    def chunks() -> Iterator[AudioChunk]:
        for start in range(0, original.shape[1], buffer.shape[1]):
            width = min(buffer.shape[1], original.shape[1] - start)
            buffer.fill(0)
            buffer[:, :width] = original[:, start : start + width]
            yield AudioChunk(buffer, np.array([width], dtype=np.int64))

    windows = [(start, window.copy()) for start, window in AudioStream(chunks(), batch_size=1).windows(160, 160)]
    actual = np.concatenate([window for _, window in windows], axis=1)
    np.testing.assert_array_equal(actual[:, :1000], original)
    np.testing.assert_array_equal(actual[:, 1000:], 0)


def test_padding_does_not_wait_for_the_next_speech_to_end() -> None:
    consumed = []

    def chunks() -> Iterator[AudioChunk]:
        consumed.append(0)
        yield _chunk([0.9] * 10 + [0.0] * 2 + [0.9] * 8)
        consumed.append(1)
        yield _chunk([0.9] * 10)

    results = _segment_stream(
        _ProbabilityVad(),
        AudioStream(chunks(), batch_size=1),
        16_000,
        min_speech_duration_ms=50,
        min_silence_duration_ms=10,
        max_speech_duration_s=float("inf"),
    )
    assert next(results) == DetectedSpan(0, 0, 1760)
    assert consumed == [0]
    assert list(results) == [DetectedSpan(0, 1760, 4800)]


def test_audio_stream_is_one_shot_and_tracks_recording_ends() -> None:
    audio = np.zeros((2, 160), dtype=np.float32)
    first = AudioChunk(audio, np.array([160, 37], dtype=np.int64))
    empty = AudioChunk(audio[:, :0], np.zeros(2, dtype=np.int64))
    last = AudioChunk(audio, np.array([160, 0], dtype=np.int64))
    stream = AudioStream([first, empty, last], batch_size=2)
    np.testing.assert_array_equal(stream.lengths, [0, 0])
    np.testing.assert_array_equal(stream.ended, [False, False])
    assert iter(stream) is stream
    assert next(iter(stream)) is first
    np.testing.assert_array_equal(stream.lengths, [160, 37])
    np.testing.assert_array_equal(stream.ended, [False, True])
    assert next(stream) is empty
    np.testing.assert_array_equal(stream.lengths, [160, 37])
    np.testing.assert_array_equal(stream.ended, [False, True])
    assert next(iter(stream)) is last
    np.testing.assert_array_equal(stream.lengths, [320, 37])
    np.testing.assert_array_equal(stream.ended, [False, True])
    assert list(stream) == []
    np.testing.assert_array_equal(stream.ended, [True, True])
    assert list(stream) == []
    np.testing.assert_array_equal(stream.lengths, [320, 37])


def test_windows_ignore_input_padding_without_modifying_input() -> None:
    audio = np.array([[1, 2, 3, 4], [5, 6, 99, 99]], dtype=np.float32)
    audio.setflags(write=False)
    stream = AudioStream([AudioChunk(audio, np.array([4, 2], dtype=np.int64))], batch_size=2)
    windows = [(start, window.copy()) for start, window in stream.windows(3, 2)]
    assert [start for start, _ in windows] == [0, 2]
    np.testing.assert_array_equal(windows[0][1], [[1, 2, 3], [5, 6, 0]])
    np.testing.assert_array_equal(windows[1][1], [[3, 4, 0], [0, 0, 0]])
    np.testing.assert_array_equal(audio, [[1, 2, 3, 4], [5, 6, 99, 99]])


def test_pyannote_hamming_overlap_preserves_completed_rows_and_excludes_extended_tail() -> None:
    vad = PyAnnoteVad.__new__(PyAnnoteVad)
    vad._model = Mock()
    vad._model.run.side_effect = [
        [np.full((2, 589, 1), np.log(1 - probability), dtype=np.float32)] for probability in (0.2, 0.8)
    ]
    hop_frames = 296
    length = 160000 + hop_frames * 270
    stream = AudioStream(
        [AudioChunk(np.zeros((2, length), dtype=np.float32), np.array([length, 160000], dtype=np.int64))],
        batch_size=2,
    )
    blocks = list(vad.iter_probabilities(stream, 16000))
    actual = np.concatenate([block.probabilities for block in blocks], axis=1)
    weights = np.hamming(589)
    overlap = 589 - hop_frames
    # Original overlap-add: sum(probability * Hamming) / sum(Hamming).
    expected = (0.2 * weights[hop_frames:] + 0.8 * weights[:overlap]) / (weights[hop_frames:] + weights[:overlap])
    np.testing.assert_allclose(actual[0, hop_frames:589], expected, atol=1e-7)
    # Repeated tail values from the first window cannot dilute real predictions.
    np.testing.assert_allclose(actual[0, 589:591], 0.8, atol=1e-7)
    # The second row ends at the first window: future windows cannot change it.
    np.testing.assert_allclose(actual[1, :591], 0.2, atol=1e-7)


def test_pause_split_preserves_silence_already_in_progress() -> None:
    # The one-second limit is reached 150 ms into the final silence.
    chunk = _chunk([0.9] * 30 + [0.0] * 15 + [0.9] * 40 + [0.0] * 60)
    assert list(
        _segment_stream(
            _ProbabilityVad(),
            AudioStream([chunk], batch_size=1),
            16_000,
            min_speech_duration_ms=0,
            min_silence_duration_ms=500,
            max_speech_duration_s=1,
            speech_pad_ms=0,
        )
    ) == [DetectedSpan(0, 0, 4800), DetectedSpan(0, 7200, 13600)]
