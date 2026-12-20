from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf

import onnx_asr
from onnx_asr.adapters import SegmentResult, TextResultsAsrAdapter, TimestampedSegmentResult, VadAdapter
from onnx_asr.asr import TimestampedResult
from onnx_asr.vad import AudioChunk, AudioStream, DetectedSpan, ProbabilityChunk, Vad, iter_vad_frames, segment_chunks


@pytest.fixture
def segment_chunks_mock(monkeypatch: pytest.MonkeyPatch) -> Mock:
    mock = Mock()
    monkeypatch.setattr("onnx_asr.adapters.segment_chunks", mock)
    monkeypatch.setattr("onnx_asr.adapters.iter_vad_frames", lambda _vad, stream, _rate: stream)
    return mock


@pytest.mark.parametrize("end_timestamps", [[0.01], None])
def test_vad_preserves_token_end_timestamps(segment_chunks_mock: Mock, end_timestamps: list[float] | None) -> None:
    segments = [(160, 480), (640, 960)]
    segment_chunks_mock.side_effect = lambda *_args, **_kwargs: (DetectedSpan(0, *s) for s in segments)
    result = TimestampedResult("a", [0.005], ["a"], [-0.2], end_timestamps)
    asr = Mock()
    asr.recognize_batch.side_effect = lambda *_args, **_kwargs: iter([result, result])

    asr._get_sample_rate.return_value = 16_000
    resampler = Mock(side_effect=lambda audio, lengths, _rate: (audio, lengths))
    factory = Mock()
    vad = VadAdapter(Mock(supported_sample_rates=(16_000,)), factory)
    model = TextResultsAsrAdapter(asr, resampler)
    audio = np.zeros(1600, dtype=np.float32)
    actual = list(model.with_vad(vad).with_timestamps().recognize(audio))
    resampler.assert_called_once()
    assert actual == list(model.with_timestamps().with_vad(vad).recognize(audio))
    spans = vad.segment(audio)
    assert actual == list(model.with_timestamps().recognize_segments(audio, spans))
    factory.assert_not_called()
    assert actual == [
        TimestampedSegmentResult(start / 16_000, end / 16_000, "a", [0.005], ["a"], [-0.2], end_timestamps)
        for start, end in segments
    ]


def test_segment_metadata_and_itn(segment_chunks_mock: Mock) -> None:
    spans = [(160, 480), (640, 960)]
    segment_chunks_mock.side_effect = lambda *_args, **_kwargs: (DetectedSpan(0, *s) for s in spans)
    vad = VadAdapter(Mock(supported_sample_rates=(16_000,)), Mock())
    asr = Mock()
    asr._get_sample_rate.return_value = 16_000
    metadata = [{"language": "en", "event": "Speech"}, {"language": "de"}]
    asr.recognize_batch.side_effect = lambda *_args, **_kwargs: (TimestampedResult("a", metadata=m) for m in metadata)
    resampler = Mock(side_effect=lambda audio, lengths, _rate: (audio, lengths))
    model = TextResultsAsrAdapter(asr, resampler).with_timestamps()
    audio = np.zeros(1600, dtype=np.float32)
    actual = list(model.with_vad(vad).recognize(audio, batch_size=2, itn=False))
    assert [s.language for s in actual] == ["en", "de"]
    assert [s.metadata for s in actual] == metadata
    assert actual == list(model.recognize_segments(audio, vad.segment(audio), batch_size=2, itn=False))
    assert all(call.kwargs["itn"] is False for call in asr.recognize_batch.call_args_list)


def test_recognize_external_segments() -> None:
    asr = Mock()
    asr._get_sample_rate.return_value = 8000
    asr.recognize_batch.side_effect = lambda rows, _lengths, **_kwargs: (TimestampedResult("a") for _ in rows)
    resampler = Mock(side_effect=lambda audio, lengths, _rate: (audio[:, ::2], lengths // 2))
    adapter = TextResultsAsrAdapter(asr, resampler)
    audio = np.arange(160, dtype=np.float32)
    spans = [(0.004, 0.008), (0.002, 0.006)]
    results = adapter.recognize_segments([audio, audio[:16]], (iter(spans), []), batch_size=1, language="en")

    asr.recognize_batch.assert_not_called()
    assert next(results) == (0, SegmentResult(0.004, 0.008, "a"))
    assert [call.args[0].shape for call in resampler.call_args_list] == [(1, 160)]
    assert list(results) == [(0, SegmentResult(0.002, 0.006, "a"))]
    assert [call.args[0].shape for call in resampler.call_args_list] == [(1, 160), (1, 16)]
    assert asr.recognize_batch.call_count == 2
    for call, (start, end) in zip(asr.recognize_batch.call_args_list, spans, strict=True):
        np.testing.assert_array_equal(call.args[0][0], audio[round(start * 16000) : round(end * 16000) : 2])
        assert call.kwargs == {"language": "en"}


def test_recognize_segments_uses_original_duration(segment_chunks_mock: Mock) -> None:
    asr = Mock()
    asr._get_sample_rate.return_value = 16_000
    asr.recognize_batch.return_value = iter([TimestampedResult("a")])
    backend = Mock(supported_sample_rates=(16_000,))
    segment_chunks_mock.return_value = iter([DetectedSpan(0, 0, 16_001)])
    resampler = Mock(side_effect=lambda audio, lengths, _rate: (audio[:, ::3], (lengths + 2) // 3))
    vad = VadAdapter(backend, Mock(return_value=resampler))
    adapter = TextResultsAsrAdapter(asr, resampler)
    audio = np.zeros(48_001, dtype=np.float32)

    with pytest.raises(ValueError, match="Invalid segment"):
        list(adapter.recognize_segments([audio], [[(0, 16_001 / 16_000)]], sample_rate=48_000, read_batch_size=None))
    asr.recognize_batch.assert_not_called()

    spans = list(vad.segment(audio, sample_rate=48_000))
    assert spans == [(0, len(audio) / 48_000)]
    assert list(adapter.recognize_segments(audio, spans, sample_rate=48_000)) == [SegmentResult(0, 1, "a")]


@pytest.mark.parametrize("use_vad", [False, True])
def test_recognize_batches_segments_across_recordings(use_vad: bool, tmp_path: Path, segment_chunks_mock: Mock) -> None:
    rate = 16_000
    file = tmp_path / "8k.wav"
    sf.write(file, np.full(240, 0.5, dtype=np.float32), 8_000)
    waveforms: list[str | Path | npt.NDArray[np.float32]] = [
        np.zeros(480, dtype=np.float32),
        np.full(480, 0.25, dtype=np.float32),
        file,
        np.full(320, 0.75, dtype=np.float32),
    ]
    spans = [[(start, start + 160) for start in range(0, count * 160, 160)] for count in (3, 2, 1, 0)]
    asr = Mock()
    asr._get_sample_rate.return_value = rate
    asr.recognize_batch.side_effect = lambda rows, _lengths: (TimestampedResult(str(int(row[0] * 4))) for row in rows)
    resampler = Mock(
        side_effect=lambda audio, lengths, rate: (
            (audio.repeat(2, axis=1), lengths * 2) if rate == 8_000 else (audio, lengths)
        )
    )
    adapter = TextResultsAsrAdapter(asr, resampler)

    backend = Mock(supported_sample_rates=(rate,))
    if use_vad:
        segment_chunks_mock.side_effect = lambda chunks, _rate, **_kwargs: (
            DetectedSpan(index, start, end)
            for index, row in enumerate(next(chunks).waveforms)
            for start, end in spans[int(row[0] * 4)]
        )
        results = adapter.with_vad(VadAdapter(backend, Mock())).recognize(waveforms)
    else:
        intervals = [[(start / rate, end / rate) for start, end in group] for group in spans]
        results = adapter.recognize_segments(waveforms, intervals, read_batch_size=2)

    resampler.assert_not_called()
    asr.recognize_batch.assert_not_called()
    assert list(results) == [
        (index, SegmentResult(start / rate, end / rate, str(index)))
        for index, group in enumerate(spans)
        for start, end in group
    ]
    assert [len(call.args[0]) for call in asr.recognize_batch.call_args_list] == [4, 2]
    input_rates = [call.args[2] for call in resampler.call_args_list]
    if use_vad:
        assert input_rates == [16_000, 16_000, 8_000, 16_000]
        assert [
            (len(call.args[0].lengths), int(call.args[0].lengths.max())) for call in segment_chunks_mock.call_args_list
        ] == [
            (1, 480),
            (1, 480),
            (1, 480),
            (1, 320),
        ]
    else:
        assert input_rates == [16_000, 8_000, 16_000]


def test_external_segments_validate_batch() -> None:
    asr = Mock()
    asr._get_sample_rate.return_value = 16000
    resampler = Mock(side_effect=lambda audio, lengths, _rate: (audio, lengths))
    adapter = TextResultsAsrAdapter(asr, resampler)
    audio = np.zeros(1600, dtype=np.float32)
    assert next(adapter.recognize_segments([], []), None) is None
    with pytest.raises(ValueError, match="The number of recordings per batch must be positive"):
        adapter.recognize_segments([], [], read_batch_size=0)
    with pytest.raises(ValueError, match="The number of segments per batch must be positive"):
        adapter.recognize_segments([], [], batch_size=0)
    with pytest.raises(ValueError, match="Expected 1 segment groups, got 2"):
        adapter.recognize_segments(["missing.wav"], [[], []])
    resampler.assert_not_called()
    results = adapter.recognize_segments([audio, audio[:160]], [[], [(0.0, 0.1)]])
    with pytest.raises(ValueError, match="Invalid segment"):
        list(results)
    asr.recognize_batch.assert_not_called()


@pytest.fixture(scope="module")
def model() -> TextResultsAsrAdapter:
    return onnx_asr.load_model("whisper-base", quantization="int8")


@pytest.fixture(
    scope="module",
    params=[
        "silero-vad",
        "onnx-community/pyannote-segmentation-3.0",
        "gigaam-vad",
        "nemo-marblenet-vad",
        "firered-vad",
        "ten-vad",
    ],
)
def vad(request: pytest.FixtureRequest) -> VadAdapter:
    return onnx_asr.load_vad(request.param)


@pytest.mark.parametrize("batched", [False, True])
def test_recognize_with_vad(model: TextResultsAsrAdapter, vad: VadAdapter, batched: bool) -> None:
    rng = np.random.default_rng(0)
    waveform = rng.random((10 * 16_000), dtype=np.float32)

    adapter = model.with_vad(vad)
    if batched:
        results = list(adapter.recognize([waveform, waveform[:16_000]], vad_batch_size=2))
        assert all(index in (0, 1) and isinstance(segment, SegmentResult) for index, segment in results)
    else:
        assert all(isinstance(segment, SegmentResult) for segment in adapter.recognize(waveform))


def test_segment_silence_batch(vad: VadAdapter) -> None:
    silence = np.zeros(10 * 16_000, dtype=np.float32)
    assert next(vad.segment([]), None) is None
    assert list(vad.segment(silence)) == []
    assert list(vad.segment([silence, silence[:16_000]], batch_size=2)) == []


def test_segment_validates_batch_size_before_reading(tmp_path: Path) -> None:
    vad = VadAdapter(Mock(), Mock())
    with pytest.raises(ValueError, match="The number of recordings per batch must be positive"):
        vad.segment([], batch_size=0)

    intervals = vad.segment(tmp_path / "missing.wav")
    with pytest.raises(FileNotFoundError):
        next(intervals)


def test_process_reuses_batched_probabilities_for_segmentation() -> None:
    def predict(stream: AudioStream, sample_rate: int) -> Iterator[ProbabilityChunk]:
        step = sample_rate // 100
        for start, frame in stream.windows(step, step):
            yield ProbabilityChunk(start, step, frame[:, :1])

    backend = Mock(supported_sample_rates=(16_000,))
    backend.iter_probabilities.side_effect = predict
    vad = VadAdapter(backend, Mock())
    recordings: list[str | Path | npt.NDArray[np.float32]] = [
        np.full(320, 0.8, dtype=np.float32),
        np.full(80, 0.6, dtype=np.float32),
        np.empty(0, dtype=np.float32),
    ]

    pending = vad.process(recordings, batch_size=3)
    backend.iter_probabilities.assert_not_called()
    long, short, empty = (result for _, result in sorted(pending))
    np.testing.assert_allclose(long.probabilities, [0.8, 0.8])
    np.testing.assert_allclose(short.probabilities, [0.6])
    assert empty.probabilities.size == 0
    assert (short.first_frame_time, short.frame_step, short.duration) == (0, 0.01, 0.005)
    assert (empty.first_frame_time, empty.frame_step, empty.duration) == (None, None, 0)
    assert list(short.segment(threshold=0.5, min_speech_duration_ms=0, speech_pad_ms=0)) == [(0, 0.005)]
    assert list(short.segment(threshold=0.7, min_speech_duration_ms=0, speech_pad_ms=0)) == []
    assert list(empty.segment()) == []
    backend.iter_probabilities.assert_called_once()


def test_segment_resampling_and_channel(segment_chunks_mock: Mock) -> None:
    backend = Mock(supported_sample_rates=(16_000,))
    segment_chunks_mock.side_effect = lambda *_args, **_kwargs: iter([DetectedSpan(0, 0, 40)])
    resampler = Mock(side_effect=lambda audio, lengths, _rate: (audio[:, ::3], lengths // 3))
    factory = Mock(return_value=resampler)
    vad = VadAdapter(backend, factory)
    stereo = np.arange(240, dtype=np.float32).reshape(120, 2)
    for channel in (0, 1):
        assert list(vad.segment(stereo, sample_rate=48_000, channel=channel, threshold=0.7)) == [(0, 40 / 16_000)]
        stream, rate = segment_chunks_mock.call_args.args
        audio, lengths = next(stream)
        np.testing.assert_array_equal(audio[0], stereo[::3, channel])
        assert (lengths.tolist(), rate) == ([40], 16_000)
        assert segment_chunks_mock.call_args.kwargs == {"batch_size": 1, "threshold": 0.7}
    factory.assert_called_once_with(16_000)


def test_interleaved_vad_spans(segment_chunks_mock: Mock) -> None:
    backend = Mock(supported_sample_rates=(16_000,))
    events = [DetectedSpan(2, 0, 160), DetectedSpan(0, 160, 320), DetectedSpan(2, 320, 480)]
    segment_chunks_mock.side_effect = lambda *_args, **_kwargs: iter(events)
    vad = VadAdapter(backend, Mock())
    audio: list[str | Path | npt.NDArray[np.float32]] = [np.full(480, i, dtype=np.float32) for i in range(3)]
    assert list(vad.segment(audio, batch_size=None)) == [(2, (0, 0.01)), (0, (0.01, 0.02)), (2, (0.02, 0.03))]

    asr = Mock()
    asr._get_sample_rate.return_value = 16_000
    asr.recognize_batch.side_effect = lambda rows, _lengths: (TimestampedResult(str(int(row[0]))) for row in rows)
    adapter = TextResultsAsrAdapter(asr, Mock(side_effect=lambda rows, lengths, _rate: (rows, lengths)))
    pipeline = adapter.with_vad(vad)
    assert next(pipeline.recognize([]), None) is None
    asr.recognize_batch.assert_not_called()
    results = pipeline.recognize(audio, batch_size=1, vad_batch_size=None)
    assert list(results) == [
        (2, SegmentResult(0, 0.01, "2")),
        (0, SegmentResult(0.01, 0.02, "0")),
        (2, SegmentResult(0.02, 0.03, "2")),
    ]


def test_segment_mixed_rates_and_batch_size(tmp_path: Path, segment_chunks_mock: Mock) -> None:
    file = tmp_path / "8k.wav"
    sf.write(file, np.ones(80, dtype=np.float32) / 2, 8_000)
    backend = Mock(supported_sample_rates=(16_000, 8_000))
    segment_chunks_mock.side_effect = lambda chunks, _rate, **_kwargs: (
        DetectedSpan(index, 0, length) for index, (row, length) in enumerate(zip(*next(chunks), strict=True)) if row[0]
    )
    factory = Mock()
    vad = VadAdapter(backend, factory)
    silence = np.zeros(160, dtype=np.float32)
    speech = np.ones(160, dtype=np.float32)

    assert list(vad.segment([silence, speech, file, speech])) == [
        (1, (0, 0.01)),
        (2, (0, 0.01)),
        (3, (0, 0.01)),
    ]
    assert [(len(call.args[0].lengths), call.args[1]) for call in segment_chunks_mock.call_args_list] == [
        (1, 16_000),
        (1, 16_000),
        (1, 8_000),
        (1, 16_000),
    ]
    factory.assert_not_called()


def test_per_call_vad_options(segment_chunks_mock: Mock) -> None:
    backend = Mock(supported_sample_rates=(16_000,))
    segment_chunks_mock.side_effect = lambda *_args, **kw: iter([DetectedSpan(0, 0, round(kw["threshold"] * 100))])
    asr = Mock()
    asr._get_sample_rate.return_value = 16_000
    asr.recognize_batch.side_effect = lambda *_args, **_kw: iter([TimestampedResult("a")])
    model = TextResultsAsrAdapter(asr, Mock(side_effect=lambda audio, lengths, _rate: (audio, lengths)))
    pipeline = model.with_vad(VadAdapter(backend, Mock()), threshold=0.5, min_silence_duration_ms=200)
    audio = np.zeros(100, dtype=np.float32)
    override = pipeline.recognize(audio, threshold=0.7, language="en")
    default = pipeline.recognize(audio, language="ru")
    segment_chunks_mock.assert_not_called()
    assert list(default) == [SegmentResult(0, 50 / 16_000, "a")]
    assert list(override) == [SegmentResult(0, 70 / 16_000, "a")]
    assert [call.kwargs for call in segment_chunks_mock.call_args_list] == [
        {"batch_size": 1, "threshold": 0.5, "min_silence_duration_ms": 200},
        {"batch_size": 1, "threshold": 0.7, "min_silence_duration_ms": 200},
    ]
    assert [call.kwargs for call in asr.recognize_batch.call_args_list] == [{"language": "ru"}, {"language": "en"}]


def test_per_call_batch_sizes(segment_chunks_mock: Mock) -> None:
    backend = Mock(supported_sample_rates=(16_000,))
    segment_chunks_mock.side_effect = lambda chunks, _rate, **_kwargs: (
        DetectedSpan(index, 0, 160) for index in range(len(next(chunks).waveforms))
    )
    asr = Mock()
    asr._get_sample_rate.return_value = 16_000
    asr.recognize_batch.side_effect = lambda rows, _lengths: (TimestampedResult("a") for _ in rows)
    model = TextResultsAsrAdapter(asr, Mock(side_effect=lambda audio, lengths, _rate: (audio, lengths)))
    pipeline = model.with_vad(VadAdapter(backend, Mock()))
    audio = np.zeros(160, dtype=np.float32)
    recordings: list[str | Path | npt.NDArray[np.float32]] = [audio, audio, audio]
    expected = [(index, SegmentResult(0, 0.01, "a")) for index in range(3)]

    default = pipeline.recognize(recordings)
    assert list(pipeline.recognize(recordings, batch_size=1, vad_batch_size=None)) == expected
    assert list(default) == expected
    assert [len(call.args[0].lengths) for call in segment_chunks_mock.call_args_list] == [3, 1, 1, 1]
    assert [len(call.args[0]) for call in asr.recognize_batch.call_args_list] == [1, 1, 1, 3]

    with pytest.raises(ValueError, match="batch_size must be positive"):
        pipeline.recognize([], batch_size=0)
    with pytest.raises(ValueError, match="The number of recordings per batch must be positive"):
        pipeline.recognize([], vad_batch_size=0)


def _audio_chunks(audio: npt.NDArray[np.float32], lengths: npt.NDArray[np.int64], width: int) -> Iterator[AudioChunk]:
    for start in range(0, audio.shape[1], width):
        chunk = audio[:, start : start + width]
        yield AudioChunk(chunk, np.clip(lengths - start, 0, chunk.shape[1]))


def _probabilities(
    vad: Vad, chunks: Iterable[AudioChunk], rate: Literal[8000, 16000] = 16_000, *, batch_size: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    blocks = list(vad.iter_probabilities(AudioStream(chunks, batch_size=batch_size), rate))
    if not blocks:
        return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int64)
    return (
        np.concatenate([block.probabilities for block in blocks], axis=1),
        np.concatenate(
            [block.start_sample + np.arange(block.probabilities.shape[1]) * block.step_samples for block in blocks]
        ),
    )


# These models expose dense probability grids without per-block valid lengths.
@pytest.mark.parametrize("vad", ["silero-vad", "onnx-community/pyannote-segmentation-3.0"], indirect=True)
def test_model_probabilities_ignore_chunk_boundaries_and_batch_padding(vad: VadAdapter) -> None:
    rng = np.random.default_rng(42)
    audio = rng.uniform(-0.2, 0.2, (5, 320173)).astype(np.float32)
    lengths = np.array([320173, 160000, 79921, 513, 0], dtype=np.int64)
    padded_audio = audio.copy()
    padded_audio.setflags(write=False)
    for row, length in zip(audio, lengths, strict=True):
        row[length:] = 0
    backend = vad.vad
    expected, grid = _probabilities(backend, _audio_chunks(audio, lengths, audio.shape[1]), batch_size=len(audio))
    for width in (317, 16001, audio.shape[1]):
        actual, actual_grid = _probabilities(
            backend, _audio_chunks(padded_audio, lengths, width), batch_size=len(audio)
        )
        np.testing.assert_array_equal(actual_grid, grid)
        np.testing.assert_allclose(actual, expected, atol=1e-6)
    for index, length in enumerate(lengths):
        if not length:
            stream = AudioStream(
                [AudioChunk(audio[index : index + 1, :1], np.array([0], dtype=np.int64))], batch_size=1
            )
            assert list(segment_chunks(iter_vad_frames(backend, stream, 16_000), 16_000, batch_size=1)) == []
            continue
        single, single_grid = _probabilities(
            backend,
            _audio_chunks(audio[index : index + 1, :length], np.array([length], dtype=np.int64), 10001),
            batch_size=1,
        )
        valid = grid < length
        np.testing.assert_array_equal(single_grid[single_grid < length], grid[valid])
        np.testing.assert_allclose(single[0, single_grid < length], expected[index, valid], atol=2e-6)


@pytest.mark.parametrize("vad", ["silero-vad", "onnx-community/pyannote-segmentation-3.0"], indirect=True)
def test_model_iterators_have_independent_state(vad: VadAdapter) -> None:
    backend = vad.vad
    rng = np.random.default_rng(43)
    audio = rng.uniform(-0.2, 0.2, (2, 240513)).astype(np.float32)
    lengths = np.array([240513, 170013], dtype=np.int64)
    for row, length in zip(audio, lengths, strict=True):
        row[length:] = 0
    expected, grid = _probabilities(backend, _audio_chunks(audio, lengths, 797), batch_size=len(audio))
    first = backend.iter_probabilities(AudioStream(_audio_chunks(audio, lengths, 317), batch_size=len(audio)), 16000)
    second = backend.iter_probabilities(
        AudioStream(_audio_chunks(-audio, lengths, 16000), batch_size=len(audio)), 16000
    )
    blocks = []
    for block in first:
        blocks.append(block.probabilities)
        next(second, None)
    np.testing.assert_allclose(np.concatenate(blocks, axis=1), expected, atol=1e-6)
    assert np.all(np.diff(grid) > 0)


@pytest.mark.parametrize("length", [1, 31, 255, 256, 511, 512, 513, 160000])
def test_model_short_and_exact_window_inputs(vad: VadAdapter, length: int) -> None:
    audio = np.zeros((2, length), dtype=np.float32)
    lengths = np.array([length, length // 2], dtype=np.int64)
    stream = AudioStream(_audio_chunks(audio, lengths, 127), batch_size=len(audio))
    assert list(segment_chunks(iter_vad_frames(vad.vad, stream, 16_000), 16_000, batch_size=len(audio))) == []


def test_silero_8k_streaming() -> None:
    backend = onnx_asr.load_vad("silero-vad").vad
    rng = np.random.default_rng(44)
    audio = rng.uniform(-0.2, 0.2, (2, 8257)).astype(np.float32)
    lengths = np.array([8257, 2173], dtype=np.int64)
    for row, length in zip(audio, lengths, strict=True):
        row[length:] = 0
    expected, grid = _probabilities(backend, _audio_chunks(audio, lengths, 8257), 8000, batch_size=len(audio))
    actual, actual_grid = _probabilities(backend, _audio_chunks(audio, lengths, 53), 8000, batch_size=len(audio))
    np.testing.assert_array_equal(actual_grid, grid)
    np.testing.assert_allclose(actual, expected, atol=1e-6)

    # Full model windows can be views into a producer's reused buffer.
    def reused_chunks() -> Iterator[AudioChunk]:
        buffer = np.empty((2, 256), dtype=np.float32)
        for start in range(0, audio.shape[1], buffer.shape[1]):
            width = min(buffer.shape[1], audio.shape[1] - start)
            buffer.fill(0)
            buffer[:, :width] = audio[:, start : start + width]
            yield AudioChunk(buffer, np.clip(lengths - start, 0, buffer.shape[1]))

    actual, actual_grid = _probabilities(backend, reused_chunks(), 8000, batch_size=len(audio))
    np.testing.assert_array_equal(actual_grid, grid)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
