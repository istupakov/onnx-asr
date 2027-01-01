from collections.abc import Iterator
from pathlib import Path
from typing import TypeAlias
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest

from onnx_asr.models.firered import FireRedVad
from onnx_asr.models.gigaam_vad import GigaamVad
from onnx_asr.models.marblenet import MarbleNetVad
from onnx_asr.models.ten import TenVad
from onnx_asr.preprocessors.numpy_preprocessor import create_numpy_preprocessor
from onnx_asr.preprocessors.preprocessor import OnnxPreprocessor, Preprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.vad import AudioChunk, AudioStream, BaseVad, Vad, iter_vad_frames, segment_chunks

ModelCase: TypeAlias = tuple[type[GigaamVad | MarbleNetVad | FireRedVad], str, int, int, list[int]]


def create_preprocessor(name: str, implementation: str) -> Preprocessor:
    if implementation == "numpy":
        return create_numpy_preprocessor(name)
    return OnnxPreprocessor(
        f"{name}_conv" if implementation == "conv" else name, {"providers": ["CPUExecutionProvider"]}
    )


@pytest.fixture(
    params=[
        pytest.param(
            (
                GigaamVad,
                "gigaam_v4",
                640,
                320,
                [0, 0, 0, 0, 0, 1, 1, 1, 1, 210, 250, 250, 250, 250, 250, 251, 420, 501, 625],
            ),
            id="gigaam",
        ),
        pytest.param(
            (
                MarbleNetVad,
                "nemo80_vad",
                320,
                160,
                [0, 0, 0, 1, 1, 1, 1, 1, 2, 420, 500, 500, 500, 501, 501, 501, 840, 1001, 1250],
            ),
            id="marblenet",
        ),
        pytest.param(
            (
                FireRedVad,
                "kaldi_povey",
                160,
                400,
                [0, 0, 0, 0, 0, 0, 1, 1, 2, 838, 998, 998, 998, 999, 1000, 1000, 1678, 2000, 2498],
            ),
            id="firered",
        ),
    ],
)
def model_case(request: pytest.FixtureRequest) -> ModelCase:
    case: ModelCase = request.param
    return case


def create_model(model_case: ModelCase, implementation: str, monkeypatch: pytest.MonkeyPatch) -> tuple[BaseVad, Mock]:
    model_type, name, _, _, _ = model_case
    session = Mock()

    def run(_outputs: list[str], inputs: dict[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        features = inputs["features"]
        if model_type is GigaamVad:
            return [np.full((len(features), (features.shape[2] + 3) // 4), 9, dtype=np.float32)]
        if model_type is MarbleNetVad:
            logits = np.zeros((len(features), (features.shape[2] + 1) // 2, 2), dtype=np.float32)
            logits[:, :, 1] = 9
            return [logits]
        if model_type is FireRedVad:
            return [np.full(features.shape[:2], 0.999, dtype=np.float32)]
        raise ValueError(model_type)

    session.run.side_effect = run
    preprocessor = create_preprocessor(name, implementation)
    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *_args, **_kwargs: session)
    model = model_type(ModelFiles({"model": Path("unused.onnx")}), lambda _name, **_kwargs: preprocessor, {})
    return model, session


@pytest.fixture(params=["numpy", "onnx", "conv"])
def implementation(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def chunks(audio: npt.NDArray[np.float32], lengths: npt.NDArray[np.int64], width: int) -> Iterator[AudioChunk]:
    for start in range(0, audio.shape[1], width):
        chunk = audio[:, start : start + width]
        yield AudioChunk(chunk, np.clip(lengths - start, 0, chunk.shape[1]))


def vad_audio() -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    lengths = np.array(
        [
            0,
            1,
            159,
            160,
            319,
            320,
            400,
            401,
            640,
            134400,
            159999,
            160000,
            160001,
            160160,
            160319,
            160320,
            268800,
            320320,
            400000,
        ],
        dtype=np.int64,
    )
    # Nonzero padding must not create features or predictions for completed rows.
    audio = np.full((len(lengths), int(lengths.max())), 0.1, dtype=np.float32)
    return audio, lengths


def test_vad_preprocessor_valid_frames(
    model_case: ModelCase, implementation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, _ = create_model(model_case, implementation, monkeypatch)
    _, _, step, _, expected_counts = model_case
    audio, lengths = vad_audio()
    counts = np.zeros(len(lengths), dtype=np.int64)
    finished = np.zeros(len(lengths), dtype=np.bool_)
    stream = AudioStream([AudioChunk(audio, lengths)], batch_size=len(lengths))
    for block in model.iter_probabilities(stream, 16000):
        assert block.valid_frames is not None
        active = block.valid_frames > 0
        np.testing.assert_array_equal(counts[active], np.full(int(active.sum()), block.start_sample // step))
        counts += block.valid_frames
        if block.last_chunk is not None:
            finished |= block.last_chunk
    np.testing.assert_array_equal(counts, expected_counts)
    if isinstance(model, GigaamVad):
        assert finished.all()


def test_vad_full_window_preserves_lengths(model_case: ModelCase, monkeypatch: pytest.MonkeyPatch) -> None:
    model, session = create_model(model_case, "numpy", monkeypatch)
    audio = np.zeros((2, 192000), dtype=np.float32)
    lengths = np.array([192000, 16000], dtype=np.int64)

    def predict() -> list[tuple[int, int, int]]:
        stream = AudioStream([AudioChunk(audio, lengths)], batch_size=2)
        return list(segment_chunks(iter_vad_frames(model, stream, 16000), 16000, batch_size=2))

    expected = predict()
    first, tail = [call.args[1] for call in session.run.call_args_list]
    assert first["features"].shape != tail["features"].shape

    session.reset_mock()
    model.use_full_window = True
    assert predict() == expected
    full_first, full_tail = [call.args[1] for call in session.run.call_args_list]
    assert full_first["features"].shape == full_tail["features"].shape == first["features"].shape
    np.testing.assert_array_equal(full_tail["lengths"], tail["lengths"])


@pytest.mark.parametrize("width", [317, 16001, 400000])
def test_vad_streaming_recording_ends(model_case: ModelCase, width: int, monkeypatch: pytest.MonkeyPatch) -> None:
    model, _ = create_model(model_case, "numpy", monkeypatch)
    _, _, _, minimum, _ = model_case
    audio, lengths = vad_audio()

    def segment(rows: npt.NDArray[np.float32], lens: npt.NDArray[np.int64]) -> list[tuple[int, int, int]]:
        stream = AudioStream(chunks(rows, lens, width), batch_size=len(lens))
        return list(
            segment_chunks(
                iter_vad_frames(model, stream, 16000),
                16000,
                batch_size=len(lens),
                min_speech_duration_ms=0,
                speech_pad_ms=0,
                max_speech_duration_s=30,
            )
        )

    assert sorted(segment(audio, lengths)) == [
        (i, 0, int(length)) for i, length in enumerate(lengths) if length >= minimum
    ]
    for i, length in enumerate(lengths):
        assert segment(audio[i : i + 1, :length], np.array([length], dtype=np.int64)) == (
            [(0, 0, int(length))] if length >= minimum else []
        )


@pytest.mark.parametrize("model_type", [MarbleNetVad, FireRedVad])
@pytest.mark.parametrize("width", [317, 16001, 400000])
def test_windowed_vad_overlap_probabilities(
    monkeypatch: pytest.MonkeyPatch, width: int, model_type: type[MarbleNetVad | FireRedVad]
) -> None:
    # A finite-context classifier makes incorrect window joins visible.
    firered = model_type is FireRedVad
    step = 160 if firered else 320
    context = 170 if firered else 80
    kernel = np.full(2 * context + 1, 1 / (2 * context + 1), dtype=np.float32)

    def logits(features: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        scores = np.stack([np.convolve(np.pad(row, (context, context)), kernel, mode="valid") for row in features])
        return np.stack((np.zeros_like(scores), scores), axis=-1)

    def preprocessor(
        waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        lens = model_type._frame_lengths(waveforms_lens)
        features = waveforms[:, ::step][:, : int(lens.max())].copy()
        features[np.arange(features.shape[1]) >= lens[:, None]] = 0
        return (features[:, :, None] if firered else features[:, None, :]), lens * (1 if firered else 2)

    def run(_outputs: list[str], inputs: dict[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        features = inputs["features"][:, :, 0] if firered else inputs["features"][:, 0]
        scores = logits(features)
        return [(1 / (1 + np.exp(-scores[:, :, 1]))).astype(np.float32) if firered else scores]

    session = Mock()
    session.run.side_effect = run
    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *_args, **_kwargs: session)
    model = model_type(ModelFiles({"model": Path("unused.onnx")}), lambda _name, **_kwargs: preprocessor, {})
    lengths = np.array([160000, 200000, 400000], dtype=np.int64)
    signal = np.sin(np.arange(int(lengths.max()) // step, dtype=np.float32) * 0.07)
    audio = np.broadcast_to(np.repeat(signal, step), (len(lengths), int(lengths.max()))).copy()
    audio[np.arange(audio.shape[1]) >= lengths[:, None]] = 0
    features, _ = preprocessor(audio, lengths)
    if firered:
        # FireRed scales the input to PCM units before calling the mock preprocessor.
        audio /= 32768.0
    expected_logits = logits(features[:, :, 0] if firered else features[:, 0])[:, :, 1]
    expected = 1 / (1 + np.exp(-expected_logits))
    actual: list[list[float]] = [[] for _ in lengths]
    for block in model.iter_probabilities(AudioStream(chunks(audio, lengths, width), batch_size=len(lengths)), 16000):
        assert block.valid_frames is not None
        for i, count in enumerate(block.valid_frames):
            actual[i].extend(block.probabilities[i, :count])
    for i, count in enumerate(model_type._frame_lengths(lengths)):
        np.testing.assert_allclose(actual[i], expected[i, :count], atol=1e-7)


@pytest.fixture
def ten_model(implementation: str, monkeypatch: pytest.MonkeyPatch) -> tuple[TenVad, Preprocessor, Mock]:
    preprocessor = create_preprocessor("ten", implementation)
    session = Mock()

    def run(_outputs: list[str], inputs: dict[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        features = inputs["features"]
        output = (features.mean(axis=1) + inputs["context"][:, -1, 0] + inputs["h1"][:, 0])[:, None, None]
        frame = np.pad(features, ((0, 0), (0, 1)))[:, None, :]
        context = np.concatenate((inputs["context"][:, 1:], frame), axis=1)
        return [output, *(inputs[name] + 1 for name in ("h1", "c1", "h2", "c2")), context]

    session.run.side_effect = run
    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *_args, **_kwargs: session)
    model = TenVad(ModelFiles({"model": Path("unused.onnx")}), lambda _name, **_kwargs: preprocessor, {})
    return model, preprocessor, session


@pytest.fixture
def ten_audio() -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    rng = np.random.default_rng(42)
    audio = rng.normal(0, 0.1, (4, 4097)).astype(np.float32)
    return audio, np.array([4097, 1024, 17, 0], dtype=np.int64)


def ten_probabilities(
    model: Vad, audio: npt.NDArray[np.float32], lengths: npt.NDArray[np.int64], width: int
) -> npt.NDArray[np.float32]:
    stream = AudioStream(chunks(audio, lengths, width), batch_size=len(lengths))
    values = [block.probabilities for block in model.iter_probabilities(stream, 16000)]
    return np.concatenate(values, axis=1)


@pytest.mark.parametrize("width", [1, 256, 317, 4097])
def test_ten_streaming_features(
    ten_model: tuple[TenVad, Preprocessor, Mock],
    ten_audio: tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]],
    width: int,
) -> None:
    model, preprocessor, session = ten_model
    audio, lengths = ten_audio
    # Nonzero caller padding must not affect a completed recording.
    reference, _ = preprocessor(np.where(np.arange(audio.shape[1]) < lengths[:, None], audio, 0), lengths)
    ten_probabilities(model, audio, lengths, width)
    features = np.stack([call.args[1]["features"] for call in session.run.call_args_list], axis=-1)
    for row, length in enumerate(lengths):
        count = (int(length) + 255) // 256
        np.testing.assert_allclose(features[row, :, :count], reference[row, :, :count], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("width", [1, 256, 317, 4097])
def test_ten_batch_and_state(
    ten_model: tuple[TenVad, Preprocessor, Mock],
    ten_audio: tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]],
    width: int,
) -> None:
    model, _, _ = ten_model
    audio, lengths = ten_audio
    expected = ten_probabilities(model, audio, lengths, audio.shape[1])
    np.testing.assert_allclose(ten_probabilities(model, audio, lengths, width), expected, atol=1e-4, rtol=1e-4)
    for row, length in enumerate(lengths):
        if length == 0:
            stream = AudioStream([], batch_size=1)
            assert list(model.iter_probabilities(stream, 16000)) == []
            continue
        single = ten_probabilities(model, audio[row : row + 1, :length], np.array([length], dtype=np.int64), width)
        np.testing.assert_allclose(single[0], expected[row, : single.shape[1]], atol=1e-4, rtol=1e-4)
