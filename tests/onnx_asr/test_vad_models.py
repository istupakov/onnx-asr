from collections.abc import Iterator
from pathlib import Path
from typing import TypeAlias
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest

from onnx_asr.asr import Preprocessor
from onnx_asr.models.gigaam_vad import GigaamVad
from onnx_asr.preprocessors.numpy_preprocessor import create_numpy_preprocessor
from onnx_asr.preprocessors.preprocessor import OnnxPreprocessor
from onnx_asr.vad import AudioChunk, AudioStream, BaseVad

ModelCase: TypeAlias = tuple[type[GigaamVad], str, int, int, list[int]]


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
    ],
)
def model_case(request: pytest.FixtureRequest) -> ModelCase:
    case: ModelCase = request.param
    return case


@pytest.fixture
def model(model_case: ModelCase, implementation: str, monkeypatch: pytest.MonkeyPatch) -> BaseVad:
    model_type, name, _, _, _ = model_case
    session = Mock()

    def run(_outputs: list[str], inputs: dict[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        features = inputs["features"]
        if model_type is GigaamVad:
            return [np.full((len(features), (features.shape[2] + 3) // 4), 9, dtype=np.float32)]
        raise ValueError(model_type)

    session.run.side_effect = run
    preprocessor = create_preprocessor(name, implementation)
    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *_args, **_kwargs: session)
    return model_type({"model": Path("unused.onnx")}, lambda _name: preprocessor, {})


@pytest.fixture(params=["numpy", "onnx", "conv"])
def implementation(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def chunks(audio: npt.NDArray[np.float32], lengths: npt.NDArray[np.int64], width: int) -> Iterator[AudioChunk]:
    for start in range(0, audio.shape[1], width):
        chunk = audio[:, start : start + width]
        yield AudioChunk(chunk, np.clip(lengths - start, 0, chunk.shape[1]))


@pytest.mark.parametrize("width", [317, 16001, 400000])
def test_vad_valid_frames_and_recording_ends(model: BaseVad, model_case: ModelCase, width: int) -> None:
    _, _, step, minimum, expected_counts = model_case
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
    counts = np.zeros(len(lengths), dtype=np.int64)
    finished = np.zeros(len(lengths), dtype=np.bool_)
    for block in model._iter_probabilities(AudioStream(chunks(audio, lengths, width), batch_size=len(lengths)), 16000):
        assert block.lengths is not None
        active = block.lengths > 0
        np.testing.assert_array_equal(counts[active], np.full(int(active.sum()), block.start_sample // step))
        counts += block.lengths
        if block.finished is not None:
            finished |= block.finished
    np.testing.assert_array_equal(counts, expected_counts)
    if isinstance(model, GigaamVad):
        assert finished.all()

    def segment(rows: npt.NDArray[np.float32], lens: npt.NDArray[np.int64]) -> list[tuple[int, int, int]]:
        return list(
            model.segment(
                AudioStream(chunks(rows, lens, width), batch_size=len(lens)),
                16000,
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
