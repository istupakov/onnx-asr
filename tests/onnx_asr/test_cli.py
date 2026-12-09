from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from onnx_asr.adapters import SegmentResult
from onnx_asr.cli import parse_args, run


@pytest.fixture(params=[True, False], ids=["with-vad", "without-vad"])
def args_list(tmp_path: Path, request: pytest.FixtureRequest) -> list[str]:
    vad = ["--vad", "silero"] if request.param else []
    return [
        "whisper-base",
        str(tmp_path.joinpath("test1.wav")),
        str(tmp_path.joinpath("test2.wav")),
        "-q",
        "int8",
        "--lang",
        "en",
        "-p",
        str(tmp_path.joinpath("model")),
        *vad,
    ]


def test_parse_args(args_list: list[str]) -> None:
    args = parse_args(args_list)
    assert args.model == "whisper-base"
    assert args.filename[0].name == "test1.wav"
    assert args.filename[1].name == "test2.wav"
    assert args.model_path.name == "model"
    assert args.quantization == "int8"
    assert args.lang == "en"
    assert args.vad == ("silero" if "silero" in args_list else None)


def test_file_not_found_error(args_list: list[str]) -> None:
    args = parse_args(args_list)
    args.model_path = None
    with pytest.raises(FileNotFoundError):
        run(args)


def test_cli_run(args_list: list[str]) -> None:
    args = parse_args(args_list)
    args.model_path = None

    rng = np.random.default_rng(0)
    for file in args.filename:
        sf.write(file, rng.random((16_000), dtype=np.float32), 16_000)

    run(args)


@pytest.mark.parametrize(
    ("segments", "expected"), [([(0, SegmentResult(0, 0.5, "first"))], "[  0.0,   0.5]: first\n"), ([], "")]
)
def test_cli_keeps_single_file_vad_output(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    segments: list[tuple[int, SegmentResult]],
    expected: str,
) -> None:
    model = Mock()
    model.with_vad.return_value.recognize.return_value = iter(segments)
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_model", Mock(return_value=model))
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_vad", Mock())

    run(parse_args(["whisper-base", "first.wav", "--vad", "silero"]))

    assert capsys.readouterr().out == expected


def test_cli_prints_vad_results_as_they_arrive(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def segments() -> Iterator[tuple[int, SegmentResult]]:
        yield 2, SegmentResult(0.5, 1, "third")
        assert capsys.readouterr().out == f"{Path('b/audio.wav')}: [  0.5,   1.0]: third\n"
        yield 0, SegmentResult(0, 0.5, "first")

    model = Mock()
    model.with_vad.return_value.recognize.return_value = segments()
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_model", Mock(return_value=model))
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_vad", Mock())

    run(parse_args(["whisper-base", "a/audio.wav", "silent.wav", "b/audio.wav", "--vad", "silero"]))

    assert capsys.readouterr().out == f"{Path('a/audio.wav')}: [  0.0,   0.5]: first\n"
