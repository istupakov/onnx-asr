from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest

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
    assert args.providers is None
    assert args.channel is None


def test_cli_forwards_providers_in_priority_order(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock()
    model.with_vad.return_value.recognize.return_value = iter(())
    load_model = Mock(return_value=model)
    load_vad = Mock()
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_model", load_model)
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_vad", load_vad)

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    args = ["whisper-base", "test.wav", "--vad", "silero", "--provider", providers[0], "--provider", providers[1]]
    run(parse_args(args))

    load_model.assert_called_once_with("whisper-base", None, quantization=None, providers=providers)
    load_vad.assert_called_once_with("silero", providers=providers)


def test_file_not_found_error(args_list: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_audio(filename: Path) -> str:
        raise FileNotFoundError(filename)

    args = parse_args(args_list)
    results = (missing_audio(filename) for filename in args.filename)
    model = Mock()
    model.recognize.return_value = results
    model.with_vad.return_value.recognize.return_value = results
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_model", Mock(return_value=model))
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_vad", Mock())

    with pytest.raises(FileNotFoundError, match=r"test1\.wav"):
        run(args)


@pytest.mark.parametrize(("channel_arg", "channel"), [("0", 0), ("mean", "mean")])
def test_cli_forwards_channel(
    args_list: list[str], channel_arg: str, channel: int | str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = Mock()
    model.recognize.return_value = iter(())
    model.with_vad.return_value.recognize.return_value = iter(())
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_model", Mock(return_value=model))
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_vad", Mock())

    args = parse_args([*args_list, "--channel", channel_arg])
    run(args)

    if args.vad:
        model.with_vad.return_value.recognize.assert_called_once_with(
            args.filename, batch_size=1, vad_batch_size=1, language="en", channel=channel
        )
    else:
        model.recognize.assert_called_once_with(args.filename, language="en", channel=channel)


def test_cli_run(args_list: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    args = parse_args(args_list)
    model = Mock()
    model.recognize.return_value = iter(("first", "second"))
    model.with_vad.return_value.recognize.return_value = iter(
        [(0, SegmentResult(0, 0.5, "first")), (1, SegmentResult(0.5, 1, "second"))]
    )
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_model", Mock(return_value=model))
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_vad", Mock())

    run(args)

    expected = "[  0.0,   0.5]: first\n\n[  0.5,   1.0]: second\n\n" if args.vad else "first\nsecond\n"
    assert capsys.readouterr().out == expected


@pytest.mark.parametrize(
    ("segments", "expected"), [([(0, SegmentResult(0, 0.5, "first"))], "[  0.0,   0.5]: first\n\n"), ([], "\n")]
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
        yield 1, SegmentResult(0, 0.5, "first")
        assert capsys.readouterr().out == "\n[  0.0,   0.5]: first\n"
        yield 1, SegmentResult(0.5, 1, "second")
        yield 3, SegmentResult(0, 0.5, "third")

    model = Mock()
    model.with_vad.return_value.recognize.return_value = segments()
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_model", Mock(return_value=model))
    monkeypatch.setattr("onnx_asr.cli.onnx_asr.load_vad", Mock())

    args = ["whisper-base", "silent.wav", "a/audio.wav", "silent.wav", "b/audio.wav", "silent.wav", "--vad", "silero"]
    run(parse_args(args))

    assert capsys.readouterr().out == "[  0.5,   1.0]: second\n\n\n[  0.0,   0.5]: third\n\n\n"
