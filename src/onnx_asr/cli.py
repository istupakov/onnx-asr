"""CLI for speech recognition from WAV files."""

import argparse
import pathlib
from collections.abc import Sequence
from typing import Literal, get_args

import onnx_asr
from onnx_asr.model_specs import VadNames


def _parse_channel(value: str) -> int | Literal["mean"]:
    if value == "mean":
        return "mean"
    if value.isdecimal():
        return int(value)
    msg = "Expected a zero-based channel index or 'mean'."
    raise argparse.ArgumentTypeError(msg)


def parse_args(args: Sequence[str] | None) -> argparse.Namespace:
    """Parse CLI args."""
    parser = argparse.ArgumentParser(prog="onnx_asr", description=onnx_asr.__doc__)
    parser.add_argument(
        "model",
        help="ASR model name, model type, Hugging Face repository ID, or local directory starting with './'.",
    )
    parser.add_argument(
        "filename",
        help="Path to a WAV file (mono by default).",
        type=pathlib.Path,
        nargs="+",
    )
    parser.add_argument(
        "-p",
        "--model_path",
        type=pathlib.Path,
        help="Local model directory or download destination if the directory does not exist.",
    )
    parser.add_argument("-q", "--quantization", help="Model quantization ('int8' for example)")
    parser.add_argument(
        "--provider",
        dest="providers",
        action="append",
        metavar="NAME",
        help="ONNX Runtime execution provider for ASR and VAD. Repeat in priority order.",
    )
    parser.add_argument("--lang", help="Input speech language for models that support language selection.")
    parser.add_argument(
        "--channel",
        type=_parse_channel,
        metavar="INDEX|mean",
        help="Select a zero-based channel or use 'mean' to average channels. Applies to all files.",
    )
    parser.add_argument("--vad", help="Use VAD model", choices=get_args(VadNames))
    parser.add_argument("--version", action="version", version=f"%(prog)s {onnx_asr.__version__}")
    return parser.parse_args(args)


def run(args: argparse.Namespace) -> None:
    """Run CLI with args."""
    model = onnx_asr.load_model(args.model, args.model_path, quantization=args.quantization, providers=args.providers)
    if args.vad:
        vad = onnx_asr.load_vad(args.vad, providers=args.providers)
        file_index = 0
        for index, res in model.with_vad(vad).recognize(
            args.filename, batch_size=1, vad_batch_size=1, language=args.lang, channel=args.channel
        ):
            for _ in range(file_index, index):
                print(flush=True)  # noqa: T201
            file_index = index
            print(f"[{res.start:5.1f}, {res.end:5.1f}]: {res.text}", flush=True)  # noqa: T201
        for _ in range(file_index, len(args.filename)):
            print(flush=True)  # noqa: T201
    else:
        for text in model.recognize(args.filename, language=args.lang, channel=args.channel):
            print(text)  # noqa: T201


def main() -> None:
    """CLI scripts entrypoint."""
    run(parse_args(None))
