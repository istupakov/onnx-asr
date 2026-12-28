"""Convert exported ASR graphs to mixed FP16, dynamic INT8 or TinyASR INT4."""

import argparse
import json
from pathlib import Path

import onnx

from wrappers.precision import convert_fp16, convert_int4, convert_int8


def _sources(directory: Path, kind: str) -> list[Path]:
    if kind == "tinyasr":
        return [directory / name for name in ("encoder.onnx", "decoder.onnx", "joiner.onnx")]
    if kind == "whisper-ort":
        return sorted(directory.glob("whisper-*_beamsearch.onnx"))
    if kind.startswith("gigaam"):
        return sorted(
            p for p in directory.glob("*.onnx") if p.stem.startswith(("v4_", "multilingual_v2_")) and "." not in p.stem
        )
    if kind == "cohere-transcribe-2":
        return [directory / "encoder-model.onnx", directory / "decoder-model.onnx"]
    if kind == "qwen3-forced-aligner":
        return [directory / "alignment-model.onnx"]
    if kind in ("nemo-conformer-aed", "qwen3-asr"):
        return [
            directory / "encoder-model.onnx",
            directory / "decoder-model.onnx",
            *directory.glob("alignment-model.onnx"),
        ]
    ctc = directory / "model.onnx"
    rnnt = [directory / "encoder-model.onnx", directory / "decoder_joint-model.onnx"]
    if kind in ("nemo-conformer-ctc", "sensevoice"):
        return [ctc]
    if kind in ("nemo-conformer-rnnt", "nemo-conformer-tdt"):
        return rnnt
    if kind == "nemo-conformer":
        return ([ctc] if ctc.is_file() else []) + (rnnt if rnnt[0].is_file() else [])
    return []


def main() -> None:
    """Convert all FP32 graphs in one ASR export directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("precision", choices=("int8", "fp16", "int4"))
    args = parser.parse_args()
    directory = args.directory
    configs = (directory / "config.json", directory / "alignment.json")
    config = next((path for path in configs if path.is_file()), None)
    if config is None:
        parser.error(f"Missing config.json or alignment.json in {directory}")
    kind = json.loads(config.read_text(encoding="utf-8")).get("model_type")
    if not kind or (config.name == "alignment.json" and kind != "qwen3-forced-aligner"):
        parser.error(f"Unsupported or missing model_type in {config}")
    if kind == "whisper-ort" and args.precision == "int8":
        parser.error(
            "Export Whisper INT8 from the checkpoint with python -m wrappers.whisper_onnx CHECKPOINT DIRECTORY --int8"
        )
    if args.precision == "int4" and kind != "tinyasr":
        parser.error("INT4 conversion is only supported for TinyASR")
    convert = {"fp16": convert_fp16, "int8": convert_int8, "int4": convert_int4}[args.precision]
    sources = _sources(directory, kind)
    if not sources:
        parser.error("No supported FP32 graphs found")
    for source in sources:
        if not source.is_file():
            parser.error(f"Missing FP32 graph {source}")
    for source in sources:
        target = source.with_suffix(f".{args.precision}.onnx")
        if target.exists() and source.samefile(target):
            parser.error("The converted graph must not overwrite the FP32 source")
        convert(source, target, kind=kind)
        onnx.checker.check_model(str(target), full_check=True)


if __name__ == "__main__":
    main()
