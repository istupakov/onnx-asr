"""Export a local Whisper checkpoint with ONNX Runtime's BeamSearch operator."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnxruntime.quantization import quantize_dynamic
from onnxruntime.transformers.models.whisper import convert_to_onnx as ort


def _default_masks(graph: onnx.GraphProto) -> None:
    """Let older clients omit both masks and broadcast the default prefix over the batch."""
    prefix = next(value for value in graph.input if value.name == "prefix_vocab_mask")
    rows, vocab = prefix.type.tensor_type.shape.dim
    rows.dim_param = "mask_rows"
    size = vocab.dim_value
    graph.input.remove(prefix)
    graph.input.append(prefix)
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.ones(size, dtype=np.int32), "vocab_mask"),
            numpy_helper.from_array(np.ones((1, size), dtype=np.int32), "prefix_vocab_mask"),
            numpy_helper.from_array(np.array([0], dtype=np.int64), "prefix_mask_batch_index"),
            numpy_helper.from_array(np.array([size], dtype=np.int64), "prefix_mask_vocab_size"),
        ]
    )
    beam = graph.node[0]
    beam.input[list(beam.input).index(prefix.name)] = "expanded_prefix_vocab_mask"
    nodes = [
        helper.make_node("Shape", ["input_features"], ["prefix_mask_feature_shape"]),
        helper.make_node(
            "Gather", ["prefix_mask_feature_shape", "prefix_mask_batch_index"], ["prefix_mask_batch"], axis=0
        ),
        helper.make_node("Concat", ["prefix_mask_batch", "prefix_mask_vocab_size"], ["prefix_mask_shape"], axis=0),
        helper.make_node("Expand", [prefix.name, "prefix_mask_shape"], ["expanded_prefix_vocab_mask"]),
    ]
    for index, node in enumerate(nodes):
        graph.node.insert(index, node)


def _quantize(source: Path) -> Path:
    target = source.with_suffix(".int8.onnx")
    # Keep positional embeddings in FP32 in both decoder passes.
    quantize_dynamic(
        source,
        target,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        nodes_to_exclude=["/decoder/embed_positions/Gather", "/decoder/decoder/embed_positions/Gather"],
    )
    return target


def export_whisper(checkpoint: Path, directory: Path, *, int8: bool = False) -> None:
    """Export Whisper and its tokenizer from a local Hugging Face checkpoint."""
    directory.mkdir(parents=True, exist_ok=True)
    args = ort.parse_arguments(
        [
            "-m",
            str(checkpoint.resolve()),
            "--use_forced_decoder_ids",
            "--use_vocab_mask",
            "--use_prefix_vocab_mask",
            "--precision",
            "int8" if int8 else "fp32",
        ]
    )
    with TemporaryDirectory() as tmp:
        paths = ort.export_onnx_models(
            args.model_name_or_path,
            "hf",
            args.cache_dir,
            tmp,
            use_gpu=False,
            use_external_data_format=False,
            optimize_onnx=not int8,
            precision=ort.Precision.FLOAT32,
            verbose=False,
            use_forced_decoder_ids=True,
        )
        # ORT exports the decoder first, then the encoder with the initial decoder pass.
        decoder, encoder = map(Path, paths)
        args.decoder_path = str(_quantize(decoder) if int8 else decoder)
        args.encoder_path = str(_quantize(encoder) if int8 else encoder)
        args.beam_model_output_dir = str(Path(tmp) / "beamsearch.onnx")
        ort.chain_model(args)
        model = onnx.load(args.beam_model_output_dir)
        _default_masks(model.graph)
        onnx.checker.check_model(model, full_check=True)
        suffix = ".int8" if int8 else ""
        onnx.save(model, directory / f"{checkpoint.name}_beamsearch{suffix}.onnx")

    for name in ("vocab.json", "added_tokens.json"):
        shutil.copyfile(checkpoint / name, directory / name)
    generation = json.loads((checkpoint / "generation_config.json").read_text(encoding="utf-8"))
    preprocessor = json.loads((checkpoint / "preprocessor_config.json").read_text(encoding="utf-8"))
    config = {
        "model_type": "whisper-ort",
        "features_size": json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["num_mel_bins"],
        "max_audio_samples": preprocessor["n_samples"],
        "suppress_tokens": generation["suppress_tokens"],
        "begin_suppress_tokens": generation["begin_suppress_tokens"],
    }
    (directory / "config.json").write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--int8", action="store_true")
    options = parser.parse_args()
    export_whisper(options.checkpoint, options.directory, int8=options.int8)
