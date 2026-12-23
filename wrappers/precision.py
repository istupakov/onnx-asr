"""Mixed FP16 and dynamic INT8 conversion for exported ASR graphs."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel

# AED models share FP16 embeddings and KV cache on device. Keep host inputs and scores in FP32.
_FP32_IO = {
    "nemo-conformer-aed": ["audio_signal", "logits", "logprobs"],
    "cohere-transcribe-2": ["audio_signal", "logits", "alignment_logits", "word_boundary_logits"],
}


def _fp32_nodes(model: onnx.ModelProto, source: Path, kind: str) -> list[str]:
    """Keep numerically sensitive parts of the graph in FP32."""
    blocked = []
    if kind == "nemo-conformer-ctc" or (
        kind == "nemo-conformer"
        and source.name == "model.onnx"
        and not source.with_name("encoder-model.onnx").is_file()
    ):
        # Parakeet CTC overflows when the scaled projection enters the first residual path.
        for node in model.graph.node:
            blocked.append(node.name)
            if "encoder.layers.0.norm_out.weight" in node.input:
                break
        else:
            msg = "Could not identify the first Conformer layer"
            raise ValueError(msg)
    elif kind == "cohere-transcribe-2":
        # FP16 squares and sums overflow in RMSNorm and the word boundary head.
        protected = {"Pow", "ReduceMean", "ReduceSum", "Div", "Sqrt", "Reciprocal"}
        squares = set()
        for node in model.graph.node:
            # Keep x * x and its mask in FP32 until ReduceSum computes the variance.
            square = node.op_type == "Mul" and node.input[0] == node.input[1]
            if square:
                squares.add(node.output[0])
            if node.op_type in protected or square or (node.op_type == "Where" and squares.intersection(node.input)):
                blocked.append(node.name)
    return blocked


def convert_fp16(source: Path, target: Path, *, kind: str) -> None:
    """Convert to mixed FP16 while preserving the runtime interface."""
    if source.stem.endswith(("_decoder", "_joint", "decoder_joint-model")):
        shutil.copyfile(source, target)
        return
    if source.name == "alignment-model.onnx":
        # Infer shapes before loading the external weights (>2 GB).
        model = onnx.shape_inference.infer_shapes(onnx.load(source, load_external_data=False))
        onnx.external_data_helper.load_external_data_for_model(model, str(source.parent))
    else:
        model = onnx.load(source)
    blocked = _fp32_nodes(model, source, kind)
    model = convert_float_to_float16(
        model,
        keep_io_types=_FP32_IO.get(kind, True),
        disable_shape_infer=True,
        op_block_list=DEFAULT_OP_BLOCK_LIST
        if kind in ("whisper-ort", "cohere-transcribe-2")
        else [*DEFAULT_OP_BLOCK_LIST, "Conv"],
        node_block_list=blocked,
    )
    graph = OnnxModel(model)
    if kind == "cohere-transcribe-2":
        # The export already has dtype information. ORT symbolic inference fails on its dynamic shapes.
        graph.disable_shape_inference()
    if blocked:
        # Remove FP32 -> FP16 -> FP32 round trips between protected nodes.
        graph.remove_cascaded_cast_nodes()
        graph.remove_useless_cast_nodes()
    graph.topological_sort()
    # ORT marks some initializers as FP16 even when blocked operators keep FP32 weights.
    weights = {w.name: w.data_type for w in model.graph.initializer}
    for value in model.graph.value_info:
        if value.name in weights:
            value.type.tensor_type.elem_type = weights[value.name]
    onnx.save(graph.model, target)


def _pack_fp16(weight: onnx.TensorProto, suffix: str) -> onnx.NodeProto:
    """Store the weight in FP16 and restore its original FP32 output."""
    name = weight.name
    half = numpy_helper.to_array(weight).astype(np.float16)
    weight.CopyFrom(numpy_helper.from_array(half, name + suffix))
    return helper.make_node("Cast", [weight.name], [name], to=onnx.TensorProto.FLOAT)


def _prepare_canary(source: Path, target: Path) -> None:
    """Expose pointwise Conv1d as MatMul for ORT per-channel quantization."""
    model = onnx.load(source)
    graph = model.graph
    weights = {w.name: w for w in graph.initializer}
    nodes = list(graph.node)
    del graph.node[:]
    del graph.value_info[:]
    for name, weight in weights.items():
        if name.endswith("pos_enc.pe"):
            graph.node.append(_pack_fp16(weight, "_pack"))
    for node in nodes:
        if node.op_type != "Conv" or "pointwise_conv" not in node.input[1]:
            graph.node.append(node)
            continue
        x, name, *bias = node.input
        weight = weights[name]
        values = numpy_helper.to_array(weight).squeeze(axis=2).T
        weight.CopyFrom(numpy_helper.from_array(values, name))
        y = node.output[0]
        graph.node.append(helper.make_node("Transpose", [x], [y + "_in"], perm=[0, 2, 1]))
        graph.node.append(helper.make_node("MatMul", [y + "_in", name], [y + "_out"], name=y + "_mm"))
        if bias:
            graph.node.append(helper.make_node("Add", [y + "_out", *bias], [y + "_bias"]))
        output = y + "_bias" if bias else y + "_out"
        graph.node.append(helper.make_node("Transpose", [output], [y], perm=[0, 2, 1]))
    onnx.save_model(model, target, save_as_external_data=True, location="weights.data")


def _compact_weights(graph: onnx.GraphProto) -> None:
    """Compress remaining large NeMo weights without quantizing Conv activations."""
    conv_weights = {node.input[1] for node in graph.node if node.op_type == "Conv"}
    half_weights = {node.input[0] for node in graph.node if node.op_type == "Gather"}
    for node in graph.node:
        if node.op_type == "LSTM":
            half_weights.update(node.input[1:3])

    constants = []
    restores = []
    for weight in graph.initializer:
        if weight.data_type != onnx.TensorProto.FLOAT:
            continue
        name = weight.name
        kernel = list(weight.dims[2:]) if name in conv_weights else []
        if kernel == [1]:
            # One scale per output channel. Conv itself still runs in FP32.
            values = numpy_helper.to_array(weight)
            scales = np.maximum(np.abs(values).max(axis=(1, 2)) / 127, 1e-12)
            packed = np.rint(values / scales[:, None, None]).astype(np.int8)
            weight.CopyFrom(numpy_helper.from_array(packed, name + "_q"))
            constants.append(numpy_helper.from_array(scales, name + "_s"))
            constants.append(numpy_helper.from_array(np.zeros_like(scales, dtype=np.int8), name + "_z"))
            restores.append(
                helper.make_node("DequantizeLinear", [weight.name, name + "_s", name + "_z"], [name], axis=0)
            )
        elif name in half_weights or name.endswith("pos_enc.pe") or kernel == [1, 1]:
            restores.append(_pack_fp16(weight, "_half"))
    graph.initializer.extend(constants)
    for node in reversed(restores):
        graph.node.insert(0, node)


def _cohere_alignment_nodes(source: Path) -> list[str]:
    """Keep the word boundary projection in FP32 to preserve timestamp accuracy."""
    graph = onnx.load(source, load_external_data=False).graph
    # Dynamo splits the linear layer into a MatMul with a generated name and a bias Add.
    for node in graph.node:
        if node.op_type == "Add" and "alignment.projector.encoder_projection.bias" in node.input:
            names = [n.name for n in graph.node if n.op_type == "MatMul" and n.output[0] in node.input]
            if len(names) == 1:
                return names
    msg = "Could not identify the Cohere word boundary projection"
    raise ValueError(msg)


def convert_int8(source: Path, target: Path, *, kind: str) -> None:
    """Quantize an ASR graph or a Whisper subgraph before BeamSearch assembly."""
    whisper = kind == "whisper-ort"
    gigaam = kind.startswith("gigaam")
    is_joint = gigaam and source.stem.endswith("_joint")
    ops = ["MatMul"]
    exclude = []
    if whisper:
        ops.extend(["Gemm", "Gather"])
        # Keep positional embeddings in FP32 in both decoder passes.
        exclude = ["/decoder/embed_positions/Gather", "/decoder/decoder/embed_positions/Gather"]
    elif kind == "cohere-transcribe-2" and source.stem == "encoder-model":
        exclude = _cohere_alignment_nodes(source)
    if source.stem == "decoder_joint-model":
        ops.append("LSTM")
    with TemporaryDirectory() as tmp:
        prepared = Path(tmp) / source.name
        if kind == "nemo-conformer-aed" and source.stem != "decoder-model":
            _prepare_canary(source, prepared)
        elif gigaam and source.stem.endswith("_decoder"):
            # Fold the slices and concatenations that build GigaAM LSTM weights.
            ops.append("LSTM")
            quant_pre_process(source, prepared, skip_symbolic_shape=True)
        else:
            prepared = source
        # Limit signed per-channel weights to avoid saturation on x86 without VNNI.
        # Whisper loses accuracy with reduced-range per-tensor quantization.
        quantize_dynamic(
            prepared,
            target,
            op_types_to_quantize=ops,
            nodes_to_exclude=exclude,
            weight_type=QuantType.QUInt8 if is_joint else QuantType.QInt8,
            per_channel=not whisper,
            reduce_range=not whisper and not is_joint,
        )
    nemo_encoder = kind.startswith("nemo-conformer") and source.stem != "decoder-model"
    if not nemo_encoder and kind != "cohere-transcribe-2":
        return
    model = onnx.load(target)
    if kind == "nemo-conformer-aed":
        # SkipLayerNormalization fusion helps Canary 180M (width 512) but hurts v2.
        if not any(w.name.endswith("pos_enc.pe_pack") and w.dims[-1] == 512 for w in model.graph.initializer):
            del model.graph.value_info[:]
    else:
        _compact_weights(model.graph)
    onnx.save(model, target)
