"""Mixed FP16, dynamic INT8 and TinyASR INT4 conversion for exported ASR graphs."""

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
    "qwen3-asr": ["features", "logprobs", "token_logprobs"],
    "nemo-conformer-aed": ["audio_signal", "logits", "logprobs"],
    "cohere-transcribe-2": ["audio_signal", "logits", "alignment_logits", "word_boundary_logits"],
}


def _precision_kind(kind: str) -> str:
    # Standalone and bundled Qwen aligners use the same conversion rules.
    return "qwen3-asr" if kind == "qwen3-forced-aligner" else kind


def _qwen_decoder_fp32_nodes(graph: onnx.GraphProto) -> list[str]:
    """Follow the exported RMSNorm and rotary paths independently of layer count and node order."""
    producers = {output: node for node in graph.node for output in node.output}
    protected = set()
    for node in graph.node:
        if node.op_type == "LogSoftmax":
            protected.add(node.name)
        elif node.op_type in ("Div", "Cos", "Sin"):
            # The combined aligner also divides integer audio lengths.
            if node.op_type == "Div":
                denominator = producers.get(node.input[1])
                if denominator is None or denominator.op_type != "Sqrt":
                    continue
            # RMSNorm ends before the learned scale. RoPE ends before rotating Q and K.
            path = ("Sqrt", "Add", "ReduceMean", "Pow") if node.op_type == "Div" else ("Concat", "Mul", "Cast")
            protected.add(node.name)
            value = node.input[-1]
            for op in path:
                parent = producers.get(value)
                if parent is None or parent.op_type != op:
                    msg = f"Expected {op} producing {value} in Qwen3-ASR decoder"
                    raise ValueError(msg)
                protected.add(parent.name)
                value = parent.input[0]
    return [node.name for node in graph.node if node.name in protected]


def _fp32_nodes(model: onnx.ModelProto, source: Path, kind: str) -> list[str]:
    """Keep numerically sensitive parts of the graph in FP32."""
    if kind == "qwen3-asr" and source.name in ("decoder-model.onnx", "alignment-model.onnx"):
        return _qwen_decoder_fp32_nodes(model.graph)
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
        sqrt_inputs = {node.input[0] for node in model.graph.node if node.op_type == "Sqrt"}
        squares = set()
        for node in model.graph.node:
            # Keep x * x and its mask in FP32 until ReduceSum computes the variance.
            square = node.op_type == "Mul" and node.input[0] == node.input[1]
            if square:
                squares.add(node.output[0])
            # Cohere's RMSNorm epsilon is too small to represent in FP16.
            rms_add = node.op_type == "Add" and node.output[0] in sqrt_inputs
            if (
                node.op_type in protected
                or square
                or rms_add
                or (node.op_type == "Where" and squares.intersection(node.input))
            ):
                blocked.append(node.name)
    return blocked


def _pack_cohere_kernels(graph: onnx.GraphProto) -> None:
    """Pack Conv kernels in FP16 only when ORT casts them back to FP32 before use."""
    kernels = {n.input[1] for n in graph.node if n.op_type == "Conv"}
    weights = {n.input[0] for n in graph.node if n.op_type == "Cast" and n.output[0] in kernels}
    for w in graph.initializer:
        if w.name in weights and w.data_type == onnx.TensorProto.FLOAT:
            w.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(w).astype(np.float16), w.name))


def convert_fp16(source: Path, target: Path, *, kind: str) -> None:
    """Convert to mixed FP16 while preserving the runtime interface."""
    kind = _precision_kind(kind)
    # Keep the recurrent decoder and joiner in FP32 for faster single-step inference.
    if source.stem.endswith(("_decoder", "_joint", "decoder_joint-model")) or (
        kind == "tinyasr" and source.stem in ("decoder", "joiner")
    ):
        shutil.copyfile(source, target)
        return
    if source.name == "alignment-model.onnx" or kind == "tinyasr":
        # TinyASR needs intermediate types for FP32 convolutions. Infer before loading large external weights.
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
        if kind in ("whisper-ort", "qwen3-asr")
        else [*DEFAULT_OP_BLOCK_LIST, "Conv"],
        node_block_list=blocked,
    )
    graph = OnnxModel(model)
    if kind in ("cohere-transcribe-2", "qwen3-asr"):
        # The export already has dtype information. ORT symbolic inference fails on its dynamic shapes.
        graph.disable_shape_inference()
    if blocked:
        # Remove FP32 -> FP16 -> FP32 round trips between protected nodes.
        graph.remove_cascaded_cast_nodes()
        graph.remove_useless_cast_nodes()
    graph.topological_sort()
    if kind == "cohere-transcribe-2" and source.name == "encoder-model.onnx":
        _pack_cohere_kernels(model.graph)
    # ORT marks some initializers as FP16 even when blocked operators keep FP32 weights.
    weights = {w.name: w.data_type for w in model.graph.initializer}
    for value in model.graph.value_info:
        if value.name in weights:
            value.type.tensor_type.elem_type = weights[value.name]
    _save_model(graph.model, target)


def _save_model(model: onnx.ModelProto, target: Path) -> None:
    """Keep weights external when the converted graph approaches the protobuf size limit."""
    # ByteSize() on the entire model can fail above 2 GiB. Leave room for graph metadata.
    if sum(w.ByteSize() for w in model.graph.initializer) < 2_000_000_000:
        onnx.save(model, target)
        return
    # Stage both files so repeated conversion never appends to existing weights.
    with TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / target.name
        data = output.with_suffix(".onnx.data")
        onnx.save_model(model, output, save_as_external_data=True, location=data.name, size_threshold=1024)
        onnx.checker.check_model(str(output), full_check=True)
        data.replace(target.with_suffix(".onnx.data"))
        output.replace(target)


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


def _cohere_encoder_nodes(source: Path) -> tuple[list[str], list[onnx.NodeProto]]:
    """Identify the FP32 word boundary head and weight-only FFN projections by their biases."""
    graph = onnx.load(source, load_external_data=False).graph
    products = {n.output[0]: n for n in graph.node if n.op_type == "MatMul"}
    alignment = []
    down = []
    for node in graph.node:
        if node.op_type != "Add":
            continue
        for bias, value in (node.input, node.input[::-1]):
            if value not in products:
                continue
            if bias == "alignment.projector.encoder_projection.bias":
                alignment.append(products[value].name)
            elif bias.startswith("encoder.layers.") and bias.endswith(".down_proj.bias"):
                down.append(products[value])
    if len(alignment) != 1 or not down:
        msg = "Could not identify the Cohere word boundary and FFN projections"
        raise ValueError(msg)
    return alignment, down


def _matmul_weights(producers: dict[str, onnx.NodeProto], output: str) -> tuple[str, str, str]:
    """Find the weight, scale and zero point in ORT's Cast(MatMulInteger) * (x_scale * w_scale)."""
    result = producers[output]
    cast, scales = (producers[name] for name in result.input)
    product = producers[cast.input[0]]
    if (result.op_type, cast.op_type, scales.op_type, product.op_type) != ("Mul", "Cast", "Mul", "MatMulInteger"):
        msg = f"Expected a dynamically quantized MatMul producing {output}"
        raise ValueError(msg)
    return product.input[1], scales.input[1], product.input[3]


def _weight_only_matmul(graph: onnx.GraphProto, producers: dict[str, onnx.NodeProto], node: onnx.NodeProto) -> None:
    """Restore the original MatMul with FP32 activations and ORT's per-channel INT8 weights."""
    output = node.output[0]
    weights = _matmul_weights(producers, output)
    graph.node.append(helper.make_node("DequantizeLinear", weights, [node.input[1]], axis=1))
    producers[output].CopyFrom(node)


def _share_embedding_weights(
    original: onnx.GraphProto, graph: onnx.GraphProto, producers: dict[str, onnx.NodeProto]
) -> None:
    """Store one row per token for the LM head and gather only the requested rows and scales."""
    (head,) = [n for n in original.node if n.op_type == "Gemm"]
    (lookup,) = [n for n in graph.node if n.op_type == "Gather" and n.input[0] == head.input[1]]
    codes, scale, zero = _matmul_weights(producers, head.output[0])
    tensors = {w.name: w for w in graph.initializer}
    if numpy_helper.to_array(tensors[zero]).any() or list(tensors[scale].dims) != [tensors[codes].dims[1]]:
        msg = "Expected symmetric per-token INT8 weights for the Qwen3-ASR LM head"
        raise ValueError(msg)
    rows = codes + "_rows"
    tensors[codes].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensors[codes]).T, rows))
    graph.node.append(helper.make_node("Transpose", [rows], [codes], perm=[1, 0]))
    _gather_int8_embeddings(graph, lookup, rows, scale)


def _quantize_aligner_embeddings(graph: onnx.GraphProto) -> None:
    """Quantize the untied token table symmetrically with one FP32 scale per row."""
    (lookup,) = [n for n in graph.node if n.op_type == "Gather" and n.input[1] == "input_ids"]
    table = next(w for w in graph.initializer if w.name == lookup.input[0])
    weights = numpy_helper.to_array(table)
    scales = np.maximum(weights.max(axis=1), -weights.min(axis=1)) / 127
    scales[scales == 0] = 1
    codes = weights / scales[:, None]
    np.rint(codes, out=codes)
    rows, scale = table.name + "_int8", table.name + "_scale"
    table.CopyFrom(numpy_helper.from_array(codes.astype(np.int8), rows))
    graph.initializer.append(numpy_helper.from_array(scales, scale))
    _gather_int8_embeddings(graph, lookup, rows, scale)


def _gather_int8_embeddings(graph: onnx.GraphProto, lookup: onnx.NodeProto, rows: str, scale: str) -> None:
    """Dequantize only the rows selected by the input IDs."""
    ids, embedding = lookup.input[1], lookup.output[0]
    lookup.input[0] = rows
    lookup.output[0] = embedding + "_int8"
    graph.initializer.append(helper.make_tensor("embedding_axes", onnx.TensorProto.INT64, [1], [-1]))
    graph.node.extend(
        [
            helper.make_node("Gather", [scale, ids], ["embedding_scales"]),
            helper.make_node("Unsqueeze", ["embedding_scales", "embedding_axes"], ["embedding_factor"]),
            helper.make_node("Cast", [lookup.output[0]], ["embedding_values"], to=onnx.TensorProto.FLOAT),
            helper.make_node("Mul", ["embedding_values", "embedding_factor"], [embedding]),
        ]
    )


def _finish_qwen_int8(source: Path, quantized: Path, target: Path) -> None:
    """Keep activations in FP32 for encoder projections and decoder down_proj."""
    original = onnx.load(source, load_external_data=False).graph
    model = onnx.load(quantized)
    graph = model.graph
    producers = {output: node for node in graph.node for output in node.output}
    weights = {w.name for w in original.initializer}
    projections = [n for n in original.node if n.op_type == "MatMul" and n.input[1] in weights]
    if source.stem in ("decoder-model", "alignment-model"):
        namespaces = {n.name: p.value for n in projections for p in n.metadata_props if p.key == "namespace"}
        down = [n for n in projections if ".mlp.down_proj:" in namespaces.get(n.name, "")]
        if source.stem == "alignment-model":
            # The aligner has no cache inputs and its classifier is independent of the embedding table.
            encoder = [n for n in projections if "/encoder:" in namespaces.get(n.name, "")]
            if not encoder or not any("/score:" in ns for ns in namespaces.values()):
                msg = "Could not identify Qwen3-ForcedAligner encoder and classifier"
                raise ValueError(msg)
            layers = sum(".mlp.gate_proj:" in ns for ns in namespaces.values())
            projections = encoder + down
        else:
            layers = sum(i.name.startswith("past_key.") for i in original.input)
            projections = down
        if not down or len(down) != layers:
            msg = "Expected one down_proj per Qwen3-ASR decoder layer"
            raise ValueError(msg)
        if source.stem == "decoder-model":
            _share_embedding_weights(original, graph, producers)
        else:
            _quantize_aligner_embeddings(graph)
    _restore_projections(model, projections, producers)
    onnx.save(model, target)


def _restore_projections(
    model: onnx.ModelProto, projections: list[onnx.NodeProto], producers: dict[str, onnx.NodeProto] | None = None
) -> None:
    """Remove activation quantization only for the selected MatMuls."""
    if not projections:
        return
    if producers is None:
        producers = {output: node for node in model.graph.node for output in node.output}
    for node in projections:
        _weight_only_matmul(model.graph, producers, node)
    optimized = OnnxModel(model)
    optimized.prune_graph(allow_remove_graph_inputs=False)
    optimized.topological_sort()


def _int8_ops(source: Path, kind: str) -> list[str]:
    ops = ["MatMul"]
    if kind == "whisper-ort":
        ops.extend(["Gemm", "Gather"])
    elif kind == "tinyasr" and source.stem == "decoder":
        ops.extend(["LSTM", "Gather"])
    elif source.stem == "decoder_joint-model" or (kind.startswith("gigaam") and source.stem.endswith("_decoder")):
        ops.append("LSTM")
    return ops


def convert_int8(source: Path, target: Path, *, kind: str) -> None:
    """Quantize an ASR graph or a Whisper subgraph before BeamSearch assembly."""
    whisper = kind == "whisper-ort"
    gigaam = kind.startswith("gigaam")
    is_joint = gigaam and source.stem.endswith("_joint")
    qwen = _precision_kind(kind) == "qwen3-asr"
    exclude = []
    weight_only: list[onnx.NodeProto] = []
    if whisper:
        # Keep positional embeddings in FP32 in both decoder passes.
        exclude = ["/decoder/embed_positions/Gather", "/decoder/decoder/embed_positions/Gather"]
    elif kind == "cohere-transcribe-2" and source.stem == "encoder-model":
        exclude, weight_only = _cohere_encoder_nodes(source)
    with TemporaryDirectory() as tmp:
        prepared = Path(tmp) / source.name
        if kind == "nemo-conformer-aed" and source.stem != "decoder-model":
            _prepare_canary(source, prepared)
        elif gigaam and source.stem.endswith("_decoder"):
            # Fold the slices and concatenations that build GigaAM LSTM weights.
            quant_pre_process(source, prepared, skip_symbolic_shape=True)
        else:
            prepared = source
        # Both the Qwen decoder and the full Cohere encoder can exceed 2 GiB before compaction.
        cohere_encoder = kind == "cohere-transcribe-2" and source.stem == "encoder-model"
        quantized = Path(tmp) / target.name if qwen or cohere_encoder else target
        # Limit signed per-channel weights to avoid saturation on x86 without VNNI.
        # Whisper loses accuracy with reduced-range per-tensor quantization.
        quantize_dynamic(
            prepared,
            quantized,
            use_external_data_format=cohere_encoder or (qwen and source.stem in ("decoder-model", "alignment-model")),
            op_types_to_quantize=_int8_ops(source, kind),
            nodes_to_exclude=exclude,
            weight_type=QuantType.QUInt8 if is_joint else QuantType.QInt8,
            per_channel=not whisper,
            reduce_range=not whisper and not is_joint,
        )
        if qwen:
            _finish_qwen_int8(source, quantized, target)
            return
        nemo_encoder = kind.startswith("nemo-conformer") and source.stem != "decoder-model"
        if not nemo_encoder and kind != "cohere-transcribe-2":
            return
        model = onnx.load(quantized)
    _restore_projections(model, weight_only)
    if kind == "nemo-conformer-aed":
        # SkipLayerNormalization fusion helps Canary 180M (width 512) but hurts v2.
        if not any(w.name.endswith("pos_enc.pe_pack") and w.dims[-1] == 512 for w in model.graph.initializer):
            del model.graph.value_info[:]
    else:
        _compact_weights(model.graph)
    _save_model(model, target)


def _pack_int4(weight: onnx.TensorProto, block_size: int) -> tuple[onnx.TensorProto, onnx.TensorProto]:
    """Pack each output channel into blocks of biased 4-bit values, low nibble first."""
    matrix = numpy_helper.to_array(weight).T
    n, k = matrix.shape
    blocks = np.pad(matrix, ((0, 0), (0, -k % block_size))).reshape(n, -1, block_size)
    # Match TinyASR's symmetric [-7, 7] codes and FP16 rounding while preserving the FP32 graph interface.
    scales = (np.abs(blocks).max(axis=-1, keepdims=True) / 7).astype(np.float16).astype(np.float32)
    scales[scales == 0] = 1
    codes = (np.clip(np.rint(blocks / scales), -7, 7) + 8).astype(np.uint8)
    packed = codes[:, :, ::2] | (codes[:, :, 1::2] << 4)
    return (
        numpy_helper.from_array(packed, weight.name + "_q4"),
        numpy_helper.from_array(scales.ravel(), weight.name + "_scale"),
    )


def convert_int4(source: Path, target: Path, *, kind: str) -> None:
    """Convert TinyASR encoder projections to INT4 and the decoder and joiner to dynamic INT8."""
    if kind != "tinyasr" or source.stem not in ("encoder", "decoder", "joiner"):
        msg = f"Unsupported INT4 graph: {kind}/{source.name}"
        raise ValueError(msg)
    if source.stem != "encoder":
        convert_int8(source, target, kind=kind)
        return

    model = onnx.load(source)
    graph = model.graph
    weights = {w.name: w for w in graph.initializer if w.data_type == onnx.TensorProto.FLOAT and len(w.dims) == 2}
    block_size = 64
    replaced: set[str] = set()
    for node in graph.node:
        if node.op_type != "MatMul" or node.input[1] not in weights:
            continue
        name = node.input[1]
        if name not in replaced:
            graph.initializer.extend(_pack_int4(weights[name], block_size))
            replaced.add(name)
        k, n = weights[name].dims
        node.CopyFrom(
            helper.make_node(
                "MatMulNBits",
                [node.input[0], name + "_q4", name + "_scale"],
                list(node.output),
                name=node.name,
                domain="com.microsoft",
                K=k,
                N=n,
                bits=4,
                block_size=block_size,
                accuracy_level=4,
            )
        )
    # A shared weight can still be needed by another operator.
    replaced.difference_update(key for node in graph.node for key in node.input)
    keep = [w for w in graph.initializer if w.name not in replaced]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    if not any(op.domain == "com.microsoft" for op in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    onnx.save(model, target)
