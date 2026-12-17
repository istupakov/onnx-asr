"""Optimize offline GigaAM v4 and Multilingual v2 graphs exported by Dynamo."""

from pathlib import Path

import onnx
import onnx_ir as ir
from onnx_ir.passes.common import RemoveUnusedNodesPass


def _trace(value: ir.Value | None, *ops: str) -> ir.Value | None:
    for op in ops:
        if value is None or (node := value.producer()) is None or node.op_type != op:
            return None
        value = node.inputs[0]
    return value


def _window(left: ir.Value | None) -> bool:
    window = _trace(left, "Not", "Unsqueeze")
    if _trace(window, "Slice") is not None:
        window = _trace(window, "Slice")
    scalar = _trace(window, "Expand")
    return scalar is not None and scalar.const_value is not None and scalar.const_value.numpy().item() is True


def _zero(value: ir.Value | None) -> bool:
    return value is not None and value.const_value is not None and value.const_value.numpy().item() == 0


def _normalize_context(node: ir.Node, graph: ir.Graph, means: dict[tuple[ir.Value, ir.Value], ir.Value]) -> None:
    total, count = node.inputs
    if total is None or (matmul := total.producer()) is None or matmul.op_type != "MatMul":
        return
    mask = matmul.inputs[0]
    context = _trace(mask, "Cast")
    if (
        mask is None
        or count is None
        or context is None
        or _trace(count, "Cast", "Clip", "ReduceSum", "Cast") is not context
    ):
        return
    if (mask, count) not in means:
        means[mask, count] = ir.node("Div", [mask, count], graph=graph).outputs[0]
    matmul.replace_input_with(0, means[mask, count])
    node.outputs[0].replace_all_uses_with(total)


def optimize_encoder(path: Path) -> None:
    """Simplify attention and normalize context weights before FP16 accumulation."""
    model = ir.load(path)
    graph = model.graph
    masks = softmaxes = 0
    means: dict[tuple[ir.Value, ir.Value], ir.Value] = {}
    for node in list(graph):
        if node.op_type == "Or":
            left, right = node.inputs
            # Offline attention has the same valid keys for every query.
            if _window(left) and right is not None and _trace(right, "Not", "Unsqueeze") is not None:
                node.outputs[0].replace_all_uses_with(right)
                masks += 1
        elif node.op_type == "Where":
            cond, zero, value = node.inputs
            # GigaAM already unmasks fully masked rows before SDPA.
            if (
                value is not None
                and _trace(cond, "IsNaN") is value
                and _trace(value, "Softmax") is not None
                and _zero(zero)
            ):
                node.outputs[0].replace_all_uses_with(value)
                softmaxes += 1
        elif node.op_type == "Div":
            _normalize_context(node, graph, means)
    if not masks or not softmaxes or not means:
        msg = "Expected an unoptimized GigaAM offline encoder"
        raise ValueError(msg)
    graph.sort()
    RemoveUnusedNodesPass()(model)
    proto = ir.to_proto(model)
    del proto.graph.value_info[:]
    onnx.save(proto, path)
    onnx.shape_inference.infer_shapes_path(str(path), str(path))
    onnx.checker.check_model(str(path), full_check=True)
