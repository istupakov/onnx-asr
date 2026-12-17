"""Wrapper for TEN VAD export."""

import json
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


class TenVad:
    """Include normalization and feature context in the original ONNX graph."""

    def __init__(self, path: str | Path):
        """Load the model and statistics from the original TEN VAD source directory."""
        path = Path(path)
        self.model = onnx.load(path / "onnx_model/ten-vad.onnx")
        coefficients = (path / "coeff.h").read_text()
        statistics = []
        for name in ("MEANS", "STDS"):
            match = re.search(rf"AUP_AED_FEATURE_{name}\[.*?\]\s*=\s*\{{(.*?)\}}", coefficients, re.DOTALL)
            assert match is not None
            statistics.append(
                np.array(
                    [float(x.strip().removesuffix("f")) for x in match[1].split(",") if x.strip()], dtype=np.float32
                )
            )
        self.means, self.stds = statistics

    def export(self, path: str | Path) -> None:
        """Export a batched single-frame model with explicit streaming state."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        model = onnx.version_converter.convert_version(self.model, 17)
        # The original export folds the batch-one LSTM transposes into reshapes.
        initializers = {tensor.name: tensor for tensor in model.graph.initializer}
        for name, expected in (
            ("new_shape__177", [-1, 1, 80]),
            ("new_shape__176", [1, -1, 64]),
        ):
            tensor = initializers[name]
            shape = numpy_helper.to_array(tensor).copy()
            assert np.array_equal(shape, expected)
            shape[:2] = shape[1::-1]
            tensor.CopyFrom(numpy_helper.from_array(shape, name))
        del model.graph.value_info[:]
        names = dict(
            zip(
                (value.name for value in (*model.graph.input, *model.graph.output)),
                ("ten_context", "h1", "c1", "h2", "c2", "probabilities", "h1_out", "c1_out", "h2_out", "c2_out"),
                strict=True,
            )
        )
        for node in model.graph.node:
            for arguments in (node.input, node.output):
                for index, name in enumerate(arguments):
                    arguments[index] = names.get(name, name)
        for value in (*model.graph.input, *model.graph.output):
            value.name = names[value.name]
            value.type.tensor_type.shape.dim[0].dim_param = "batch"
        for name, value in (
            ("ten_means", self.means),
            ("ten_stds", self.stds + np.float32(1e-20)),
            ("ten_pads", np.array([0, 0, 0, 1], dtype=np.int64)),
            ("ten_axes", np.array([1], dtype=np.int64)),
            ("ten_indices", np.array([1, 2], dtype=np.int64)),
        ):
            model.graph.initializer.append(numpy_helper.from_array(value, name))
        nodes = [
            helper.make_node("Pad", ["features", "ten_pads"], ["ten_features"]),
            helper.make_node("Sub", ["ten_features", "ten_means"], ["ten_centered"]),
            helper.make_node("Div", ["ten_centered", "ten_stds"], ["ten_normalized"]),
            helper.make_node("Unsqueeze", ["ten_normalized", "ten_axes"], ["ten_frame"]),
            helper.make_node("Concat", ["context", "ten_frame"], ["ten_context"], axis=1),
            helper.make_node("Gather", ["ten_context", "ten_indices"], ["context_out"], axis=1),
        ]
        for node in reversed(nodes):
            model.graph.node.insert(0, node)
        del model.graph.input[0]
        model.graph.input.insert(0, helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 40]))
        model.graph.input.insert(1, helper.make_tensor_value_info("context", TensorProto.FLOAT, ["batch", 2, 41]))
        model.graph.output.append(helper.make_tensor_value_info("context_out", TensorProto.FLOAT, ["batch", 2, 41]))
        onnx.save(model, path / "model.onnx")
        onnx.checker.check_model(str(path / "model.onnx"), full_check=True)
        (path / "config.json").write_text(json.dumps({"model_type": "ten-vad"}, indent=4), encoding="utf-8")
