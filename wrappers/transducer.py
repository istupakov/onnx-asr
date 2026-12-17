"""Transducer dimensions for exported model configurations."""

from pathlib import Path

import onnx


def transducer_config(decoder: Path, joint: Path | None = None) -> dict[str, int]:
    """Read static dimensions from separate GigaAM heads or a combined NeMo graph."""
    inputs = {
        node.name: node.type.tensor_type.shape.dim
        for path in ([decoder] if joint is None else [decoder, joint])
        for node in onnx.load(path, load_external_data=False).graph.input
    }
    state = inputs["input_states_1" if joint is None else "h.1"]
    encoder = inputs["encoder_outputs" if joint is None else "enc"]
    dimensions = {
        "encoder_hidden_size": encoder[1].dim_value,
        "decoder_layers": state[0].dim_value,
        "decoder_hidden_size": state[2].dim_value,
    }
    return dimensions if all(dimensions.values()) else {}
