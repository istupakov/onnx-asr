from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from onnx_asr.onnx import get_onnx_device


@pytest.mark.parametrize(("name", "device_id"), [("Cpu", 0), ("Cuda", 1), ("DML", 0)])
def test_get_onnx_device(name: str, device_id: int) -> None:
    session = Mock(spec=["get_output_memory_infos"])
    session.get_output_memory_infos.return_value = [SimpleNamespace(name=name, device_id=device_id)]

    assert get_onnx_device(session) == (name.lower(), device_id)


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("CUDAExecutionProvider", ("cuda", 1)),
        ("ROCMExecutionProvider", ("cuda", 1)),
        ("DmlExecutionProvider", ("dml", 1)),
        ("CPUExecutionProvider", ("cpu", 0)),
    ],
)
def test_get_onnx_device_legacy(provider: str, expected: tuple[str, int]) -> None:
    session = Mock(spec=["get_providers", "get_provider_options"])
    session.get_providers.return_value = [provider]
    session.get_provider_options.return_value = {provider: {"device_id": "1"}}

    assert get_onnx_device(session) == expected
