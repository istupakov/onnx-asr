from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from onnx_asr.onnx import get_onnx_device


@pytest.mark.parametrize(
    ("name", "device_id", "expected"),
    [
        ("Cpu", 0, "cpu"),
        ("Cuda", 1, "cuda"),
        ("Cann", 1, "cann"),
        ("DML", 0, "dml"),
        ("WebGPU_Buf", 1, "webgpu"),
        ("TensorRTRTX", 1, "cuda"),
    ],
)
def test_get_onnx_device(name: str, device_id: int, expected: str) -> None:
    session = Mock(spec=["get_output_memory_infos"])
    session.get_output_memory_infos.return_value = [SimpleNamespace(name=name, device_id=device_id)]

    assert get_onnx_device(session) == (expected, device_id)


@pytest.mark.parametrize("name", ["OpenVINO_shared_GPU.0", "MLX", "QnnHtpShared", "Unknown"])
def test_get_onnx_device_cpu_fallback(name: str) -> None:
    session = Mock(spec=["get_output_memory_infos"])
    session.get_output_memory_infos.return_value = [SimpleNamespace(name=name, device_id=1)]

    assert get_onnx_device(session) == ("cpu", 0)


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
