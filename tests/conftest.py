from collections.abc import Iterator

import huggingface_hub as hf
import numpy as np
import onnxruntime as rt
import pytest


@pytest.fixture(scope="session", autouse=True)
def default_to_cpu_provider() -> Iterator[None]:
    # Keep explicit provider-selection tests working without requiring accelerators for normal inference tests.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(rt, "get_available_providers", lambda: ["CPUExecutionProvider"])
        yield


def pytest_report_header() -> str:
    return (
        f"onnx-asr deps: numpy-{np.__version__}, onnxruntime-{rt.__version__}, huggingface-hub-{hf.__version__}"
        f"\nonnxruntime providers: {rt.get_available_providers()} (tests default to CPUExecutionProvider)"
    )
