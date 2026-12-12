import numpy as np
import pytest

from onnx_asr.utils import log_softmax


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
def test_log_softmax_normalizes_along_axis(axis: int | None) -> None:
    logits = np.array([[1000, 1001, 1002], [1003, 1001, 1000]], dtype=np.float32)
    result = log_softmax(logits, axis=axis)

    assert result.shape == logits.shape
    np.testing.assert_allclose(
        result, logits - np.logaddexp.reduce(logits.astype(np.float64), axis=axis, keepdims=True), atol=1e-6
    )
