import numpy as np
import pytest
import torch

from preprocessors.fbanks import _linspace


@pytest.mark.parametrize(
    ("start", "stop", "num"),
    [
        (0, 8000, 161),
        (0, 8000, 201),
        (0, 8000, 257),
        (0, 2595 * np.log10(1 + 8000 / 700), 66),
        (20, 7600, 82),
        (0, 8000, 0),
        (0, 8000, 1),
    ],
)
def test_linspace_matches_torch(start: float, stop: float, num: int) -> None:
    actual = _linspace(start, stop, num)
    expected = torch.linspace(start, stop, num, dtype=torch.float32).numpy()

    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)
