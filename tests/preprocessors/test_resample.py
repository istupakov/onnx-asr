from collections.abc import Callable
from functools import partial
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt
import pytest
import torch
import torchaudio

from onnx_asr.preprocessors.resampler import Resampler
from onnx_asr.utils import SampleRates, pad_list
from preprocessors import resample


def onnx_preprocessor(
    waveforms: npt.NDArray[np.float32],
    waveforms_lens: npt.NDArray[np.int64],
    sample_rate: SampleRates,
    *,
    target_sample_rate: Literal[8_000, 16_000],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    if sample_rate == target_sample_rate:
        return waveforms, waveforms_lens
    resampled, resampled_lens = resample.create_resampler(sample_rate, target_sample_rate)(waveforms, waveforms_lens)
    return resampled, resampled_lens


@pytest.fixture(scope="module", params=[8_000, 16_000])
def target_sample_rate(request: pytest.FixtureRequest) -> Literal[8_000, 16_000]:
    rate: Literal[8_000, 16_000] = request.param
    return rate


@pytest.fixture(scope="module", params=["onnx_func", "onnx_model"])
def preprocessor(
    target_sample_rate: Literal[8_000, 16_000], request: pytest.FixtureRequest
) -> Callable[
    [npt.NDArray[np.float32], npt.NDArray[np.int64], SampleRates],
    tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]],
]:
    match request.param:
        case "onnx_func":
            return partial(onnx_preprocessor, target_sample_rate=target_sample_rate)
        case "onnx_model":
            return Resampler(target_sample_rate, {})
    raise ValueError(request.param)


@pytest.mark.parametrize("sample_rate", get_args(SampleRates))
def test_resample_preprocessor(
    preprocessor: Callable[
        [npt.NDArray[np.float32], npt.NDArray[np.int64], SampleRates],
        tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]],
    ],
    sample_rate: SampleRates,
    target_sample_rate: Literal[8_000, 16_000],
    waveforms: list[npt.NDArray[np.float32]],
) -> None:
    expected_waveforms = [
        torchaudio.functional.resample(torch.tensor(waveform).unsqueeze(0), sample_rate, target_sample_rate)[0].numpy()
        for waveform in waveforms
    ]
    expected, expected_lens = pad_list(expected_waveforms)
    actual, actual_lens = preprocessor(*pad_list(waveforms), sample_rate)

    np.testing.assert_array_equal(actual_lens, expected_lens)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
