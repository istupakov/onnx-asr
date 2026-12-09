from functools import partial
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest
import torch
import torchaudio

from onnx_asr.asr import Preprocessor
from onnx_asr.preprocessors.numpy_preprocessor import GigaamPreprocessorNumpy
from onnx_asr.preprocessors.preprocessor import ConcurrentPreprocessor, OnnxPreprocessor
from onnx_asr.utils import pad_list
from preprocessors import gigaam


@pytest.fixture(scope="module", params=["v2", "v4"])
def version(request: pytest.FixtureRequest) -> Literal["v2", "v4"]:
    value: Literal["v2", "v4"] = request.param
    return value


def preprocessor_origin(
    waveforms: npt.NDArray[np.float32], lens: npt.NDArray[np.int64], *, version: Literal["v2", "v4"]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    n_fft = gigaam.n_fft_v2 if version == "v2" else gigaam.n_fft_v4
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=gigaam.sample_rate,
        n_fft=n_fft,
        win_length=n_fft,
        hop_length=gigaam.hop_length,
        n_mels=gigaam.n_mels,
        center=version == "v2",
    )

    features_lens = (lens - (0 if version == "v2" else n_fft)) // gigaam.hop_length + 1
    return torch.log(
        transform(torch.from_numpy(waveforms)).clamp_(gigaam.clamp_min, gigaam.clamp_max)
    ).numpy(), features_lens


def preprocessor_torch(
    waveforms: npt.NDArray[np.float32], lens: npt.NDArray[np.int64], *, version: Literal["v2", "v4"]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    n_fft = gigaam.n_fft_v2 if version == "v2" else gigaam.n_fft_v4
    window = torch.hann_window(n_fft)
    mel_fbanks = torchaudio.functional.melscale_fbanks(
        n_fft // 2 + 1, gigaam.f_min, gigaam.f_max, gigaam.n_mels, gigaam.sample_rate
    )

    spectrogram = torchaudio.functional.spectrogram(
        torch.from_numpy(waveforms),
        pad=0,
        window=window,
        n_fft=n_fft,
        hop_length=gigaam.hop_length,
        win_length=n_fft,
        power=2,
        normalized=False,
        center=version == "v2",
    )
    mel_spectrogram = torch.matmul(spectrogram.transpose(-1, -2), mel_fbanks).transpose(-1, -2)
    features_lens = (lens - (0 if version == "v2" else n_fft)) // gigaam.hop_length + 1
    return torch.log(mel_spectrogram.clamp_(gigaam.clamp_min, gigaam.clamp_max)).numpy(), features_lens


@pytest.fixture(
    scope="module",
    params=["torch", "numpy", "onnx_func", "onnx_model", "onnx_model_mt", "onnx_func_conv", "onnx_model_conv"],
)
def preprocessor_tol(request: pytest.FixtureRequest, version: Literal["v2", "v4"]) -> tuple[Preprocessor, float]:
    name = f"gigaam_{version}"
    match request.param:
        case "torch":
            return partial(preprocessor_torch, version=version), 0
        case "numpy":
            return GigaamPreprocessorNumpy(name), 5e-5
        case "onnx_func":
            return gigaam.create_preprocessor(version), 1e-3
        case "onnx_model":
            return OnnxPreprocessor(name, {}), 1e-3
        case "onnx_model_mt":
            return ConcurrentPreprocessor(OnnxPreprocessor(name, {}), 2), 1e-3
        case "onnx_func_conv":
            return gigaam.create_preprocessor(version, conv=True), 1e-4
        case "onnx_model_conv":
            return OnnxPreprocessor(f"{name}_conv", {}), 1e-4
    raise ValueError(request.param)


def test_gigaam_preprocessor(
    version: Literal["v2", "v4"],
    preprocessor_tol: tuple[Preprocessor, float],
    waveforms: list[npt.NDArray[np.float32]],
) -> None:
    preprocessor, tol = preprocessor_tol
    audio, lens = pad_list(waveforms)
    expected, expected_lens = preprocessor_origin(audio, lens, version=version)
    actual, actual_lens = preprocessor(audio, lens)

    assert actual.dtype == np.float32
    assert actual_lens.dtype == np.int64
    assert actual.shape == expected.shape
    assert expected.shape[2] == max(expected_lens)
    np.testing.assert_array_equal(actual_lens, expected_lens)
    if tol == 0:
        np.testing.assert_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def test_gigaam_melscale_fbanks(version: Literal["v2", "v4"]) -> None:
    n_fft = gigaam.n_fft_v2 if version == "v2" else gigaam.n_fft_v4
    expected = torchaudio.functional.melscale_fbanks(
        n_fft // 2 + 1, gigaam.f_min, gigaam.f_max, gigaam.n_mels, gigaam.sample_rate
    )
    actual = getattr(gigaam, f"melscale_fbanks_{version}")

    np.testing.assert_allclose(actual, expected.numpy(), atol=5e-6, rtol=5e-6)
