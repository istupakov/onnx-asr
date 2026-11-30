from functools import partial

import numpy as np
import pytest
import torch
import torchaudio

from onnx_asr.preprocessors.numpy_preprocessor import GigaamPreprocessorNumpy
from onnx_asr.preprocessors.preprocessor import ConcurrentPreprocessor, OnnxPreprocessor
from onnx_asr.utils import pad_list
from preprocessors import gigaam


@pytest.fixture(scope="module", params=["v2", "v4"])
def version(request):
    return request.param


def preprocessor_origin(waveforms, lens, *, version):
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


def preprocessor_torch(waveforms, lens, *, version):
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
def preprocessor(request, version):
    name = f"gigaam_{version}"
    function_name = f"GigaamPreprocessor{version.upper()}"
    match request.param:
        case "torch":
            return partial(preprocessor_torch, version=version), 0
        case "numpy":
            return GigaamPreprocessorNumpy(name), 5e-5
        case "onnx_func":
            return getattr(gigaam, function_name), 1e-3
        case "onnx_model":
            return OnnxPreprocessor(name, {}), 1e-3
        case "onnx_model_mt":
            return ConcurrentPreprocessor(OnnxPreprocessor(name, {}), 2), 1e-3
        case "onnx_func_conv":
            return getattr(gigaam, f"{function_name}Conv"), 1e-3
        case "onnx_model_conv":
            return OnnxPreprocessor(f"{name}_conv", {}), 1e-3


def test_gigaam_preprocessor(version, preprocessor, waveforms):
    preprocessor, tol = preprocessor
    waveforms, lens = pad_list(waveforms)
    expected, expected_lens = preprocessor_origin(waveforms, lens, version=version)
    actual, actual_lens = preprocessor(waveforms, lens)

    assert actual.dtype == np.float32
    assert actual_lens.dtype == np.int64
    assert actual.shape == expected.shape
    assert expected.shape[2] == max(expected_lens)
    np.testing.assert_equal(actual_lens, expected_lens)
    if tol == 0:
        np.testing.assert_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def test_gigaam_melscale_fbanks(version):
    n_fft = gigaam.n_fft_v2 if version == "v2" else gigaam.n_fft_v4
    expected = torchaudio.functional.melscale_fbanks(
        n_fft // 2 + 1, gigaam.f_min, gigaam.f_max, gigaam.n_mels, gigaam.sample_rate
    )
    actual = getattr(gigaam, f"melscale_fbanks_{version}")

    np.testing.assert_allclose(actual, expected.numpy(), atol=5e-6, rtol=5e-6)
