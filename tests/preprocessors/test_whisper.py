from functools import partial
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest
import torch
import torchaudio
from transformers import WhisperFeatureExtractor

from onnx_asr.preprocessors.numpy_preprocessor import WhisperPreprocessorNumpy
from onnx_asr.preprocessors.preprocessor import OnnxPreprocessor, Preprocessor
from onnx_asr.utils import pad_list
from preprocessors import whisper


@pytest.fixture
def base_sec() -> int:
    return 30


@pytest.fixture(scope="module", params=[80, 128])
def n_mels(request: pytest.FixtureRequest) -> Literal[80, 128]:
    value: Literal[80, 128] = request.param
    return value


@pytest.fixture(scope="module")
def feature_extractor(n_mels: Literal[80, 128]) -> WhisperFeatureExtractor:
    return WhisperFeatureExtractor(feature_size=n_mels, sampling_rate=whisper.sample_rate)  # type: ignore[no-untyped-call, unused-ignore]


def preprocessor_torch(
    waveforms: npt.NDArray[np.float32], lens: npt.NDArray[np.int64], n_mels: Literal[80, 128]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    audio = torch.from_numpy(waveforms)
    audio = audio[:, : whisper.chunk_length * whisper.sample_rate]
    audio = torch.nn.functional.pad(audio, (0, whisper.chunk_length * whisper.sample_rate - audio.shape[-1]))
    spectrogram = torchaudio.functional.spectrogram(
        audio,
        pad=0,
        window=torch.hann_window(whisper.win_length),
        n_fft=whisper.n_fft,
        hop_length=whisper.hop_length,
        win_length=whisper.win_length,
        power=2,
        normalized=False,
    )[..., :-1]
    mel_spectrogram = torch.matmul(
        spectrogram.transpose(-1, -2),
        torch.from_numpy(whisper.melscale_fbanks80 if n_mels == 80 else whisper.melscale_fbanks128),
    ).transpose(-1, -2)
    log_mel_spectrogram = torch.clamp(mel_spectrogram, min=whisper.clamp_min).log10()
    peak = log_mel_spectrogram.amax(dim=(1, 2), keepdim=True)
    features = (torch.maximum(log_mel_spectrogram, peak - 8.0) + 4.0) / 4.0
    return features.numpy(), np.full_like(lens, whisper.chunk_length * whisper.sample_rate // whisper.hop_length)


@pytest.fixture(
    scope="module", params=["torch", "numpy", "onnx_func", "onnx_model", "onnx_func_conv", "onnx_model_conv"]
)
def preprocessor_tol(request: pytest.FixtureRequest, n_mels: Literal[80, 128]) -> tuple[Preprocessor, float]:
    match request.param:
        case "torch":
            return partial(preprocessor_torch, n_mels=n_mels), 5e-5
        case "numpy":
            return WhisperPreprocessorNumpy(f"whisper{n_mels}"), 5e-5
        case "onnx_func":
            return whisper.create_preprocessor(n_mels), 5e-3
        case "onnx_model":
            return OnnxPreprocessor(f"whisper{n_mels}", {}), 5e-3
        case "onnx_func_conv":
            return whisper.create_preprocessor(n_mels, conv=True), 1e-4
        case "onnx_model_conv":
            return OnnxPreprocessor(f"whisper{n_mels}_conv", {}), 1e-4
    raise ValueError(request.param)


def test_whisper_preprocessor(
    feature_extractor: WhisperFeatureExtractor,
    preprocessor_tol: tuple[Preprocessor, float],
    waveforms: list[npt.NDArray[np.float32]],
) -> None:
    preprocessor, tol = preprocessor_tol
    if len(waveforms) > 1:
        waveforms = [waveforms[0] * np.float32(0.001), *waveforms[1:]]
    audio, lens = pad_list(waveforms)
    expected = feature_extractor(waveforms, sampling_rate=whisper.sample_rate, return_tensors="np").input_features
    expected_lens = np.full_like(lens, feature_extractor.nb_max_frames)
    actual, actual_lens = preprocessor(audio, lens)

    assert actual.dtype == np.float32
    assert expected.shape[2] == max(expected_lens)
    np.testing.assert_array_equal(actual_lens, expected_lens)
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def test_whisper_melscale_fbanks(n_mels: Literal[80, 128], feature_extractor: WhisperFeatureExtractor) -> None:
    expected = feature_extractor.mel_filters
    melscale_fbanks = whisper.melscale_fbanks80 if n_mels == 80 else whisper.melscale_fbanks128

    np.testing.assert_allclose(melscale_fbanks, expected, atol=5e-7)
