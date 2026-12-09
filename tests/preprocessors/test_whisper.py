from functools import partial
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest
import torch
import torchaudio
from whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, mel_filters, pad_or_trim

from onnx_asr.asr import Preprocessor
from onnx_asr.preprocessors.numpy_preprocessor import WhisperPreprocessorNumpy
from onnx_asr.preprocessors.preprocessor import OnnxPreprocessor
from onnx_asr.utils import pad_list
from preprocessors import whisper


@pytest.fixture
def base_sec() -> int:
    return 30


@pytest.fixture(scope="module", params=[80, 128])
def n_mels(request: pytest.FixtureRequest) -> Literal[80, 128]:
    value: Literal[80, 128] = request.param
    return value


def preprocessor_origin(
    waveforms: npt.NDArray[np.float32], lens: npt.NDArray[np.int64], n_mels: Literal[80, 128]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    waveforms = pad_or_trim(waveforms, N_SAMPLES)
    return log_mel_spectrogram(waveforms, n_mels).numpy(), np.full_like(lens, N_FRAMES)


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
    features = (torch.maximum(log_mel_spectrogram, log_mel_spectrogram.max() - 8.0) + 4.0) / 4.0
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
    n_mels: Literal[80, 128],
    preprocessor_tol: tuple[Preprocessor, float],
    waveforms: list[npt.NDArray[np.float32]],
) -> None:
    preprocessor, tol = preprocessor_tol
    audio, lens = pad_list(waveforms)
    expected, expected_lens = preprocessor_origin(audio, lens, n_mels)
    actual, actual_lens = preprocessor(audio, lens)

    assert actual.dtype == np.float32
    assert expected.shape[2] == max(expected_lens)
    np.testing.assert_array_equal(actual_lens, expected_lens)
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def test_whisper_melscale_fbanks(n_mels: Literal[80, 128]) -> None:
    expected = mel_filters("cpu", n_mels).T.numpy()
    melscale_fbanks = whisper.melscale_fbanks80 if n_mels == 80 else whisper.melscale_fbanks128

    np.testing.assert_allclose(melscale_fbanks, expected, atol=5e-7)
