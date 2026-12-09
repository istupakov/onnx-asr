import numpy as np
import pytest
import torch
import torchaudio
from nemo.collections.asr.modules import AudioToMelSpectrogramPreprocessor

from onnx_asr.preprocessors.numpy_preprocessor import NemoPreprocessorNumpy
from onnx_asr.preprocessors.preprocessor import ConcurrentPreprocessor, OnnxPreprocessor
from onnx_asr.utils import pad_list
from preprocessors import nemo


@pytest.fixture(scope="module", params=["nemo64", "nemo80", "nemo128", "nemo80_vad"])
def preprocessor_name(request):
    return request.param


@pytest.fixture(scope="module")
def n_mels(preprocessor_name):
    return int(preprocessor_name.removeprefix("nemo").removesuffix("_vad"))


@pytest.fixture(scope="module")
def preprocessor_origin(n_mels, preprocessor_name):
    vad = preprocessor_name.endswith("_vad")
    # Checkpoint settings: QuartzNet/Jasper use 20 ms; Conformer uses 25 ms.
    preprocessor = AudioToMelSpectrogramPreprocessor(
        sample_rate=16_000,
        window_size=0.02 if n_mels == 64 else 0.025,
        window_stride=0.01,
        features=n_mels,
        n_fft=512,
        window="hann",
        normalize=None if vad else "per_feature",
        preemph=0.97,
        dither=0.0,
        log_zero_guard_type="add",
        log_zero_guard_value=2**-24,
        pad_to=2 if vad else 0,
    )
    preprocessor.eval()
    return preprocessor


def preprocessor_torch(waveforms, lens, n_mels, *, vad=False):
    win_length = 320 if n_mels == 64 else 400
    waveforms = torch.from_numpy(waveforms)
    if nemo.preemph != 0.0:
        timemask = torch.arange(waveforms.shape[-1]).unsqueeze(0) < torch.from_numpy(lens).unsqueeze(1)
        waveforms = torch.cat((waveforms[:, :1], waveforms[:, 1:] - nemo.preemph * waveforms[:, :-1]), dim=1)
        waveforms = waveforms.masked_fill(~timemask, 0.0)

    spectrogram = torchaudio.functional.spectrogram(
        waveforms,
        pad=0,
        window=torch.hann_window(win_length, periodic=False),
        n_fft=nemo.n_fft,
        hop_length=nemo.hop_length,
        win_length=win_length,
        power=2,
        normalized=False,
        pad_mode="constant",
    )
    mel_spectrogram = torch.matmul(
        spectrogram.transpose(-1, -2),
        torch.from_numpy(getattr(nemo, f"melscale_fbanks{n_mels}")),
    ).transpose(-1, -2)
    log_mel_spectrogram = torch.log(mel_spectrogram + nemo.log_zero_guard_value)

    features_lens = torch.from_numpy(lens) // nemo.hop_length
    mask = torch.arange(log_mel_spectrogram.shape[-1]) < features_lens[:, None, None]
    if vad:
        features = torch.where(mask, log_mel_spectrogram, 0)
        features = torch.nn.functional.pad(features, (0, features.shape[-1] % 2))
        return features.numpy(), features_lens.numpy()
    mean = torch.where(mask, log_mel_spectrogram, 0).sum(dim=-1, keepdim=True) / features_lens[:, None, None]
    var = torch.where(mask, (log_mel_spectrogram - mean) ** 2, 0).sum(dim=-1, keepdim=True) / (
        features_lens[:, None, None] - 1
    )
    features = torch.where(mask, (log_mel_spectrogram - mean) / (var.sqrt() + 1e-5), 0)
    return features.numpy(), features_lens.numpy()


@pytest.fixture(
    scope="module",
    params=["torch", "numpy", "onnx_func", "onnx_model", "onnx_model_mt", "onnx_func_conv", "onnx_model_conv"],
)
def preprocessor(request, n_mels, preprocessor_name):
    vad = preprocessor_name.endswith("_vad")
    match request.param:
        case "torch":
            return lambda waveforms, lens: preprocessor_torch(waveforms, lens, n_mels, vad=vad)
        case "numpy":
            return NemoPreprocessorNumpy(preprocessor_name)
        case "onnx_func":
            return nemo.create_preprocessor(n_mels, vad=vad)
        case "onnx_model":
            return OnnxPreprocessor(preprocessor_name, {})
        case "onnx_model_mt":
            return ConcurrentPreprocessor(OnnxPreprocessor(preprocessor_name, {}), 2)
        case "onnx_func_conv":
            return nemo.create_preprocessor(n_mels, conv=True, vad=vad)
        case "onnx_model_conv":
            return OnnxPreprocessor(f"{preprocessor_name}_conv", {})


def test_nemo_preprocessor(preprocessor_origin, preprocessor, waveforms):
    waveforms, lens = pad_list(waveforms)
    expected, expected_lens = preprocessor_origin(
        input_signal=torch.from_numpy(waveforms), length=torch.from_numpy(lens)
    )
    actual, actual_lens = preprocessor(waveforms, lens)

    assert actual.dtype == np.float32
    assert expected.shape[2] >= max(expected_lens)
    np.testing.assert_array_equal(actual_lens, expected_lens.numpy())
    np.testing.assert_allclose(actual, expected.numpy(), atol=5e-4, rtol=1e-4)


def test_nemo_melscale_fbanks(preprocessor_origin, n_mels):
    expected = preprocessor_origin.filter_banks[0].T.numpy()
    melscale_fbanks = getattr(nemo, f"melscale_fbanks{n_mels}")

    np.testing.assert_allclose(melscale_fbanks, expected, atol=5e-7)
