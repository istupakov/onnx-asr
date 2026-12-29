"""LogMelSpectrogram feature extractor for GigaAM models."""

from typing import Any, Literal, no_type_check

import numpy as np
from onnxscript import FLOAT, INT64, OnnxFunction, script
from onnxscript import opset17 as op

from preprocessors import onnx_asr_opset
from preprocessors.fbanks import melscale_fbanks
from preprocessors.stft import conv_power_spectrogram, fourier_coefficients, stft_conv_weights

sample_rate = 16_000
n_fft_v2 = sample_rate // 40
n_fft_v4 = sample_rate // 50
win_length_v2 = sample_rate // 40
win_length_v4 = sample_rate // 50
hop_length = sample_rate // 100
n_mels = 64

f_min = 0
f_max = 8_000

clamp_min = 1e-9
clamp_max = 1e9

melscale_fbanks_v2 = melscale_fbanks(n_fft_v2 // 2 + 1, f_min, f_max, n_mels, sample_rate)
melscale_fbanks_v4 = melscale_fbanks(n_fft_v4 // 2 + 1, f_min, f_max, n_mels, sample_rate)


def create_preprocessor(version: Literal["v2", "v4"], *, conv: bool = False) -> OnnxFunction[..., Any]:
    """Create a GigaAM v2 or v3/v4 feature extractor."""
    n_fft = n_fft_v2 if version == "v2" else n_fft_v4
    window_length = win_length_v2 if version == "v2" else win_length_v4
    filters = melscale_fbanks_v2 if version == "v2" else melscale_fbanks_v4
    window = np.hanning(window_length + 1)[:-1].astype(np.float32).astype(np.float64)
    center = version == "v2"
    length_offset = 0 if center else window_length
    description = "v2" if center else "v3/v4"
    coefficients = fourier_coefficients(n_fft)

    @no_type_check
    @script(
        onnx_asr_opset,
        doc_string=f"LogMelSpectrogram feature extractor for GigaAM {description} models "
        f"({n_mels} mel bins, {'Conv' if conv else 'STFT'})",
    )
    def GigaamPreprocessor(
        waveforms: FLOAT["batch_size", "N"], waveforms_lens: INT64["batch_size"]
    ) -> tuple[FLOAT["batch_size", n_mels, "T"], INT64["batch_size"]]:
        if center:
            waveforms = op.Pad(waveforms, pads=op.Constant(value=[0, n_fft // 2, 0, n_fft // 2]), mode="reflect")
        if conv:
            weights = stft_conv_weights(window, coefficients, 0.0, remove_dc_offset=False)
            spectrogram = conv_power_spectrogram(waveforms, weights)
        else:
            hann_window = op.HannWindow(window_length)
            image = op.STFT(op.Unsqueeze(waveforms, axes=[-1]), hop_length, hann_window)
            spectrogram = op.ReduceSumSquare(image, axes=[-1], keepdims=0)
        mel_spectrogram = op.MatMul(spectrogram, filters)
        log_mel_spectrogram = op.Log(op.Clip(mel_spectrogram, clamp_min, clamp_max))
        features_lens = (waveforms_lens - length_offset) / hop_length + 1
        features = op.Transpose(log_mel_spectrogram, perm=[0, 2, 1])
        return features, features_lens

    assert isinstance(GigaamPreprocessor, OnnxFunction)
    return GigaamPreprocessor
