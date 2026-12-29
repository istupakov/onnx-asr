"""Causal log-Mel features for TEN VAD.

Pitch, fixed normalization and three-frame context belong to the VAD model.
"""

from typing import Any, no_type_check

import numpy as np
from onnxscript import FLOAT, INT64, OnnxFunction, script
from onnxscript import opset17 as op

from preprocessors import onnx_asr_opset
from preprocessors.fbanks import ten_melscale_fbanks
from preprocessors.stft import conv_power_spectrogram, fourier_coefficients, stft_conv_weights

sample_rate = 16_000
n_fft = 1024
win_length = 768
hop_length = 256
n_mels = 40
preemph = 0.97
# ONNX Script's add_0 rule treats a scalar 1e-20 as zero and removes the guard.
log_zero_guard_value = np.array([1e-20], dtype=np.float32)

melscale_fbanks = ten_melscale_fbanks(n_fft, n_mels, sample_rate)
window = np.hanning(win_length + 1)[:-1].astype(np.float32)
conv_window = window.astype(np.float64)


def create_preprocessor(*, conv: bool = False) -> OnnxFunction[..., Any]:
    """Create a TEN VAD log-Mel feature extractor."""
    coefficients = fourier_coefficients(n_fft)

    @no_type_check
    @script(
        onnx_asr_opset,
        doc_string=f"LogMelSpectrogram feature extractor for TEN VAD ({n_mels} mel bins, {'Conv' if conv else 'STFT'})",
        default_opset=op,
    )
    def TenPreprocessor(
        waveforms: FLOAT["batch_size", "N"], waveforms_lens: INT64["batch_size"]
    ) -> tuple[FLOAT["batch_size", n_mels, "T"], INT64["batch_size"]]:
        samples = op.Squeeze(op.Shape(waveforms, start=1, end=2))
        mask = op.Range(0, samples, 1) < op.Unsqueeze(waveforms_lens, axes=[1])
        waveforms = op.Where(mask, waveforms, 0.0)
        tail = (hop_length - samples % hop_length) % hop_length
        waveforms = op.Pad(waveforms, pads=op.Concat(op.Constant(value=[0, 0, 0]), op.Reshape(tail, [1]), axis=0))
        waveforms = waveforms - preemph * op.Pad(waveforms, pads=[0, 1, 0, -1])
        waveforms = op.Pad(waveforms, pads=op.Constant(value=[0, win_length - hop_length, 0, 0]))
        if conv:
            conv_weights = stft_conv_weights(conv_window, coefficients, 0.0, remove_dc_offset=False)
            spectrogram = conv_power_spectrogram(waveforms, conv_weights, strides=[hop_length])
        else:
            waveforms = op.Pad(waveforms, pads=op.Constant(value=[0, 0, 0, n_fft - win_length]))
            padded_window = op.Pad(window, pads=op.Constant(value=[0, n_fft - win_length]))
            image = op.STFT(op.Unsqueeze(waveforms, axes=[-1]), hop_length, padded_window)
            spectrogram = op.ReduceSumSquare(image, axes=[-1], keepdims=0)
        mel_spectrogram = op.MatMul(spectrogram, melscale_fbanks)
        log_mel_spectrogram = op.Log(mel_spectrogram + log_zero_guard_value)
        features_lens = (waveforms_lens + hop_length - 1) / hop_length
        frames = op.Squeeze(op.Shape(log_mel_spectrogram, start=1, end=2))
        mask = op.Range(0, frames, 1) < op.Unsqueeze(features_lens, axes=[1])
        features = op.Transpose(op.Where(op.Unsqueeze(mask, axes=[-1]), log_mel_spectrogram, 0.0), perm=[0, 2, 1])
        return features, features_lens

    assert isinstance(TenPreprocessor, OnnxFunction)
    return TenPreprocessor
