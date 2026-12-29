"""LogMelSpectrogram feature extractor for Whisper models."""

from typing import Any, Literal, no_type_check

import numpy as np
from onnxscript import FLOAT, INT64, OnnxFunction, script
from onnxscript import opset17 as op

from preprocessors import onnx_asr_opset
from preprocessors.fbanks import melscale_fbanks
from preprocessors.stft import conv_power_spectrogram, fourier_coefficients, stft_conv_weights

chunk_length = 30
sample_rate = 16_000
n_fft = 400
win_length = 400
hop_length = 160

clamp_min = 1e-10
ln10 = 2.302585092994046

features_length = np.array([chunk_length * sample_rate // hop_length])
melscale_fbanks80 = melscale_fbanks(n_fft // 2 + 1, 0, sample_rate // 2, 80, sample_rate, "slaney", "slaney")
melscale_fbanks128 = melscale_fbanks(n_fft // 2 + 1, 0, sample_rate // 2, 128, sample_rate, "slaney", "slaney")


def create_preprocessor(n_mels: Literal[80, 128], *, conv: bool = False) -> OnnxFunction[..., Any]:
    """Create a Whisper feature extractor."""
    filters = melscale_fbanks80 if n_mels == 80 else melscale_fbanks128
    window = np.hanning(win_length + 1)[:-1].astype(np.float32).astype(np.float64)
    coefficients = fourier_coefficients(n_fft)

    @no_type_check
    @script(
        onnx_asr_opset,
        doc_string=f"LogMelSpectrogram feature extractor for Whisper models "
        f"({n_mels} mel bins, {'Conv' if conv else 'STFT'})",
        default_opset=op,
    )
    def WhisperPreprocessor(
        waveforms: FLOAT["batch_size", "N"], waveforms_lens: INT64["batch_size"]
    ) -> tuple[FLOAT["batch_size", filters.shape[1], "T"], INT64["batch_size"]]:
        waveforms = op.Pad(
            waveforms,
            pads=(chunk_length * sample_rate - op.Shape(waveforms, start=1, end=2)) * op.Constant(value=[0, 0, 0, 1]),
        )
        waveforms = op.Pad(waveforms, pads=op.Constant(value=[0, n_fft // 2, 0, n_fft // 2]), mode="reflect")
        if conv:
            weights = stft_conv_weights(window, coefficients, 0.0, remove_dc_offset=False)
            spectrogram = conv_power_spectrogram(waveforms, weights)[:, :-1]
        else:
            hann_window = op.HannWindow(win_length)
            image = op.STFT(op.Unsqueeze(waveforms, axes=[-1]), hop_length, hann_window)[:, :-1]
            spectrogram = op.ReduceSumSquare(image, axes=[-1], keepdims=0)
        mel_spectrogram = op.MatMul(spectrogram, filters)
        log_mel_spectrogram = op.Log(op.Clip(mel_spectrogram, clamp_min)) / ln10
        peak = op.ReduceMax(log_mel_spectrogram, axes=[1, 2], keepdims=1)
        log_mel_spectrogram = (op.Max(log_mel_spectrogram, peak - 8) + 4) / 4.0
        features = op.Transpose(log_mel_spectrogram, perm=[0, 2, 1])
        features_lens = op.ConstantOfShape(op.Shape(waveforms_lens), value=features_length)
        return features, features_lens

    assert isinstance(WhisperPreprocessor, OnnxFunction)
    return WhisperPreprocessor
