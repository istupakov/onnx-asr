"""LogMelSpectrogram feature extractor for Nemo models."""

from typing import Any, Literal, no_type_check

import numpy as np
from onnxscript import FLOAT, INT64, OnnxFunction, script
from onnxscript import opset17 as op

from preprocessors import onnx_asr_opset
from preprocessors.fbanks import melscale_fbanks
from preprocessors.stft import conv_power_spectrogram, fourier_coefficients, stft_conv_weights

sample_rate = 16_000
n_fft = 512
win_length64 = 320
win_length = 400
hop_length = 160
preemph = 0.97

log_zero_guard_value = float(2**-24)

melscale_fbanks64 = melscale_fbanks(n_fft // 2 + 1, 0, sample_rate // 2, 64, sample_rate, "slaney", "slaney")
melscale_fbanks80 = melscale_fbanks(n_fft // 2 + 1, 0, sample_rate // 2, 80, sample_rate, "slaney", "slaney")
melscale_fbanks128 = melscale_fbanks(n_fft // 2 + 1, 0, sample_rate // 2, 128, sample_rate, "slaney", "slaney")


def create_preprocessor(
    n_mels: Literal[64, 80, 128], *, conv: bool = False, vad: bool = False
) -> OnnxFunction[..., Any]:
    """Create a NeMo ASR or VAD feature extractor."""
    filters = {64: melscale_fbanks64, 80: melscale_fbanks80, 128: melscale_fbanks128}[n_mels]
    window_length = win_length64 if n_mels == 64 else win_length
    window_pad = (n_fft - window_length) // 2
    window = np.pad(np.hanning(window_length), (window_pad, window_pad)).astype(np.float32).astype(np.float64)
    description = "NeMo VAD" if vad else "NeMo ASR"
    coefficients = fourier_coefficients(n_fft)

    @no_type_check
    @script(
        onnx_asr_opset,
        doc_string=f"LogMelSpectrogram feature extractor for {description} "
        f"({n_mels} mel bins, {'Conv' if conv else 'STFT'})",
        default_opset=op,
    )
    def NemoPreprocessor(
        waveforms: FLOAT["batch_size", "N"], waveforms_lens: INT64["batch_size"]
    ) -> tuple[FLOAT["batch_size", filters.shape[1], "T"], INT64["batch_size"]]:
        if preemph != 0.0:
            timemask = op.Range(0, op.Squeeze(op.Shape(waveforms, start=1, end=2)), 1) < op.Unsqueeze(
                waveforms_lens, axes=[1]
            )
            waveforms = op.Concat(waveforms[:, :1], waveforms[:, 1:] - preemph * waveforms[:, :-1], axis=-1)
            waveforms = op.Where(timemask, waveforms, 0.0)
        waveforms = op.Pad(waveforms, pads=op.Constant(value=[0, n_fft // 2, 0, n_fft // 2]))
        if conv:
            weights = stft_conv_weights(window, coefficients, 0.0, remove_dc_offset=False)
            spectrogram = conv_power_spectrogram(waveforms, weights)
        else:
            hann_window = op.Pad(
                op.HannWindow(window_length, periodic=0),
                pads=op.Constant(value=[window_pad, window_pad]),
            )
            image = op.STFT(op.Unsqueeze(waveforms, axes=[-1]), hop_length, hann_window)
            spectrogram = op.ReduceSumSquare(image, axes=[-1], keepdims=0)
        mel_spectrogram = op.MatMul(spectrogram, filters)
        log_mel_spectrogram = op.Log(mel_spectrogram + log_zero_guard_value)
        raw_features = op.Transpose(log_mel_spectrogram, perm=[0, 2, 1])
        features_lens = waveforms_lens / hop_length
        frames = op.Squeeze(op.Shape(raw_features, start=2, end=3))
        lens_3d = op.Unsqueeze(features_lens, axes=[1, 2])
        mask = op.Range(0, frames, 1) < lens_3d
        if vad:
            masked_features = op.Where(mask, raw_features, 0.0)
            features = op.Pad(
                masked_features, pads=op.Concat(op.Constant(value=[0, 0, 0, 0, 0]), op.Reshape(frames % 2, [1]), axis=0)
            )
        else:
            lens_3d = op.CastLike(lens_3d, raw_features)
            mean = op.ReduceSum(op.Where(mask, raw_features, 0.0), axes=[-1], keepdims=1) / lens_3d
            var = op.ReduceSumSquare(op.Where(mask, raw_features - mean, 0.0), axes=[-1], keepdims=1) / (lens_3d - 1)
            features = op.Where(mask, (raw_features - mean) / (op.Sqrt(var) + 1e-5), 0.0)
        return features, features_lens

    assert isinstance(NemoPreprocessor, OnnxFunction)
    return NemoPreprocessor
