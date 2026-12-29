"""Log-Mel feature extractor for Qwen3-ASR."""

from typing import Any, no_type_check

import numpy as np
from onnxscript import FLOAT, INT64, OnnxFunction, script
from onnxscript import opset17 as op

from preprocessors import onnx_asr_opset
from preprocessors.stft import conv_power_spectrogram, fourier_coefficients, stft_conv_weights
from preprocessors.whisper import clamp_min, hop_length, ln10, melscale_fbanks128, n_fft, sample_rate

min_samples = sample_rate // 2
window_frames = 100


@no_type_check
@script(onnx_asr_opset)
def reflect_pad(waveforms: FLOAT["batch_size", "N"], lengths: INT64["batch_size"]):
    # Omitting the last centered STFT frame saves one hop of right padding.
    left = op.Constant(value=n_fft // 2)
    right = op.Constant(value=n_fft // 2 - hop_length)
    waveforms = op.Concat(waveforms[:, left:0:-1], waveforms, axis=1)
    waveforms = op.Pad(waveforms, pads=op.Constant(value=[0, 0, 0, n_fft // 2 - hop_length]))
    end = op.Unsqueeze(lengths, axes=[1]) + left
    offset = op.Range(0, right, 1)
    # Reflect skips the endpoint, unlike Kaldi's symmetric padding.
    tail = op.GatherElements(waveforms, end - 2 - offset, axis=1)
    return op.ScatterElements(waveforms, end + offset, tail, axis=1)


def create_preprocessor(*, conv: bool = False) -> OnnxFunction[..., Any]:
    """Create a Qwen3-ASR feature extractor with per-recording reflection."""
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32).astype(np.float64)
    coefficients = fourier_coefficients(n_fft)

    @no_type_check
    @script(
        onnx_asr_opset,
        doc_string=f"Qwen3-ASR log-Mel feature extractor ({'Conv' if conv else 'STFT'})",
        default_opset=op,
    )
    def QwenPreprocessor(
        waveforms: FLOAT["batch_size", "N"], waveforms_lens: INT64["batch_size"]
    ) -> tuple[FLOAT["batch_size", 128, "T"], INT64["batch_size"]]:
        width = op.Shape(waveforms, start=1)
        valid = op.Range(0, op.Squeeze(width), 1) < op.Unsqueeze(waveforms_lens, axes=[1])
        waveforms = op.Where(valid, waveforms, 0.0)
        extra = op.Max(min_samples - width, 0)
        waveforms = op.Pad(waveforms, pads=op.Concat(op.Constant(value=[0, 0, 0]), extra, axis=0))
        lengths = op.Max(waveforms_lens, min_samples)
        waveforms = reflect_pad(waveforms, lengths)
        if conv:
            weights = stft_conv_weights(window, coefficients, 0.0, remove_dc_offset=False)
            spectrogram = conv_power_spectrogram(waveforms, weights)
        else:
            image = op.STFT(op.Unsqueeze(waveforms, axes=[-1]), hop_length, op.HannWindow(n_fft))
            spectrogram = op.ReduceSumSquare(image, axes=[-1], keepdims=0)

        features_lens = lengths / hop_length
        frames = op.Shape(spectrogram, start=1, end=2)
        mask = op.Unsqueeze(op.Range(0, op.Squeeze(frames), 1) < op.Unsqueeze(features_lens, axes=[1]), axes=[2])
        mel = op.Where(mask, op.MatMul(spectrogram, melscale_fbanks128), 0.0)
        log_mel = op.Log(op.Clip(mel, clamp_min)) / ln10
        peak = op.ReduceMax(log_mel, axes=[1, 2], keepdims=1)
        normalized = (op.Max(log_mel, peak - 8) + 4) / 4.0
        masked = op.Transpose(op.Where(mask, normalized, 0.0), perm=[0, 2, 1])
        padding = (window_frames - frames % window_frames) % window_frames
        features = op.Pad(masked, pads=op.Concat(op.Constant(value=[0, 0, 0, 0, 0]), padding, axis=0))
        return features, features_lens

    assert isinstance(QwenPreprocessor, OnnxFunction)
    return QwenPreprocessor
