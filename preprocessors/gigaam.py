"""LogMelSpectrogram feature extractor for GigaAM models."""

import numpy as np
from onnxscript import FLOAT, INT64, script
from onnxscript import opset17 as op

from preprocessors import onnx_asr_opset
from preprocessors.fbanks import melscale_fbanks
from preprocessors.stft import conv_power_spectrogram, stft_conv_weights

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

melscale_fbanks_v2 = melscale_fbanks(n_fft_v2 // 2 + 1, f_min, f_max, n_mels, sample_rate).astype(np.float32)
melscale_fbanks_v4 = melscale_fbanks(n_fft_v4 // 2 + 1, f_min, f_max, n_mels, sample_rate).astype(np.float32)

stft_conv_weights_v2 = stft_conv_weights(np.hanning(win_length_v2 + 1)[:-1].astype(np.float32))
stft_conv_weights_v4 = stft_conv_weights(np.hanning(win_length_v4 + 1)[:-1].astype(np.float32))


@script(onnx_asr_opset, doc_string="LogMelSpectrogram feature extractor for GigaAM v2 models")
def GigaamPreprocessorV2(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
) -> tuple[FLOAT["batch_size", n_mels, "T"], INT64["batch_size"]]:
    waveforms = op.Pad(
        waveforms,
        pads=op.Constant(value=[0, n_fft_v2 // 2, 0, n_fft_v2 // 2]),
        mode="reflect",
    )

    hann_window = op.HannWindow(win_length_v2)
    image = op.STFT(waveforms, hop_length, hann_window)
    spectrogram = op.ReduceSumSquare(image, axes=[-1], keepdims=0)

    mel_spectrogram = op.MatMul(spectrogram, melscale_fbanks_v2)
    log_mel_spectrogram = op.Log(op.Clip(mel_spectrogram, clamp_min, clamp_max))

    features_lens = waveforms_lens / hop_length + 1
    features = op.Transpose(log_mel_spectrogram, perm=[0, 2, 1])
    return features, features_lens


@script(onnx_asr_opset, doc_string="LogMelSpectrogram feature extractor for GigaAM v3/v4 models")
def GigaamPreprocessorV4(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
) -> tuple[FLOAT["batch_size", n_mels, "T"], INT64["batch_size"]]:
    hann_window = op.HannWindow(win_length_v4)
    image = op.STFT(waveforms, hop_length, hann_window)
    spectrogram = op.ReduceSumSquare(image, axes=[-1], keepdims=0)

    mel_spectrogram = op.MatMul(spectrogram, melscale_fbanks_v4)
    log_mel_spectrogram = op.Log(op.Clip(mel_spectrogram, clamp_min, clamp_max))

    features_lens = (waveforms_lens - win_length_v4) / hop_length + 1
    features = op.Transpose(log_mel_spectrogram, perm=[0, 2, 1])
    return features, features_lens


@script(onnx_asr_opset, doc_string="LogMelSpectrogram feature extractor for GigaAM v2 models (Conv-based STFT)")
def GigaamPreprocessorV2Conv(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
) -> tuple[FLOAT["batch_size", n_mels, "T"], INT64["batch_size"]]:
    waveforms = op.Pad(
        waveforms,
        pads=op.Constant(value=[0, n_fft_v2 // 2, 0, n_fft_v2 // 2]),
        mode="reflect",
    )

    spectrogram = conv_power_spectrogram(waveforms, stft_conv_weights_v2)

    mel_spectrogram = op.MatMul(spectrogram, melscale_fbanks_v2)
    log_mel_spectrogram = op.Log(op.Clip(mel_spectrogram, clamp_min, clamp_max))

    features_lens = waveforms_lens / hop_length + 1
    features = op.Transpose(log_mel_spectrogram, perm=[0, 2, 1])
    return features, features_lens


@script(onnx_asr_opset, doc_string="LogMelSpectrogram feature extractor for GigaAM v3/v4 models (Conv-based STFT)")
def GigaamPreprocessorV4Conv(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
) -> tuple[FLOAT["batch_size", n_mels, "T"], INT64["batch_size"]]:
    spectrogram = conv_power_spectrogram(waveforms, stft_conv_weights_v4)

    mel_spectrogram = op.MatMul(spectrogram, melscale_fbanks_v4)
    log_mel_spectrogram = op.Log(op.Clip(mel_spectrogram, clamp_min, clamp_max))

    features_lens = (waveforms_lens - win_length_v4) / hop_length + 1
    features = op.Transpose(log_mel_spectrogram, perm=[0, 2, 1])
    return features, features_lens
