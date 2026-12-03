"""LogMelSpectrogram feature extractor for Nemo models."""

import numpy as np
from onnxscript import FLOAT, INT64, script
from onnxscript import opset17 as op

from preprocessors import onnx_asr_opset
from preprocessors.fbanks import melscale_fbanks
from preprocessors.stft import conv_power_spectrogram, stft_conv_weights

sample_rate = 16_000
n_fft = 512
win_length64 = 320
win_length = 400
hop_length = 160
preemph = 0.97

log_zero_guard_value = float(2**-24)

melscale_fbanks64 = melscale_fbanks(n_fft // 2 + 1, 0, sample_rate // 2, 64, sample_rate, "slaney", "slaney").astype(
    np.float32
)
melscale_fbanks80 = melscale_fbanks(n_fft // 2 + 1, 0, sample_rate // 2, 80, sample_rate, "slaney", "slaney").astype(
    np.float32
)
melscale_fbanks128 = melscale_fbanks(n_fft // 2 + 1, 0, sample_rate // 2, 128, sample_rate, "slaney", "slaney").astype(
    np.float32
)
stft_conv_weights_nemo64 = stft_conv_weights(
    np.pad(np.hanning(win_length64), ((n_fft - win_length64) // 2, (n_fft - win_length64) // 2)).astype(np.float32)
)
stft_conv_weights_nemo = stft_conv_weights(
    np.pad(np.hanning(win_length), (n_fft // 2 - win_length // 2, n_fft // 2 - win_length // 2)).astype(np.float32)
)


@script(onnx_asr_opset)
def normalize(x: FLOAT["batch_size", "M", "T"], lens: INT64["batch_size"]):
    lens_3d = op.Unsqueeze(lens, axes=[1, 2])
    mask = op.Range(0, op.Squeeze(op.Shape(x, start=2, end=3)), 1) < lens_3d
    lens_3d = op.CastLike(lens_3d, x)
    mean = op.ReduceSum(op.Where(mask, x, 0.0), axes=[-1], keepdims=1) / lens_3d
    var = op.ReduceSumSquare(op.Where(mask, x - mean, 0.0), axes=[-1], keepdims=1) / (lens_3d - 1)
    return op.Where(mask, (x - mean) / (op.Sqrt(var) + 1e-5), 0.0)


@script(onnx_asr_opset)
def nemo_preprocessor(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
    melscale_fbanks: FLOAT[n_fft // 2 + 1, "M"],
    window_length: INT64,
):
    if preemph != 0.0:
        timemask = op.Range(0, op.Squeeze(op.Shape(waveforms, start=1, end=2)), 1) < op.Unsqueeze(
            waveforms_lens, axes=[1]
        )
        waveforms = op.Concat(waveforms[:, :1], waveforms[:, 1:] - preemph * waveforms[:, :-1], axis=-1)
        waveforms = op.Where(timemask, waveforms, 0.0)

    waveforms = op.Pad(
        waveforms,
        pads=op.Constant(value=[0, n_fft // 2, 0, n_fft // 2]),
    )
    hann_window = op.Pad(
        op.HannWindow(window_length, periodic=0),
        pads=op.Expand((n_fft - window_length) / 2, [2]),
    )
    image = op.STFT(waveforms, hop_length, hann_window)
    spectrogram = op.ReduceSumSquare(image, axes=[-1], keepdims=0)

    mel_spectrogram = op.MatMul(spectrogram, melscale_fbanks)
    log_mel_spectrogram = op.Log(mel_spectrogram + log_zero_guard_value)

    features_lens = waveforms_lens / hop_length
    return normalize(op.Transpose(log_mel_spectrogram, perm=[0, 2, 1]), features_lens), features_lens


@script(onnx_asr_opset, doc_string="LogMelSpectrogram feature extractor for Nemo models", default_opset=op)
def NemoPreprocessor64(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
) -> tuple[FLOAT["batch_size", 64, "T"], INT64["batch_size"]]:
    features, features_lens = nemo_preprocessor(
        waveforms,
        waveforms_lens,
        melscale_fbanks64,
        win_length64,
    )
    return features, features_lens


@script(onnx_asr_opset, doc_string="LogMelSpectrogram feature extractor for Nemo models", default_opset=op)
def NemoPreprocessor80(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
) -> tuple[FLOAT["batch_size", 80, "T"], INT64["batch_size"]]:
    features, features_lens = nemo_preprocessor(
        waveforms,
        waveforms_lens,
        melscale_fbanks80,
        win_length,
    )
    return features, features_lens


@script(onnx_asr_opset, doc_string="LogMelSpectrogram feature extractor for Nemo models", default_opset=op)
def NemoPreprocessor128(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
) -> tuple[FLOAT["batch_size", 128, "T"], INT64["batch_size"]]:
    features, features_lens = nemo_preprocessor(
        waveforms,
        waveforms_lens,
        melscale_fbanks128,
        win_length,
    )
    return features, features_lens


@script(onnx_asr_opset)
def nemo_preprocessor_conv(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
    melscale_fbanks: FLOAT[n_fft // 2 + 1, "M"],
    conv_weights: FLOAT["channels", 1, n_fft],
):
    if preemph != 0.0:
        timemask = op.Range(0, op.Squeeze(op.Shape(waveforms, start=1, end=2)), 1) < op.Unsqueeze(
            waveforms_lens, axes=[1]
        )
        waveforms = op.Concat(waveforms[:, :1], waveforms[:, 1:] - preemph * waveforms[:, :-1], axis=-1)
        waveforms = op.Where(timemask, waveforms, 0.0)

    waveforms = op.Pad(
        waveforms,
        pads=op.Constant(value=[0, n_fft // 2, 0, n_fft // 2]),
    )
    spectrogram = conv_power_spectrogram(waveforms, conv_weights)

    mel_spectrogram = op.MatMul(spectrogram, melscale_fbanks)
    log_mel_spectrogram = op.Log(mel_spectrogram + log_zero_guard_value)

    features_lens = waveforms_lens / hop_length
    return normalize(op.Transpose(log_mel_spectrogram, perm=[0, 2, 1]), features_lens), features_lens


@script(
    onnx_asr_opset, doc_string="LogMelSpectrogram feature extractor for Nemo models (Conv-based STFT)", default_opset=op
)
def NemoPreprocessor64Conv(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
) -> tuple[FLOAT["batch_size", 64, "T"], INT64["batch_size"]]:
    features, features_lens = nemo_preprocessor_conv(
        waveforms,
        waveforms_lens,
        melscale_fbanks64,
        stft_conv_weights_nemo64,
    )
    return features, features_lens


@script(
    onnx_asr_opset, doc_string="LogMelSpectrogram feature extractor for Nemo models (Conv-based STFT)", default_opset=op
)
def NemoPreprocessor80Conv(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
) -> tuple[FLOAT["batch_size", 80, "T"], INT64["batch_size"]]:
    features, features_lens = nemo_preprocessor_conv(
        waveforms,
        waveforms_lens,
        melscale_fbanks80,
        stft_conv_weights_nemo,
    )
    return features, features_lens


@script(
    onnx_asr_opset, doc_string="LogMelSpectrogram feature extractor for Nemo models (Conv-based STFT)", default_opset=op
)
def NemoPreprocessor128Conv(
    waveforms: FLOAT["batch_size", "N"],
    waveforms_lens: INT64["batch_size"],
) -> tuple[FLOAT["batch_size", 128, "T"], INT64["batch_size"]]:
    features, features_lens = nemo_preprocessor_conv(
        waveforms,
        waveforms_lens,
        melscale_fbanks128,
        stft_conv_weights_nemo,
    )
    return features, features_lens
