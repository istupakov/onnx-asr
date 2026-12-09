"""LogMelSpectrogram feature extractor for Kaldi models."""

from typing import Any, Literal, no_type_check

import numpy as np
from onnxscript import FLOAT, INT64, OnnxFunction, script
from onnxscript import opset17 as op

from preprocessors import onnx_asr_opset
from preprocessors.fbanks import melscale_fbanks
from preprocessors.stft import conv_power_spectrogram, fourier_coefficients, stft_conv_weights

sample_rate = 16_000
n_fft = 512
win_length = 400
hop_length = 160
num_mel_bins = 80

snip_edges = False
dither = 0.0
remove_dc_offset = True
preemphasis_coefficient = 0.97

low_freq = 20
high_freq = -400

float_eps = float(np.finfo(np.float32).eps)

kaldi_mel_banks = melscale_fbanks(n_fft // 2 + 1, low_freq, high_freq, num_mel_bins, sample_rate, mel_scale="kaldi")
wespeaker_mel_banks = melscale_fbanks(n_fft // 2 + 1, low_freq, 0, num_mel_bins, sample_rate, mel_scale="kaldi")
povey_window = np.hanning(win_length).astype(np.float32) ** 0.85
wespeaker_window = np.hamming(win_length).astype(np.float32)

povey_spectrum = np.fft.rfft(povey_window, n_fft)
povey_spectrum = np.stack((povey_spectrum.real, povey_spectrum.imag), axis=-1).astype(np.float32)
wespeaker_spectrum = np.fft.rfft(wespeaker_window, n_fft)
wespeaker_spectrum = np.stack((wespeaker_spectrum.real, wespeaker_spectrum.imag), axis=-1).astype(np.float32)


@no_type_check
@script(onnx_asr_opset)
def symmetric_pad(waveforms: FLOAT["batch_size", "N"], waveforms_lens: INT64["batch_size"]):
    pad_left = op.Constant(value=win_length // 2 - hop_length // 2)
    pad_right = op.Constant(value=win_length // 2)

    waveforms = op.Concat(waveforms[:, pad_left - 1 :: -1], waveforms, axis=-1)
    waveforms = op.Pad(waveforms, pads=op.Constant(value=[0, 0, 0, win_length // 2]))

    indices_from = op.Unsqueeze(waveforms_lens, axes=[1]) + pad_left - op.Range(1, pad_right + 1, 1)
    indices_to = op.Unsqueeze(waveforms_lens, axes=[1]) + pad_left + op.Range(0, pad_right, 1)

    return op.ScatterElements(waveforms, indices_to, op.GatherElements(waveforms, indices_from, axis=1), axis=1)


def create_preprocessor(
    name: Literal["kaldi", "wespeaker", "firered"] = "kaldi", *, conv: bool = False
) -> OnnxFunction[..., Any]:
    """Create a Kaldi, WeSpeaker or FireRed feature extractor."""
    window = wespeaker_window if name == "wespeaker" else povey_window
    window_first = float(window[0])
    spectrum = wespeaker_spectrum if name == "wespeaker" else povey_spectrum
    conv_window = np.hamming(win_length) if name == "wespeaker" else np.hanning(win_length) ** 0.85
    coefficient = np.array(preemphasis_coefficient, dtype=np.float64)
    mel_banks = kaldi_mel_banks if name == "kaldi" else wespeaker_mel_banks
    snip = snip_edges if name == "kaldi" else True
    scale = 32768.0 if name == "firered" else 1.0
    length_offset = win_length if snip else -hop_length // 2
    frame_offset = 1 if snip else 0
    coefficients = fourier_coefficients(n_fft)

    @no_type_check
    @script(
        onnx_asr_opset,
        doc_string=f"LogMelSpectrogram feature extractor for {name} models "
        f"({num_mel_bins} mel bins, {'Conv' if conv else 'STFT'})",
        default_opset=op,
    )
    def KaldiPreprocessor(
        waveforms: FLOAT["batch_size", "N"], waveforms_lens: INT64["batch_size"]
    ) -> tuple[FLOAT["batch_size", "T", num_mel_bins], INT64["batch_size"]]:
        if scale != 1.0:
            waveforms = waveforms * scale
        if not snip:
            waveforms = symmetric_pad(waveforms, waveforms_lens)
        if dither != 0.0:
            waveforms = waveforms + op.RandomNormalLike(waveforms, scale=dither)
        if remove_dc_offset:
            # Center around one sample first to reduce cancellation for DC-heavy audio.
            waveforms = waveforms - waveforms[:, :1]
        if conv:
            weights = stft_conv_weights(conv_window, coefficients, coefficient, remove_dc_offset=remove_dc_offset)
            spectrogram = conv_power_spectrogram(waveforms, weights)
        else:
            if remove_dc_offset:
                means = op.Transpose(
                    op.AveragePool(op.Unsqueeze(waveforms, axes=[1]), kernel_shape=[win_length], strides=[hop_length]),
                    perm=[0, 2, 1],
                )
            emphasized = waveforms - preemphasis_coefficient * op.Pad(waveforms, pads=[0, 1, 0, -1], mode="edge")
            emphasized = op.Pad(emphasized, pads=op.Constant(value=[0, 0, 0, n_fft - win_length]))
            padded_window = op.Pad(window, pads=op.Constant(value=[0, n_fft - win_length]))
            image = op.STFT(emphasized, hop_length, padded_window)
            # Correct in complex space, before power, mel filtering and logarithms.
            if remove_dc_offset:
                image = image - op.Unsqueeze((1.0 - preemphasis_coefficient) * means, axes=[-1]) * spectrum
            # Global preemphasis uses the preceding frame's sample at each boundary.
            # Kaldi repeats the first sample instead. Povey has window[0] == 0;
            # Hamming needs this correction.
            samples = op.Squeeze(op.Shape(waveforms, start=1, end=2))
            first = waveforms[:, 0:samples:hop_length]
            previous = op.Pad(waveforms, pads=[0, 1, 0, -1], mode="edge")[:, 0:samples:hop_length]
            count = op.Squeeze(op.Shape(image, start=1, end=2))
            correction = preemphasis_coefficient * (previous[:, :count] - first[:, :count]) * window_first
            correction = op.Unsqueeze(correction, axes=[-1]) * op.CastLike(op.Constant(value=[1.0, 0.0]), image)
            image = image + op.Unsqueeze(correction, axes=[2])
            spectrogram = op.ReduceSumSquare(image, axes=[-1], keepdims=0)
        mel_spectrogram = op.MatMul(spectrogram, mel_banks)
        log_mel_spectrogram = op.Log(op.Clip(mel_spectrogram, min=float_eps))
        features_lens = (waveforms_lens - length_offset) / hop_length + frame_offset
        mask = op.Unsqueeze(
            op.Range(0, op.Squeeze(op.Shape(log_mel_spectrogram, start=1, end=2)), 1), axes=[0, 2]
        ) < op.Unsqueeze(features_lens, axes=[1, 2])
        features = op.Where(mask, log_mel_spectrogram, 0.0)
        return features, features_lens

    assert isinstance(KaldiPreprocessor, OnnxFunction)
    return KaldiPreprocessor
