"""STFT computed as a fixed 1d convolution.

As of ONNX Runtime 1.32.0, the CUDA execution provider has no STFT kernel,
so STFT nodes fall back to CPU when using that provider. See:
https://github.com/microsoft/onnxruntime/blob/v1.32.0/docs/OperatorKernels.md

The discrete Fourier transform can instead be written as a 1d convolution
with a fixed kernel (the cos/sin Fourier basis multiplied by the analysis
window). This keeps the transform on GPU without requiring an STFT kernel.
"""

from collections.abc import Sequence
from typing import no_type_check

import numpy as np
import numpy.typing as npt
from onnxscript import DOUBLE, FLOAT, script
from onnxscript import opset17 as op

from preprocessors import onnx_asr_opset


def fourier_coefficients(n_fft: int) -> npt.NDArray[np.float64]:
    """Tabulate one period in FP64; ONNX Runtime < 1.29 lacks a CPU FP64 Cos kernel."""
    angles = 2 * np.pi * np.arange(n_fft) / n_fft
    return np.stack((np.cos(angles), -np.sin(angles)))


@no_type_check
@script(onnx_asr_opset)
def stft_conv_weights(
    window: DOUBLE["kernel_size"],
    coefficients: DOUBLE[2, "n_fft"],
    preemphasis_coefficient: DOUBLE,
    remove_dc_offset: bool,
) -> FLOAT["channels", 1, "kernel_size"]:
    """Generate a windowed Fourier kernel in FP64, then cast to FP32.

    Keep the large intermediate tensors unfolded at build time so ONNX Runtime
    can generate and constant-fold the kernel when creating a session.
    """
    n_fft = op.Squeeze(op.Shape(coefficients, start=1, end=2))
    frequencies = op.Range(0, n_fft / 2 + 1, 1)
    samples = op.Range(0, op.Squeeze(op.Shape(window)), 1)
    indices = (op.Unsqueeze(frequencies, axes=[1]) * op.Unsqueeze(samples, axes=[0])) % n_fft
    basis = op.Flatten(op.Gather(coefficients, indices, axis=1), axis=2) * window
    weights = basis
    preemphasis_coefficient = op.Cast(preemphasis_coefficient, to=DOUBLE.dtype)
    if preemphasis_coefficient != op.Constant(value=np.array(0.0, dtype=np.float64)):
        weights = basis - preemphasis_coefficient * op.Pad(basis[:, 1:], pads=[0, 0, 0, 1])
        first = weights[:, :1] - preemphasis_coefficient * basis[:, :1]
        weights = op.Concat(first, weights[:, 1:], axis=1)
    if remove_dc_offset:
        weights = weights - op.ReduceMean(weights, axes=[1], keepdims=1)
    return op.Cast(op.Unsqueeze(weights, axes=[1]), to=FLOAT.dtype)


@no_type_check
@script(onnx_asr_opset)
def conv_power_spectrogram(
    waveforms: FLOAT["batch_size", "N"],
    conv_weights: FLOAT["channels", 1, "kernel_size"],
    strides: Sequence[int] = (160,),
):
    """Power spectrogram [batch_size, frames, n_bins] via a Conv-based STFT.

    Drop-in replacement for ``op.STFT`` followed by ``ReduceSumSquare`` over the
    real/imaginary axis. ``conv_weights`` is built by :func:`stft_conv_weights`.
    """
    image = op.Conv(op.Unsqueeze(waveforms, axes=[1]), conv_weights, strides=strides)
    n_bins = op.Shape(conv_weights, start=0, end=1) / 2
    shape = op.Concat(op.Constant(value=[0, 2]), n_bins, op.Constant(value=[-1]), axis=0)
    spectrogram = op.ReduceSumSquare(op.Reshape(image, shape), axes=[1], keepdims=0)
    return op.Transpose(spectrogram, perm=[0, 2, 1])
