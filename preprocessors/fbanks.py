"""Filterbank generation for Mel spectrograms."""

from typing import Literal, cast

import numpy as np
import numpy.typing as npt

_FloatArray = npt.NDArray[np.float32 | np.float64]


def _linspace(start: float, stop: float, num: int) -> npt.NDArray[np.float32]:
    """Match the float32 CPU torch.linspace grid, without depending on Torch."""
    start, stop = float(np.float32(start)), float(np.float32(stop))
    if num <= 1:
        return np.linspace(start, stop, num, dtype=np.float32)

    step = float(np.float32((stop - start) / (num - 1)))
    indices = np.arange(num, dtype=np.float64)
    # Torch computes from both endpoints. Float64 intermediates reproduce a
    # fused multiply-add followed by a single rounding to float32.
    left = start + step * indices
    right = stop - step * (num - indices - 1)
    return np.where(indices < num // 2, left, right).astype(np.float32)


def _hz_to_mel(freq: float | _FloatArray, mel_scale: Literal["htk", "kaldi", "slaney"]) -> np.float64 | _FloatArray:
    if mel_scale == "htk":
        return 2595 * np.log10(1.0 + freq / 700.0)
    if mel_scale == "kaldi":
        return 1127 * np.log(1.0 + freq / 700.0)
    return np.where(
        freq < 1000, 3 * freq / 200.0, 15 + 27 * np.log(freq / 1000.0 + np.finfo(np.float32).eps) / np.log(6.4)
    )


def _mel_to_hz(mels: _FloatArray, mel_scale: Literal["htk", "slaney"]) -> _FloatArray:
    if mel_scale == "htk":
        return cast("_FloatArray", 700 * (np.pow(10.0, mels / 2595.0) - 1.0))
    return np.where(mels < 15, 200 * mels / 3.0, 1000 * np.pow(6.4, ((mels - 15) / 27.0)))


def melscale_fbanks(
    n_freqs: int,
    f_min: float,
    f_max: float,
    n_mels: int,
    sample_rate: int,
    norm: Literal["slaney"] | None = None,
    mel_scale: Literal["htk", "slaney", "kaldi"] = "htk",
) -> npt.NDArray[np.float32]:
    """Create triangular Mel filters for a linear-frequency spectrogram."""
    if f_max <= 0.0:
        f_max += sample_rate / 2

    all_freqs = _linspace(0, sample_rate // 2, n_freqs)
    m_min = _hz_to_mel(f_min, mel_scale=mel_scale)
    m_max = _hz_to_mel(f_max, mel_scale=mel_scale)

    m_pts: _FloatArray = _linspace(float(m_min), float(m_max), n_mels + 2)
    if mel_scale == "kaldi":
        mel = np.asarray(_hz_to_mel(all_freqs, mel_scale=mel_scale))
    else:
        mel = all_freqs
        m_pts = _mel_to_hz(m_pts, mel_scale=mel_scale)

    up_slopes = (mel[:, None] - m_pts[:-2]) / (m_pts[1:-1] - m_pts[:-2])
    down_slopes = (m_pts[2:] - mel[:, None]) / (m_pts[2:] - m_pts[1:-1])
    fb = np.maximum(0.0, np.minimum(up_slopes, down_slopes))

    if norm == "slaney":
        fb *= 2.0 / (m_pts[2:] - m_pts[:-2])

    return fb


def ten_melscale_fbanks(n_fft: int, n_mels: int, sample_rate: int) -> npt.NDArray[np.float32]:
    """Create TEN VAD's HTK Mel filters with vertices quantized to FFT bins."""
    mel_points = np.linspace(0, 2595 * np.log10(1 + sample_rate / 2 / 700), n_mels + 2)
    bins = np.floor((n_fft + 1) * 700 * (10 ** (mel_points / 2595) - 1) / sample_rate).astype(np.int64)
    filters = np.zeros((n_fft // 2 + 1, n_mels), dtype=np.float32)
    for index, (left, center, right) in enumerate(zip(bins[:-2], bins[1:-1], bins[2:], strict=True)):
        filters[left:center, index] = np.arange(center - left) / (center - left)
        filters[center:right, index] = np.arange(right - center, 0, -1) / (right - center)
    return filters
