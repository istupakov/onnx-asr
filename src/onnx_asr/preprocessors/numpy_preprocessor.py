"""ASR preprocessor implementations in NumPy."""

from __future__ import annotations

from importlib.resources import as_file, files

import numpy as np
import numpy.typing as npt

import onnx_asr.preprocessors
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.utils import ModelNotSupportedError


class _NumpyPreprocessor:
    def __init__(self, name: str):
        """Create preprocessor.

        Args:
            name: Preprocessor name.

        """
        with (
            as_file(files(onnx_asr.preprocessors).joinpath("data").joinpath("fbanks.npz")) as file,
            np.load(file) as data,
        ):
            self._melscale_fbanks = data[name]


class GigaamPreprocessorNumpy(_NumpyPreprocessor):
    """GigaAM preprocessor implementation in NumPy."""

    _sample_rate = 16_000
    _hop_length = _sample_rate // 100
    _clamp_min = 1e-9
    _clamp_max = 1e9

    def __init__(self, name: str):  # noqa: D107
        assert name in ("gigaam_v2", "gigaam_v4")
        super().__init__(name)
        self._v2 = name == "gigaam_v2"
        self._n_fft = self._sample_rate // (40 if self._v2 else 50)
        self._window = np.hanning(self._n_fft + 1)[:-1].astype(np.float32)

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        if self._v2:
            waveforms = np.pad(waveforms, ((0, 0), (self._n_fft // 2, self._n_fft // 2)), mode="reflect")

        strided_input = np.lib.stride_tricks.sliding_window_view(waveforms, self._n_fft, axis=1)[:, :: self._hop_length]
        strided_input = strided_input * self._window
        spectrum = np.abs(np.fft.rfft(strided_input, self._n_fft)).astype(np.float32) ** 2

        mel_energies = np.matmul(spectrum, self._melscale_fbanks)

        return np.log(np.clip(mel_energies, self._clamp_min, self._clamp_max)).transpose(0, 2, 1), (
            waveforms_lens - (0 if self._v2 else self._n_fft)
        ) // self._hop_length + 1


class KaldiPreprocessorNumpy(_NumpyPreprocessor):
    """Kaldi preprocessor implementation with NumPy."""

    _n_fft = 512
    _win_length = 400
    _hop_length = 160
    _dither = 0.0
    _remove_dc_offset = True
    _preemphasis_coefficient = 0.97
    _float_eps = float(np.finfo(np.float32).eps)

    def __init__(self, name: str):  # noqa: D107
        assert name in ("kaldi_vosk", "kaldi_hamming", "kaldi_povey")
        super().__init__("kaldi_vosk" if name == "kaldi_vosk" else "kaldi_full_band")
        self._snip_edges = name != "kaldi_vosk"
        self._window = (
            np.hamming(self._win_length).astype(np.float32)
            if name == "kaldi_hamming"
            else np.hanning(self._win_length).astype(np.float32) ** 0.85
        )

    def _symmetric_pad(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.float32]:
        pad_left = self._win_length // 2 - self._hop_length // 2
        pad_right = self._win_length // 2
        res = np.pad(waveforms, ((0, 0), (pad_left, pad_right)), mode="symmetric")
        if waveforms.shape[0] == 1:
            return res

        for i in range(waveforms.shape[0]):
            tail = res[i, pad_left + waveforms_lens[i] :]
            tail[:pad_right] = waveforms[i, waveforms_lens[i] - pad_right : waveforms_lens[i]][::-1]
            tail[pad_right:] = 0
        return res

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        if not self._snip_edges:
            waveforms = self._symmetric_pad(waveforms, waveforms_lens)
            features_lens = (waveforms_lens + self._hop_length // 2) // self._hop_length
        else:
            features_lens = 1 + (waveforms_lens - self._win_length) // self._hop_length

        strided_input = np.lib.stride_tricks.sliding_window_view(waveforms, self._win_length, axis=1)[
            :, :: self._hop_length
        ]

        if self._dither != 0.0:
            rng = np.random.default_rng()
            strided_input = strided_input + self._dither * rng.standard_normal(strided_input.shape).astype(np.float32)

        if self._remove_dc_offset:
            strided_input = strided_input - np.mean(strided_input, axis=-1, keepdims=True)

        if self._preemphasis_coefficient != 0.0:
            offset_strided_input = np.pad(strided_input, ((0, 0), (0, 0), (1, 0)), mode="edge")
            strided_input = strided_input - self._preemphasis_coefficient * offset_strided_input[..., :-1]

        strided_input = strided_input * self._window
        spectrum = np.abs(np.fft.rfft(strided_input, self._n_fft)).astype(np.float32) ** 2
        mel_energies = np.matmul(spectrum, self._melscale_fbanks)

        features = np.log(np.maximum(mel_energies, np.finfo(np.float32).eps))
        if features.shape[0] > 0:
            features[np.arange(features.shape[1]) >= features_lens[:, None]] = 0

        return features, features_lens


class NemoPreprocessorNumpy(_NumpyPreprocessor):
    """Nemo preprocessor implementation with NumPy."""

    _n_fft = 512
    _win_length = 400
    _hop_length = 160
    _preemph = 0.97
    _log_zero_guard_value = float(2**-24)

    def __init__(self, name: str):  # noqa: D107
        assert name.startswith("nemo")
        super().__init__(name.removesuffix("_vad"))
        self._normalize = not name.endswith("_vad")
        if name == "nemo64":
            self._win_length = 320

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        if self._preemph != 0.0:
            waveforms = waveforms - self._preemph * np.pad(waveforms, ((0, 0), (1, 0)))[:, :-1]
            waveforms[np.arange(waveforms.shape[-1]) >= waveforms_lens[:, None]] = 0

        waveforms = np.pad(waveforms, ((0, 0), (self._n_fft // 2, self._n_fft // 2)))
        strided_input = np.lib.stride_tricks.sliding_window_view(waveforms, self._n_fft, axis=1)[:, :: self._hop_length]
        strided_input = strided_input * np.pad(
            np.hanning(self._win_length), ((self._n_fft - self._win_length) // 2, (self._n_fft - self._win_length) // 2)
        )
        spectrogram = np.abs(np.fft.rfft(strided_input, self._n_fft)).astype(np.float32) ** 2
        mel_spectrogram = np.matmul(spectrogram, self._melscale_fbanks)
        log_mel_spectrogram = np.log(mel_spectrogram + self._log_zero_guard_value)

        features_lens = waveforms_lens // self._hop_length
        mask = np.arange(log_mel_spectrogram.shape[1])[None, :, None] < features_lens[:, None, None]
        if not self._normalize:
            features = np.where(mask, log_mel_spectrogram, 0.0)
            features = np.pad(features, ((0, 0), (0, features.shape[1] % 2), (0, 0)))
            return features.transpose(0, 2, 1), features_lens
        mean = np.divide(
            np.where(mask, log_mel_spectrogram, 0.0).sum(axis=1, keepdims=True),
            features_lens[:, None, None],
            dtype=np.float32,
        )
        var = np.divide(
            np.where(mask, (log_mel_spectrogram - mean) ** 2, 0.0).sum(axis=1, keepdims=True),
            features_lens[:, None, None] - 1,
            dtype=np.float32,
        )
        features = np.where(mask, (log_mel_spectrogram - mean) / (np.sqrt(var) + 1e-5), 0.0)
        return features.transpose(0, 2, 1), features_lens


class TenPreprocessorNumpy(_NumpyPreprocessor):
    """Causal TEN VAD log-Mel features without model-specific normalization."""

    _n_fft = 1024
    _win_length = 768
    _hop_length = 256
    _preemph = np.float32(0.97)
    _log_zero_guard_value = 1e-20

    def __init__(self, name: str):  # noqa: D107
        assert name == "ten"
        super().__init__(name)
        self._window = np.hanning(self._win_length + 1)[:-1].astype(np.float32)

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to causal features, padding the last partial hop."""
        waveforms = np.where(np.arange(waveforms.shape[1]) < waveforms_lens[:, None], waveforms, 0.0)
        tail = (-waveforms.shape[1]) % self._hop_length
        waveforms = np.pad(waveforms, ((0, 0), (0, tail)))
        waveforms = waveforms - self._preemph * np.pad(waveforms, ((0, 0), (1, 0)))[:, :-1]
        waveforms = np.pad(waveforms, ((0, 0), (self._win_length - self._hop_length, 0)))
        frames = np.lib.stride_tricks.sliding_window_view(waveforms, self._win_length, axis=1)[:, :: self._hop_length]
        spectrum = np.abs(np.fft.rfft(frames * self._window, self._n_fft)).astype(np.float32) ** 2
        log_mel_spectrogram = np.log(np.matmul(spectrum, self._melscale_fbanks) + self._log_zero_guard_value)
        features_lens = (waveforms_lens + self._hop_length - 1) // self._hop_length
        mask = np.arange(log_mel_spectrogram.shape[1]) < features_lens[:, None]
        return np.where(mask[:, :, None], log_mel_spectrogram, 0.0).transpose(0, 2, 1), features_lens


class WhisperPreprocessorNumpy(_NumpyPreprocessor):
    """Whisper preprocessor implementation with NumPy."""

    _sample_rate = 16_000
    _chunk_length = 30
    _n_fft = 400
    _win_length = 400
    _hop_length = 160
    _clamp_min = 1e-10

    def __init__(self, name: str):  # noqa: D107
        assert name.startswith("whisper")
        super().__init__(name)

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        waveforms = waveforms[:, : self._chunk_length * self._sample_rate]
        waveforms = np.pad(waveforms, ((0, 0), (0, self._chunk_length * self._sample_rate - waveforms.shape[-1])))
        return self._log_mel(waveforms), np.full_like(
            waveforms_lens, self._chunk_length * self._sample_rate // self._hop_length
        )

    def _log_mel(self, waveforms: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        waveforms = np.pad(waveforms, ((0, 0), (self._n_fft // 2, self._n_fft // 2)), mode="reflect")

        strided_input = np.lib.stride_tricks.sliding_window_view(waveforms, self._win_length, axis=1)[
            :, :: self._hop_length
        ]
        strided_input = strided_input * np.hanning(self._win_length + 1)[:-1].astype(np.float32)
        spectrum = np.abs(np.fft.rfft(strided_input, self._n_fft)[:, :-1]).astype(np.float32) ** 2

        mel_spectrogram = np.matmul(spectrum, self._melscale_fbanks)
        log_mel_spectrogram = np.log10(np.maximum(mel_spectrogram, self._clamp_min))
        peak = log_mel_spectrogram.max(axis=(1, 2), keepdims=True)
        features: npt.NDArray[np.float32] = (np.maximum(log_mel_spectrogram, peak - 8.0) + 4.0) / 4.0
        return features.transpose(0, 2, 1)


class QwenPreprocessorNumpy(WhisperPreprocessorNumpy):
    """Qwen3-ASR log-Mel features with independent recording boundaries."""

    _min_samples = 8_000
    _window_frames = 100

    def __init__(self) -> None:  # noqa: D107
        super().__init__("whisper128")

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Reflect each recording before padding its features to full CNN windows."""
        lengths = np.maximum(waveforms_lens, self._min_samples) // self._hop_length
        frames = max(waveforms.shape[1], self._min_samples) // self._hop_length
        width = frames + (-frames % self._window_frames)
        features = np.zeros((len(waveforms), 128, width), dtype=np.float32)
        for i, length in enumerate(waveforms_lens):
            audio = waveforms[i, :length]
            if length < self._min_samples:
                audio = np.pad(audio, (0, self._min_samples - length))
            features[i, :, : lengths[i]] = self._log_mel(audio[None])[0]
        return features, lengths


def create_numpy_preprocessor(name: str) -> Preprocessor:
    """Create a NumPy feature extractor by model family."""
    match name:
        case _ if name.startswith("gigaam"):
            return GigaamPreprocessorNumpy(name)
        case _ if name.startswith("kaldi"):
            return KaldiPreprocessorNumpy(name)
        case _ if name.startswith("nemo"):
            return NemoPreprocessorNumpy(name)
        case "qwen":
            return QwenPreprocessorNumpy()
        case "ten":
            return TenPreprocessorNumpy(name)
        case _ if name.startswith("whisper"):
            return WhisperPreprocessorNumpy(name)
        case _:
            raise ModelNotSupportedError(name)
