"""Utils for ASR."""

import codecs
import sys
import wave
from collections.abc import Iterable, Iterator, Sequence
from itertools import groupby, islice
from operator import itemgetter
from pathlib import Path
from typing import Literal, TypeGuard, cast, get_args

import numpy as np
import numpy.typing as npt

SampleRates = Literal[8_000, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000]
"""Supported sample rates."""


def read_vocab(path: Path) -> Iterator[tuple[int, str]]:
    """Yield token IDs and raw token strings from vocab.txt."""
    with path.open("rt", encoding="utf-8") as f:
        for line in f:
            token, index = line.rstrip("\n").split(" ")
            yield int(index), token


def decode_byte_vocab(vocab: Iterable[tuple[int, str]]) -> dict[int, bytes]:
    """Convert GPT-2 byte-level BPE tokens to their original bytes."""
    codes = [*range(33, 127), *range(161, 173), *range(174, 256)]
    decoder = {chr(i): i for i in codes}
    missing = (i for i in range(256) if chr(i) not in decoder)
    decoder.update((chr(i), b) for i, b in enumerate(missing, 256))
    return {i: bytes(decoder[c] for c in token) for i, token in vocab}


def decode_utf8(pieces: Sequence[bytes]) -> list[str]:
    """Decode split UTF-8 characters while keeping one output entry per token."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    return [decoder.decode(piece, final=i == len(pieces) - 1) for i, piece in enumerate(pieces)]


def read_model_card(path: Path) -> dict[str, object]:
    """Read local Hugging Face model card metadata, or return an empty dict if unavailable."""
    try:
        from huggingface_hub import ModelCard  # noqa: PLC0415

        card = ModelCard(path.read_text(encoding="utf-8"), ignore_metadata_errors=True)
        return cast(dict[str, object], card.data.to_dict())  # type: ignore[no-untyped-call]
    except Exception:  # noqa: BLE001
        return {}


def is_supported_sample_rate(sample_rate: int) -> TypeGuard[SampleRates]:
    """Sample rate is supported."""
    return sample_rate in get_args(SampleRates)


def is_float16_array(x: object) -> TypeGuard[npt.NDArray[np.float16]]:
    """Numpy array is float16."""
    return isinstance(x, np.ndarray) and x.dtype == np.float16


def is_float32_array(x: object) -> TypeGuard[npt.NDArray[np.float32]]:
    """Numpy array is float32."""
    return isinstance(x, np.ndarray) and x.dtype == np.float32


def is_int32_array(x: object) -> TypeGuard[npt.NDArray[np.int32]]:
    """Numpy array is int32."""
    return isinstance(x, np.ndarray) and x.dtype == np.int32


def is_int64_array(x: object) -> TypeGuard[npt.NDArray[np.int64]]:
    """Numpy array is int64."""
    return isinstance(x, np.ndarray) and x.dtype == np.int64


class ModelLoadingError(Exception):
    """Model loading error."""


class ModelNotSupportedError(ModelLoadingError, ValueError):
    """Model not supported error."""

    def __init__(self, model: str):
        """Create error."""
        super().__init__(f"Model '{model}' not supported!")


class ModelPathNotDirectoryError(ModelLoadingError, NotADirectoryError):
    """Model path not a directory error."""

    def __init__(self, path: str | Path):
        """Create error."""
        super().__init__(f"The path '{path}' is not a directory.")


class ModelFileNotFoundError(ModelLoadingError, FileNotFoundError):
    """Model file not found error."""

    def __init__(self, filename: str | Path, path: str | Path):
        """Create error."""
        super().__init__(f"File '{filename}' not found in path '{path}'.")


class MoreThanOneModelFileFoundError(ModelLoadingError, OSError):
    """More than one model file found error."""

    def __init__(self, filename: str | Path, path: str | Path):
        """Create error."""
        super().__init__(f"Found more than 1 file '{filename}' in path '{path}'.")


class NoModelNameOrPathSpecifiedError(ModelLoadingError, ValueError):
    """No model name or path specified error."""

    def __init__(self) -> None:
        """Create error."""
        super().__init__("If the path is not specified, you must specify a specific model name.")


class InvalidModelTypeInConfigError(ModelLoadingError, ValueError):
    """Invalid model type in config error."""

    def __init__(self, model_type: str) -> None:
        """Create error."""
        super().__init__(f"Invalid model type '{model_type}' in config.json.")


class LanguageNotSupportedError(ValueError):
    """Language not supported by model error."""

    def __init__(self, language: str | list[str], languages: list[str] | None = None) -> None:
        """Create error."""
        codes = [language] if isinstance(language, str) else language
        message = f"Unsupported language code(s): {', '.join(repr(code) for code in codes)}."
        if languages is not None:
            message += f" Supported codes: {', '.join(languages)}."
        super().__init__(message)


class AudioTooShortError(ValueError):
    """An audio segment is shorter than the minimum ASR input duration."""

    def __init__(self, length: int, minimum: int, sample_rate: int) -> None:
        """Create error."""
        super().__init__(f"Audio duration ({length / sample_rate} s) is below the minimum ({minimum / sample_rate} s).")


class AudioTooLongError(ValueError):
    """An audio segment exceeds the model's input limit."""

    def __init__(self, length: int, limit: int, sample_rate: int) -> None:
        """Create error."""
        super().__init__(
            f"Audio duration ({length / sample_rate} s) exceeds the model limit ({limit / sample_rate} s). "
            "Use with_vad() to split the recording or provide shorter segments."
        )


class AudioLoadingError(ValueError):
    """Audio loading error."""


class SupportedOnlyMonoAudioError(AudioLoadingError):
    """Supported only mono audio error."""

    def __init__(self) -> None:
        """Create error."""
        super().__init__(
            "Supported only mono audio. Use the 'channel' parameter to select a channel or 'mean' to average channels."
        )


class WrongSampleRateError(AudioLoadingError):
    """Wrong sample rate error."""

    def __init__(self) -> None:
        """Create error."""
        super().__init__(f"Supported only {get_args(SampleRates)} sample rates.")


class WrongDataTypeError(AudioLoadingError):
    """Wrong data type error."""

    def __init__(self) -> None:
        """Create error."""
        super().__init__("Waveform must be a path (str or Path), a float32 NumPy array, or a list of these.")


def read_wav(filename: str) -> tuple[npt.NDArray[np.float32], int]:
    """Read a WAV file as float32 samples with shape (frames, channels) and return its sample rate.

    Supports integer PCM and, on Python 3.15 or later, 32- and 64-bit IEEE float WAV.
    """
    with wave.open(filename, mode="rb") as f:
        data = f.readframes(f.getnframes())
        if len(data) < f.getnframes() * f.getsampwidth() * f.getnchannels():
            msg = (
                f"Truncated WAV data: the header declares {f.getnframes()} frames "
                f"({f.getsampwidth() * f.getnchannels()} bytes each), "
                f"but the file holds only {len(data)} bytes of sample data."
            )
            raise AudioLoadingError(msg)
        if sys.version_info >= (3, 15) and f.getformat() == wave.WAVE_FORMAT_IEEE_FLOAT:
            sample_width = f.getsampwidth()
            if sample_width not in (4, 8):
                msg = f"Unsupported IEEE float WAV sample width: {sample_width} bytes"
                raise wave.Error(msg)
            samples = np.frombuffer(data, dtype=f"f{sample_width}")
            return samples.reshape(f.getnframes(), f.getnchannels()).astype(np.float32), f.getframerate()

        zero_value = 0
        if f.getsampwidth() == 1:
            buffer = np.frombuffer(data, dtype="u1")
            zero_value = 1
        elif f.getsampwidth() == 3:
            buffer = np.zeros((len(data) // 3, 4), dtype="V1")
            buffer[:, -3:] = np.frombuffer(data, dtype="V1").reshape(-1, f.getsampwidth())
            buffer = buffer.view(dtype="<i4")
        else:
            buffer = np.frombuffer(data, dtype=f"<i{f.getsampwidth()}")

        max_value = np.float32(2 ** (8 * buffer.itemsize - 1))
        return buffer.reshape(f.getnframes(), f.getnchannels()).astype(
            np.float32
        ) / max_value - zero_value, f.getframerate()


def _select_channel(
    waveform: npt.NDArray[np.float32], channel: int | Literal["mean"] | None
) -> npt.NDArray[np.float32]:
    if channel is not None:
        return waveform.mean(axis=-1) if channel == "mean" else waveform[:, channel]
    if waveform.shape[1] == 1:
        return waveform[:, 0]
    raise SupportedOnlyMonoAudioError


def _read_waveform(
    item: str | Path | npt.NDArray[np.float32],
    numpy_sample_rate: SampleRates,
    channel: int | Literal["mean"] | None,
) -> tuple[SampleRates, npt.NDArray[np.float32]]:
    if isinstance(item, (str, Path)):
        waveform, rate = read_wav(str(item))
    elif is_float32_array(item):
        waveform, rate = item, numpy_sample_rate
        # Without a channel selector, row vectors are also accepted as mono.
        if waveform.ndim > 2 or (waveform.ndim == 2 and channel is None):
            waveform = np.atleast_1d(waveform.squeeze())
    else:
        raise WrongDataTypeError
    if waveform.ndim != 1:
        waveform = _select_channel(waveform, channel)
    if not is_supported_sample_rate(rate):
        raise WrongSampleRateError
    return rate, waveform


def read_wav_files(
    waveforms: npt.NDArray[np.float32] | str | Path | list[npt.NDArray[np.float32] | str | Path],
    numpy_sample_rate: SampleRates = 16_000,
    channel: int | Literal["mean"] | None = None,
    *,
    batch_size: int | None = None,
) -> Iterator[tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], SampleRates]]:
    """Yield padded batches, splitting on sample-rate changes or at batch_size recordings."""
    if batch_size is not None and batch_size <= 0:
        msg = "The number of recordings per batch must be positive."
        raise ValueError(msg)

    inputs = waveforms if isinstance(waveforms, list) else [waveforms]
    recordings = (_read_waveform(item, numpy_sample_rate, channel) for item in inputs)

    def batches() -> Iterator[tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], SampleRates]]:
        for rate, group in groupby(recordings, key=itemgetter(0)):
            rows = (waveform for _, waveform in group)
            while batch := list(islice(rows, batch_size)):
                yield *pad_list(batch), rate

    return batches()


def pad_list(arrays: list[npt.NDArray[np.float32]]) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Pad list of Numpy arrays to common length."""
    lens = np.array([array.shape[0] for array in arrays], dtype=np.int64)

    result = np.zeros((len(arrays), lens.max()), dtype=np.float32)
    for i, x in enumerate(arrays):
        result[i, : x.shape[0]] = x[: min(x.shape[0], result.shape[1])]

    return result, lens


def log_softmax(logits: npt.NDArray[np.float32], axis: int | None = None) -> npt.NDArray[np.float32]:
    """Calculate logarithm of softmax."""
    tmp = logits - np.max(logits, axis=axis, keepdims=True)
    tmp -= np.log(np.sum(np.exp(tmp), axis=axis, keepdims=True))
    return cast(npt.NDArray[np.float32], tmp)
