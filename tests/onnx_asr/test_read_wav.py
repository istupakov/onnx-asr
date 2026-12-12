import struct
import sys
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pytest
import soundfile as sf

from onnx_asr.utils import (
    AudioLoadingError,
    SampleRates,
    SupportedOnlyMonoAudioError,
    WrongDataTypeError,
    WrongSampleRateError,
    read_wav,
    read_wav_files,
)


@pytest.mark.parametrize(
    "subtype",
    [
        "PCM_16",
        "PCM_24",
        "PCM_32",
        "PCM_U8",
        pytest.param("FLOAT", marks=pytest.mark.skipif(sys.version_info < (3, 15), reason="Requires Python 3.15")),
        pytest.param("DOUBLE", marks=pytest.mark.skipif(sys.version_info < (3, 15), reason="Requires Python 3.15")),
    ],
)
@pytest.mark.parametrize("sample_rate", [16_000, 44_100])
@pytest.mark.parametrize("channels", [1, 2])
def test_read_wav(tmp_path: Path, subtype: str, sample_rate: int, channels: int) -> None:
    rng = np.random.default_rng(0)
    file = tmp_path.joinpath("test.wav")
    sf.write(file, rng.random((1 * sample_rate, channels), dtype=np.float32), sample_rate, subtype)

    expected_data, _ = sf.read(file, dtype="float32", always_2d=True)
    readed_data, readed_sample_rate = read_wav(str(file))

    assert readed_sample_rate == sample_rate
    assert readed_data.shape[1] == channels
    assert readed_data.dtype == np.float32
    np.testing.assert_equal(readed_data, expected_data)


@pytest.mark.parametrize("sample_rate", get_args(SampleRates))
def test_read_wav_files(tmp_path: Path, sample_rate: SampleRates) -> None:
    rng = np.random.default_rng(0)
    files = [tmp_path.joinpath(f"test{k}.wav") for k in [1, 2]]
    data = [rng.random((k * sample_rate), dtype=np.float32) for k in [1, 2, 3, 4]]

    sf.write(files[0], data[0], sample_rate, "PCM_32")
    sf.write(files[1], data[1], sample_rate, "PCM_32")

    ((result_data, result_lens, result_sample_rate),) = read_wav_files(
        [*files, data[2].reshape(1, -1), data[3].reshape(-1, 1)], numpy_sample_rate=sample_rate
    )
    assert result_sample_rate == sample_rate
    assert result_data.shape[0] == len(data)
    np.testing.assert_equal(result_lens, [d.shape[0] for d in data])
    for i in range(len(data)):
        np.testing.assert_equal(result_data[i], np.pad(data[i], (0, result_data.shape[1] - result_lens[i])))


@pytest.mark.parametrize("sample_rate", [16_000, 44_100])
@pytest.mark.parametrize("channel", [0, 1, "mean"])
def test_read_wav_files_multichannel(tmp_path: Path, sample_rate: SampleRates, channel: int | Literal["mean"]) -> None:
    rng = np.random.default_rng(0)
    files = [tmp_path.joinpath(f"test{k}.wav") for k in [1, 2]]
    data = [rng.random((k * sample_rate, 2), dtype=np.float32) for k in [1, 2, 3, 4]]

    sf.write(files[0], data[0], sample_rate, "PCM_32")
    sf.write(files[1], data[1], sample_rate, "PCM_32")

    ((result_data, result_lens, result_sample_rate),) = read_wav_files(
        [*files, data[2], data[3]], numpy_sample_rate=sample_rate, channel=channel
    )
    assert result_sample_rate == sample_rate
    assert result_data.shape[0] == len(data)
    np.testing.assert_equal(result_lens, [d.shape[0] for d in data])
    for i in range(len(data)):
        expected = data[i].mean(axis=-1) if channel == "mean" else data[i][:, channel]
        np.testing.assert_equal(result_data[i], np.pad(expected, (0, result_data.shape[1] - result_lens[i])))


@pytest.mark.parametrize(
    ("samples", "channel", "expected"),
    [([0.25], None, 0.25), ([[0.25]], None, 0.25), ([[0.25, 0.75]], 1, 0.75), ([[0.25, 0.75]], "mean", 0.5)],
)
def test_read_wav_files_single_sample(
    samples: list[float] | list[list[float]], channel: int | Literal["mean"] | None, expected: float
) -> None:
    audio, lengths, _ = next(read_wav_files(np.array(samples, dtype=np.float32), channel=channel))
    np.testing.assert_array_equal(audio, [[expected]])
    np.testing.assert_array_equal(lengths, [1])


def test_read_wav_files_mono_error_numpy() -> None:
    rng = np.random.default_rng(0)
    data = rng.random((16_000, 2), dtype=np.float32)

    with pytest.raises(SupportedOnlyMonoAudioError):
        next(read_wav_files([data], 16_000))


def test_read_wav_files_wrong_date_type_error() -> None:
    rng = np.random.default_rng(0)
    data = rng.integers(-100, 100, (16_000, 2), dtype=np.int16)

    with pytest.raises(WrongDataTypeError):
        next(read_wav_files([data], 16_000))  # type: ignore[list-item]


def test_read_wav_files_mono_error_file(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    file = tmp_path.joinpath("test.wav")
    data = rng.random((16_000, 2), dtype=np.float32)
    sf.write(file, data, 16_000)

    with pytest.raises(SupportedOnlyMonoAudioError):
        next(read_wav_files([file], 16_000))


@pytest.mark.parametrize(
    ("batch_size", "expected"),
    [(None, [(16_000, 2), (8_000, 1), (16_000, 1)]), (1, [(16_000, 1), (16_000, 1), (8_000, 1), (16_000, 1)])],
)
def test_read_wav_files_batch_boundaries(
    tmp_path: Path, batch_size: int | None, expected: list[tuple[int, int]]
) -> None:
    file = tmp_path / "8k.wav"
    sf.write(file, np.full(16, 0.5, dtype=np.float32), 8_000)
    data = np.zeros(32, dtype=np.float32)

    batches = list(read_wav_files([data, data[:16], file, data], batch_size=batch_size))
    assert [(rate, len(lengths)) for _, lengths, rate in batches] == expected
    assert [length for _, lengths, _ in batches for length in lengths] == [32, 16, 16, 32]


def test_read_wav_files_wrong_sample_rate_error(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    file = tmp_path.joinpath("test.wav")
    sf.write(file, rng.random((16_000), dtype=np.float32), 10_000)

    with pytest.raises(WrongSampleRateError):
        next(read_wav_files([file], 16_000))


def test_read_wav_truncated_raises_audio_loading_error(tmp_path: Path) -> None:
    """A WAV whose data chunk declares more bytes than it holds raises AudioLoadingError (#170)."""
    fmt = struct.pack("<HHLLHH", 1, 1, 16000, 32000, 2, 16)  # PCM, mono/16-bit (no frame count here)
    fmt_chunk = b"fmt " + struct.pack("<L", len(fmt)) + fmt
    data_chunk = b"data" + struct.pack("<L", 2000) + b"\x00\x01" * 10  # declares 2000 bytes (1000 frames), holds 20
    file = tmp_path / "truncated.wav"
    with file.open("wb") as fh:
        fh.write(b"RIFF" + struct.pack("<L", 4 + len(fmt_chunk) + len(data_chunk)) + b"WAVE" + fmt_chunk + data_chunk)

    with pytest.raises(AudioLoadingError):
        read_wav(str(file))


@pytest.mark.parametrize("shape", [(4,), (4, 1)])
def test_read_wav_files_missing_mono_channel(shape: tuple[int, ...]) -> None:
    waveform = np.ones(shape, dtype=np.float32)
    with pytest.raises(IndexError):
        next(read_wav_files(waveform, channel=1))


@pytest.mark.parametrize("channel", [0, "mean"])
def test_read_wav_files_select_mono_channel(channel: int | Literal["mean"]) -> None:
    waveform = np.arange(4, dtype=np.float32)
    audio, lengths, _ = next(read_wav_files(waveform, channel=channel))
    np.testing.assert_array_equal(audio, waveform[None, :])
    np.testing.assert_array_equal(lengths, [4])
