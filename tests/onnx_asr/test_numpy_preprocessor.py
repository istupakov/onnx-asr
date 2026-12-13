import numpy as np
import numpy.typing as npt
import pytest

from onnx_asr.preprocessors.numpy_preprocessor import KaldiPreprocessorNumpy
from onnx_asr.utils import pad_list


def test_kaldi_numpy_batch_short_waveforms() -> None:
    rng = np.random.default_rng(0)
    lengths = [16000, 199, 120, 100, 80, 0]
    waveforms: list[npt.NDArray[np.float32]] = [
        (rng.random(length, dtype=np.float32) * 2 - 1) if length > 0 else np.zeros(0, dtype=np.float32)
        for length in lengths
    ]
    audio, lens = pad_list(waveforms)

    preprocessor = KaldiPreprocessorNumpy("kaldi")
    actual, actual_lens = preprocessor(audio, lens)

    expected_lens = (lens + 80) // 160
    np.testing.assert_array_equal(actual_lens, expected_lens)
    assert actual.dtype == np.float32

    for idx, waveform in enumerate(waveforms):
        valid_frames = int(actual_lens[idx])
        np.testing.assert_array_equal(actual[idx, valid_frames:], 0)
        if waveform.shape[0] > 0:
            expected, expected_len = preprocessor(waveform[None, :], np.array([waveform.shape[0]], dtype=np.int64))
            assert expected_len[0] == valid_frames
            np.testing.assert_allclose(actual[idx, :valid_frames], expected[0, :valid_frames], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("length", [500, 100])
def test_kaldi_numpy_single_padded_waveform(length: int) -> None:
    rng = np.random.default_rng(42)
    padded = np.full((1, 1000), 9.0, dtype=np.float32)
    padded[0, :length] = rng.random(length, dtype=np.float32) * 2 - 1

    preprocessor = KaldiPreprocessorNumpy("kaldi")
    actual, actual_lens = preprocessor(padded, np.array([length], dtype=np.int64))
    expected, expected_lens = preprocessor(padded[:, :length].copy(), np.array([length], dtype=np.int64))

    np.testing.assert_array_equal(actual_lens, expected_lens)
    valid_frames = int(expected_lens[0])
    np.testing.assert_allclose(actual[:, :valid_frames], expected[:, :valid_frames], atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(actual[:, valid_frames:], 0)
