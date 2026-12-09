import numpy as np
import numpy.typing as npt
import pytest
import torch

from onnx_asr.asr import Preprocessor
from onnx_asr.preprocessors.numpy_preprocessor import TenPreprocessorNumpy
from onnx_asr.preprocessors.preprocessor import ConcurrentPreprocessor, OnnxPreprocessor
from onnx_asr.utils import pad_list
from preprocessors import ten


def preprocessor_origin(
    waveforms: npt.NDArray[np.float32], lens: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    results = []
    for waveform, length in zip(waveforms, lens, strict=True):
        if length == 0:
            results.append(np.empty((0, 40), dtype=np.float32))
            continue
        audio = torch.from_numpy(waveform[:length].copy())
        audio = torch.nn.functional.pad(audio, (0, (-len(audio)) % 256))
        audio = audio - 0.97 * torch.nn.functional.pad(audio, (1, 0))[:-1]
        audio = torch.nn.functional.pad(audio, (512, 256))
        spectrum = (
            torch.stft(
                audio,
                n_fft=1024,
                hop_length=256,
                window=torch.nn.functional.pad(torch.hann_window(768), (0, 256)),
                center=False,
                return_complex=True,
            ).abs()
            ** 2
        )
        mel = spectrum.T @ torch.from_numpy(ten.melscale_fbanks)
        results.append(torch.log(mel + 1e-20).numpy())
    features_lens = np.array([len(features) for features in results], dtype=np.int64)
    features = np.zeros((len(results), 40, max(features_lens)), dtype=np.float32)
    for index, result in enumerate(results):
        features[index, :, : len(result)] = result.T
    return features, features_lens


@pytest.fixture(
    scope="module",
    params=["numpy", "onnx_func", "onnx_model", "onnx_model_mt", "onnx_func_conv", "onnx_model_conv"],
)
def preprocessor(request: pytest.FixtureRequest) -> Preprocessor:
    match request.param:
        case "numpy":
            return TenPreprocessorNumpy("ten")
        case "onnx_func":
            return ten.create_preprocessor()
        case "onnx_model":
            return OnnxPreprocessor("ten", {})
        case "onnx_model_mt":
            return ConcurrentPreprocessor(OnnxPreprocessor("ten", {}), 2)
        case "onnx_func_conv":
            return ten.create_preprocessor(conv=True)
        case "onnx_model_conv":
            return OnnxPreprocessor("ten_conv", {})
    raise ValueError(request.param)


def test_ten_preprocessor(
    preprocessor: Preprocessor,
    waveforms: list[npt.NDArray[np.float32]],
) -> None:
    audio, lengths = pad_list(waveforms)
    expected, expected_lens = preprocessor_origin(audio, lengths)
    actual, actual_lens = preprocessor(audio, lengths)

    assert actual.dtype == np.float32
    assert actual_lens.dtype == np.int64
    np.testing.assert_array_equal(actual_lens, expected_lens)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)


def test_ten_preprocessor_partial_hops(
    preprocessor: Preprocessor,
) -> None:
    rng = np.random.default_rng(42)
    lengths = np.array([0, 1, 255, 256, 257, 767, 768, 769], dtype=np.int64)
    audio = rng.normal(0, 0.1, (len(lengths), int(lengths.max()))).astype(np.float32)
    # Padding is deliberately nonzero and must not affect valid features.
    expected, expected_lens = preprocessor_origin(audio, lengths)
    actual, actual_lens = preprocessor(audio, lengths)

    np.testing.assert_array_equal(actual_lens, expected_lens)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    for features, length in zip(actual, actual_lens, strict=True):
        np.testing.assert_array_equal(features[:, length:], 0)
