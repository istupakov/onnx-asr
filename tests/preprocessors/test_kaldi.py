from functools import partial

import kaldi_native_fbank as knf
import numpy as np
import numpy.typing as npt
import pytest
import torch
import torchaudio

from onnx_asr.preprocessors.numpy_preprocessor import KaldiPreprocessorNumpy
from onnx_asr.preprocessors.preprocessor import (
    ConcurrentPreprocessor,
    OnnxPreprocessor,
    Preprocessor,
    ScaledPreprocessor,
)
from onnx_asr.utils import pad_list
from preprocessors import kaldi


def pad_features(arrays: list[npt.NDArray[np.float32]]) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    lens = np.array([array.shape[0] for array in arrays])
    max_len = lens.max()
    return np.stack([np.pad(array, ((0, max_len - array.shape[0]), (0, 0))) for array in arrays]), lens


def preprocessor_origin(
    waveforms: npt.NDArray[np.float32],
    lens: npt.NDArray[np.int64],
    *,
    snip_edges: bool = kaldi.snip_edges,
    remove_dc_offset: bool = kaldi.remove_dc_offset,
    high_freq: float = kaldi.high_freq,
    window_type: str = "povey",
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    opts = knf.FbankOptions()
    opts.frame_opts.snip_edges = snip_edges
    opts.frame_opts.dither = kaldi.dither
    opts.frame_opts.remove_dc_offset = remove_dc_offset
    opts.frame_opts.preemph_coeff = kaldi.preemphasis_coefficient
    opts.frame_opts.window_type = window_type
    opts.mel_opts.num_bins = kaldi.num_mel_bins
    opts.mel_opts.high_freq = high_freq

    results = []
    for waveform, len in zip(waveforms, lens, strict=True):
        fbank = knf.OnlineFbank(opts)
        fbank.accept_waveform(kaldi.sample_rate, waveform[:len])
        fbank.input_finished()
        results.append(np.array([fbank.get_frame(i) for i in range(fbank.num_frames_ready)]))

    return pad_features(results)


def preprocessor_torch(
    waveforms: npt.NDArray[np.float32],
    lens: npt.NDArray[np.int64],
    *,
    snip_edges: bool = kaldi.snip_edges,
    remove_dc_offset: bool = kaldi.remove_dc_offset,
    high_freq: float = kaldi.high_freq,
    window_type: str = "povey",
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    results = []
    for waveform, len in zip(waveforms, lens, strict=True):
        results.append(
            torchaudio.compliance.kaldi.fbank(
                torch.from_numpy(waveform[:len]).unsqueeze(0).contiguous(),
                snip_edges=snip_edges,
                dither=kaldi.dither,
                remove_dc_offset=remove_dc_offset,
                preemphasis_coefficient=kaldi.preemphasis_coefficient,
                num_mel_bins=kaldi.num_mel_bins,
                high_freq=high_freq,
                window_type=window_type,
            ).numpy()
        )

    return pad_features(results)


@pytest.fixture(
    scope="module", params=["torch", "numpy", "onnx_func", "onnx_model", "onnx_func_conv", "onnx_model_conv"]
)
def preprocessor(request: pytest.FixtureRequest) -> Preprocessor:
    match request.param:
        case "torch":
            return partial(preprocessor_torch)
        case "numpy":
            return KaldiPreprocessorNumpy("kaldi_vosk")
        case "onnx_func":
            return kaldi.create_preprocessor("kaldi_vosk")
        case "onnx_model":
            return OnnxPreprocessor("kaldi_vosk", {})
        case "onnx_func_conv":
            return kaldi.create_preprocessor("kaldi_vosk", conv=True)
        case "onnx_model_conv":
            return OnnxPreprocessor("kaldi_vosk_conv", {})
    raise ValueError(request.param)


@pytest.fixture(
    scope="module",
    params=["torch", "numpy", "onnx_func", "onnx_model", "onnx_model_mt", "onnx_func_conv", "onnx_model_conv"],
)
def preprocessor_wespeaker(request: pytest.FixtureRequest) -> Preprocessor:
    match request.param:
        case "torch":
            return partial(preprocessor_torch, snip_edges=True, high_freq=0, window_type="hamming")
        case "numpy":
            return KaldiPreprocessorNumpy("kaldi_hamming")
        case "onnx_func":
            return kaldi.create_preprocessor("kaldi_hamming")
        case "onnx_model":
            return OnnxPreprocessor("kaldi_hamming", {})
        case "onnx_model_mt":
            return ConcurrentPreprocessor(OnnxPreprocessor("kaldi_hamming", {}), 2)
        case "onnx_func_conv":
            return kaldi.create_preprocessor("kaldi_hamming", conv=True)
        case "onnx_model_conv":
            return OnnxPreprocessor("kaldi_hamming_conv", {})
    raise ValueError(request.param)


def test_kaldi_preprocessor(
    preprocessor: Preprocessor,
    waveforms: list[npt.NDArray[np.float32]],
) -> None:
    audio, lens = pad_list(waveforms)
    expected, expected_lens = preprocessor_origin(audio, lens)
    actual, actual_lens = preprocessor(audio, lens)

    assert actual.dtype == np.float32
    assert expected.shape[1] == max(expected_lens)
    np.testing.assert_array_equal(actual_lens, expected_lens)
    np.testing.assert_allclose(actual, expected, atol=5e-4, rtol=1e-4)


def test_wespeaker_preprocessor(
    preprocessor_wespeaker: Preprocessor,
    waveforms: list[npt.NDArray[np.float32]],
) -> None:
    audio, lens = pad_list(waveforms)
    expected, expected_lens = preprocessor_origin(audio, lens, snip_edges=True, high_freq=0, window_type="hamming")
    actual, actual_lens = preprocessor_wespeaker(audio, lens)

    assert actual.dtype == np.float32
    assert expected.shape[1] == max(expected_lens)
    np.testing.assert_array_equal(actual_lens, expected_lens)
    np.testing.assert_allclose(actual, expected, atol=5e-4, rtol=5e-4)


@pytest.mark.parametrize("implementation", ["numpy", "onnx_func", "onnx_model", "onnx_func_conv", "onnx_model_conv"])
def test_firered_preprocessor(implementation: str, waveforms: list[npt.NDArray[np.float32]]) -> None:
    audio, lens = pad_list(waveforms)
    expected, expected_lens = preprocessor_origin(audio * 32768, lens, snip_edges=True, high_freq=0)
    preprocessor: Preprocessor
    match implementation:
        case "numpy":
            preprocessor = KaldiPreprocessorNumpy("kaldi_povey")
        case "onnx_func":
            preprocessor = kaldi.create_preprocessor("kaldi_povey")
        case "onnx_model":
            preprocessor = OnnxPreprocessor("kaldi_povey", {"providers": ["CPUExecutionProvider"]})
        case "onnx_func_conv":
            preprocessor = kaldi.create_preprocessor("kaldi_povey", conv=True)
        case "onnx_model_conv":
            preprocessor = OnnxPreprocessor("kaldi_povey_conv", {"providers": ["CPUExecutionProvider"]})
    actual, actual_lens = ScaledPreprocessor(preprocessor, 32768.0)(audio, lens)
    np.testing.assert_array_equal(actual_lens, expected_lens)
    np.testing.assert_allclose(actual, expected, atol=5e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("name", "scale"),
    [("kaldi_vosk", 1.0), ("kaldi_hamming", 1.0), ("kaldi_povey", 1.0), ("kaldi_povey", 32768.0)],
)
@pytest.mark.parametrize("conv", [False, True])
def test_exact_fbank_dc_offset(name: str, scale: float, conv: bool) -> None:
    rng = np.random.default_rng(42)
    audio = rng.normal(0, 0.1, (2, 16000)).astype(np.float32)
    audio += np.linspace(-0.9, 0.7, audio.shape[1], dtype=np.float32)
    lengths = np.array([16000, 9001], dtype=np.int64)
    audio[np.arange(audio.shape[1]) >= lengths[:, None]] = 0
    expected, expected_lengths = preprocessor_origin(
        audio * scale,
        lengths,
        snip_edges=name != "kaldi_vosk",
        high_freq=-400 if name == "kaldi_vosk" else 0,
        window_type="hamming" if name == "kaldi_hamming" else "povey",
    )
    processor: Preprocessor = OnnxPreprocessor(
        name + ("_conv" if conv else ""), {"providers": ["CPUExecutionProvider"]}
    )
    if scale != 1.0:
        processor = ScaledPreprocessor(processor, scale)
    actual, actual_lengths = processor(audio, lengths)
    np.testing.assert_array_equal(actual_lengths, expected_lengths)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)

    # A constant signal has zero energy after per-frame DC removal.
    constant = np.full((1, 16000), 0.25, dtype=np.float32)
    features, lens = processor(constant, np.array([16000], dtype=np.int64))
    np.testing.assert_allclose(features[:, : lens[0]], np.log(np.finfo(np.float32).eps), atol=1e-5)
