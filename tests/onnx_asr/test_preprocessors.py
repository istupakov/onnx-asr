import numpy as np
import onnxruntime as rt
import pytest

from onnx_asr.models.gigaam import GigaamMultilingualV2Rnnt, GigaamV2Ctc, GigaamV2Rnnt, GigaamV4Ctc
from onnx_asr.preprocessors.numpy_preprocessor import create_numpy_preprocessor
from onnx_asr.preprocessors.preprocessor import (
    IdentityPreprocessor,
    OnnxPreprocessor,
    PaddedPreprocessor,
    ScaledPreprocessor,
)


@pytest.mark.parametrize(
    ("model_type", "version"),
    [
        (GigaamV2Ctc, "v2"),
        (GigaamV2Rnnt, "v2"),
        (GigaamV2Ctc, "v3"),
        (GigaamV2Rnnt, "v3"),
        (GigaamV4Ctc, "v4"),
        (GigaamV2Rnnt, "v4"),
        (GigaamMultilingualV2Rnnt, "v4"),
    ],
)
def test_gigaam_encoder_profile_matches_features(model_type: type[GigaamV2Ctc | GigaamV2Rnnt], version: str) -> None:
    model = model_type.__new__(model_type)
    model.config = {"version": version}
    preprocessor = create_numpy_preprocessor(model._preprocessor_name)
    assert model._feature_frames(10) == (2 if version == "v2" else 9)
    for ms in (100, 109, 110, 1009, 1010):
        samples = ms * 16
        features, _ = preprocessor(np.zeros((2, samples), np.float32), np.full(2, samples, np.int64))
        frames = features.shape[2]
        if isinstance(model, GigaamV2Ctc):
            expected = f"features:2x64x{frames},feature_lengths:2"
        else:
            expected = f"audio_signal:2x64x{frames},length:2"
            if isinstance(model, GigaamMultilingualV2Rnnt):
                expected += ",language_vector:2x32"
        assert model._encoder_shapes(batch=2, waveform_len_ms=ms) == expected


@pytest.mark.parametrize("multiple", [0, -1])
def test_invalid_padding_multiple(multiple: int) -> None:
    with pytest.raises(ValueError, match="multiple must be positive"):
        PaddedPreprocessor(IdentityPreprocessor(), multiple, None)


def test_padded_preprocessor() -> None:
    waveforms = np.array([[-1, 0.5], [0.25, 0]], dtype=np.float32)
    lengths = np.array([2, 1], dtype=np.int64)
    preprocessor = PaddedPreprocessor(IdentityPreprocessor(), 4, None)
    padded, actual_lengths = preprocessor(waveforms, lengths)
    np.testing.assert_array_equal(padded, [[-1, 0.5, 0, 0], [0.25, 0, 0, 0]])
    np.testing.assert_array_equal(actual_lengths, [2, 1])
    assert padded.dtype == np.float32
    assert preprocessor(padded, lengths)[0] is padded


def test_scaled_preprocessor() -> None:
    waveforms = np.array([[-1, 0.5], [0.25, 0]], dtype=np.float32)
    lengths = np.array([2, 1], dtype=np.int64)
    original = waveforms.copy()
    preprocessor = ScaledPreprocessor(IdentityPreprocessor(), 32768.0)

    features, feature_lengths = preprocessor(waveforms, lengths)

    assert features.dtype == np.float32
    np.testing.assert_array_equal(features, [[-32768, 16384], [8192, 0]])
    np.testing.assert_array_equal(feature_lengths, lengths)
    np.testing.assert_array_equal(waveforms, original)


@pytest.mark.parametrize(
    ("name", "atol"),
    [
        ("gigaam_v2", 3e-3),
        ("gigaam_v4", 3e-3),
        ("kaldi_vosk", 5e-4),
        ("kaldi_hamming", 5e-4),
        ("kaldi_povey", 5e-4),
        ("nemo64", 5e-4),
        ("nemo80", 5e-4),
        ("nemo80_vad", 5e-4),
        ("nemo128", 5e-4),
        ("qwen", 5e-4),
        ("ten", 5e-4),
        ("whisper80", 5e-4),
        ("whisper128", 5e-4),
    ],
)
@pytest.mark.parametrize("suffix", ["", "_conv"], ids=["standard", "conv"])
def test_onnx_preprocessor_matches_numpy(name: str, atol: float, suffix: str) -> None:
    lengths = np.array([16_003, 8_127], dtype=np.int64)
    waveforms = np.random.default_rng(42).uniform(-0.5, 0.5, (2, 16_003)).astype(np.float32)
    waveforms[1, 8_127:] = 0

    session_options = rt.SessionOptions()
    session_options.intra_op_num_threads = 1
    onnx_preprocessor = OnnxPreprocessor(
        name + suffix, {"sess_options": session_options, "providers": ["CPUExecutionProvider"]}
    )
    expected, expected_lengths = create_numpy_preprocessor(name)(waveforms, lengths)
    actual, actual_lengths = onnx_preprocessor(waveforms, lengths)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float32
    assert actual_lengths.dtype == expected_lengths.dtype == np.int64
    np.testing.assert_array_equal(actual_lengths, expected_lengths)
    # The standard GigaAM graphs show larger numerical differences than the convolution variants.
    np.testing.assert_allclose(actual, expected, atol=min(atol, 5e-4) if suffix else atol, rtol=1e-4, equal_nan=False)
