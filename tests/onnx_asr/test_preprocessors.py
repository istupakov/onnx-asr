import numpy as np
import onnxruntime as rt
import pytest

from onnx_asr.preprocessors.numpy_preprocessor import create_numpy_preprocessor
from onnx_asr.preprocessors.preprocessor import IdentityPreprocessor, OnnxPreprocessor, ScaledPreprocessor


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
