import numpy as np
import onnxruntime as rt
import pytest

from onnx_asr.preprocessors.numpy_preprocessor import create_numpy_preprocessor
from onnx_asr.preprocessors.preprocessor import OnnxPreprocessor


@pytest.mark.parametrize(
    ("name", "atol"),
    [
        ("gigaam_v2", 3e-3),
        ("gigaam_v4", 3e-3),
        ("kaldi", 5e-4),
        ("wespeaker", 5e-4),
        ("firered", 5e-4),
        ("nemo64", 5e-4),
        ("nemo80", 5e-4),
        ("nemo80_vad", 5e-4),
        ("nemo128", 5e-4),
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
