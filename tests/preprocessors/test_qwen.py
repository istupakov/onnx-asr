import numpy as np
import pytest
from transformers import Qwen3ASRFeatureExtractor

from onnx_asr.preprocessors.numpy_preprocessor import create_numpy_preprocessor
from onnx_asr.preprocessors.preprocessor import OnnxPreprocessor, Preprocessor


@pytest.fixture(scope="module", params=["numpy", "qwen", "qwen_conv"])
def preprocessor(request: pytest.FixtureRequest) -> tuple[Preprocessor, float]:
    if request.param == "numpy":
        return create_numpy_preprocessor("qwen"), 5e-5
    return OnnxPreprocessor(request.param, {}), 5e-3 if request.param == "qwen" else 1e-4


@pytest.mark.parametrize(
    "sizes",
    [(1600,), (16001,), (16160,), (480160,), (1, 7999, 8000, 15999, 16000, 16001, 16159, 16160, 32160)],
)
def test_qwen_matches_single_recordings(preprocessor: tuple[Preprocessor, float], sizes: tuple[int, ...]) -> None:
    extract, tol = preprocessor
    reference = Qwen3ASRFeatureExtractor()  # type: ignore[no-untyped-call, unused-ignore]
    lengths = np.array(sizes, dtype=np.int64)
    audio = np.random.default_rng(42).standard_normal((len(sizes), max(sizes)), dtype=np.float32)
    # A loud unused tail must not change the peak or the reflected samples.
    for row, size in zip(audio, sizes, strict=True):
        row[size:] = 100
    features, frames = extract(audio, lengths)
    assert features.dtype == np.float32
    assert features.shape == (len(sizes), 128, ((max(sizes) // 160 + 99) // 100) * 100)
    for i, size in enumerate(sizes):
        expected = reference(
            audio[i, :size],
            sampling_rate=16_000,
            padding="longest",
            truncation=False,
            return_tensors="np",
            return_attention_mask=True,
        )
        assert frames[i] == expected.attention_mask.sum() == max(size, 8000) // 160
        np.testing.assert_allclose(
            features[i, :, : frames[i]], expected.input_features[0, :, : frames[i]], atol=tol, rtol=tol
        )
        np.testing.assert_array_equal(features[i, :, frames[i] :], 0)
