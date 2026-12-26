from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt
import pytest

from preprocessors import build, onnx_asr_opset, resample


def test_raw_preprocessor_domains() -> None:
    functions = [function for conv in (False, True) for function in build.create_preprocessors(conv=conv).values()]
    functions.append(resample.create_resampler(44_100, 16_000))
    for function in functions:
        assert function.to_function_proto().domain == onnx_asr_opset.domain
        model = function.to_model_proto()  # type: ignore[no-untyped-call]
        onnx.checker.check_model(model, full_check=True)
        assert "this" not in {opset.domain for opset in model.opset_import}
        assert all(local.domain == onnx_asr_opset.domain for local in model.functions)
        assert "this" not in {node.domain for node in model.graph.node}


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("preprocessors")
    build.build(directory, "tests")
    return directory


@pytest.fixture(
    params=[
        f"{name}{suffix}"
        for name in (
            "gigaam_v2",
            "gigaam_v4",
            "kaldi_vosk",
            "kaldi_hamming",
            "kaldi_povey",
            "nemo64",
            "nemo80",
            "nemo80_vad",
            "nemo128",
            "qwen",
            "ten",
            "whisper80",
            "whisper128",
        )
        for suffix in ("", "_conv")
    ]
    + [
        f"resample_{source // 1000}_{target // 1000}"
        for source in (8_000, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000)
        for target in (8_000, 16_000)
        if source != target
    ]
)
def model_path(models_dir: Path, request: pytest.FixtureRequest) -> Path:
    return models_dir / f"{request.param}.onnx"


def test_build(models_dir: Path) -> None:
    assert len(list(models_dir.glob("*.onnx"))) == 40
    assert len(list(models_dir.glob("*_conv.onnx"))) == 13
    assert len(list(models_dir.glob("*.npz"))) == 1


def test_model(model_path: Path) -> None:
    onnx.checker.check_model(model_path, full_check=True)
    model = onnx.load_model(model_path)
    assert model_path.stat().st_size < 200_000
    if model_path.stem.endswith("_conv"):
        assert not any(node.op_type in {"Sin", "Cos"} for node in model.graph.node)
    assert [value.name for value in model.graph.input] == ["waveforms", "waveforms_lens"]
    output_names = (
        ["resampled", "resampled_lens"] if model_path.stem.startswith("resample_") else ["features", "features_lens"]
    )
    assert [value.name for value in model.graph.output] == output_names


def test_constant_folding(model_path: Path, tmp_path: Path) -> None:
    options = rt.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(tmp_path / "optimized.onnx")
    rt.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    optimized = onnx.load_model(options.optimized_model_filepath)
    constants = {value.name for value in optimized.graph.initializer}
    for node in optimized.graph.node:
        assert node.op_type not in {"Sin", "Cos", "If"}
        if node.op_type == "Conv":
            assert node.input[1] in constants


@pytest.mark.parametrize("filename", ["ten.onnx", "ten_conv.onnx"])
def test_ten_silence_after_optimization(models_dir: Path, filename: str) -> None:
    session = rt.InferenceSession(str(models_dir / filename), providers=["CPUExecutionProvider"])
    inputs = {"waveforms": np.zeros((1, 1024), dtype=np.float32), "waveforms_lens": np.array([1024], dtype=np.int64)}
    features, lengths = session.run(None, inputs)
    assert isinstance(features, np.ndarray)
    np.testing.assert_array_equal(lengths, [4])
    np.testing.assert_allclose(features, np.log(1e-20), atol=1e-5)


def test_fbanks(models_dir: Path) -> None:
    filename = models_dir / "fbanks.npz"

    assert filename.exists()
    with np.load(filename) as data:
        assert set(data.files) == {
            "gigaam_v2",
            "gigaam_v4",
            "kaldi_vosk",
            "kaldi_full_band",
            "nemo64",
            "nemo80",
            "nemo128",
            "ten",
            "whisper80",
            "whisper128",
        }
