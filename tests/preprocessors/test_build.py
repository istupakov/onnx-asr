from pathlib import Path

import numpy as np
import onnx

from preprocessors import build, gigaam, kaldi, nemo, resample, whisper


def _assert_no_placeholder_domain(model: onnx.ModelProto) -> None:
    assert "this" not in {opset.domain for opset in model.opset_import}
    assert "this" not in {fn.domain for fn in model.functions}
    assert "this" not in {node.domain for node in model.graph.node}


def test_build(tmp_path: Path):
    build.build(tmp_path, "tests")
    assert len(list(tmp_path.glob("*.onnx"))) == 31
    assert len(list(tmp_path.glob("*.npz"))) == 1


def test_save_preprocessor_models(tmp_path: Path):
    build.save_preprocessor_models(tmp_path, "tests")
    files = list(tmp_path.glob("*.onnx"))

    assert len(files) == 17
    for filename in files:
        onnx.checker.check_model(filename, full_check=True)
        model = onnx.load_model(filename)
        _assert_no_placeholder_domain(model)

        assert len(model.graph.input) == 2
        assert model.graph.input[0].name == "waveforms"
        assert model.graph.input[1].name == "waveforms_lens"

        assert len(model.graph.output) == 2
        assert model.graph.output[0].name == "features"
        assert model.graph.output[1].name == "features_lens"


def test_save_resampler_models(tmp_path: Path):
    build.save_resampler_models(tmp_path, "tests")
    files = list(tmp_path.glob("*.onnx"))

    assert len(files) == 14
    for filename in files:
        onnx.checker.check_model(filename, full_check=True)
        model = onnx.load_model(filename)
        _assert_no_placeholder_domain(model)

        assert len(model.graph.input) == 2
        assert model.graph.input[0].name == "waveforms"
        assert model.graph.input[1].name == "waveforms_lens"

        assert len(model.graph.output) == 2
        assert model.graph.output[0].name == "resampled"
        assert model.graph.output[1].name == "resampled_lens"


def test_save_fbanks(tmp_path: Path):
    build.save_fbanks(tmp_path)
    filename = Path(tmp_path, "fbanks.npz")

    assert filename.exists()
    with np.load(filename) as data:
        assert set(data.files) == {
            "gigaam_v2",
            "gigaam_v4",
            "kaldi",
            "wespeaker",
            "nemo64",
            "nemo80",
            "nemo128",
            "whisper80",
            "whisper128",
        }


def test_raw_preprocessor_protos_have_no_placeholder_domain():
    for fn in (
        gigaam.GigaamPreprocessorV2,
        gigaam.GigaamPreprocessorV4,
        kaldi.KaldiPreprocessor,
        kaldi.KaldiPreprocessorFast,
        kaldi.WespeakerPreprocessor,
        nemo.NemoPreprocessor64,
        nemo.NemoPreprocessor80,
        nemo.NemoPreprocessor128,
        whisper.WhisperPreprocessor80,
        whisper.WhisperPreprocessor128,
        gigaam.GigaamPreprocessorV2Conv,
        gigaam.GigaamPreprocessorV4Conv,
        kaldi.KaldiPreprocessorFastConv,
        nemo.NemoPreprocessor64Conv,
        nemo.NemoPreprocessor80Conv,
        nemo.NemoPreprocessor128Conv,
        whisper.WhisperPreprocessor80Conv,
        whisper.WhisperPreprocessor128Conv,
        resample.create_resampler(44_100, 16_000),
    ):
        _assert_no_placeholder_domain(fn.to_model_proto())
