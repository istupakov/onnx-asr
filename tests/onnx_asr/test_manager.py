from math import ceil
from pathlib import Path
from typing import Literal, get_args
from unittest.mock import Mock

import numpy as np
import onnxruntime as rt
import pytest

from onnx_asr import load_model, load_vad
from onnx_asr.asr import AsrModelInfo
from onnx_asr.manager import Manager
from onnx_asr.model_specs import create_asr_resolver, create_se_resolver, create_vad_resolver
from onnx_asr.models.gigaam import GigaamV2Ctc
from onnx_asr.models.kaldi import KaldiTransducer
from onnx_asr.models.wav2vec2 import Wav2Vec2Ctc
from onnx_asr.onnx import OnnxSessionOptions, TensorRtOptions, TensorRtProfile
from onnx_asr.preprocessors.numpy_preprocessor import _NumpyPreprocessor
from onnx_asr.preprocessors.preprocessor import ConcurrentPreprocessor, OnnxPreprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import SampleRates
from onnx_asr.vad import BaseVad


@pytest.mark.parametrize(
    ("provider", "padding_ms", "width_ms"),
    [
        ("CPUExecutionProvider", None, 1001),
        ("TensorrtExecutionProvider", None, 1001),
        ("NvTensorRTRTXExecutionProvider", None, 15000),
        ("NvTensorRTRTXExecutionProvider", 0, 1001),
        ("MLXExecutionProvider", None, 15000),
        ("MLXExecutionProvider", 0, 1001),
        ("MLXExecutionProvider", 5000, 5000),
        ("CUDAExecutionProvider", 5000, 5000),
        ("CPUExecutionProvider", 5000, 5000),
    ],
)
def test_asr_padding_follows_model_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, padding_ms: int | None, width_ms: int
) -> None:
    (tmp_path / "model.onnx").touch()
    (tmp_path / "vocab.txt").write_text("<blk> 0\n")
    session = Mock()
    monkeypatch.setattr(rt, "InferenceSession", session)
    session.return_value.run.return_value = [np.zeros((1, 51, 1), dtype=np.float32)]
    model = load_model(
        "wav2vec2-ctc",
        path=tmp_path,
        providers=["CPUExecutionProvider"],
        asr_config={"providers": [provider]},
        preprocessor_config={"pad_to_multiple_of_ms": padding_ms},
    )
    model.recognize(np.ones(16016, dtype=np.float32), sample_rate=16000)
    inputs = session.return_value.run.call_args.args[1]
    assert inputs["input_values"].shape == (1, width_ms * 16)
    np.testing.assert_array_equal(inputs["input_lengths"], [16016])


@pytest.mark.parametrize(("limit_ms", "expected"), [(18000, 240000), (9000, 144000)])
def test_asr_padding_limits(monkeypatch: pytest.MonkeyPatch, limit_ms: int, expected: int) -> None:
    session = Mock()
    monkeypatch.setattr(rt, "InferenceSession", session)
    session.return_value.run.return_value = [np.zeros((1, 64, 99), np.float32), np.array([99], np.int64)]
    manager = Manager(
        {"providers": ["NvTensorRTRTXExecutionProvider"], "tensorrt_profile": {"max": {"waveform_len_ms": limit_ms}}},
    )
    resolver = Mock(model_type=GigaamV2Ctc)
    resolver.resolve_model.return_value = ModelFiles({"model": Path("unused.onnx")})
    model = manager.create_asr(resolver).asr
    assert isinstance(model, GigaamV2Ctc)
    model._preprocessor(np.ones((1, 16000), np.float32), np.array([16000], np.int64))
    assert session.return_value.run.call_args.args[1]["waveforms"].shape == (1, expected)


def test_asr_padding_respects_vosk_encoder_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = Mock()
    encoder.get_modelmeta.return_value.custom_metadata_map = {"model_type": "zipformer"}
    monkeypatch.setattr("onnx_asr.models.kaldi.create_onnx_session", Mock(side_effect=[encoder, Mock(), Mock()]))
    resolver = Mock(model_type=KaldiTransducer)
    resolver.resolve_model.return_value = ModelFiles({name: Path(name) for name in ("encoder", "decoder", "joiner")})
    manager = Manager(preprocessor_config={"pad_to_multiple_of_ms": 15000})
    model = manager.create_asr(resolver).asr
    assert isinstance(model, KaldiTransducer)
    features, lengths = model._preprocessor(np.zeros((1, 256000), np.float32), np.array([256000], np.int64))
    assert features.shape == (1, 2008, 80)
    np.testing.assert_array_equal(lengths, [1600])


def test_asr_padding_sample_rate_and_profile() -> None:
    model = Wav2Vec2Ctc.__new__(Wav2Vec2Ctc)
    model.model_info = AsrModelInfo(sample_rate=8000)
    model._preprocessor = Manager()._create_preprocessor("identity")
    model.add_waveform_padding(5000, 7000)
    for width, expected in [(8000, 40000), (40001, 56000), (60000, 60000)]:
        padded, _ = model._preprocessor(np.zeros((1, width), np.float32), np.array([width], np.int64))
        assert padded.shape == (1, expected)


def test_asr_padding_preserves_automatic_cuda_preprocessing(monkeypatch: pytest.MonkeyPatch) -> None:
    config: OnnxSessionOptions = {"providers": ["NvTensorRTRTXExecutionProvider", "CUDAExecutionProvider"]}
    manager = Manager(config, preprocessor_config={"pad_to_multiple_of_ms": 5000})
    session = Mock()
    monkeypatch.setattr(rt, "InferenceSession", session)
    session.return_value.run.return_value = [np.zeros((1, 64, 499), np.float32), np.array([99], np.int64)]
    resolver = Mock(model_type=GigaamV2Ctc)
    resolver.resolve_model.return_value = ModelFiles({"model": Path("unused.onnx")})
    model = manager.create_asr(resolver).asr
    assert isinstance(model, GigaamV2Ctc)
    assert session.call_args_list[0].kwargs["providers"] == ["CUDAExecutionProvider"]
    assert "pad_to_multiple_of_ms" not in session.call_args_list[0].kwargs
    model._preprocessor(np.ones((1, 16000), np.float32), np.array([16000], np.int64))
    assert session.return_value.run.call_args.args[1]["waveforms"].shape == (1, 80000)


def test_with_cpu_provider() -> None:
    providers = ["CPUExecutionProvider"]
    manager = Manager({"providers": providers})

    assert manager.default_onnx_config.get("providers") == providers
    assert manager.preprocessor_max_workers == 1
    assert manager.use_numpy_preprocessors is True
    assert manager.use_conv_preprocessors is False
    assert manager.preprocessor_config.get("providers") == providers
    assert manager.resampler_config.get("providers") == providers


@pytest.mark.parametrize("use_conv_preprocessors", [False, True])
@pytest.mark.parametrize("max_concurrent_workers", [None, 1, 2])
@pytest.mark.parametrize("use_numpy_preprocessors", [None, True, False])
def test_preprocessor_options(
    max_concurrent_workers: int | None, use_numpy_preprocessors: bool | None, use_conv_preprocessors: bool
) -> None:
    manager = Manager(
        {"providers": ["CPUExecutionProvider"]},
        preprocessor_config={
            "max_concurrent_workers": max_concurrent_workers,
            "use_numpy_preprocessors": use_numpy_preprocessors,
            "use_conv_preprocessors": use_conv_preprocessors,
        },
    )
    preprocessor = manager._create_preprocessor("kaldi_vosk")
    if max_concurrent_workers != 1:
        assert isinstance(preprocessor, ConcurrentPreprocessor)
        backend = preprocessor.preprocessor
    else:
        backend = preprocessor
    if use_numpy_preprocessors is False:
        assert isinstance(backend, OnnxPreprocessor)
    else:
        assert isinstance(backend, _NumpyPreprocessor)

    waveforms = np.random.default_rng(0).random((2, 16_000), dtype=np.float32)
    features, lengths = preprocessor(waveforms, np.array([16_000, 8_000], dtype=np.int64))
    assert features.shape == (2, 100, 80)
    np.testing.assert_array_equal(lengths, [100, 50])


def test_with_cuda_provider() -> None:
    providers = ["CUDAExecutionProvider"]
    manager = Manager({"providers": providers})

    assert manager.default_onnx_config.get("providers") == providers
    assert manager.preprocessor_max_workers == 1
    assert manager.use_numpy_preprocessors is False
    assert manager.use_conv_preprocessors is True
    assert manager.preprocessor_config.get("providers") == providers
    assert manager.resampler_config.get("providers") == providers


@pytest.mark.parametrize("provider", ["TensorrtExecutionProvider", "NvTensorRTRTXExecutionProvider"])
def test_with_tensorrt_provider(provider: str) -> None:
    providers = [provider]
    manager = Manager({"providers": providers})

    assert manager.default_onnx_config.get("providers") == providers
    assert manager.preprocessor_max_workers == 1
    assert manager.use_numpy_preprocessors is False
    assert manager.use_conv_preprocessors is True
    assert manager.preprocessor_config.get("providers") == providers
    assert manager.resampler_config.get("providers") == []


@pytest.mark.parametrize("provider", ["TensorrtExecutionProvider", "NvTensorRTRTXExecutionProvider"])
@pytest.mark.parametrize("quantization", ["int8", "ctx"])
def test_load_vad_keeps_explicit_tensorrt_for_export_variant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str, quantization: str
) -> None:
    model_path = tmp_path / f"model_{quantization}.onnx"
    model_path.touch()
    session = Mock()
    monkeypatch.setattr(rt, "InferenceSession", session)

    providers = [provider, "CPUExecutionProvider"]
    load_vad(
        "firered-vad",
        path=tmp_path,
        quantization=quantization,
        providers=providers,
        preprocessor_config={"use_numpy_preprocessors": True},
    )

    assert session.call_args.args == (model_path,)
    assert session.call_args.kwargs["providers"] == providers


@pytest.mark.parametrize("provider", ["TensorrtExecutionProvider", "NvTensorRTRTXExecutionProvider"])
def test_preprocessors_prefer_cuda(monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    providers = [provider, "CUDAExecutionProvider", "CPUExecutionProvider"]
    manager = Manager({"providers": providers, "provider_options": [{}, {"device_id": 1}, {}]})
    preprocessor = Mock()
    monkeypatch.setattr("onnx_asr.manager.OnnxPreprocessor", preprocessor)

    assert manager.default_onnx_config["providers"] == providers
    for name in ("kaldi_povey", "kaldi_hamming", "kaldi_vosk", "nemo80", "gigaam_v4", "ten", "whisper80"):
        manager._create_preprocessor(name)
        graph, options = preprocessor.call_args.args
        assert graph == f"{name}_conv"
        assert options["providers"] == providers[1:]
        assert options["provider_options"] == [{"device_id": 1}, {}]


@pytest.mark.parametrize("provider", ["TensorrtExecutionProvider", "NvTensorRTRTXExecutionProvider"])
@pytest.mark.parametrize("fallback", [[], ["CPUExecutionProvider"]])
def test_firered_tensorrt_stft(monkeypatch: pytest.MonkeyPatch, provider: str, fallback: list[str]) -> None:
    providers = [provider, *fallback]
    manager = Manager({"providers": providers})
    preprocessor = Mock()
    monkeypatch.setattr("onnx_asr.manager.OnnxPreprocessor", preprocessor)
    for name in ("kaldi_povey", "kaldi_hamming", "kaldi_vosk", "nemo80", "gigaam_v4", "ten", "whisper80"):
        manager._create_preprocessor(name)
        graph, options = preprocessor.call_args.args
        assert graph == (name if name == "kaldi_povey" else f"{name}_conv")
        assert options["providers"] == providers


@pytest.mark.parametrize("provider", ["TensorrtExecutionProvider", "NvTensorRTRTXExecutionProvider"])
@pytest.mark.parametrize("use_conv", [None, True, False])
def test_firered_preprocessor_graph(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str, use_conv: bool | None
) -> None:
    providers = [provider, "CUDAExecutionProvider"]
    (tmp_path / "model.onnx").touch()
    session = Mock()
    monkeypatch.setattr(rt, "InferenceSession", session)
    preprocessor = Mock()
    monkeypatch.setattr("onnx_asr.manager.OnnxPreprocessor", preprocessor)

    load_vad(
        "firered-vad",
        path=tmp_path,
        providers=providers,
        preprocessor_config={"max_concurrent_workers": 2, "use_conv_preprocessors": use_conv},
    )

    assert session.call_args.kwargs["providers"] == providers
    assert preprocessor.call_args.args[0] == ("kaldi_povey" if use_conv is False else "kaldi_povey_conv")
    assert preprocessor.call_args.args[1]["providers"] == (providers if use_conv is not None else providers[1:])


@pytest.mark.parametrize(
    ("provider", "prefix"),
    [("TensorrtExecutionProvider", "trt"), ("NvTensorRTRTXExecutionProvider", "nv")],
)
def test_wav2vec2_and_wespeaker_profiles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str, prefix: str
) -> None:
    asr = tmp_path / "model.onnx"
    asr.touch()
    (tmp_path / "vocab.txt").write_text("<blk> 0\n")
    se = tmp_path / "wespeaker" / "resnet34.onnx"
    se.parent.mkdir()
    se.touch()
    session = Mock()
    monkeypatch.setattr(rt, "InferenceSession", session)
    manager = Manager(
        {"providers": [provider], "tensorrt_profile": {"opt": {"batch": 2, "waveform_len_ms": 1005}}},
        preprocessor_config={"use_numpy_preprocessors": True},
    )
    manager.create_asr(create_asr_resolver("wav2vec2-ctc", local_dir=tmp_path))
    manager.create_se(create_se_resolver(local_dir=se.parent))
    profiles = {
        call.args[0]: call.kwargs["provider_options"][0]
        for call in session.call_args_list
        if isinstance(call.args[0], Path)
    }
    assert profiles[asr] == {
        f"{prefix}_profile_min_shapes": "input_values:1x400,input_lengths:1",
        f"{prefix}_profile_opt_shapes": "input_values:2x16080,input_lengths:2",
        f"{prefix}_profile_max_shapes": "input_values:4x480000,input_lengths:4",
    }
    assert profiles[se] == {
        f"{prefix}_profile_min_shapes": "feats:1x9x80",
        f"{prefix}_profile_opt_shapes": "feats:2x99x80",
        f"{prefix}_profile_max_shapes": "feats:4x2998x80",
    }


def test_loaders_forward_tensorrt_profile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    asr_path = tmp_path / "v2_ctc.onnx"
    vad_path = tmp_path / "model.onnx"
    asr_path.touch()
    vad_path.touch()
    (tmp_path / "v2_vocab.txt").write_text("<blk> 0\n")
    session = Mock()
    monkeypatch.setattr(rt, "InferenceSession", session)

    providers = ["TensorrtExecutionProvider", "CPUExecutionProvider"]
    load_model("gigaam-v2-ctc", path=tmp_path, providers=providers, tensorrt_profile={"max": {"batch": 8}})
    load_vad("firered-vad", path=tmp_path, providers=providers, tensorrt_profile={"max": {"batch": 1}})

    profiles = {
        call.args[0]: call.kwargs["provider_options"][0]["trt_profile_max_shapes"]
        for call in session.call_args_list
        if isinstance(call.args[0], Path)
    }
    assert profiles == {
        asr_path: "features:8x64x3001,feature_lengths:8",
        vad_path: "features:1x1000x80,lengths:1",
    }


@pytest.mark.parametrize(
    ("name", "filename", "config", "min_samples", "full_samples", "encoder_input"),
    [
        ("firered-vad", "model.onnx", "{}", 400, 160240, "features:4x1000x80,lengths:4"),
        (
            "firered-vad",
            "model.onnx",
            '{"window_duration_ms": 30000}',
            400,
            480240,
            "features:4x3000x80,lengths:4",
        ),
        (
            "nemo-marblenet-vad",
            "model.onnx",
            '{"window_duration_ms": 19980}',
            160,
            319680,
            "features:4x80x2000,lengths:4",
        ),
        ("gigaam-vad", "vad.onnx", "{}", 160160, 160160, "features:4x64x1000,lengths:4"),
        ("ten-vad", "model.onnx", "{}", 1024, 1024, None),
    ],
)
@pytest.mark.parametrize(
    ("provider", "prefix"),
    [("TensorrtExecutionProvider", "trt"), ("NvTensorRTRTXExecutionProvider", "nv")],
)
def test_vad_tensorrt_profiles_match_window(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    filename: str,
    config: str,
    min_samples: int,
    full_samples: int,
    encoder_input: str | None,
    provider: str,
    prefix: str,
) -> None:
    (tmp_path / filename).touch()
    (tmp_path / "config.json").write_text(config)
    session = Mock()
    monkeypatch.setattr(rt, "InferenceSession", session)

    providers = [provider, "CPUExecutionProvider"]
    load_vad(name, path=tmp_path, providers=providers, preprocessor_config={"providers": providers})

    encoder, frontend = session.call_args_list
    if encoder_input is not None:
        assert encoder.kwargs["provider_options"][0][f"{prefix}_profile_max_shapes"] == encoder_input
    else:
        assert encoder.kwargs["providers"] == ["CPUExecutionProvider"]
    options = frontend.kwargs["provider_options"][0]
    assert options[f"{prefix}_profile_min_shapes"] == f"waveforms:1x{min_samples},waveforms_lens:1"
    assert options[f"{prefix}_profile_opt_shapes"] == f"waveforms:1x{full_samples},waveforms_lens:1"
    assert options[f"{prefix}_profile_max_shapes"] == f"waveforms:4x{full_samples},waveforms_lens:4"


@pytest.mark.parametrize(
    ("name", "duration", "error"),
    [
        ("firered-vad", 3400, "must exceed"),
        ("firered-vad", 3401, "integer multiple"),
        ("nemo-marblenet-vad", 20000, "MarbleNet export limit"),
    ],
)
def test_reject_invalid_vad_window(tmp_path: Path, name: str, duration: int, error: str) -> None:
    (tmp_path / "model.onnx").touch()
    (tmp_path / "config.json").write_text(f'{{"window_duration_ms": {duration}}}')
    with pytest.raises(ValueError, match=error):
        load_vad(name, path=tmp_path)


@pytest.mark.parametrize(
    ("provider", "prefix"),
    [("TensorrtExecutionProvider", "trt"), ("NvTensorRTRTXExecutionProvider", "nv")],
)
def test_tensorrt_clamps_default_opt(provider: str, prefix: str) -> None:
    defaults = TensorRtOptions.profile_opt_shapes.copy()
    config = TensorRtOptions.add_profile(
        {"providers": [provider]},
        lambda batch, waveform_len_ms: f"signal:{batch}x{waveform_len_ms}",
        profile={"min": {"batch": 2}, "max": {"batch": 2, "waveform_len_ms": 5000}},
    )
    assert config["provider_options"] == [
        {
            f"{prefix}_profile_min_shapes": "signal:2x10",
            f"{prefix}_profile_opt_shapes": "signal:2x5000",
            f"{prefix}_profile_max_shapes": "signal:2x5000",
        }
    ]
    assert TensorRtOptions.profile_opt_shapes == defaults


@pytest.mark.parametrize(
    ("profile", "error"),
    [
        ({"min": {"batch": 0}}, "min.batch"),
        ({"max": {"waveform_len_ms": -1}}, "max.waveform_len_ms"),
        ({"min": {"batch": 8}}, "min.batch"),
        ({"opt": {"batch": 8}}, "opt.batch"),
        ({"min": {"waveform_len_ms": 5000}, "opt": {"waveform_len_ms": 1000}}, "opt.waveform_len_ms"),
    ],
)
def test_invalid_tensorrt_profile(profile: TensorRtProfile, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        TensorRtOptions.add_profile({"providers": ["TensorrtExecutionProvider"]}, Mock(), profile=profile)


@pytest.mark.parametrize("name", ["firered-vad", "nemo-marblenet-vad", "gigaam-vad"])
def test_vad_full_window_follows_model_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    (tmp_path / ("vad.onnx" if name == "gigaam-vad" else "model.onnx")).touch()
    monkeypatch.setattr(rt, "InferenceSession", Mock())
    resolver = create_vad_resolver(name, local_dir=tmp_path)

    def uses_full_window(manager: Manager, config: OnnxSessionOptions | None = None) -> bool:
        vad = manager.create_vad(resolver, config=config).vad
        assert isinstance(vad, BaseVad)
        return vad.use_full_window

    rtx: OnnxSessionOptions = {"providers": ["NvTensorRTRTXExecutionProvider", "CUDAExecutionProvider"]}
    manager = Manager(rtx)
    assert uses_full_window(manager)
    assert not uses_full_window(manager, {"providers": ["TensorrtExecutionProvider"]})
    assert uses_full_window(Manager({"providers": ["CPUExecutionProvider"]}), rtx)


def test_with_tensorrt_rtx_profile() -> None:
    provider = "NvTensorRTRTXExecutionProvider"
    config = TensorRtOptions.add_profile(
        {"providers": [(provider, {"nv_profile_opt_shapes": "signal:2x8000"})]},
        lambda batch, waveform_len_ms: f"signal:{batch}x{waveform_len_ms}",
    )

    assert config["providers"] == [provider]
    assert config["provider_options"] == [
        {
            "nv_profile_min_shapes": "signal:1x10",
            "nv_profile_max_shapes": "signal:4x30000",
            "nv_profile_opt_shapes": "signal:2x8000",
        }
    ]


@pytest.mark.parametrize(
    ("provider", "option"),
    [
        ("TensorrtExecutionProvider", "trt_profile_max_shapes"),
        ("NvTensorRTRTXExecutionProvider", "nv_profile_max_shapes"),
    ],
)
def test_tensorrt_profile_is_scoped_to_manager(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str, option: str
) -> None:
    encoder = tmp_path / "v2_rnnt_encoder.onnx"
    decoder = tmp_path / "v2_rnnt_decoder.onnx"
    joint = tmp_path / "v2_rnnt_joint.onnx"
    vad = tmp_path / "model.onnx"
    for path in (encoder, decoder, joint, vad):
        path.touch()
    (tmp_path / "v2_vocab.txt").write_text("<blk> 0\n")
    (tmp_path / "config.json").write_text(
        '{"encoder_hidden_size": 768, "decoder_layers": 1, "decoder_hidden_size": 320}'
    )
    asr_resolver = create_asr_resolver("gigaam-v2-rnnt", local_dir=tmp_path)
    vad_resolver = create_vad_resolver("firered-vad", local_dir=tmp_path)
    session = Mock()
    session.return_value.get_inputs.return_value = [Mock(shape=["batch", 1])]
    monkeypatch.setattr(rt, "InferenceSession", session)
    providers = [provider, "CPUExecutionProvider"]
    config: OnnxSessionOptions = {"providers": providers}
    batch8 = Manager({**config, "tensorrt_profile": {"max": {"batch": 8}}}, resampler_config=config)
    batch1 = Manager({**config, "tensorrt_profile": {"max": {"batch": 1}}})
    monkeypatch.setitem(TensorRtOptions.profile_max_shapes, "batch", 3)
    monkeypatch.setitem(TensorRtOptions.profile_max_shapes, "waveform_len_ms", 50_000)

    for manager, batch in ((batch8, 8), (batch1, 1), (batch8, 8)):
        session.reset_mock()
        manager.create_asr(asr_resolver, config=config)
        preprocessor, encoder_session, decoder_session, joint_session = session.call_args_list[:4]

        assert preprocessor.kwargs["provider_options"][0][option] == f"waveforms:{batch}x800000,waveforms_lens:{batch}"
        assert encoder_session.args == (encoder,)
        assert encoder_session.kwargs["provider_options"][0][option] == f"audio_signal:{batch}x64x5001,length:{batch}"
        assert decoder_session.args == (decoder,)
        assert joint_session.args == (joint,)
        assert decoder_session.kwargs["provider_options"][0][option] == (
            f"x:{batch}x1,h.1:1x{batch}x320,c.1:1x{batch}x320"
        )
        assert joint_session.kwargs["provider_options"][0][option] == f"enc:{batch}x768x1,dec:{batch}x320x1"
        assert all("tensorrt_profile" not in call.kwargs for call in session.call_args_list)

    session.reset_mock()
    batch8.create_asr(
        asr_resolver, config={"providers": providers, "tensorrt_profile": {"max": {"waveform_len_ms": 40_000}}}
    )
    preprocessor, encoder_session = session.call_args_list[:2]
    assert preprocessor.kwargs["provider_options"][0][option] == "waveforms:8x800000,waveforms_lens:8"
    assert encoder_session.kwargs["provider_options"][0][option] == "audio_signal:3x64x4001,length:3"
    assert all("tensorrt_profile" not in call.kwargs for call in session.call_args_list)

    profiled_vad = batch8.create_vad(vad_resolver)
    session.reset_mock()
    Manager(config).create_vad(vad_resolver)
    assert session.call_args_list[0].args == (vad,)
    assert session.call_args_list[0].kwargs["provider_options"][0][option] == "features:3x1000x80,lengths:3"

    session.reset_mock()
    _ = profiled_vad._resampler
    assert session.call_args.kwargs["provider_options"][0][option] == "waveforms:8x2400000,waveforms_lens:8"


@pytest.mark.parametrize("target", [8000, 16000])
@pytest.mark.parametrize(
    ("provider", "prefix"),
    [("TensorrtExecutionProvider", "trt"), ("NvTensorRTRTXExecutionProvider", "nv")],
)
def test_resampler_profiles(
    monkeypatch: pytest.MonkeyPatch, target: Literal[8000, 16000], provider: str, prefix: str
) -> None:
    session = Mock()
    monkeypatch.setattr(rt, "InferenceSession", session)
    manager = Manager(
        resampler_config={
            "providers": [provider],
            "tensorrt_profile": {"opt": {"batch": 2, "waveform_len_ms": 1001}, "max": {"waveform_len_ms": 30001}},
        }
    )
    manager._create_resampler(target)
    rates = [rate for rate in get_args(SampleRates) if rate != target]
    for rate, call in zip(rates, session.call_args_list, strict=True):
        assert call.kwargs["provider_options"][0] == {
            f"{prefix}_profile_min_shapes": f"waveforms:1x{rate // 100},waveforms_lens:1",
            f"{prefix}_profile_opt_shapes": f"waveforms:2x{ceil(rate * 1001 / 1000)},waveforms_lens:2",
            f"{prefix}_profile_max_shapes": f"waveforms:4x{ceil(rate * 30001 / 1000)},waveforms_lens:4",
        }


@pytest.mark.parametrize("provider_options", [None, [{"device_id": 1}]])
def test_with_providers_in_session_options(
    recwarn: pytest.WarningsRecorder, provider_options: list[dict[str, int]] | None
) -> None:
    options = rt.SessionOptions()
    if not hasattr(options, "has_providers"):
        pytest.skip("ONNX Runtime does not expose SessionOptions.has_providers()")
    device = next(device for device in rt.get_ep_devices() if device.ep_name == "CPUExecutionProvider")
    options.add_provider_for_devices([device], {})

    warning = "Automatic provider filtering and TensorRT shape profiles"
    with pytest.warns(UserWarning, match=warning) as emitted:
        manager = Manager({"sess_options": options, "provider_options": provider_options})
    assert len(emitted) == 1
    assert "set sess_options in the model's session configuration" in str(emitted[0].message)
    for config in (manager.default_onnx_config, manager.preprocessor_config, manager.resampler_config):
        assert config.get("sess_options") is options
        assert config.get("providers") is None
        assert config.get("provider_options") is None

    explicit_providers = ["CPUExecutionProvider"]
    explicit_options = [{"use_arena": 0}]
    with pytest.warns(UserWarning, match=warning):
        manager = Manager(
            {"sess_options": options, "providers": explicit_providers, "provider_options": explicit_options}
        )
    assert manager.default_onnx_config.get("providers") == explicit_providers
    assert manager.default_onnx_config.get("provider_options") == explicit_options

    Manager(preprocessor_config={"sess_options": options}, resampler_config={"sess_options": options})
    assert not recwarn


@pytest.mark.parametrize("providers", [None, []])
def test_with_session_options_without_providers(
    monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder, providers: list[str] | None
) -> None:
    get_available_providers = Mock(
        return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    monkeypatch.setattr(rt, "get_available_providers", get_available_providers)
    options = rt.SessionOptions()
    onnx_config: OnnxSessionOptions = {
        "sess_options": options,
        "providers": providers,
        "provider_options": [{"device_id": 1}],
    }
    manager = Manager(onnx_config)

    get_available_providers.assert_not_called()
    assert onnx_config.get("providers") == providers
    assert onnx_config.get("provider_options") == [{"device_id": 1}]
    for config in (manager.default_onnx_config, manager.preprocessor_config, manager.resampler_config):
        assert config.get("sess_options") is options
        assert config.get("providers") is None
        assert config.get("provider_options") is None
    assert manager.use_numpy_preprocessors is True
    assert not recwarn


def test_use_conv_preprocessors_override() -> None:
    manager = Manager(
        {"providers": ["CUDAExecutionProvider"]},
        preprocessor_config={"use_numpy_preprocessors": False, "use_conv_preprocessors": False},
    )
    assert manager.use_conv_preprocessors is False

    manager = Manager(
        {"providers": ["CPUExecutionProvider"]},
        preprocessor_config={"use_numpy_preprocessors": False, "use_conv_preprocessors": True},
    )
    assert manager.use_conv_preprocessors is True


def test_decoder_config_only_replaces_decoder_and_joiner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for role in ("encoder", "decoder", "joint"):
        (tmp_path / f"v2_rnnt_{role}.onnx").touch()
    (tmp_path / "v2_vocab.txt").write_text("<blk> 0\n")
    session = Mock()
    session.return_value.get_inputs.return_value = [Mock(shape=["batch", 1])]
    monkeypatch.setattr(rt, "InferenceSession", session)

    cpu = {"providers": ["CPUExecutionProvider"]}
    cuda: OnnxSessionOptions = {"providers": ["CUDAExecutionProvider"]}
    load_model("gigaam-v2-rnnt", path=tmp_path, asr_config=cuda, decoder_config={"providers": ["CPUExecutionProvider"]})
    encoder, decoder, joint = session.call_args_list[:3]
    assert encoder.kwargs == cuda
    assert decoder.kwargs == joint.kwargs == cpu

    session.reset_mock()
    load_model("gigaam-v2-rnnt", path=tmp_path, asr_config=cuda)
    assert all(call.kwargs == cuda for call in session.call_args_list[:3])

    # Legacy exports have no hidden dimensions. Leave profile selection to the provider.
    session.reset_mock()
    manager = Manager(cuda)
    resolver = create_asr_resolver("gigaam-v2-rnnt", local_dir=tmp_path)
    manager.create_asr(resolver, decoder_config={"providers": ["TensorrtExecutionProvider"]})
    decoder, joint = session.call_args_list[2:4]
    assert decoder.kwargs == joint.kwargs == {"providers": ["TensorrtExecutionProvider"]}


def test_decoder_profile_overrides_loader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for filename in ("encoder-model.onnx", "decoder_joint-model.onnx"):
        (tmp_path / filename).touch()
    (tmp_path / "vocab.txt").write_text("<blk> 0\n")
    session = Mock()
    monkeypatch.setattr(rt, "InferenceSession", session)
    (tmp_path / "config.json").write_text(
        '{"encoder_hidden_size": 1024, "decoder_layers": 2, "decoder_hidden_size": 640}'
    )
    load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        path=tmp_path,
        tensorrt_profile={"max": {"batch": 8}},
        decoder_config={
            "providers": [("TensorrtExecutionProvider", {"trt_fp16_enable": False})],
            "tensorrt_profile": {"min": {"batch": 4}, "opt": {"batch": 4}, "max": {"batch": 16}},
        },
    )
    options = session.call_args_list[1].kwargs["provider_options"][0]
    assert options["trt_fp16_enable"] is False
    for point, batch in (("min", 1), ("opt", 4), ("max", 16)):
        assert options[f"trt_profile_{point}_shapes"] == (
            f"encoder_outputs:{batch}x1024x1,targets:{batch}x1,target_length:{batch},"
            f"input_states_1:2x{batch}x640,input_states_2:2x{batch}x640"
        )


def test_kaldi_explicit_decoder_providers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model = tmp_path / "am"
    model.mkdir()
    for role in ("encoder", "decoder", "joiner"):
        (model / f"{role}.onnx").touch()
    (model / "tokens.txt").write_text("<blk> 0\n")
    session = Mock()
    monkeypatch.setattr(rt, "InferenceSession", session)
    load_model(
        "kaldi-rnnt",
        path=tmp_path,
        providers=["TensorrtExecutionProvider", "CPUExecutionProvider"],
        tensorrt_profile={"max": {"batch": 8}},
        decoder_config={"providers": ["TensorrtExecutionProvider", "CPUExecutionProvider"]},
        preprocessor_config={"use_numpy_preprocessors": True},
    )
    encoder, decoder, joiner = session.call_args_list[:3]
    assert encoder.kwargs["providers"] == ["CPUExecutionProvider"]
    assert decoder.kwargs == joiner.kwargs == {"providers": ["TensorrtExecutionProvider", "CPUExecutionProvider"]}
