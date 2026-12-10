from pathlib import Path
from unittest.mock import Mock

import onnxruntime as rt
import pytest

from onnx_asr import load_model, load_vad
from onnx_asr.manager import Manager
from onnx_asr.model_specs import create_asr_resolver, create_vad_resolver
from onnx_asr.onnx import OnnxSessionOptions, TensorRtOptions


def test_with_cpu_provider() -> None:
    providers = ["CPUExecutionProvider"]
    manager = Manager({"providers": providers})

    assert manager.default_onnx_config.get("providers") == providers
    assert manager.preprocessor_max_workers == 1
    assert manager.use_numpy_preprocessors is True
    assert manager.use_conv_preprocessors is False
    assert manager.preprocessor_config.get("providers") == providers
    assert manager.resampler_config.get("providers") == providers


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
        asr_path: "features:8x64x3000,feature_lengths:8",
        vad_path: "features:1x1000x80,lengths:1",
    }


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
    asr_resolver = create_asr_resolver("gigaam-v2-rnnt", local_dir=tmp_path)
    vad_resolver = create_vad_resolver("firered-vad", local_dir=tmp_path)
    session = Mock()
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
        assert encoder_session.kwargs["provider_options"][0][option] == f"audio_signal:{batch}x64x5000,length:{batch}"
        assert decoder_session.args == (decoder,)
        assert joint_session.args == (joint,)
        assert decoder_session.kwargs == joint_session.kwargs == config
        assert all("tensorrt_profile" not in call.kwargs for call in session.call_args_list)

    session.reset_mock()
    batch8.create_asr(
        asr_resolver, config={"providers": providers, "tensorrt_profile": {"max": {"waveform_len_ms": 40_000}}}
    )
    preprocessor, encoder_session = session.call_args_list[:2]
    assert preprocessor.kwargs["provider_options"][0][option] == "waveforms:8x800000,waveforms_lens:8"
    assert encoder_session.kwargs["provider_options"][0][option] == "audio_signal:3x64x4000,length:3"
    assert all("tensorrt_profile" not in call.kwargs for call in session.call_args_list)

    profiled_vad = batch8.create_vad(vad_resolver)
    session.reset_mock()
    Manager(config).create_vad(vad_resolver)
    assert session.call_args_list[0].args == (vad,)
    assert session.call_args_list[0].kwargs["provider_options"][0][option] == "features:3x1000x80,lengths:3"

    session.reset_mock()
    _ = profiled_vad._resampler
    assert session.call_args.kwargs["provider_options"][0][option] == "waveforms:8x2400000,waveforms_lens:8"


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
