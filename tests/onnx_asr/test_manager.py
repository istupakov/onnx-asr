import onnxruntime as rt
import pytest

from onnx_asr.manager import Manager
from onnx_asr.onnx import TensorRtOptions


def test_with_cpu_provider() -> None:
    providers = ["CPUExecutionProvider"]
    manager = Manager(providers=providers)

    assert manager.default_onnx_config.get("providers") == providers
    assert manager.preprocessor_max_workers == 1
    assert manager.use_numpy_preprocessors is True
    assert manager.use_conv_preprocessors is False
    assert manager.preprocessor_config.get("providers") == providers
    assert manager.resampler_config.get("providers") == providers


def test_with_cuda_provider() -> None:
    providers = ["CUDAExecutionProvider"]
    manager = Manager(providers=providers)

    assert manager.default_onnx_config.get("providers") == providers
    assert manager.preprocessor_max_workers == 1
    assert manager.use_numpy_preprocessors is False
    assert manager.use_conv_preprocessors is True
    assert manager.preprocessor_config.get("providers") == providers
    assert manager.resampler_config.get("providers") == providers


@pytest.mark.parametrize("provider", ["TensorrtExecutionProvider", "NvTensorRTRTXExecutionProvider"])
def test_with_tensorrt_provider(provider: str) -> None:
    providers = [provider]
    manager = Manager(providers=providers)

    assert manager.default_onnx_config.get("providers") == providers
    assert manager.preprocessor_max_workers == 1
    assert manager.use_numpy_preprocessors is False
    assert manager.use_conv_preprocessors is True
    assert manager.preprocessor_config.get("providers") == providers
    assert manager.resampler_config.get("providers") == []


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
        manager = Manager(sess_options=options, provider_options=provider_options)
    assert len(emitted) == 1
    for config in (manager.default_onnx_config, manager.preprocessor_config, manager.resampler_config):
        assert config.get("sess_options") is options
        assert config.get("providers") is None
        assert config.get("provider_options") is None

    explicit_providers = ["CPUExecutionProvider"]
    explicit_options = [{"use_arena": 0}]
    with pytest.warns(UserWarning, match=warning):
        manager = Manager(sess_options=options, providers=explicit_providers, provider_options=explicit_options)
    assert manager.default_onnx_config.get("providers") == explicit_providers
    assert manager.default_onnx_config.get("provider_options") == explicit_options

    Manager(preprocessor_config={"sess_options": options}, resampler_config={"sess_options": options})
    assert not recwarn


@pytest.mark.parametrize("providers", [None, []])
def test_with_session_options_without_providers(
    monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder, providers: list[str] | None
) -> None:
    monkeypatch.setattr(rt, "get_available_providers", lambda: ["AzureExecutionProvider", "CPUExecutionProvider"])
    manager = Manager(sess_options=rt.SessionOptions(), providers=providers, provider_options=[{"device_id": 1}])

    assert manager.default_onnx_config.get("providers") == ["CPUExecutionProvider"]
    assert manager.default_onnx_config.get("provider_options") is None
    assert not recwarn


def test_use_conv_preprocessors_override() -> None:
    manager = Manager(
        providers=["CUDAExecutionProvider"],
        preprocessor_config={"use_numpy_preprocessors": False, "use_conv_preprocessors": False},
    )
    assert manager.use_conv_preprocessors is False

    manager = Manager(
        providers=["CPUExecutionProvider"],
        preprocessor_config={"use_numpy_preprocessors": False, "use_conv_preprocessors": True},
    )
    assert manager.use_conv_preprocessors is True
