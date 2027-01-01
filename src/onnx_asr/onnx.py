"""Helpers for ONNX."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias, TypedDict

if TYPE_CHECKING:
    import numpy.typing as npt
    import onnxruntime as rt

Provider: TypeAlias = Literal[
    "CPUExecutionProvider",
    "CUDAExecutionProvider",
    "TensorrtExecutionProvider",
    "NvTensorRTRTXExecutionProvider",
    "CoreMLExecutionProvider",
    "MLXExecutionProvider",
    "DmlExecutionProvider",
    "WebGpuExecutionProvider",
]
"""Common ONNX Runtime provider names. Session settings also accept other names as strings."""


class TensorRtProfileShape(TypedDict, total=False):
    """Audio input dimensions at one point of a TensorRT profile."""

    batch: int
    """Number of recordings in the batch."""
    waveform_len_ms: int
    """Duration of each waveform in milliseconds."""


class TensorRtProfile(TypedDict, total=False):
    """Overrides for the default TensorRT shape profile."""

    min: TensorRtProfileShape
    """Smallest input dimensions supported by the profile."""
    opt: TensorRtProfileShape
    """Input dimensions TensorRT optimizes for."""
    max: TensorRtProfileShape
    """Largest input dimensions supported by the profile."""


class OnnxSessionOptions(TypedDict, total=False):
    """Options for creating an ONNX Runtime session."""

    sess_options: rt.SessionOptions | None
    """ONNX Session options."""
    providers: Sequence[str | Provider | tuple[str | Provider, dict[Any, Any]]] | None
    """ONNX providers."""
    provider_options: Sequence[dict[Any, Any]] | None
    """One options dictionary per provider, in the same order. Requires a list of provider names."""
    tensorrt_profile: TensorRtProfile | None
    """Overrides for the global TensorRT shape defaults. None supplies no override."""


class TensorRtOptions:
    """Mutable, process-wide defaults for generated TensorRT shape profiles."""

    profile_min_shapes: ClassVar[dict[str, int]] = {"batch": 1, "waveform_len_ms": 10}
    """Minimal value for model input shapes."""
    profile_max_shapes: ClassVar[dict[str, int]] = {"batch": 4, "waveform_len_ms": 30_000}
    """Maximal value for model input shapes."""
    profile_opt_shapes: ClassVar[dict[str, int]] = {"batch": 1, "waveform_len_ms": 20_000}
    """Optimal value for model input shapes."""

    @classmethod
    def add_profile(
        cls,
        onnx_options: OnnxSessionOptions,
        transform_shapes: Callable[..., str],
        *,
        profile: TensorRtProfile | None = None,
        waveform_samples: tuple[int, int] | None = None,
    ) -> OnnxSessionOptions:
        """Generate graph-specific shape options for the selected TensorRT providers.

        Unspecified profile fields use the current global defaults, or the
        given 16 kHz waveform range for durations. Transforms may request the
        profile point (min, opt, max) with a named point parameter.
        Explicit provider options take precedence over generated shape options.
        """
        if not set(get_onnx_providers(onnx_options)).intersection(cls.get_provider_names()):
            return onnx_options

        overrides = profile if profile is not None else {}
        dimensions: dict[str, dict[str, int]] = {
            "min": dict(cls.profile_min_shapes, **overrides.get("min", {})),
            "opt": dict(cls.profile_opt_shapes, **overrides.get("opt", {})),
            "max": dict(cls.profile_max_shapes, **overrides.get("max", {})),
        }
        prefixes = {"TensorrtExecutionProvider": "trt", "NvTensorRTRTXExecutionProvider": "nv"}
        if waveform_samples is not None:
            min_ms, max_ms = (samples // 16 for samples in waveform_samples)
            max_override = overrides.get("max", {}).get("waveform_len_ms", max_ms)
            if min_ms < max_ms and max_override < max_ms:
                providers = _merge_onnx_provider_options(onnx_options)
                if any(
                    provider in providers and f"{prefix}_profile_max_shapes" not in providers[provider]
                    for provider, prefix in prefixes.items()
                ):
                    msg = f"TensorRT profile max waveform_len_ms must cover the {max_ms} ms VAD input."
                    raise ValueError(msg)
            min_ms = min(max_ms, max(min_ms, overrides.get("min", {}).get("waveform_len_ms", min_ms)))
            opt_ms = min(max_ms, max(min_ms, overrides.get("opt", {}).get("waveform_len_ms", max_ms)))
            for point, duration in (("min", min_ms), ("opt", opt_ms), ("max", max_ms)):
                dimensions[point]["waveform_len_ms"] = duration

        for key in ("batch", "waveform_len_ms"):
            lower, upper = dimensions["min"][key], dimensions["max"][key]
            if not 0 < lower <= upper:
                msg = f"TensorRT profile requires 0 < min.{key} <= max.{key}, got {lower} and {upper}."
                raise ValueError(msg)
            opt = dimensions["opt"][key]
            if key in overrides.get("opt", {}) and not lower <= opt <= upper:
                msg = f"TensorRT profile opt.{key} must be between {lower} and {upper}, got {opt}."
                raise ValueError(msg)
            dimensions["opt"][key] = min(upper, max(lower, opt))

        with_point = "point" in signature(transform_shapes).parameters
        shapes = {
            point: transform_shapes(point=point, **dims) if with_point else transform_shapes(**dims)
            for point, dims in dimensions.items()
        }
        return update_onnx_providers(
            onnx_options,
            default_options={
                provider: {f"{prefix}_profile_{point}_shapes": shape for point, shape in shapes.items()}
                for provider, prefix in prefixes.items()
            },
        )

    @staticmethod
    def get_provider_names() -> list[Provider]:
        """Get TensorRT provider names."""
        return ["TensorrtExecutionProvider", "NvTensorRTRTXExecutionProvider"]

    @classmethod
    def max_waveform_ms(cls, onnx_options: OnnxSessionOptions) -> int | None:
        """Return the waveform limit for the generated TensorRT profile."""
        if not set(get_onnx_providers(onnx_options)).intersection(cls.get_provider_names()):
            return None
        profile = onnx_options.get("tensorrt_profile") or {}
        return profile.get("max", {}).get("waveform_len_ms", cls.profile_max_shapes["waveform_len_ms"])

    @staticmethod
    def is_low_precision(onnx_options: OnnxSessionOptions) -> bool:
        """Check if TensorRT provider use int8/fp16/bf16 precision."""
        trt_config = _merge_onnx_provider_options(onnx_options).get("TensorrtExecutionProvider", {})
        return bool(
            trt_config.get("trt_int8_enable", False)
            or trt_config.get("trt_fp16_enable", False)
            or trt_config.get("trt_bf16_enable", False)
        )


def _merge_onnx_provider_options(onnx_options: OnnxSessionOptions) -> dict[str, dict[Any, Any]]:
    providers = onnx_options.get("providers")
    if providers is None:
        return {}

    provider_options = onnx_options.get("provider_options")
    merged_providers: dict[str, dict[Any, Any]] = {}
    if provider_options is None:
        for provider in providers:
            if isinstance(provider, tuple):
                merged_providers[provider[0]] = provider[1]
            else:
                merged_providers[provider] = {}
    else:
        for name, options in zip(providers, provider_options, strict=True):
            assert isinstance(name, str)
            merged_providers[name] = options

    return merged_providers


def update_onnx_providers(
    onnx_options: OnnxSessionOptions,
    *,
    default_options: dict[str | Provider, dict[Any, Any]] | None = None,
    new_options: dict[str | Provider, dict[Any, Any]] | None = None,
    excluded_providers: Sequence[str | Provider] | None = None,
) -> OnnxSessionOptions:
    """Update or exclude providers from the existing list without adding providers.

    For each retained provider, explicit options override `default_options`,
    and `new_options` override both.
    """
    providers_dict = _merge_onnx_provider_options(onnx_options)
    if not providers_dict:
        return onnx_options
    default_options = default_options or {}
    new_options = new_options or {}
    excluded_providers = excluded_providers or []

    providers_dict = {
        name: default_options.get(name, {}) | options | new_options.get(name, {})
        for name, options in providers_dict.items()
        if name not in excluded_providers
    }
    return {**onnx_options, "providers": list(providers_dict.keys()), "provider_options": list(providers_dict.values())}


def get_onnx_providers(onnx_options: OnnxSessionOptions) -> list[str]:
    """Get providers list from onnxruntime options."""
    return list(_merge_onnx_provider_options(onnx_options).keys())


def create_onnx_session(
    model: str | Path | bytes,
    onnx_options: OnnxSessionOptions,
    *,
    transform_shapes: Callable[..., str] | None = None,
    waveform_samples: tuple[int, int] | None = None,
) -> rt.InferenceSession:
    """Create a session using only ONNX Runtime options and graph-specific shapes."""
    import onnxruntime as rt  # noqa: PLC0415

    options = onnx_options.copy()
    profile = options.pop("tensorrt_profile", None)
    if transform_shapes is not None:
        options = TensorRtOptions.add_profile(
            options, transform_shapes, profile=profile, waveform_samples=waveform_samples
        )
    return rt.InferenceSession(model, **options)


def create_ort_value(array: npt.NDArray[Any], device_type: str = "cpu", device_id: int = 0) -> rt.OrtValue:
    """Create an ONNX Runtime value from a NumPy array on the selected device."""
    import onnxruntime as rt  # noqa: PLC0415

    return rt.OrtValue.ortvalue_from_numpy(array, device_type, device_id)


def get_onnx_device(session: rt.InferenceSession) -> tuple[str, int]:
    """Get onnxruntime device type and id from session."""
    if hasattr(session, "get_output_memory_infos"):
        info = session.get_output_memory_infos()[0]
        # Plugin allocator names can differ from the device types accepted by IO binding.
        name = info.name.lower()
        device_type = {"webgpu_buf": "webgpu", "tensorrtrtx": "cuda"}.get(name, name)
        if device_type in {"cuda", "dml", "cann", "webgpu"}:
            return device_type, info.device_id
        return "cpu", 0

    provider = session.get_providers()[0]
    match provider:
        case "CUDAExecutionProvider" | "ROCMExecutionProvider":
            device_type = "cuda"
        case "DmlExecutionProvider":
            device_type = "dml"
        case _:
            return "cpu", 0

    return device_type, int(session.get_provider_options()[provider].get("device_id", 0))
