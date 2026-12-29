"""Loader for ASR and VAD models."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from onnx_asr.adapters import TextResultsAsrAdapter, VadAdapter
from onnx_asr.manager import Manager, PreprocessorRuntimeConfig
from onnx_asr.model_specs import (
    AsrNames,
    AsrTypeNames,
    VadNames,
    VadTypeNames,
    create_asr_resolver,
    create_vad_resolver,
)
from onnx_asr.onnx import OnnxSessionOptions, Provider, TensorRtProfile

if TYPE_CHECKING:
    import onnxruntime as rt


def load_model(
    model: str | AsrNames | AsrTypeNames | None = None,
    path: str | Path | None = None,
    *,
    repo_id: str | None = None,
    revision: str | None = None,
    subfolder: str | None = None,
    quantization: str | None = None,
    sess_options: rt.SessionOptions | None = None,
    providers: Sequence[str | Provider | tuple[str | Provider, dict[Any, Any]]] | None = None,
    provider_options: Sequence[dict[Any, Any]] | None = None,
    tensorrt_profile: TensorRtProfile | None = None,
    asr_config: OnnxSessionOptions | None = None,
    decoder_config: OnnxSessionOptions | None = None,
    preprocessor_config: PreprocessorRuntimeConfig | None = None,
    resampler_config: OnnxSessionOptions | None = None,
    cpu_preprocessing: bool | None = None,
) -> TextResultsAsrAdapter:
    """Load ASR model.

    Args:
        model: Model name, model type, Hugging Face repository ID, or local directory
            starting with `./`. The model type is read from `config.json` when
            `model` is a local directory, an unregistered repository ID, or `None`.
            See [supported model names](https://istupakov.github.io/onnx-asr/supported-models/#supported-model-names)
            and [model types](https://istupakov.github.io/onnx-asr/supported-models/#supported-model-types).
        path: Local directory or download destination. Omit when `model` is a local path.
        repo_id: Hugging Face repository ID. Overrides the default repository for the model.
        revision: Hugging Face branch, tag, or commit hash. Ignored for local files.
        subfolder: Exact relative directory within the repository or local directory.
            `None` uses the default subfolder, and `""` selects the root.
        quantization: Export variant (e.g. `int8` or `fp16`). `None` uses the default variant.
        sess_options: Default ONNX Runtime session options.
        providers: Execution providers in priority order. If omitted, use
            the providers selected in `sess_options` or the ONNX Runtime default (CPU).
        provider_options: One options dictionary per provider, in the same order.
            When supplied, `providers` must contain names only. Ignored without providers.
        tensorrt_profile: TensorRT shape overrides for this load. A profile in a component's
            session options takes precedence.
        asr_config: Session options for the ASR model only, replacing the default model session options.
        decoder_config: ONNX Runtime session options for decoding. Omit to use the ASR model settings.
        preprocessor_config: Preprocessor ONNX options and runtime settings.
        resampler_config: ONNX options for resampling.
        cpu_preprocessing: Deprecated and ignored, use `preprocessor_config` and `resampler_config` instead.

    Returns:
        ASR adapter.

    Raises:
        utils.ModelLoadingError: Model loading error (onnx-asr specific).

    """
    if cpu_preprocessing is not None:
        warnings.warn(
            "onnx-asr: The cpu_preprocessing argument is deprecated and ignored "
            "(use preprocessor_config and resampler_config).",
            stacklevel=2,
        )

    manager = Manager(
        onnx_config={
            "sess_options": sess_options,
            "providers": providers,
            "provider_options": provider_options,
            "tensorrt_profile": tensorrt_profile,
        },
        preprocessor_config=preprocessor_config,
        resampler_config=resampler_config,
    )
    resolver = create_asr_resolver(model, local_dir=path, repo_id=repo_id, revision=revision, subfolder=subfolder)
    return manager.create_asr(resolver, quantization=quantization, config=asr_config, decoder_config=decoder_config)


def load_vad(
    model: str | VadNames | VadTypeNames | None = None,
    path: str | Path | None = None,
    *,
    repo_id: str | None = None,
    revision: str | None = None,
    subfolder: str | None = None,
    quantization: str | None = None,
    sess_options: rt.SessionOptions | None = None,
    providers: Sequence[str | Provider | tuple[str | Provider, dict[Any, Any]]] | None = None,
    provider_options: Sequence[dict[Any, Any]] | None = None,
    tensorrt_profile: TensorRtProfile | None = None,
    vad_config: OnnxSessionOptions | None = None,
    preprocessor_config: PreprocessorRuntimeConfig | None = None,
    resampler_config: OnnxSessionOptions | None = None,
) -> VadAdapter:
    """Load VAD model.

    Args:
        model: Model name, model type, Hugging Face repository ID, or local directory
            starting with `./`. The model type is read from `config.json` when
            `model` is a local directory, an unregistered repository ID, or `None`.
            See [supported VAD names and types](https://istupakov.github.io/onnx-asr/supported-models/#supported-vad-names).
        path: Local directory or download destination. Omit when `model` is a local path.
        repo_id: Hugging Face repository ID. Overrides the default repository for the model.
        revision: Hugging Face branch, tag, or commit hash. Ignored for local files.
        subfolder: Exact relative directory within the repository or local directory.
            `None` uses the default subfolder, and `""` selects the root.
        quantization: Export variant (e.g. `int8` or `fp16`). `None` uses the default variant.
        sess_options: Default ONNX Runtime session options.
        providers: Execution providers in priority order. If omitted, use
            the providers selected in `sess_options` or the ONNX Runtime default (CPU).
        provider_options: One options dictionary per provider, in the same order.
            When supplied, `providers` must contain names only. Ignored without providers.
        tensorrt_profile: TensorRT shape overrides for this load. A profile in a component's
            session options takes precedence.
        vad_config: Session options for the VAD model only, replacing the default model session options.
        preprocessor_config: Preprocessor ONNX options and runtime settings.
        resampler_config: ONNX options for resampling.

    Returns:
        VAD adapter.

    Raises:
        utils.ModelLoadingError: Model loading error (onnx-asr specific).

    """
    manager = Manager(
        onnx_config={
            "sess_options": sess_options,
            "providers": providers,
            "provider_options": provider_options,
            "tensorrt_profile": tensorrt_profile,
        },
        preprocessor_config=preprocessor_config,
        resampler_config=resampler_config,
    )
    resolver = create_vad_resolver(model, local_dir=path, repo_id=repo_id, revision=revision, subfolder=subfolder)
    return manager.create_vad(resolver, quantization=quantization, config=vad_config)
