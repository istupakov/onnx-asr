"""Loader for ASR and VAD models."""

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import onnxruntime as rt

from onnx_asr import manager
from onnx_asr.adapters import TextResultsAsrAdapter, VadAdapter
from onnx_asr.model_specs import (
    AsrNames,
    AsrTypeNames,
    VadNames,
    VadTypeNames,
    create_asr_resolver,
    create_vad_resolver,
)
from onnx_asr.onnx import OnnxSessionOptions, Provider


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
    asr_config: OnnxSessionOptions | None = None,
    preprocessor_config: manager.PreprocessorRuntimeConfig | None = None,
    resampler_config: OnnxSessionOptions | None = None,
    cpu_preprocessing: bool | None = None,
) -> TextResultsAsrAdapter:
    """Load ASR model.

    Args:
        model: Model name, model type, Hugging Face repository ID, or local directory
            starting with `./`. In the last case, the type is read from `config.json`.
            Supported model names and types include:

                GigaAM v2 (`gigaam-v2-ctc` | `gigaam-v2-rnnt`)
                GigaAM v3 (`gigaam-v3-ctc` | `gigaam-v3-rnnt` |
                           `gigaam-v3-e2e-ctc` | `gigaam-v3-e2e-rnnt`)
                GigaAM v4 (`gigaam-v4-ctc` | `gigaam-v4-e2e-ctc` |
                           `gigaam-v4-rnnt` | `gigaam-v4-e2e-rnnt`)
                GigaAM Multilingual (`gigaam-multilingual-ctc` | `gigaam-multilingual-large-ctc`)
                GigaAM Multilingual v2 (`gigaam-multilingual-v2-rnnt` | `gigaam-multilingual-v2-e2e-rnnt`)
                Kaldi Transducer (`kaldi-rnnt`)
                NeMo Conformer (`nemo-conformer-ctc` | `nemo-conformer-rnnt` | `nemo-conformer-tdt` |
                                `nemo-conformer-aed`)
                NeMo FastConformer Hybrid Large Ru P&C (`nemo-fastconformer-ru-ctc` |
                                                        `nemo-fastconformer-ru-rnnt`)
                NeMo Parakeet 0.6B En (`nemo-parakeet-ctc-0.6b` | `nemo-parakeet-rnnt-0.6b` |
                                       `nemo-parakeet-tdt-0.6b-v2`)
                NeMo Parakeet 0.6B Multilingual (`nemo-parakeet-tdt-0.6b-v3`)
                NeMo Canary (`nemo-canary-1b-v2`)
                T-One (`t-one-ctc` | `t-tech/t-one`)
                Vosk (`vosk` | `alphacep/vosk-model-ru` | `alphacep/vosk-model-small-ru`)
                Wav2Vec2 CTC (`wav2vec2-ctc`)
                Whisper exported with onnxruntime (`whisper-ort` | `whisper-base`)
                Whisper exported with Optimum (`whisper` or a repository ID such as
                                               `onnx-community/whisper-large-v3-turbo`)
        path: Local model directory or download destination. Omit when `model` is a local path.
        repo_id: Explicit Hugging Face repository ID. If `model` is omitted, read the type from `config.json`.
        revision: Hugging Face branch, tag or commit hash. Ignored when loading local files.
        subfolder: Exact relative directory within the repository or local directory.
            `None` uses the default subfolder, and `""` selects the root.
        quantization: Model quantization (`None` | `int8` | ... ).
        sess_options: Default SessionOptions for onnxruntime.
        providers: Default providers for onnxruntime.
        provider_options: Options corresponding to the explicit providers list. Ignored without providers.
        asr_config: ASR ONNX config.
        preprocessor_config: Preprocessor ONNX and concurrency config.
        resampler_config: Resampler ONNX config.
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

    model_manager = manager.Manager(
        sess_options,
        providers,
        provider_options,
        preprocessor_config=preprocessor_config,
        resampler_config=resampler_config,
    )

    resolver = create_asr_resolver(model, local_dir=path, repo_id=repo_id, revision=revision, subfolder=subfolder)
    return model_manager.create_asr(resolver, quantization=quantization, config=asr_config)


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
    vad_config: OnnxSessionOptions | None = None,
    preprocessor_config: manager.PreprocessorRuntimeConfig | None = None,
    resampler_config: OnnxSessionOptions | None = None,
) -> VadAdapter:
    """Load VAD model.

    Args:
        model: Model name, model type, Hugging Face repository ID, or local directory
            starting with `./`. In the last case, the type is read from `config.json`.
            Pass `None` to read the type from `config.json`.
        path: Local model directory or download destination. Omit when `model` is a local path.
        repo_id: Explicit Hugging Face repository ID.
        revision: Hugging Face branch, tag or commit hash. Ignored when loading local files.
        subfolder: Exact relative directory within the repository or local directory.
            `None` uses the default subfolder, and `""` selects the root.
        quantization: Model quantization (`None` | `int8` | ... ).
        sess_options: Optional SessionOptions for onnxruntime.
        providers: Optional providers for onnxruntime.
        provider_options: Options corresponding to the explicit providers list. Ignored without providers.
        vad_config: VAD ONNX config.
        preprocessor_config: Preprocessor ONNX and concurrency config.
        resampler_config: Resampler ONNX config.

    Returns:
        Loaded VAD model.

    Raises:
        utils.ModelLoadingError: Model loading error (onnx-asr specific).

    """
    model_manager = manager.Manager(
        sess_options,
        providers,
        provider_options,
        preprocessor_config=preprocessor_config,
        resampler_config=resampler_config,
    )
    resolver = create_vad_resolver(model, local_dir=path, repo_id=repo_id, revision=revision, subfolder=subfolder)
    return model_manager.create_vad(
        resolver,
        quantization=quantization,
        config=vad_config,
    )
