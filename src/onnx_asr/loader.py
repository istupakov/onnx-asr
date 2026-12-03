"""Loader for ASR and VAD models."""

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias

import onnxruntime as rt
from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OnnxRuntimeFail  # type: ignore[import-not-found]

from onnx_asr.adapters import SeAdapter, TextResultsAsrAdapter
from onnx_asr.asr import Asr, Preprocessor
from onnx_asr.models.gigaam import (
    GigaamMultilingualCtc,
    GigaamMultilingualV2E2eRnnt,
    GigaamMultilingualV2Rnnt,
    GigaamV2Ctc,
    GigaamV2Rnnt,
    GigaamV3E2eCtc,
    GigaamV3E2eRnnt,
    GigaamV4Ctc,
    GigaamV4E2eCtc,
    GigaamV4E2eRnnt,
    GigaamV4Rnnt,
)
from onnx_asr.models.kaldi import KaldiTransducer
from onnx_asr.models.nemo import NemoConformerAED, NemoConformerCtc, NemoConformerRnnt, NemoConformerTdt
from onnx_asr.models.pyannote import PyAnnoteVad
from onnx_asr.models.silero import SileroVad
from onnx_asr.models.tone import TOneCtc
from onnx_asr.models.wav2vec2 import Wav2Vec2Ctc
from onnx_asr.models.wespeaker import WespeakerEmbeddings
from onnx_asr.models.whisper import WhisperHf, WhisperOrt
from onnx_asr.onnx import OnnxSessionOptions, Provider, TensorRtOptions, get_onnx_providers, update_onnx_providers
from onnx_asr.preprocessors.numpy_preprocessor import (
    GigaamPreprocessorNumpy,
    KaldiPreprocessorNumpy,
    NemoPreprocessorNumpy,
    WhisperPreprocessorNumpy,
)
from onnx_asr.preprocessors.preprocessor import ConcurrentPreprocessor, IdentityPreprocessor, OnnxPreprocessor
from onnx_asr.preprocessors.resampler import Resampler
from onnx_asr.resolver import Resolver
from onnx_asr.se import SpeakerEmbedding
from onnx_asr.utils import (
    ModelNotSupportedError,
)
from onnx_asr.vad import Vad

_TROUBLESHOOTING_URL = "https://istupakov.github.io/onnx-asr/troubleshooting/"

AsrNames = Literal[
    "gigaam-v2-ctc",
    "gigaam-v2-rnnt",
    "gigaam-v3-ctc",
    "gigaam-v3-rnnt",
    "gigaam-v3-e2e-ctc",
    "gigaam-v3-e2e-rnnt",
    "gigaam-v4-ctc",
    "gigaam-v4-rnnt",
    "gigaam-v4-e2e-ctc",
    "gigaam-v4-e2e-rnnt",
    "gigaam-multilingual-ctc",
    "gigaam-multilingual-large-ctc",
    "gigaam-multilingual-v2-rnnt",
    "gigaam-multilingual-v2-e2e-rnnt",
    "nemo-fastconformer-ru-ctc",
    "nemo-fastconformer-ru-rnnt",
    "nemo-parakeet-ctc-0.6b",
    "nemo-parakeet-rnnt-0.6b",
    "nemo-parakeet-tdt-0.6b-v2",
    "nemo-parakeet-tdt-0.6b-v3",
    "nemo-canary-1b-v2",
    "alphacep/vosk-model-ru",
    "alphacep/vosk-model-small-ru",
    "t-tech/t-one",
    "whisper-base",
]
"""Supported ASR model names (can be automatically downloaded from the Hugging Face)."""

AsrTypeNames = Literal[
    "kaldi-rnnt",
    "nemo-conformer-ctc",
    "nemo-conformer-rnnt",
    "nemo-conformer-tdt",
    "nemo-conformer-aed",
    "t-one-ctc",
    "vosk",
    "wav2vec2-ctc",
    "whisper-ort",
    "whisper",
]
"""Supported ASR model types."""

VadNames = Literal["silero", "onnx-community/pyannote-segmentation-3.0"]
"""Supported VAD model names (can be automatically downloaded from the Hugging Face)."""

VadTypeNames = Literal["pyannote"]
"""Supported VAD model types."""

AsrTypes: TypeAlias = (
    GigaamV2Ctc
    | GigaamV2Rnnt
    | KaldiTransducer
    | NemoConformerCtc
    | NemoConformerRnnt
    | NemoConformerAED
    | TOneCtc
    | Wav2Vec2Ctc
    | WhisperHf
    | WhisperOrt
)


def create_asr_resolver(
    model: str | None = None,
    local_dir: str | Path | None = None,
    *,
    subfolder: str | None = None,
    revision: str | None = None,
    offline: bool | None = None,
) -> Resolver[AsrTypes]:
    """Create resolver for ASR models."""
    model_types: dict[str, type[AsrTypes]] = {
        "gigaam-v2-ctc": GigaamV2Ctc,
        "gigaam-v2-rnnt": GigaamV2Rnnt,
        "gigaam-v3-ctc": GigaamV2Ctc,
        "gigaam-v3-rnnt": GigaamV2Rnnt,
        "gigaam-v3-e2e-ctc": GigaamV3E2eCtc,
        "gigaam-v3-e2e-rnnt": GigaamV3E2eRnnt,
        "gigaam-v4-ctc": GigaamV4Ctc,
        "gigaam-v4-e2e-ctc": GigaamV4E2eCtc,
        "gigaam-v4-rnnt": GigaamV4Rnnt,
        "gigaam-v4-e2e-rnnt": GigaamV4E2eRnnt,
        "gigaam-multilingual-ctc": GigaamMultilingualCtc,
        "gigaam-multilingual-large-ctc": GigaamMultilingualCtc,
        "gigaam-multilingual-v2-rnnt": GigaamMultilingualV2Rnnt,
        "gigaam-multilingual-v2-e2e-rnnt": GigaamMultilingualV2E2eRnnt,
        "nemo-fastconformer-ru-ctc": NemoConformerCtc,
        "nemo-fastconformer-ru-rnnt": NemoConformerRnnt,
        "nemo-parakeet-ctc-0.6b": NemoConformerCtc,
        "nemo-parakeet-rnnt-0.6b": NemoConformerRnnt,
        "nemo-parakeet-tdt-0.6b-v2": NemoConformerTdt,
        "nemo-parakeet-tdt-0.6b-v3": NemoConformerTdt,
        "nemo-canary-1b-v2": NemoConformerAED,
        "whisper-base": WhisperOrt,
        "kaldi-rnnt": KaldiTransducer,
        "nemo-conformer-ctc": NemoConformerCtc,
        "nemo-conformer-rnnt": NemoConformerRnnt,
        "nemo-conformer-tdt": NemoConformerTdt,
        "nemo-conformer-aed": NemoConformerAED,
        "t-one-ctc": TOneCtc,
        "vosk": KaldiTransducer,
        "wav2vec2-ctc": Wav2Vec2Ctc,
        "whisper-ort": WhisperOrt,
        "whisper": WhisperHf,
        "alphacep/vosk-model-ru": KaldiTransducer,
        "alphacep/vosk-model-small-ru": KaldiTransducer,
        "t-tech/t-one": TOneCtc,
    }
    return Resolver(model_types, model, local_dir, subfolder=subfolder, revision=revision, offline=offline)


VadTypes: TypeAlias = SileroVad | PyAnnoteVad


def create_vad_resolver(
    model: str | None = None,
    local_dir: str | Path | None = None,
    *,
    subfolder: str | None = None,
    revision: str | None = None,
    offline: bool | None = None,
) -> Resolver[VadTypes]:
    """Create resolver for VAD models."""
    model_types: dict[str, type[VadTypes]] = {
        "silero": SileroVad,
        "pyannote": PyAnnoteVad,
    }
    return Resolver(model_types, model, local_dir, subfolder=subfolder, revision=revision, offline=offline)


def create_se_resolver(
    model: str | None = None,
    local_dir: str | Path | None = None,
    *,
    subfolder: str | None = None,
    revision: str | None = None,
    offline: bool | None = None,
) -> Resolver[WespeakerEmbeddings]:
    """Create resolver for SE models."""
    return Resolver(WespeakerEmbeddings, model, local_dir, subfolder=subfolder, revision=revision, offline=offline)


class PreprocessorRuntimeConfig(OnnxSessionOptions, total=False):
    """Preprocessor runtime config."""

    max_concurrent_workers: int | None
    """Max parallel preprocessing threads (None - auto, 1 - without parallel processing)."""

    use_numpy_preprocessors: bool | None
    """Use NumPy preprocessors backend instead of ONNX."""

    use_conv_preprocessors: bool | None
    """Use Conv-based STFT in ONNX preprocessors.

    op.STFT has no kernel in the CUDA execution provider (the STFT node falls
    back to CPU with host/device copies around it). The Conv-based graph runs
    natively on every provider.
    None - auto (enabled when a CUDA execution provider is used).
    """


class Manager:
    """Manager for models creation."""

    def __init__(
        self,
        sess_options: rt.SessionOptions | None = None,
        providers: Sequence[str | Provider | tuple[str | Provider, dict[Any, Any]]] | None = None,
        provider_options: Sequence[dict[Any, Any]] | None = None,
        *,
        preprocessor_config: PreprocessorRuntimeConfig | None = None,
        resampler_config: OnnxSessionOptions | None = None,
    ) -> None:
        """Create model manager."""
        has_providers = getattr(sess_options, "has_providers", None)
        has_session_providers = has_providers is not None and has_providers()
        if has_session_providers:
            warnings.warn(
                "onnx-asr: Automatic provider filtering and TensorRT shape profiles do not apply to providers "
                "selected in the top-level sess_options. To keep these defaults, select providers with providers=. "
                "If you need SessionOptions to select providers for the model, pass them via "
                'asr_config={"sess_options": options} so they do not affect preprocessing or resampling.',
                stacklevel=2,
            )
        if not providers:
            provider_options = None
            if not has_session_providers:
                default_providers: list[str] = rt.get_available_providers()
                if default_providers and default_providers[0] == "AzureExecutionProvider":
                    default_providers.pop(0)
                providers = default_providers

        self.default_onnx_config: OnnxSessionOptions = {
            "sess_options": sess_options,
            "providers": providers,
            "provider_options": provider_options,
        }

        if preprocessor_config is None:
            preprocessor_config = {}

        self.preprocessor_max_workers = preprocessor_config.pop("max_concurrent_workers", 1)
        self.use_numpy_preprocessors = preprocessor_config.pop("use_numpy_preprocessors", None)
        self.use_conv_preprocessors = preprocessor_config.pop("use_conv_preprocessors", None)

        self.preprocessor_config = preprocessor_config or update_onnx_providers(
            self.default_onnx_config,
            new_options={"TensorrtExecutionProvider": {"trt_fp16_enable": False}},
        )

        providers = get_onnx_providers(self.preprocessor_config)
        if self.use_numpy_preprocessors is None:
            self.use_numpy_preprocessors = not providers or providers[0] == "CPUExecutionProvider"
        if self.use_conv_preprocessors is None:
            self.use_conv_preprocessors = self.use_numpy_preprocessors is False

        if resampler_config is None:
            resampler_config = update_onnx_providers(
                self.default_onnx_config, excluded_providers=Resampler._get_excluded_providers()
            )
        self.resampler_config = resampler_config

    def _create_preprocessor(self, name: str) -> Preprocessor:
        if name == "identity":
            return IdentityPreprocessor()

        preprocessor: Preprocessor
        if self.use_numpy_preprocessors or name == "wespeaker":
            if name.startswith("gigaam"):
                preprocessor = GigaamPreprocessorNumpy(name)
            elif name in ("kaldi", "wespeaker"):
                preprocessor = KaldiPreprocessorNumpy(name)
            elif name.startswith("nemo"):
                preprocessor = NemoPreprocessorNumpy(name)
            elif name.startswith("whisper"):
                preprocessor = WhisperPreprocessorNumpy(name)
            else:
                raise ModelNotSupportedError(name)
        elif self.use_conv_preprocessors:
            preprocessor = OnnxPreprocessor(f"{name}_conv", self.preprocessor_config)
        else:
            preprocessor = OnnxPreprocessor(name, self.preprocessor_config)

        if self.preprocessor_max_workers == 1:
            return preprocessor
        return ConcurrentPreprocessor(preprocessor, self.preprocessor_max_workers)

    def _create_resampler(self, sample_rate: Literal[8000, 16000]) -> Resampler:
        return Resampler(sample_rate, self.resampler_config)

    def _create_asr_adapter(self, asr: Asr) -> TextResultsAsrAdapter:
        return TextResultsAsrAdapter(asr, self._create_resampler(asr._get_sample_rate()))

    def _create_se_adapter(self, se: SpeakerEmbedding) -> SeAdapter:
        return SeAdapter(se, self._create_resampler(se._get_sample_rate()))

    def _prepare_default_onnx_config(
        self, excluded_providers: Sequence[str | Provider], quantization: str | None = None
    ) -> OnnxSessionOptions:
        if quantization is not None:
            excluded_providers = list(set(excluded_providers) | set(TensorRtOptions.get_provider_names()))
        return update_onnx_providers(self.default_onnx_config, excluded_providers=excluded_providers)

    @staticmethod
    def _add_onnxruntime_load_note(exc: OnnxRuntimeFail, *, from_hf_cache: bool) -> None:
        message = str(exc)
        version = rt.__version__
        if from_hf_cache and "External data path validation failed" in message and "escapes" in message:
            exc.add_note(
                f"onnx-asr note: ONNX Runtime {version} rejected the external weight path in the Hugging Face cache. "
                "Try ONNX Runtime <1.24 or >=1.32.0 if compatible, or download to a local directory. "
                f"See {_TROUBLESHOOTING_URL}#external-weights-in-the-hugging-face-cache"
            )
        elif "TransposeDQWeightsForMatMulNBits" in message and "Missing required scale" in message:
            exc.add_note(
                f"onnx-asr note: ONNX Runtime {version} failed to optimize the quantized model graph. "
                "Try ONNX Runtime <1.25 or >=1.27.0 if compatible, or disable graph optimizations for this load. "
                f"See {_TROUBLESHOOTING_URL}#quantized-graph-optimization"
            )

    def create_asr(
        self,
        model: str | AsrNames | AsrTypeNames | None = None,
        local_dir: str | Path | None = None,
        *,
        quantization: str | None = None,
        subfolder: str | None = None,
        revision: str | None = None,
        offline: bool | None = None,
        config: OnnxSessionOptions | None = None,
    ) -> TextResultsAsrAdapter:
        """Create ASR model."""
        resolver = create_asr_resolver(model, local_dir, subfolder=subfolder, revision=revision, offline=offline)
        if config is None:
            config = self._prepare_default_onnx_config(resolver.model_type._get_excluded_providers(), quantization)
        model_files = resolver.resolve_model(quantization=quantization)
        try:
            asr = resolver.model_type(model_files, self._create_preprocessor, config)
        except OnnxRuntimeFail as exc:
            self._add_onnxruntime_load_note(exc, from_hf_cache=resolver.local_dir is None)
            raise
        asr.clamp_encoder_out_lens = TensorRtOptions.is_low_precision(config) or quantization == "fp16"
        return self._create_asr_adapter(asr)

    def create_vad(
        self,
        model: str | VadNames | VadTypeNames | None = None,
        local_dir: str | Path | None = None,
        *,
        quantization: str | None = None,
        subfolder: str | None = None,
        revision: str | None = None,
        offline: bool | None = None,
        config: OnnxSessionOptions | None = None,
    ) -> Vad:
        """Create VAD model."""
        resolver = create_vad_resolver(model, local_dir, subfolder=subfolder, revision=revision, offline=offline)
        if config is None:
            config = self._prepare_default_onnx_config(resolver.model_type._get_excluded_providers(), quantization)
        return resolver.model_type(resolver.resolve_model(quantization=quantization), config)

    def create_se(
        self,
        model: str | None = None,
        local_dir: str | Path | None = None,
        *,
        quantization: str | None = None,
        subfolder: str | None = None,
        revision: str | None = None,
        offline: bool | None = None,
        config: OnnxSessionOptions | None = None,
    ) -> SeAdapter:
        """Create SE model."""
        resolver = create_se_resolver(model, local_dir, subfolder=subfolder, revision=revision, offline=offline)
        if config is None:
            config = self._prepare_default_onnx_config(resolver.model_type._get_excluded_providers(), quantization)
        return self._create_se_adapter(
            resolver.model_type(resolver.resolve_model(quantization=quantization), self._create_preprocessor, config)
        )


def load_model(
    model: str | AsrNames | AsrTypeNames,
    path: str | Path | None = None,
    *,
    quantization: str | None = None,
    subfolder: str | None = None,
    revision: str | None = None,
    sess_options: rt.SessionOptions | None = None,
    providers: Sequence[str | Provider | tuple[str | Provider, dict[Any, Any]]] | None = None,
    provider_options: Sequence[dict[Any, Any]] | None = None,
    cpu_preprocessing: bool | None = None,
    asr_config: OnnxSessionOptions | None = None,
    preprocessor_config: PreprocessorRuntimeConfig | None = None,
    resampler_config: OnnxSessionOptions | None = None,
) -> TextResultsAsrAdapter:
    """Load ASR model.

    Args:
        model: Model name or type (download from Hugging Face supported if full model name is provided):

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
                Whisper Base exported with onnxruntime (`whisper-ort` | `whisper-base-ort`)
                Whisper from onnx-community (`whisper` | `onnx-community/whisper-large-v3-turbo` |
                                             `onnx-community/*whisper*`)
        path: Path to directory with model files.
        quantization: Model quantization (`None` | `int8` | ... ).
        subfolder: Relative directory or glob selecting the model export ("", "*", "**", ...).
            Globs require a unique config.json; all model paths are relative to its directory.
            None or an empty string selects the root. A literal directory may omit the config.
        revision: Hugging Face branch, tag or commit hash. Ignored when loading local files.
        sess_options: Default SessionOptions for onnxruntime.
        providers: Default providers for onnxruntime.
        provider_options: Options corresponding to the explicit providers list. Ignored without providers.
        cpu_preprocessing: Deprecated and ignored, use `preprocessor_config` and `resampler_config` instead.
        asr_config: ASR ONNX config.
        preprocessor_config: Preprocessor ONNX and concurrency config.
        resampler_config: Resampler ONNX config.

    Returns:
        ASR model class.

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
        sess_options,
        providers,
        provider_options,
        preprocessor_config=preprocessor_config,
        resampler_config=resampler_config,
    )
    return manager.create_asr(
        model, path, quantization=quantization, subfolder=subfolder, revision=revision, config=asr_config
    )


def load_vad(
    model: str | VadNames | VadTypeNames = "silero",
    path: str | Path | None = None,
    *,
    quantization: str | None = None,
    subfolder: str | None = None,
    revision: str | None = None,
    sess_options: rt.SessionOptions | None = None,
    providers: Sequence[str | Provider | tuple[str | Provider, dict[Any, Any]]] | None = None,
    provider_options: Sequence[dict[Any, Any]] | None = None,
    vad_config: OnnxSessionOptions | None = None,
) -> Vad:
    """Load VAD model.

    Args:
        model: VAD model name or type (download from Hugging Face supported if full model name is provided).
        path: Path to directory with model files.
        quantization: Model quantization (`None` | `int8` | ... ).
        subfolder: Relative directory or glob selecting the model export ("", "*", "**", ...).
            Globs require a unique config.json; all model paths are relative to its directory.
            None or an empty string selects the root. A literal directory may omit the config.
        revision: Hugging Face branch, tag or commit hash. Ignored when loading local files.
        sess_options: Optional SessionOptions for onnxruntime.
        providers: Optional providers for onnxruntime.
        provider_options: Options corresponding to the explicit providers list. Ignored without providers.
        vad_config: VAD ONNX config.

    Returns:
        VAD model class.

    Raises:
        utils.ModelLoadingError: Model loading error (onnx-asr specific).

    """
    manager = Manager(sess_options, providers, provider_options)

    return manager.create_vad(
        model,
        path,
        quantization=quantization,
        subfolder=subfolder,
        revision=revision,
        config=vad_config,
    )
