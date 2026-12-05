"""Create models and adapters from resolved model files."""

import warnings
from collections.abc import Sequence
from typing import Any, Literal

import onnxruntime as rt
from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OnnxRuntimeFail  # type: ignore[import-not-found]

from onnx_asr.adapters import SeAdapter, TextResultsAsrAdapter
from onnx_asr.asr import Asr, Preprocessor
from onnx_asr.model_specs import AsrTypes, VadTypes
from onnx_asr.models.wespeaker import WespeakerEmbeddings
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
from onnx_asr.utils import ModelNotSupportedError
from onnx_asr.vad import Vad

_TROUBLESHOOTING_URL = "https://istupakov.github.io/onnx-asr/troubleshooting/"


class PreprocessorRuntimeConfig(OnnxSessionOptions, total=False):
    """Preprocessor runtime config."""

    max_concurrent_workers: int | None
    """Max parallel preprocessing threads (None - auto, 1 - without parallel processing)."""

    use_numpy_preprocessors: bool | None
    """Use NumPy preprocessors instead of ONNX.

    With the default value of None, NumPy is used when the first preprocessor provider
    is CPUExecutionProvider or no preprocessor providers are selected.
    """

    use_conv_preprocessors: bool | None
    """Use Conv-based STFT in ONNX preprocessors.

    op.STFT has no kernel in the CUDA execution provider (the STFT node falls
    back to CPU with host/device copies around it). The Conv-based graph runs
    natively on every provider.
    None enables this automatically when NumPy preprocessors are disabled.
    """


class Manager:
    """Create ASR, VAD, and speaker embedding models using a resolver.

    Reuse a manager to apply the same ONNX Runtime, preprocessing, and resampling
    settings to multiple models. The resolver selects the model class and files.
    """

    def __init__(
        self,
        sess_options: rt.SessionOptions | None = None,
        providers: Sequence[str | Provider | tuple[str | Provider, dict[Any, Any]]] | None = None,
        provider_options: Sequence[dict[Any, Any]] | None = None,
        *,
        preprocessor_config: PreprocessorRuntimeConfig | None = None,
        resampler_config: OnnxSessionOptions | None = None,
    ) -> None:
        """Set the runtime defaults for models created by this manager.

        Args:
            sess_options: Default ONNX Runtime session options.
            providers: Default execution providers. If omitted, use the providers
                in `sess_options` if set, otherwise those available in ONNX Runtime.
            provider_options: Options corresponding to the explicit provider list.
                Ignored when no providers are passed.
            preprocessor_config: Preprocessor ONNX options and runtime settings.
                The runtime settings are consumed from the supplied dictionary.
            resampler_config: ONNX options for resampling. If omitted, derive them
                from the manager defaults, excluding unsupported providers.

        """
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
        resolver: Resolver[AsrTypes],
        *,
        quantization: str | None = None,
        config: OnnxSessionOptions | None = None,
    ) -> TextResultsAsrAdapter:
        """Create a speech recognizer with preprocessing and audio resampling.

        Args:
            resolver: Resolver for the ASR model specification and files.
            quantization: Export variant to load, or `None` for the default.
            config: ONNX options for the ASR model in place of the manager defaults.

        """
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
        resolver: Resolver[VadTypes],
        *,
        quantization: str | None = None,
        config: OnnxSessionOptions | None = None,
    ) -> Vad:
        """Create a voice activity detector.

        Args:
            resolver: Resolver for the VAD model specification and files.
            quantization: Export variant to load, or `None` for the default.
            config: ONNX options for the VAD model in place of the manager defaults.

        """
        if config is None:
            config = self._prepare_default_onnx_config(resolver.model_type._get_excluded_providers(), quantization)
        return resolver.model_type(resolver.resolve_model(quantization=quantization), config)

    def create_se(
        self,
        resolver: Resolver[WespeakerEmbeddings],
        *,
        quantization: str | None = None,
        config: OnnxSessionOptions | None = None,
    ) -> SeAdapter:
        """Create a speaker embedding extractor with audio resampling.

        Args:
            resolver: Resolver for the speaker embedding model specification and files.
            quantization: Export variant to load, or `None` for the default.
            config: ONNX options for the embedding model in place of the manager defaults.

        """
        if config is None:
            config = self._prepare_default_onnx_config(resolver.model_type._get_excluded_providers(), quantization)
        return self._create_se_adapter(
            resolver.model_type(resolver.resolve_model(quantization=quantization), self._create_preprocessor, config)
        )
