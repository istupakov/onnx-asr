"""Create models and adapters from resolved model files."""

import warnings
from typing import Literal

from onnx_asr.adapters import SeAdapter, TextResultsAsrAdapter, VadAdapter
from onnx_asr.asr import Asr
from onnx_asr.model_specs import AsrTypes, VadTypes
from onnx_asr.models.wespeaker import WespeakerEmbeddings
from onnx_asr.onnx import OnnxSessionOptions, TensorRtOptions, get_onnx_providers, update_onnx_providers
from onnx_asr.preprocessors.numpy_preprocessor import create_numpy_preprocessor
from onnx_asr.preprocessors.preprocessor import (
    ConcurrentPreprocessor,
    IdentityPreprocessor,
    OnnxPreprocessor,
    Preprocessor,
)
from onnx_asr.preprocessors.resampler import Resampler
from onnx_asr.resolver import Resolver
from onnx_asr.se import SpeakerEmbedding

_TROUBLESHOOTING_URL = "https://istupakov.github.io/onnx-asr/troubleshooting/"


class PreprocessorRuntimeConfig(OnnxSessionOptions, total=False):
    """ONNX session options and runtime settings for feature extraction."""

    pad_to_multiple_of_ms: int | None
    """Round ASR batch duration up to a multiple of this many milliseconds.

    None selects 15000 for TensorRT RTX and MLX, and 0 otherwise.
    Set 0 to disable padding or a positive integer to enable it on any provider.
    T-one ignores this setting because it processes fixed-size chunks.
    """

    max_concurrent_workers: int | None
    """Maximum parallel preprocessing workers. Defaults to 1 (no parallel processing).

    Set to None to use Python's default worker count.
    """

    use_numpy_preprocessors: bool | None
    """Use NumPy preprocessors instead of ONNX.

    By default (None), use NumPy if the first preprocessor provider is
    CPUExecutionProvider or no preprocessor providers are specified.
    """

    use_conv_preprocessors: bool | None
    """Use convolution instead of the standard STFT operator in ONNX preprocessors.

    None selects the convolution-based graph except for automatic FireRed preprocessing
    on TensorRT without CUDA. This option has no effect on NumPy preprocessors.
    """


class Manager:
    """Create ASR, VAD, and speaker embedding models from resolved exports.

    Reuse a manager to share runtime settings across models. A component's
    TensorRT profile replaces the manager's profile for that component.
    """

    def __init__(
        self,
        onnx_config: OnnxSessionOptions | None = None,
        *,
        preprocessor_config: PreprocessorRuntimeConfig | None = None,
        resampler_config: OnnxSessionOptions | None = None,
    ) -> None:
        """Configure the default model, preprocessing, and resampling sessions.

        Args:
            onnx_config: Default session settings. Without a provider list, ignore
                `provider_options` and use the providers selected in `sess_options`,
                if any, or the ONNX Runtime default (CPU).
                Prefer an explicit provider list: providers selected in `sess_options`
                bypass automatic provider filtering and TensorRT shape profiles.
            preprocessor_config: Preprocessing flags and session options. Automatic
                selection skips both TensorRT providers when CUDA is listed.
                Explicit session options replace the default session settings.
            resampler_config: Session options for resampling. If omitted, use the
                default session settings, excluding TensorRT providers.

        """
        try:
            import onnxruntime  # noqa: F401, PLC0415
        except ModuleNotFoundError as exc:
            if exc.name != "onnxruntime":
                raise
            msg = "Install 'onnx-asr[cpu]' or a compatible build of ONNX Runtime to run inference."
            raise ModuleNotFoundError(msg, name=exc.name) from exc

        self.default_onnx_config: OnnxSessionOptions = onnx_config.copy() if onnx_config is not None else {}
        sess_options = self.default_onnx_config.get("sess_options")
        has_providers = getattr(sess_options, "has_providers", None)
        has_session_providers = has_providers is not None and has_providers()
        if has_session_providers:
            warnings.warn(
                "onnx-asr: Automatic provider filtering and TensorRT shape profiles do not apply to providers "
                "selected in the top-level sess_options. To use these defaults, select providers via the providers "
                "argument. To select providers through SessionOptions for the model session only, set sess_options "
                "in the model's session configuration.",
                stacklevel=2,
            )
        if not self.default_onnx_config.get("providers"):
            self.default_onnx_config["providers"] = None
            self.default_onnx_config["provider_options"] = None

        preprocessor_options: PreprocessorRuntimeConfig = (
            preprocessor_config.copy() if preprocessor_config is not None else {}
        )
        self.pad_to_multiple_of_ms = preprocessor_options.pop("pad_to_multiple_of_ms", None)
        self.preprocessor_max_workers = preprocessor_options.pop("max_concurrent_workers", 1)
        self.use_numpy_preprocessors = preprocessor_options.pop("use_numpy_preprocessors", None)
        self.use_conv_preprocessors = preprocessor_options.pop("use_conv_preprocessors", None)
        self._preprocessor_is_automatic = (
            not preprocessor_options
            and self.use_numpy_preprocessors is None
            and self.use_conv_preprocessors is None
            and not has_session_providers
        )

        prefer_cuda = self._preprocessor_is_automatic and "CUDAExecutionProvider" in get_onnx_providers(
            self.default_onnx_config
        )
        self.preprocessor_config = preprocessor_options or update_onnx_providers(
            self.default_onnx_config,
            new_options={"TensorrtExecutionProvider": {"trt_fp16_enable": False}},
            excluded_providers=TensorRtOptions.get_provider_names() if prefer_cuda else None,
        )

        if self.use_numpy_preprocessors is None:
            providers = get_onnx_providers(self.preprocessor_config)
            self.use_numpy_preprocessors = not providers or providers[0] == "CPUExecutionProvider"
        if self.use_conv_preprocessors is None:
            self.use_conv_preprocessors = self.use_numpy_preprocessors is False

        if resampler_config is None:
            resampler_config = update_onnx_providers(
                self.default_onnx_config, excluded_providers=Resampler._get_excluded_providers()
            )
        self.resampler_config = resampler_config

    def _with_tensorrt_profile(self, config: OnnxSessionOptions) -> OnnxSessionOptions:
        profile = self.default_onnx_config.get("tensorrt_profile")
        if profile is None or config.get("tensorrt_profile") is not None:
            return config
        return {**config, "tensorrt_profile": profile}

    def _create_preprocessor(self, name: str, *, waveform_samples: tuple[int, int] | None = None) -> Preprocessor:
        if name == "identity":
            return IdentityPreprocessor()

        preprocessor: Preprocessor
        if self.use_numpy_preprocessors:
            preprocessor = create_numpy_preprocessor(name)
        else:
            use_conv = self.use_conv_preprocessors
            if (
                self._preprocessor_is_automatic
                and name == "kaldi_povey"
                and get_onnx_providers(self.preprocessor_config)[0] in TensorRtOptions.get_provider_names()
            ):
                # TensorRT Conv can shift or merge FireRed speech segments.
                use_conv = False
            preprocessor = OnnxPreprocessor(
                f"{name}_conv" if use_conv else name,
                self._with_tensorrt_profile(self.preprocessor_config),
                waveform_samples=waveform_samples,
            )

        if self.preprocessor_max_workers == 1:
            return preprocessor
        return ConcurrentPreprocessor(preprocessor, self.preprocessor_max_workers)

    def _create_resampler(self, sample_rate: Literal[8000, 16000]) -> Resampler:
        return Resampler(sample_rate, self._with_tensorrt_profile(self.resampler_config))

    def _create_asr_adapter(self, asr: Asr) -> TextResultsAsrAdapter:
        return TextResultsAsrAdapter(asr, self._create_resampler(asr.model_info.sample_rate))

    def _create_se_adapter(self, se: SpeakerEmbedding) -> SeAdapter:
        return SeAdapter(se, self._create_resampler(se.model_info.sample_rate))

    @staticmethod
    def _add_onnxruntime_load_note(exc: Exception, *, from_hf_cache: bool) -> None:
        import onnxruntime as rt  # noqa: PLC0415

        message = str(exc)
        version = rt.__version__
        if from_hf_cache and "External data path validation failed" in message and "escapes" in message:
            exc.add_note(
                f"onnx-asr note: ONNX Runtime {version} rejected the external weight path in the Hugging Face cache. "
                "Download to a local directory or use an ONNX Runtime build with the Hugging Face cache fix. "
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
        decoder_config: OnnxSessionOptions | None = None,
    ) -> TextResultsAsrAdapter:
        """Create a speech recognizer with preprocessing and audio resampling.

        Args:
            resolver: Resolver for the ASR model specification and files.
            quantization: Export variant to load, or `None` to use the model specification's default.
            config: Session options for the model only, replacing the default model session options.
            decoder_config: ONNX Runtime session options for decoding. Defaults to the model settings.

        """
        from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OnnxRuntimeFail  # type: ignore[import-not-found]  # noqa: PLC0415

        if config is None:
            config = update_onnx_providers(
                self.default_onnx_config, excluded_providers=resolver.model_type._get_excluded_providers()
            )
        model_files = resolver.resolve_model(quantization=quantization)
        try:
            asr = resolver.model_type(
                model_files,
                self._create_preprocessor,
                self._with_tensorrt_profile(config),
                self._with_tensorrt_profile(decoder_config) if decoder_config is not None else None,
            )
        except OnnxRuntimeFail as exc:
            self._add_onnxruntime_load_note(exc, from_hf_cache=resolver.local_dir is None)
            raise
        asr.clamp_encoder_out_lens = TensorRtOptions.is_low_precision(config) or quantization == "fp16"
        padding_ms = self.pad_to_multiple_of_ms
        if padding_ms is None and {"NvTensorRTRTXExecutionProvider", "MLXExecutionProvider"}.intersection(
            get_onnx_providers(config)
        ):
            padding_ms = 15_000
        if padding_ms:
            asr.add_waveform_padding(padding_ms, TensorRtOptions.max_waveform_ms(asr.runtime_config))
        return self._create_asr_adapter(asr)

    def create_vad(
        self,
        resolver: Resolver[VadTypes],
        *,
        quantization: str | None = None,
        config: OnnxSessionOptions | None = None,
    ) -> VadAdapter:
        """Create a voice activity detector.

        Args:
            resolver: Resolver for the VAD model specification and files.
            quantization: Export variant to load, or `None` to use the model specification's default.
            config: Session options for the model only, replacing the default model session options.

        """
        if config is None:
            config = update_onnx_providers(
                self.default_onnx_config, excluded_providers=resolver.model_type._get_excluded_providers()
            )
        vad = resolver.model_type(
            resolver.resolve_model(quantization=quantization),
            self._create_preprocessor,
            self._with_tensorrt_profile(config),
        )
        # Avoid TensorRT RTX specializing a new shape for each recording's final window.
        vad.use_full_window = "NvTensorRTRTXExecutionProvider" in get_onnx_providers(config)
        return VadAdapter(vad, self._create_resampler)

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
            quantization: Export variant to load, or `None` to use the model specification's default.
            config: Session options for the model only, replacing the default model session options.

        """
        if config is None:
            config = update_onnx_providers(
                self.default_onnx_config, excluded_providers=resolver.model_type._get_excluded_providers()
            )
        return self._create_se_adapter(
            resolver.model_type(
                resolver.resolve_model(quantization=quantization),
                self._create_preprocessor,
                self._with_tensorrt_profile(config),
            )
        )
