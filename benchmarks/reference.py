"""Run original implementations on FLEURS from the repository root."""
# ruff: noqa: ANN401, PLC0415, T201

import argparse
import io
import json
import logging
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, nullcontext, redirect_stdout
from functools import partial
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any, NamedTuple, cast
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from packaging.version import Version

from .run import (
    RATE,
    Memory,
    Record,
    add_run_arguments,
    archive_run,
    configure_model_cache,
    device_label,
    finish_downloads,
    hardware,
    load_dataset,
    log_error,
    measure_batches,
    model_header,
    result_directory,
    retry_download,
    start_run,
    track_memory,
)

QWEN_MAX_NEW_TOKENS = 512
QWEN_SHERPA_LIMITS = {"max_new_tokens": QWEN_MAX_NEW_TOKENS, "max_total_len": 1024}
REFERENCE_DIR = Path(__file__).resolve().parents[1] / "models" / "reference"
TINYASR_NATIVE = REFERENCE_DIR / "tinyasr-native"


class Model(NamedTuple):
    """One original model and its optional head or decoder."""

    group: str
    source: str
    languages: tuple[str, ...]
    head: str = ""
    kind: str = ""
    precision: str = ""
    slow_cpu: bool = False
    alias: str = ""
    revision: str | None = None
    precisions: tuple[str, ...] = ("fp32", "int8")
    max_seconds: float | None = None
    separate_int8_repo: bool = False

    @property
    def name(self) -> str:
        """Return the command-line model name."""
        return Path(self.alias or self.source).name.removesuffix("-int8") + (f"-{self.head}" if self.head else "")


RU = ("ru",)
EN = ("en",)
BOTH = ("en", "ru")


def gigaam(name: str, repo: str, revision: str, *heads: str) -> list[Model]:
    """Register one GigaAM checkpoint with its supported heads."""
    return [Model("gigaam", repo, RU, head, alias=name, revision=revision) for head in heads or ("",)]


def sherpa(source: str, languages: tuple[str, ...], kind: str, **options: Any) -> Model:
    """Accept a short export name or a full repository ID."""
    repo = source if "/" in source else f"csukuangfj/sherpa-onnx-{source}"
    return Model("sherpa", repo, languages, kind=kind, **options)


MODELS = [
    Model("funasr", "FunAudioLLM/SenseVoiceSmall", EN),
    *gigaam("v3_ctc", "ai-sage/GigaAM-v3", "15ef3b5a88da78f93134b3cb7f015c70aefa8946"),
    *gigaam("v3_rnnt", "ai-sage/GigaAM-v3", "c7f128b8accdd9624df905e5c2d7b7a48c27c0d8"),
    *gigaam("v3_e2e_ctc", "ai-sage/GigaAM-v3", "cec030b4c4f35d928e4a9044a3bdb29ebd499fac"),
    *gigaam("v3_e2e_rnnt", "ai-sage/GigaAM-v3", "7655ad717f8122257385bb4b2f373db3697e8680"),
    *gigaam("multilingual_ctc", "ai-sage/GigaAM-Multilingual", "2f8a57144e6ec3adfd32fe0484d9ea9913305bc8"),
    *gigaam("multilingual_large_ctc", "ai-sage/GigaAM-Multilingual", "3905cd51c3ed4e88c8edf33f3302969ba480a327"),
    *gigaam("v4_ctc", "ai-sage/GigaAM-v4", "5b81216afa29c8b5a1a3e64c424c8416e18c1e5b", "raw", "e2e"),
    *gigaam("v4_rnnt", "ai-sage/GigaAM-v4", "9fe3ebf50c9e0cce5eed60d546938632238b6a96", "raw", "e2e"),
    *gigaam(
        "multilingual_v2_rnnt",
        "ai-sage/GigaAM-Multilingual-v2",
        "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8",
        "raw",
        "e2e",
    ),
    *(Model("nemo", "nvidia/stt_ru_fastconformer_hybrid_large_pc", RU, decoder) for decoder in ("ctc", "rnnt")),
    Model("nemo", "nvidia/parakeet-ctc-0.6b", EN),
    Model("nemo", "nvidia/parakeet-tdt-0.6b-v2", EN),
    Model("nemo", "nvidia/parakeet-tdt-0.6b-v3", BOTH),
    Model("nemo", "nvidia/canary-180m-flash", EN),
    Model("nemo", "nvidia/canary-1b-v2", BOTH, slow_cpu=True),
    Model("tone", "t-tech/T-one", RU),
    Model("qwen", "Qwen/Qwen3-ASR-0.6B-hf", BOTH, slow_cpu=True),
    Model("qwen", "Qwen/Qwen3-ASR-1.7B-hf", BOTH, slow_cpu=True),
    Model("cohere", "CohereLabs/cohere-transcribe-2.0-nano", EN),
    Model("cohere", "CohereLabs/cohere-transcribe-2.0", EN, slow_cpu=True),
    sherpa("csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25", BOTH, "qwen", precisions=("int8",), slow_cpu=True),
    sherpa("cohere-transcribe-2.0-nano-int8", EN, "cohere", precisions=("int8",), slow_cpu=True),
    # Vosk Small has a fixed positional table for 2008 input frames.
    sherpa("alphacep/vosk-model-small-ru", RU, "vosk", max_seconds=321_359 / RATE),
    sherpa("alphacep/vosk-model-ru", RU, "vosk"),
    sherpa("nemo-ctc-punct-giga-am-v3-russian-2025-12-16", RU, "giga_ctc", precisions=("int8",), max_seconds=30),
    sherpa(
        "nemo-transducer-punct-giga-am-v3-russian-2025-12-16",
        RU,
        "giga_rnnt",
        precisions=("int8_encoder",),
        max_seconds=30,
    ),
    sherpa(
        "nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28",
        RU,
        "giga_rnnt",
        precisions=("int8_encoder",),
        max_seconds=30,
    ),
    sherpa("nemo-parakeet-tdt-0.6b-v2", EN, "parakeet", separate_int8_repo=True),
    sherpa("nemo-parakeet-tdt-0.6b-v3", BOTH, "parakeet", separate_int8_repo=True),
    sherpa("nemo-canary-180m-flash-en-es-de-fr", EN, "canary", separate_int8_repo=True),
    sherpa("sense-voice-zh-en-ja-ko-yue-2024-07-17", EN, "sensevoice"),
    sherpa("whisper-base", BOTH, "base", max_seconds=30),
    sherpa("whisper-turbo", BOTH, "turbo", slow_cpu=True, max_seconds=30),
    sherpa("streaming-t-one-russian-2025-09-08", RU, "tone", precisions=("mixed",)),
    Model("faster-whisper", "Systran/faster-whisper-base", BOTH),
    Model("faster-whisper", "mobiuslabsgmbh/faster-whisper-large-v3-turbo", BOTH, slow_cpu=True),
    Model("whisper", "openai/whisper-base", BOTH),
    Model("whisper", "openai/whisper-large-v3-turbo", BOTH, slow_cpu=True),
    Model("whisper", "bond005/whisper-podlodka-turbo", RU, slow_cpu=True),
    Model(
        "whisper",
        "efficient-speech/lite-whisper-large-v3-turbo",
        EN,
        slow_cpu=True,
        revision="6697ac2a887e3256da5defc9e8472f76a2b0f16e",
    ),
    Model("tinyasr", "TelegramMessenger/TinyASR", BOTH, kind="en-ru-uk", alias="tinyasr-en-ru-uk"),
    Model(
        "tinyasr-native",
        "TelegramMessenger/TinyASR",
        BOTH,
        kind="en-ru-uk",
        alias="tinyasr-native-en-ru-uk",
        precision="int4",
        revision="688bb321efd4609a4ff1378647faba0a6ce4e48e",
    ),
    Model("crisper", "nyralabs/CrisperWhisper2.0_turbo", EN, slow_cpu=True),
]
PACKAGES = {
    "qwen": "transformers",
    "cohere": "transformers",
    "tinyasr": "torch",
    "tinyasr-native": "tinyasr-native",
    "funasr": "funasr",
    "nemo": "nemo-toolkit",
    "gigaam": "transformers",
    "whisper": "transformers",
    "faster-whisper": "faster-whisper",
    "sherpa": "sherpa-onnx",
    "tone": "tone",
    "crisper": "crisperwhisper",
}


class Variant(NamedTuple):
    """Single-clip transcription and the settings used for it."""

    decoding: Record
    transcribe: Callable[[np.ndarray], str]
    max_seconds: float | None = None


def nemo_variants(model: Any, options: Record, transcribe: Callable[[np.ndarray], str]) -> Iterator[Variant]:
    """Run the checkpoint decoder before changing its strategy."""
    if model.multitask:
        options["pnc"] = True
    decoding = model.decoding()
    yield Variant(decoding, transcribe)
    if not model.multitask and decoding["strategy"] != "greedy_batch":
        model.greedy_batch()
        yield Variant(model.decoding(), transcribe)


def whisper_variants(model: Any, options: Record, transcribe: Callable[[np.ndarray], str]) -> Iterator[Variant]:
    """Compare the default decoder with greedy decoding when they differ."""
    config = model.model.generation_config
    audio = {"audio_normalization": "zero_mean_unit_variance"} if model.is_lite else {}
    if (config.num_beams or 1) != 1 or config.do_sample:
        options["greedy"] = False
        yield Variant(
            {**audio, "strategy": "default", "num_beams": config.num_beams or 1, "do_sample": bool(config.do_sample)},
            transcribe,
            30,
        )
    options["greedy"] = True
    yield Variant({**audio, "strategy": "greedy"}, transcribe, 30)


@contextmanager
def require_sherpa_cuda() -> Iterator[None]:
    """Catch Sherpa CUDA fallback reported only on native stderr."""
    with os.fdopen(os.dup(2), "wb") as stderr, TemporaryFile() as log:
        try:
            os.dup2(log.fileno(), 2)
            yield
        finally:
            os.dup2(stderr.fileno(), 2)
            log.seek(0)
            messages = log.read()
            stderr.write(messages)
    if b"fallback to cpu" in messages.lower() or b"cuda provider is disabled" in messages.lower():
        msg = "Sherpa could not enable CUDA. Check the sherpa-onnx GPU build and CUDA libraries."
        raise RuntimeError(msg)


def sherpa_variants(spec: Model, args: argparse.Namespace, language: str) -> Iterator[Variant]:
    """Run the supported Sherpa decoding methods for one export."""
    methods = ("greedy_search", "modified_beam_search") if spec.kind == "vosk" else ("greedy_search",)
    for method in methods:
        with require_sherpa_cuda() if args.device == "cuda" else nullcontext():
            model = retry_download(
                import_module("wrappers.sherpa").SherpaASR,
                spec.source,
                kind=spec.kind,
                language=language,
                precision=spec.precision,
                provider=args.device,
                num_threads=args.threads,
                decoding_method=method,
                **(QWEN_SHERPA_LIMITS if spec.kind == "qwen" else {}),
            )
        decoding: Record = {"strategy": method}
        if spec.kind == "sensevoice":
            decoding["itn"] = True
        elif spec.kind == "qwen":
            decoding.update(language=language, **QWEN_SHERPA_LIMITS)
        elif spec.kind == "cohere":
            decoding.update(language=language, verbatim=True)
        yield Variant(decoding, model.transcribe, spec.max_seconds)


def faster_whisper_variant(spec: Model, args: argparse.Namespace, language: str) -> Variant:
    """Decode a single recording with CTranslate2, including lazy generation in the timing."""
    from faster_whisper import WhisperModel

    compute = {"fp32": "float32", "fp16": "float16", "int8": "int8_float32"}[spec.precision]
    model = retry_download(
        WhisperModel, spec.source, device=args.device, compute_type=compute, cpu_threads=args.threads
    )
    if model.model.compute_type != compute:
        msg = f"CTranslate2 selected {model.model.compute_type} instead of {compute}"
        raise RuntimeError(msg)
    options: Record = {
        "language": language,
        "beam_size": 1,
        "temperature": 0.0,
        "without_timestamps": True,
        "vad_filter": False,
        "condition_on_previous_text": False,
    }

    def transcribe(audio: np.ndarray) -> str:
        segments, _ = model.transcribe(audio, **options)
        return "".join(segment.text for segment in segments).strip()

    return Variant({"strategy": "greedy", "compute_type": compute, **options}, transcribe, 30)


def variants(spec: Model, args: argparse.Namespace) -> Iterator[Variant]:  # noqa: C901
    """Load only the selected group's dependencies and reuse weights across decoding strategies."""
    device = args.device
    source = args.checkpoint or spec.source
    language = args.dataset.split("/")[-1]
    model: Any
    options: Record = {"language": language}

    def transcribe(x: np.ndarray) -> str:
        return cast("str", next(model.recognize_batch(x[None], np.array([len(x)], dtype=np.int64), **options)).text)

    if spec.group == "funasr":
        # FunASR configures the root logger and prints an ffmpeg notice on import.
        logging.basicConfig(level=logging.WARNING)
        logging.getLogger().addFilter(lambda record: record.getMessage() != "trust_remote_code: False")
        with redirect_stdout(io.StringIO()):
            sensevoice = import_module("wrappers.sensevoice")
        model = retry_download(sensevoice.SenseVoiceASR, source, device)
        yield Variant({"strategy": "greedy", "itn": True}, lambda x: model.transcribe(x, language=language))
    elif spec.group == "qwen":
        model = retry_download(import_module("wrappers.qwen").QwenASR, source, device)
        yield Variant(
            {"strategy": "greedy", "language": language, "max_new_tokens": QWEN_MAX_NEW_TOKENS},
            lambda x: model.transcribe(x, language=language, max_new_tokens=QWEN_MAX_NEW_TOKENS),
        )
    elif spec.group == "cohere":
        model = retry_download(import_module("wrappers.cohere").CohereASR, source, device)
        yield Variant({"strategy": "greedy", "language": language, "verbatim": True}, transcribe)
    elif spec.group == "tinyasr":
        model = retry_download(import_module("wrappers.tinyasr").TinyAsr, spec.kind, device)
        yield Variant({"strategy": "greedy", "language": language}, lambda x: model.transcribe(x, language=language))
    elif spec.group == "tinyasr-native":
        from wrappers.tinyasr_native import TinyAsrNative

        assert spec.revision
        native = retry_download(
            TinyAsrNative, TINYASR_NATIVE / "libtinyasr", source, spec.revision, spec.kind, args.threads
        )
        with closing(native):
            for strategy, beam in (("greedy", 1), ("beam_search", 4)):
                yield Variant(
                    {"strategy": strategy, "language": language, "beam_size": beam},
                    partial(native.transcribe, language=language, beam=beam),
                )
    elif spec.group == "nemo":
        model = retry_download(import_module("wrappers.nemo").NemoASR, source, device, spec.head or None)
        yield from nemo_variants(model, options, transcribe)
    elif spec.group == "gigaam":
        if args.checkpoint:
            model = retry_download(
                import_module("wrappers.gigaam").GigaamASR, source, device, spec.head or None, fp16_encoder=args.fp16
            )
            yield Variant({"strategy": "greedy"}, transcribe, 30)
        else:
            model = retry_download(
                import_module("wrappers.gigaam_hf").GigaamHF, source, spec.revision, device, spec.head, fp16=args.fp16
            )
            yield Variant({"strategy": "greedy"}, model.transcribe, 30)
    elif spec.group == "faster-whisper":
        yield faster_whisper_variant(spec, args, language)
    elif spec.group == "whisper":
        model = retry_download(
            import_module("wrappers.whisper").WhisperASR,
            source,
            device,
            fp16=args.fp16,
            revision=None if args.checkpoint else spec.revision,
        )
        yield from whisper_variants(model, options, transcribe)
    elif spec.group == "crisper":
        from transformers import WhisperForConditionalGeneration

        # The text decoder does not use the auxiliary blank head.
        with patch.object(
            WhisperForConditionalGeneration,
            "_keys_to_ignore_on_load_unexpected",
            [r"^encoder_blank_head\.(weight|bias)$"],
        ):
            model = retry_download(
                import_module("crisperwhisper").CrisperWhisperModel,
                source,
                backend="transformers",
                device=device,
                compute_type="float16" if args.fp16 else "float32",
            )
        # Whisper passes both limits internally. CrisperWhisper's 256 new tokens take precedence.
        conflict = "Both `max_new_tokens` (=256) and `max_length`(=448)"
        logging.getLogger("transformers.generation.utils").addFilter(
            lambda record: not record.getMessage().startswith(conflict)
        )
        yield Variant(
            {"strategy": "verbatim"},
            lambda x: model.transcribe(x, language=language, mode="verbatim", sr=RATE).text,
            30,
        )
    elif spec.group == "sherpa":
        yield from sherpa_variants(spec, args, language)
    elif spec.group == "tone":
        for method in ("greedy", "beam_search"):
            model = retry_download(import_module("wrappers.tone").TOneASR, method, args.threads)
            yield Variant({"strategy": method}, transcribe)
    else:
        msg = f"Unknown reference group: {spec.group}"
        raise ValueError(msg)


def benchmark(
    variant: Variant,
    rows: list[Record],
    archive: ZipFile,
    folder: Path,
    metadata: Record,
    args: argparse.Namespace,
    memory: Memory,
) -> None:
    """Time one clip at a time, excluding WAV reading and optional resampling."""
    resampler = None
    if metadata["sample_rate"] == 8000:
        import onnxruntime as ort

        from onnx_asr.preprocessors.resampler import Resampler

        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = args.threads
        resampler = Resampler(8000, {"providers": ["CPUExecutionProvider"], "sess_options": so})

    def transcribe(inputs: list[np.ndarray]) -> list[str]:
        text = variant.transcribe(inputs[0])
        if args.device == "cuda" and metadata["package"] not in ("sherpa-onnx", "faster-whisper"):
            import torch

            torch.cuda.synchronize()
        return [text]

    stats = measure_batches(
        rows,
        archive,
        folder,
        transcribe,
        batch_size=1,
        warmup=args.warmup,
        limit=variant.max_seconds,
        resampler=resampler,
        memory=memory,
    )
    speed = stats["rtfx"]
    result = {**metadata, "decoding": variant.decoding, **stats}
    (folder / "metadata.json").write_text(json.dumps(result, indent=2) + "\n")
    print(folder, stats["count"], "clips", round(speed, 2) if speed else "n/a", "RTFx", flush=True)


def sherpa_exports(models: list[Model], precision: str | None, device: str) -> list[Model]:
    """Omit unavailable precisions instead of substituting different weights."""
    exports = []
    for model in models:
        for actual in model.precisions:
            if device == "cuda" and actual != "fp32":
                continue
            if precision and actual.removesuffix("_encoder") != precision:
                continue
            source = model.source
            if actual == "int8" and model.separate_int8_repo:
                source += "-int8"
            exports.append(model._replace(source=source, precision=actual))
    return exports


def compatible_sherpa_models(specs: list[Model], parser: argparse.ArgumentParser, *, explicit: bool) -> list[Model]:
    """Skip unsupported exports in groups and explain explicit model failures."""
    if not any(s.kind == "cohere" for s in specs):
        return specs
    installed = Version(version("sherpa-onnx"))
    # Cohere v2 cache support landed after 2.0.4 (sherpa-onnx PR 4481).
    if installed.release > (2, 0, 4):
        return specs
    reason = f"sherpa-onnx {installed} does not support Cohere Transcribe 2 Nano"
    if explicit:
        parser.error(reason)
    print(f"Skipped Cohere Nano: {reason}", file=sys.stderr)
    return [s for s in specs if s.kind != "cohere"]


def parse_args() -> tuple[argparse.Namespace, list[Model]]:
    """Select compatible model and device settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--group", choices=PACKAGES)
    selection.add_argument("--model", choices=[s.name for s in MODELS])
    parser.add_argument(
        "--checkpoint", help="Local checkpoint override for one FunASR, NeMo, GigaAM, Qwen, Cohere or Whisper model"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--quantization", choices=["fp32", "fp16", "int8", "mixed"], help="Filter Sherpa or faster-whisper by precision"
    )
    parser.add_argument(
        "--slow-limit",
        type=int,
        help="CPU clip limit for slow models unless --limit is set",
    )
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    specs = [
        s
        for s in MODELS
        if (s.name == args.model or s.group == args.group) and args.dataset.split("/")[-1] in s.languages
    ]
    if not specs:
        parser.error("No matching models for this language")
    group = specs[0].group
    if args.checkpoint and (not args.model or group not in ("funasr", "nemo", "gigaam", "whisper", "qwen", "cohere")):
        parser.error("--checkpoint requires one FunASR, NeMo, GigaAM, Qwen, Cohere or Whisper model")
    if args.threads < 1 or (args.warmup is not None and args.warmup < 0) or (args.limit is not None and args.limit < 1):
        parser.error("Invalid threads, warmup or limit")
    if args.slow_limit is not None and args.slow_limit < 1:
        parser.error("--slow-limit must be positive")
    if group == "tone" and args.device != "cpu":
        parser.error("T-one runs on CPU")
    if group == "tinyasr-native":
        if args.device != "cpu":
            parser.error("TinyASR Native runs on CPU")
        if not (TINYASR_NATIVE / "libtinyasr").is_file():
            parser.error("Build TinyASR Native first with ./benchmarks/build_tinyasr.sh")
    if args.fp16 and (args.device != "cuda" or group not in ("gigaam", "whisper", "crisper")):
        parser.error("--fp16 requires CUDA and GigaAM, Whisper or CrisperWhisper")
    return args, select_exports(specs, args, parser)


def select_exports(specs: list[Model], args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[Model]:
    """Expand each selected model into the precisions supported on this device."""
    group = specs[0].group
    if group == "sherpa":
        specs = sherpa_exports(specs, args.quantization, args.device)
        specs = compatible_sherpa_models(specs, parser, explicit=bool(args.model))
        if not specs:
            parser.error("No Sherpa export selected for this device and precision")
    elif group == "faster-whisper":
        precisions = ("fp32", "fp16") if args.device == "cuda" else ("fp32", "int8")
        if args.quantization and args.quantization not in precisions:
            parser.error(f"faster-whisper on {args.device} supports {precisions}")
        specs = [
            s._replace(precision=p)
            for s in specs
            for p in precisions
            if not args.quantization or p == args.quantization
        ]
    elif args.quantization:
        parser.error("--quantization applies only to Sherpa and faster-whisper")
    return specs


def default_precision(group: str, *, fp16: bool) -> str:
    """Describe the precision used by the original implementation."""
    if group == "tone":
        return "mixed"
    if not fp16:
        return "fp32"
    return "fp16_encoder" if group == "gigaam" else "fp16"


def run_models(
    specs: list[Model], rows: list[Record], archive: ZipFile, root: Path, metadata: Record, args: argparse.Namespace
) -> list[str]:
    """Continue with the next decoder or checkpoint after a failure."""
    failures = []
    for index, spec in enumerate(specs, 1):
        limit = args.limit
        if limit is None and args.device == "cpu" and spec.slow_cpu:
            limit = args.slow_limit
        actual = spec.precision or default_precision(spec.group, fp16=args.fp16)
        selected = rows[:limit]
        info: Record = {
            **metadata,
            "limit": limit,
            "precision": actual,
            "sample_rate": 8000 if spec.group == "tone" or spec.kind == "tone" else RATE,
            "model": spec.alias or spec.source,
            "checkpoint": args.checkpoint,
            "head": spec.head,
        }
        if spec.revision and not args.checkpoint:
            info.update(repo_id=spec.source, revision=spec.revision)
        model_header(index, len(specs), args.checkpoint or spec.name, actual, len(selected))
        label = f"{spec.name}_{actual}"
        try:
            with track_memory(gpu=args.device == "cuda") as memory:
                for variant in variants(spec, args):
                    memory.mark("load")
                    strategy = variant.decoding["strategy"]
                    folder = result_directory(root, f"{label}_{strategy}")
                    finish_downloads()
                    print(f"Decoding: {strategy}", flush=True)
                    try:
                        benchmark(variant, selected, archive, folder, info, args, memory)
                    except Exception:  # noqa: BLE001
                        log_error(folder)
                        failures.append(folder.name)
                    del variant
                    memory.mark("before")
        except Exception:  # noqa: BLE001
            # Loading a model or switching decoders can fail before a variant exists.
            folder = result_directory(root, label)
            log_error(folder)
            failures.append(folder.name)
    return failures


def package_versions(package: str) -> dict[str, str]:
    """Record the selected runtime and installed inference dependencies without importing them."""
    runtime = (TINYASR_NATIVE / "revision").read_text().strip() if package == "tinyasr-native" else version(package)
    packages = {package: runtime}
    dependencies = (
        "ctranslate2",
        "nvidia-cublas-cu12",
        "onnx-asr",
        "numpy",
        "onnxruntime",
        "onnxruntime-gpu",
        "huggingface-hub",
        "torch",
        "torchaudio",
        "transformers",
        "tokenizers",
    )
    for name in dependencies:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return packages


def main() -> None:
    """Run one checkpoint or a group of original models."""
    args, specs = parse_args()
    dataset_cache = configure_model_cache(REFERENCE_DIR)
    group = specs[0].group
    package = "gigaam" if group == "gigaam" and args.checkpoint else PACKAGES[group]
    packages = package_versions(package)
    package_version = packages[package]
    print(f"{package} {package_version} | {args.device.upper()} | {args.dataset} | {args.threads} threads", flush=True)
    if group == "faster-whisper" and args.device == "cuda" and sys.platform == "linux":
        # CTranslate2 loads cuBLAS 12 by name even on CUDA 13 hosts.
        import ctypes
        from importlib.metadata import distribution

        if "nvidia-cublas-cu12" in packages:
            ctypes.CDLL(str(distribution("nvidia-cublas-cu12").locate_file("nvidia/cublas/lib/libcublas.so.12")))
    if group not in ("sherpa", "tone", "faster-whisper", "tinyasr-native"):
        import torch

        torch.set_num_threads(args.threads)
    if group == "tinyasr":
        revision = import_module("wrappers.tinyasr").REVISION
        specs = [spec._replace(revision=revision) for spec in specs]
    data, rows, digest = load_dataset(args, cache_dir=dataset_cache)
    machine = hardware()
    args.name = args.name or device_label(machine, args.device)
    root, timestamp = start_run(args, group)
    print(f"Results: {root}", flush=True)
    metadata = {
        "timestamp": timestamp,
        "package": package,
        "version": package_version,
        "packages": packages,
        "device": args.device,
        "dataset": args.dataset,
        "manifest_sha256": digest,
        "batch_size": 1,
        "threads": args.threads,
        "warmup": args.warmup,
        "hardware": machine,
    }
    if group == "sherpa":
        metadata["onnxruntime_version"] = import_module("sherpa_onnx").onnxruntime_version
    if group == "nemo":
        # NeMo retries this factory with get_object after Hydra logs the failed class lookup.
        lookup = "Error getting class at nemo.collections.asr.modules.transformer.get_nemo_transformer:"
        logging.getLogger("hydra.utils").addFilter(lambda record: not record.getMessage().startswith(lookup))
        print("Importing NeMo...", flush=True)
        import_module("wrappers.nemo")
    with ZipFile(data / "audio.zip") as archive:
        failures = run_models(specs, rows, archive, root, metadata, args)
    archive_run(root)
    if failures:
        raise SystemExit("Failed benchmarks:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
