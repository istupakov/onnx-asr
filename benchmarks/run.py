# /// script
# requires-python = ">=3.11"
# dependencies = ["onnx-asr[hub]>=0.13.0", "psutil", "tqdm"]
# ///
"""Measure ASR throughput and save predictions for offline scoring."""
# ruff: noqa: ANN401, PLC0415, T201

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import traceback
import wave
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import distributions, version
from pathlib import Path
from statistics import median
from threading import Event, Lock, Thread
from time import perf_counter, sleep
from typing import TYPE_CHECKING, Any, Final, NamedTuple, ParamSpec, TypeVar
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from tqdm import tqdm  # type: ignore[import-untyped]

if TYPE_CHECKING:
    import onnxruntime as ort

    from onnx_asr.manager import Manager

RATE: Final = 16000
QUICK_SEED: Final = 42
DEFAULT_LIMIT: Final = 100
WARMUP_SECONDS: Final = 2.0
Record = dict[str, Any]


class Model(NamedTuple):
    """ONNX export and the splits used by its reference implementation."""

    name: str
    languages: tuple[str, ...]
    slow_cpu: bool = False
    quick_language: str | None = None


EN = ("en",)
RU = ("ru",)
BOTH = ("en", "ru")
TINYASR = "istupakov/tinyasr-onnx"
LITE_WHISPER = "onnx-community/lite-whisper-large-v3-turbo-ONNX"
MODELS = [
    Model("nemo-fastconformer-ru-ctc", RU, quick_language="ru"),
    Model("nemo-fastconformer-ru-rnnt", RU),
    Model("nemo-parakeet-ctc-0.6b", EN),
    Model("nemo-parakeet-tdt-0.6b-v2", EN),
    Model("nemo-parakeet-tdt-0.6b-v3", BOTH, quick_language="en"),
    Model("istupakov/canary-180m-flash-onnx", EN, quick_language="en"),
    Model(TINYASR, BOTH, quick_language="ru"),
    Model("istupakov/qwen3-asr-0.6b-onnx", BOTH, slow_cpu=True, quick_language="en"),
    Model("istupakov/cohere-transcribe-2.0-nano-onnx", EN, quick_language="en"),
    Model("istupakov/sensevoice-small-onnx", EN, quick_language="en"),
    Model("nemo-canary-1b-v2", BOTH, slow_cpu=True, quick_language="en"),
    *(
        Model(f"gigaam-{version}-{head}{decoder}", RU, quick_language="ru" if version == "v4" and not head else None)
        for version in ("v3", "v4")
        for head in ("", "e2e-")
        for decoder in ("ctc", "rnnt")
    ),
    Model("gigaam-multilingual-ctc", RU),
    Model("gigaam-multilingual-large-ctc", RU),
    Model("gigaam-multilingual-v2-rnnt", RU),
    Model("gigaam-multilingual-v2-e2e-rnnt", RU),
    Model("alphacep/vosk-model-small-ru", RU, quick_language="ru"),
    Model("alphacep/vosk-model-ru", RU, quick_language="ru"),
    Model("t-tech/t-one", RU, quick_language="ru"),
    Model("whisper-base", BOTH, quick_language="en"),
    Model("onnx-community/whisper-base", BOTH, quick_language="en"),
    Model("onnx-community/whisper-large-v3-turbo", BOTH, slow_cpu=True, quick_language="en"),
    Model("onnx-community/whisper-podlodka-turbo-ONNX", RU, slow_cpu=True),
    Model(LITE_WHISPER, EN, slow_cpu=True),
    Model("onnx-community/CrisperWhisper2.0_turbo-ONNX", EN, slow_cpu=True),
]


def jobs(args: argparse.Namespace) -> Iterator[tuple[str, str, int | None]]:
    """Select exports, precisions and clip limits for one split."""
    if not args.preset:
        for name in args.model:
            yield from ((name, variant, args.limit) for variant in args.quantization or ["default"])
        return

    language = args.dataset.split("/")[-1]
    edge = args.preset == "edge"
    quick = args.quick or edge
    for model in MODELS:
        if language not in model.languages or (edge and model.slow_cpu):
            continue
        name = model.name
        if args.preset == "gpu" and name == "t-tech/t-one":
            continue
        if quick and language != model.quick_language:
            continue
        limit = args.limit
        if limit is None and (quick or (args.preset == "cpu" and model.slow_cpu)):
            limit = DEFAULT_LIMIT
        default_quantization = "uint8" if name.startswith("onnx-community/") else "int8"
        quantized = ("int8", "int4") if name == TINYASR else (default_quantization,)
        variants = {"cpu": ("fp32", *quantized), "gpu": ("fp32", "fp16"), "edge": quantized}
        for variant in ("mixed",) if name == "t-tech/t-one" else variants[args.preset]:
            if name == LITE_WHISPER and variant == "uint8":
                continue  # This export produced only periods on the English benchmark.
            yield name, variant, limit


def device_label(machine: Record, device: str) -> str:
    """Keep the model number and suffix in automatic run names."""
    if device == "cpu":
        name = machine["cpu"].lower()
        match = re.search(r"\b\d{3,}[a-z0-9]*\b", name)
        return match[0] if match else name or "cpu"
    if len(machine["gpus"]) != 1:
        return "cuda"
    name = machine["gpus"][0]["name"].lower()
    return re.sub(r"^(nvidia |geforce |rtx |gtx )+", "", name).replace(" ", "") or "cuda"


def hardware() -> Record:
    """Collect hardware and installed runtime components without extra dependencies."""
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    gpus = []
    if smi := shutil.which("nvidia-smi"):
        fields = ["name", "driver_version", "memory.total", "compute_cap"]
        query = subprocess.run(  # noqa: S603
            [smi, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
        if not query.returncode:
            gpus = [dict(zip(fields, line.split(", "), strict=True)) for line in query.stdout.splitlines()]
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu,
        "gpus": gpus,
    }


def environment() -> Record:
    """Collect ONNX runtime details for the benchmark."""
    import onnxruntime as ort

    return {
        **hardware(),
        "packages": {
            "onnx-asr": version("onnx-asr"),
            **{
                d.name: d.version
                for d in distributions()
                if d.name.startswith(("onnxruntime", "numpy", "tensorrt", "nvidia-"))
            },
        },
        "providers": ort.get_available_providers(),
        "devices": [
            {"provider": d.ep_name, "vendor": d.ep_vendor, "metadata": d.ep_metadata} for d in ort.get_ep_devices()
        ],
    }


@contextmanager
def gpu_memory() -> Iterator[Callable[[], int | None]]:
    """Read this process's compute allocations across NVIDIA devices when available."""
    try:
        nvml = importlib.import_module("pynvml")
        nvml.nvmlInit()
    except Exception:  # noqa: BLE001 - optional library or driver unavailable
        yield lambda: None
        return

    def read() -> int | None:
        try:
            allocations = [
                process.usedGpuMemory
                for device in devices
                for process in nvml.nvmlDeviceGetComputeRunningProcesses(device)
                if process.pid == os.getpid()
            ]
        except nvml.NVMLError:
            return None
        return None if None in allocations else sum(allocations)  # Windows WDDM can hide per-process usage.

    try:
        try:
            devices = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount())]
        except nvml.NVMLError:
            devices = []
        yield read
    finally:
        with suppress(nvml.NVMLError):
            nvml.nvmlShutdown()


class Memory:
    """Track process memory between load, warm-up and inference boundaries."""

    def __init__(self, vram: Callable[[], int | None]) -> None:
        """Set the baseline before loading a model or switching reference strategies."""
        self.process = importlib.import_module("psutil").Process()
        self.vram = vram
        self.lock = Lock()
        self.values: dict[str, tuple[int, int | None]] = {}
        self.peak: tuple[int, int | None] = (0, 0)
        self.mark("before")

    def mark(self, phase: str = "") -> None:
        """Sample usage and optionally close a phase with its peak."""
        with self.lock:
            ram, gpu = self.process.memory_info().rss, self.vram()
            prev, prev_gpu = self.peak
            self.peak = max(prev, ram), None if gpu is None or prev_gpu is None else max(prev_gpu, gpu)
            if not phase:
                return
            if phase == "before":
                self.values = {"before": (ram, gpu)}
            else:
                self.values[phase + "_peak"] = self.peak
                if phase == "load":
                    self.values["loaded"] = ram, gpu
            self.peak = ram, gpu

    def report(self) -> Record:
        """Return absolute and baseline-relative measurements in MiB."""
        result: Record = {}
        for i, key in enumerate(("rss_mib", "vram_mib")):
            baseline = self.values["before"][i]
            result[key] = None
            if baseline is None or not any(v[i] for v in self.values.values()):
                continue
            result[key] = {
                name: {"value": round(value / 2**20, 2), "delta": round((value - baseline) / 2**20, 2)}
                for name, pair in self.values.items()
                if (value := pair[i]) is not None
            }
        return result


@contextmanager
def track_memory(*, gpu: bool) -> Iterator[Memory]:
    """Sample in the background without querying drivers on each timed batch."""
    stop = Event()
    with gpu_memory() if gpu else nullcontext(lambda: None) as vram:
        memory = Memory(vram)

        def poll() -> None:
            while not stop.wait(0.1):
                memory.mark()

        thread = Thread(target=poll, daemon=True)
        thread.start()
        try:
            yield memory
        finally:
            stop.set()
            thread.join()


def model_header(index: int, total: int, name: str, precision: str, count: int) -> None:
    """Separate model runs in terminal output and logs."""
    print(f"\n── [{index}/{total}] {name} | {precision} | {count} clips ──", flush=True)


def print_sessions(sessions: Record, frontend: Record) -> None:
    """Show the active frontend and node counts for inference sessions."""
    kind = frontend["implementation"]

    def counts(session: Record) -> str:
        return ", ".join(
            f"{provider.removesuffix('ExecutionProvider')} {sum(nodes.values())}"
            for provider, nodes in session["nodes"].items()
        )

    active = sessions.get(f"preprocessor_{kind}")
    suffix = f" | {counts(active)}" if active else ""
    print(f"Preprocessor: {frontend['name']} ({kind}){suffix}")
    for name, session in sessions.items():
        if not name.startswith(("preprocessor_", "resampler_")):
            print(f"{name.replace('_', ' ').capitalize()}: {counts(session)}", flush=True)


def assignment(session: ort.InferenceSession) -> Record:
    """Count nodes in optimized graphs, including fallback partitions."""
    nodes: dict[str, Counter[str]] = {}
    for graph in session.get_provider_graph_assignment_info():
        nodes.setdefault(graph.ep_name, Counter()).update(n.op_type for n in graph.get_nodes())
    return {"providers": session.get_providers(), "nodes": nodes}


def compare_features(actual: tuple[np.ndarray, np.ndarray], reference: tuple[np.ndarray, np.ndarray]) -> Record:
    """Compare complete feature tensors and output lengths against NumPy."""
    features, lengths = actual
    expected, expected_lengths = reference
    result: Record = {
        "shape_match": features.shape == expected.shape,
        "lengths_match": np.array_equal(lengths, expected_lengths),
    }
    if result["shape_match"]:
        error = np.abs(features - expected)
        result.update(mae=float(error.mean()), max_abs_error=float(error.max()))
    return result


def measure(fn: Callable[[], Any]) -> float:
    """Return median seconds after one warm-up."""
    fn()
    times = []
    for _ in range(5):
        start = perf_counter()
        fn()
        times.append(perf_counter() - start)
    return median(times)


def benchmark_preprocessors(
    name: str,
    implementation: str,
    active: Any,
    manager: Manager,
    signals: dict[int, tuple[np.ndarray, np.ndarray]],
    test: Callable[..., Record],
) -> tuple[Record, Record]:
    """Reuse the active implementation and compare both ONNX variants with NumPy."""
    from onnx_asr.preprocessors.numpy_preprocessor import create_numpy_preprocessor
    from onnx_asr.preprocessors.preprocessor import OnnxPreprocessor

    tests: Record = {}
    graphs: Record = {}
    references = {}
    for kind in ("numpy", "onnx", "onnx_conv"):
        try:
            if kind == implementation:
                pre = active
            elif kind == "numpy":
                pre = create_numpy_preprocessor(name)
            else:
                pre = OnnxPreprocessor(name + ("_conv" if kind == "onnx_conv" else ""), manager.preprocessor_config)
            if isinstance(pre, OnnxPreprocessor):
                label = f"preprocessor_{kind}"
                graphs[label] = assignment(pre._preprocessor)
            tests[kind] = []
            for seconds, inputs in signals.items():
                fn = partial(pre, *inputs)
                result = test(seconds, fn)
                if kind == "numpy":
                    references[seconds] = fn()
                elif seconds in references:
                    result["vs_numpy"] = compare_features(fn(), references[seconds])
                tests[kind].append(result)
        except Exception as exc:  # noqa: BLE001
            tests[kind] = {"error": str(exc)}
            print(name, kind, exc)
    return tests, graphs


def components(model: Any, manager: Manager, batch: int, cache: dict[Any, Any], sessions: Record) -> Record:
    """Benchmark each distinct frontend once per invocation."""
    from onnx_asr.preprocessors.preprocessor import OnnxPreprocessor

    name = model.asr._preprocessor_name
    rate = model.resampler._target_sample_rate
    rng = np.random.default_rng(42)

    def signal(seconds: int, hz: int) -> tuple[np.ndarray, np.ndarray]:
        return rng.uniform(-0.5, 0.5, (batch, seconds * hz)).astype(np.float32), np.full(
            batch, seconds * hz, dtype=np.int64
        )

    def test(seconds: int, fn: Callable[[], Any]) -> Record:
        elapsed = measure(fn)
        speed = batch * seconds / elapsed
        return {"seconds": seconds, "median_ms": elapsed * 1000, "rtfx": speed}

    active = model.asr._preprocessor
    while hasattr(active, "preprocessor"):
        active = active.preprocessor
    implementation = "identity" if name == "identity" else "numpy"
    if isinstance(active, OnnxPreprocessor):
        implementation = "onnx_conv" if manager.use_conv_preprocessors else "onnx"

    frontend: Record = {"name": name, "implementation": implementation}
    key = (name, rate, implementation)
    if name != "identity" and key not in cache:
        signals = {s: signal(s, rate) for s in (1, 10, 30)}
        cache[key] = benchmark_preprocessors(name, implementation, active, manager, signals, test)
    if name != "identity":
        frontend["benchmarks"], graphs = cache[key]
        sessions.update(graphs)
    for source, session in model.resampler._preprocessors.items():
        label = f"resampler_{source}"
        sessions[label] = assignment(session)
    if rate not in cache:
        results = {}
        for source in model.resampler._preprocessors:
            inputs = signal(10, source)
            results[source] = test(10, partial(model.resampler, *inputs, source))
        cache[rate] = results
    return {"preprocessor": frontend, "target_rate": rate, "resampler": cache[rate]}


def timed(fn: Callable[..., Any], stage: str, times: dict[str, float]) -> Callable[..., Any]:
    """Include iteration of lazy decoder outputs."""

    def call(*args: Any, **kwargs: Any) -> Any:
        # A recursive decoder's outer interval already includes every nested call.
        previous = times.get(stage, 0.0)
        frontend = times.get("preprocessor", 0.0)
        start = perf_counter()
        result = fn(*args, **kwargs)
        if stage == "decoding" and isinstance(result, Iterator):
            result = list(result)
        elapsed = perf_counter() - start
        if stage == "encode":
            # Whisper calls its preprocessor from inside _encode.
            elapsed -= times.get("preprocessor", 0.0) - frontend
        times[stage] = previous + elapsed
        return result

    return call


def waveform(archive: ZipFile, row: Record, resampler: Any = None) -> np.ndarray:
    """Read and optionally resample PCM outside the timed region."""
    with wave.open(io.BytesIO(archive.read(row["audio"]))) as wav:
        audio = np.frombuffer(wav.readframes(row["samples"]), dtype="<i2").astype(np.float32) / 32768.0
    if resampler is not None:
        audio = resampler(audio[None], np.array([len(audio)], dtype=np.int64), RATE)[0][0]
    return audio


def interactive() -> bool:
    """Show dynamic progress only in an interactive terminal."""
    return not os.getenv("CI") and (
        os.getenv("ONNX_ASR_BENCH_PROGRESS") == "1" or (sys.stdout.isatty() and sys.stderr.isatty())
    )


@contextmanager
def progress(total: int | None, *, warmup: bool = False) -> Iterator[Callable[[int, int, float], None]]:
    """Count completed clips and show cumulative inference throughput."""
    samples = 0
    elapsed = 0.0
    with tqdm(
        total=total,
        desc="Warmup" if warmup else "Benchmark",
        bar_format="{desc}: {n_fmt} clips [{elapsed}]"
        if total is None
        else "{l_bar}{bar:10}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]",
        file=sys.stdout,
        dynamic_ncols=True,
        disable=total == 0 or not interactive(),
    ) as bar:

        def update(count: int, batch_samples: int, seconds: float) -> None:
            nonlocal samples, elapsed
            samples += batch_samples
            elapsed += seconds
            if not warmup and elapsed:
                bar.set_postfix_str(f"{samples / RATE / elapsed:.1f} RTFx", refresh=False)
            bar.update(count)

        yield update


ResultWriter = Callable[[list[Record], list[str], float, dict[str, float], float], None]


@contextmanager
def result_writer(folder: Path) -> Iterator[ResultWriter]:
    """Write one prediction per recording and one timing per measured batch."""
    with (
        (folder / "predictions.jsonl").open("w", encoding="utf-8") as predictions,
        (folder / "timings.jsonl").open("w", encoding="utf-8") as timings,
    ):

        def write(
            batch: list[Record],
            texts: list[str],
            elapsed: float,
            stages: dict[str, float],
            offset_s: float,
        ) -> None:
            for row, text in zip(batch, texts, strict=True):
                print(json.dumps({"id": row["id"], "text": text}, ensure_ascii=False), file=predictions)
            timing: Record = {"ids": [row["id"] for row in batch], "elapsed_s": elapsed}
            timing["offset_s"] = offset_s
            timing["audio_s"] = sum(row["samples"] for row in batch) / RATE
            if stages:
                timing["stage_seconds"] = stages
            print(json.dumps(timing), file=timings)

        yield write


def duration_limit(model: Any, name: str, rate: int) -> float | None:
    """Get the maximum supported clip duration in seconds."""
    limit = getattr(model, "max_audio_duration_s", None)
    if limit is None and (samples := model.asr.config.get("max_audio_samples")):
        limit = samples / rate
    if limit is None and name == "alphacep/vosk-model-small-ru":
        limit = 321_359 / RATE
    if limit is None and model.asr._preprocessor_name.startswith("whisper"):
        limit = 30
    return limit


def warm_up(
    rows: list[Record],
    batch_size: int,
    requested: int | None,
    infer: Callable[[list[Record]], tuple[list[str], float, float]],
) -> Record:
    """Repeat eligible batches only for automatic warm-up, counting inference time separately."""
    target = None if requested is None else min(requested, len(rows))
    clips = batches = 0
    seconds = 0.0
    start = perf_counter()
    with progress(target, warmup=True) as update:
        while rows and (
            clips < target if target is not None else clips < 10 or batches < 3 or seconds < WARMUP_SECONDS
        ):
            offset = clips % len(rows)
            size = batch_size if target is None else min(batch_size, target - clips)
            batch = rows[offset : offset + size]
            _, _, elapsed = infer(batch)
            clips += len(batch)
            batches += 1
            seconds += elapsed
            update(len(batch), sum(row["samples"] for row in batch), elapsed)
    return {
        "warmup_s": perf_counter() - start if batches else 0.0,
        "warmup_inference_s": seconds,
        "warmup_batches": batches,
        "warmup_clips": clips,
    }


def recognize(
    model: Any,
    rows: list[Record],
    archive: ZipFile,
    folder: Path,
    args: argparse.Namespace,
    *,
    name: str,
    memory: Memory,
) -> Record:
    """Measure batches and keep all timings separate from predictions."""
    normalize = name == LITE_WHISPER
    rate = model.resampler._target_sample_rate
    resampler = model.resampler if rate != RATE else None
    limit = duration_limit(model, name, rate)

    def transcribe(inputs: list[np.ndarray]) -> list[str]:
        if normalize:
            inputs = [(x - x.mean()) / np.sqrt(x.var() + 1e-7) for x in inputs]
        texts: list[str] = model.recognize(inputs, sample_rate=rate, language=args.dataset.split("/")[-1])
        return texts

    stats = measure_batches(
        rows,
        archive,
        folder,
        transcribe,
        batch_size=args.batch_size,
        warmup=args.warmup,
        limit=limit,
        resampler=resampler,
        asr=model.asr,
        memory=memory,
    )
    return {**stats, "sample_rate": rate, "audio_normalization": "zero_mean_unit_variance" if normalize else None}


def measure_batches(
    rows: list[Record],
    archive: ZipFile,
    folder: Path,
    transcribe: Callable[[list[np.ndarray]], list[str]],
    *,
    batch_size: int,
    warmup: int | None,
    limit: float | None,
    resampler: Any,
    memory: Memory,
    asr: Any = None,
) -> Record:
    """Measure inference only, keeping WAV reading, resampling and output outside the timer."""
    rows, skipped = select_rows(rows, limit)
    latency: list[float] = []
    batch_stages: dict[str, float] = {}
    stage_totals: dict[str, float] = {}
    empty = 0

    def infer(batch: list[Record]) -> tuple[list[str], float, float]:
        inputs = [waveform(archive, r, resampler) for r in batch]
        batch_stages.clear()
        start = perf_counter()
        texts = transcribe(inputs)
        return texts, start, perf_counter() - start

    warmup_stats = warm_up(rows, batch_size, warmup, infer)
    if warmup_stats["warmup_batches"]:
        memory.mark("warmup")
    with result_writer(folder) as write, ExitStack() as stack:
        if asr is not None:
            # Cohere generates tokens directly. Canary wraps the same generator in _decoding.
            decoder = "_decoding" if hasattr(asr, "_decoding") else "_generate"
            for attr, stage in (("_preprocessor", "preprocessor"), ("_encode", "encode"), (decoder, "decoding")):
                fn = getattr(asr, attr, None)
                if callable(fn):
                    stack.enter_context(patch.object(asr, attr, timed(fn, stage, batch_stages)))
        started_at = datetime.now(UTC)
        measurement_start = perf_counter()
        with progress(len(rows)) as update:
            for i in range(0, len(rows), batch_size):
                batch = rows[i : i + batch_size]
                texts, start, elapsed = infer(batch)
                update(len(batch), sum(r["samples"] for r in batch), elapsed)
                latency.append(elapsed)
                empty += sum(not text.strip() for text in texts)
                for stage, seconds in batch_stages.items():
                    stage_totals[stage] = stage_totals.get(stage, 0.0) + seconds
                write(batch, texts, elapsed, batch_stages, start - measurement_start)
        wall_time = perf_counter() - measurement_start
        finished_at = datetime.now(UTC)
    memory.mark("inference")
    if rows and empty == len(rows):
        msg = f"All {empty} measured transcriptions were empty"
        raise RuntimeError(msg)
    total = sum(latency)
    audio = sum(row["samples"] for row in rows) / RATE
    return {
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "wall_time_s": wall_time,
        **warmup_stats,
        "memory": memory.report(),
        "count": len(rows),
        "empty": empty,
        "max_audio_duration_s": limit,
        "skipped_too_long": skipped,
        "audio_s": audio,
        "elapsed_s": total,
        "rtfx": audio / total if total else None,
        **({"stage_seconds": stage_totals} if asr is not None else {}),
        "batch_latency_ms_p50_p95": (np.percentile(latency, [50, 95]) * 1000).tolist() if latency else None,
    }


P = ParamSpec("P")
T = TypeVar("T")


def transient_network_error(exc: BaseException) -> bool:
    """Follow Hub wrapper exceptions without requiring a specific HTTP client."""
    seen = set()
    while id(exc) not in seen:
        seen.add(id(exc))
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(status, int):
            return status == 429 or 500 <= status < 600
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return True
        for cls in type(exc).__mro__:
            if cls.__module__.split(".")[0] in {"httpx", "httpx2", "requests"} and cls.__name__ in {
                "NetworkError",
                "TimeoutException",
                "RemoteProtocolError",
                "ConnectionError",
                "Timeout",
            }:
                return True
        cause = exc.__cause__ or exc.__context__
        if cause is None:
            break
        exc = cause
    return False


def retry_download(load: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Retry transient failures only while acquiring data or loading a model."""
    for attempt, delay in enumerate((5, 15), start=2):
        try:
            return load(*args, **kwargs)
        except Exception as exc:
            if not transient_network_error(exc):
                raise
            print(f"{type(exc).__name__}: retry {attempt}/3 in {delay}s", file=sys.stderr, flush=True)
        sleep(delay)
    return load(*args, **kwargs)


class ProviderExcludedError(RuntimeError):
    """The model excludes the requested primary execution provider."""


def benchmark(
    name: str,
    variant: str,
    manager: Manager,
    args: argparse.Namespace,
    rows: list[Record],
    archive: ZipFile,
    folder: Path,
    cache: dict[Any, Any],
    metadata: Record,
) -> str:
    """Load one variant after resolving its files and release it before the next."""
    import onnxruntime as ort
    from huggingface_hub.errors import RevisionNotFoundError

    from onnx_asr.model_specs import create_asr_resolver

    q = {"default": None, "mixed": None, "fp32": ""}.get(variant, variant)
    revision_fallback = False
    subfolder = args.subfolder
    if name == TINYASR and subfolder is None:
        subfolder = "en-ru-uk"
    local = Path(name).is_dir()
    primary = args.providers[0]
    revision = args.revision
    while True:
        try:
            resolver = (
                create_asr_resolver(local_dir=Path(name), subfolder=subfolder)
                if local
                else retry_download(create_asr_resolver, name, revision=revision, subfolder=subfolder)
            )
            if primary in resolver.model_type._get_excluded_providers():
                msg = f"{resolver.model_type.__name__} excludes {primary}"
                raise ProviderExcludedError(msg)
            files = retry_download(resolver.resolve_model, quantization=q)
            break
        except RevisionNotFoundError:
            if local or revision is None:
                raise
            print(f"{name}: revision {revision!r} not found, using the default revision", file=sys.stderr)
            revision = None
            revision_fallback = True
    # onnx-asr 0.13 returns the path mapping directly.
    model_paths = files if isinstance(files, dict) else files.paths
    paths = set(model_paths.values())
    for path in model_paths.values():
        paths.update(path.parent.glob(path.name + ".*data*"))
    sizes = {p.name: p.stat().st_size for p in paths}
    snapshot = next((p.name for p in next(iter(paths)).parents if p.parent.name == "snapshots"), None)
    with track_memory(gpu=primary != "CPUExecutionProvider") as memory:
        start = perf_counter()
        model = manager.create_asr(resolver, quantization=q)
        load_time = perf_counter() - start
        memory.mark("load")
        finish_downloads()
        graphs = {
            k.lstrip("_"): assignment(v) for k, v in vars(model.asr).items() if isinstance(v, ort.InferenceSession)
        }
        if not any(session["nodes"].get(primary) for session in graphs.values()):
            msg = f"No ASR nodes assigned to {primary}"
            raise RuntimeError(msg)
        stats = recognize(model, rows, archive, folder, args, name=name, memory=memory)
    # Comparing alternative frontends allocates additional sessions on cache misses.
    extra = components(model, manager, args.batch_size, cache, graphs)
    print_sessions(graphs, extra["preprocessor"])
    result = {
        **metadata,
        "model": name,
        "variant": variant,
        "subfolder": subfolder,
        "revision": resolver.revision,
        "revision_fallback": revision_fallback,
        "snapshot": snapshot,
        "files": sizes,
        "load_s": load_time,
        "sessions": graphs,
        "components": extra,
        **stats,
    }
    (folder / "metadata.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    label = folder.name + (" [revision fallback]" if revision_fallback else "")
    if not stats["count"]:
        return f"{label}  No eligible recordings after duration filtering, no measurements"
    speed = f"{stats['rtfx']:.2f}"
    return (
        f"{label}  {stats['count']} clips  {len(stats['skipped_too_long'])} skipped  "
        f"{stats['empty']} empty  {speed} RTFx"
    )


def finish_downloads() -> None:
    """Separate Hub progress from the next benchmark message."""
    if interactive():
        # snapshot_download leaves progress bars in reference cycles until GC.
        gc.collect()
        print(flush=True)


def configure_model_cache(directory: Path) -> str:
    """Keep external ONNX weights beside their graph and datasets in the original Hub cache."""
    dataset_cache = os.environ.get("HF_HUB_CACHE")
    os.environ["HF_HUB_CACHE"] = str(directory.resolve())
    os.environ["HF_HUB_DISABLE_SHARED_BLOBS"] = "1"
    from huggingface_hub.constants import HUGGINGFACE_HUB_CACHE

    return dataset_cache or HUGGINGFACE_HUB_CACHE


def resolve_dataset(split: str, root: Path | None, cache_dir: str | None = None) -> Path:
    """Use the Hub unless a local dataset root is specified."""
    if root is not None:
        return root / split
    from huggingface_hub import snapshot_download

    print(f"Loading {split} from Hugging Face", flush=True)
    split = f"datasets/{split}"
    snapshot = retry_download(
        snapshot_download,
        "istupakov/onnx-asr-benchmarks",
        repo_type="dataset",
        cache_dir=cache_dir,
        allow_patterns=[f"{split}/manifest.jsonl", f"{split}/audio.zip"],
    )
    finish_downloads()
    return Path(snapshot) / split


def load_dataset(args: argparse.Namespace, *, cache_dir: str | None = None) -> tuple[Path, list[Record], str]:
    """Read the full manifest so the TensorRT profile is independent of --limit."""
    from huggingface_hub.utils.tqdm import disable_progress_bars

    if not interactive():
        disable_progress_bars()
    data = resolve_dataset(args.dataset, args.data_dir, cache_dir)
    manifest = (data / "manifest.jsonl").read_bytes()
    rows = [json.loads(line) for line in manifest.splitlines()]
    return data, rows, hashlib.sha256(manifest).hexdigest()


def result_directory(parent: Path, label: str) -> Path:
    """Reserve a directory and suffix duplicate run or model names."""
    label = re.sub(r"[^\w.-]+", "-", label).strip(".") or "run"
    path = parent / label
    index = 1
    while True:
        if not (parent / f"{path.name}.zip").exists():
            try:
                path.mkdir(parents=True)
            except FileExistsError:
                pass
            else:
                return path
        index += 1
        path = parent / f"{label}_{index}"


def start_run(args: argparse.Namespace, implementation: str) -> tuple[Path, str]:
    """Use one UTC timestamp for the run directory and metadata."""
    now = datetime.now(UTC)
    language = args.dataset.split("/")[-1]
    label = f"{implementation}_{language}"
    if args.name:
        label += f"_{args.name}"
    return result_directory(args.output, f"{label}_{now:%Y-%m-%d_%H%M%S}"), now.isoformat()


def archive_run(root: Path) -> None:
    """Keep the original results and publish a complete ZIP alongside them."""
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        return
    target = root.with_name(f"{root.name}.zip")
    temporary = target.with_suffix(".zip.part")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(root.parent))
        temporary.rename(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Archive: {target}", flush=True)


def quick_sample(rows: list[Record], limit: int) -> list[Record]:
    """Draw one clip from each duration stratum and shuffle the selected clips."""
    if not rows:
        return []
    ordered = sorted(rows, key=lambda row: row["samples"])
    count = min(limit, len(rows))
    bounds = np.arange(count + 1) * len(rows) // count
    rng = np.random.default_rng(QUICK_SEED)
    indices = rng.integers(bounds[:-1], bounds[1:])
    rng.shuffle(indices)
    return [ordered[i] for i in indices]


def select_rows(rows: list[Record], limit: float | None) -> tuple[list[Record], list[str]]:
    """Exclude recordings longer than the model supports."""
    if limit is None:
        return rows, []
    samples = limit * RATE
    return [r for r in rows if r["samples"] <= samples], [r["id"] for r in rows if r["samples"] > samples]


def add_run_arguments(parser: argparse.ArgumentParser, *, presets: bool = False) -> None:
    """Add options shared by the ONNX and reference runners."""
    parser.add_argument("--dataset", choices=["fleurs/en", "fleurs/ru"], required=not presets)
    parser.add_argument(
        "--data-dir", type=Path, help="Local directory containing fleurs/en or fleurs/ru (disables dataset downloads)"
    )
    parser.add_argument("--name", help="Optional run label, e.g. orange-pi-5")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results"))
    parser.add_argument(
        "--threads",
        type=int,
        default=None if presets else 8,
        help="CPU threads (default 8, edge 4)" if presets else "CPU threads (default 8)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        help="Warm-up clips (0 disables, auto by default: at least 10 clips, 3 batches and 2 s of inference)",
    )
    parser.add_argument(
        "--limit", type=int, help="Use the first N recordings" + (" or sample N with --quick" if presets else "")
    )


def print_run_info(args: argparse.Namespace, env: Record, count: int, root: Path) -> None:
    """Summarize the runtime and selected workload before loading models."""
    packages = [
        f"{name} {version}"
        for name, version in sorted(env["packages"].items())
        if name.startswith(("onnx-asr", "onnxruntime"))
    ]
    print(" | ".join([f"Python {env['python']}", *packages]))
    if env["cpu"]:
        print(f"CPU: {env['cpu']}")
    for gpu in env["gpus"]:
        print(f"GPU: {gpu['name']} (driver {gpu['driver_version']})")
    print(f"Providers: {' -> '.join(args.providers)}")
    warmup = "auto" if args.warmup is None else min(args.warmup, count)
    print(
        f"{args.dataset} | {count} clips | batch size {args.batch_size} | "
        f"threads {args.threads or 'auto'} | warmup {warmup}"
    )
    print(f"Results: {root}", flush=True)


def parse_args() -> argparse.Namespace:
    """Parse preset or explicit model selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser, presets=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--model", nargs="+")
    selection.add_argument("--preset", choices=["cpu", "gpu", "edge"], help="Run both splits unless --dataset is set")
    parser.add_argument(
        "--quick", action="store_true", help="Run representative models on 100 duration-stratified clips per split"
    )
    parser.add_argument("--subfolder", help="Relative model directory in a repository or local path")
    parser.add_argument("--revision", help="Hugging Face model revision (uses the model default if unavailable)")
    parser.add_argument("--quantization", nargs="+")
    parser.add_argument(
        "--providers", nargs="+", help="ORT providers in priority order (default CUDA for gpu, CPU otherwise)"
    )
    parser.add_argument(
        "--plugins", nargs="+", default=[], help="Python plugin modules to register before loading models"
    )
    parser.add_argument(
        "--provider-options", type=json.loads, default={}, help="JSON object mapping provider names to options"
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Recordings per inference batch (default 1)")
    args = parser.parse_args()
    if args.quick and not args.preset:
        parser.error("--quick requires --preset")
    if args.model and not args.dataset:
        parser.error("--model requires --dataset")
    if args.subfolder is not None and not args.model:
        parser.error("--subfolder requires --model")
    if args.preset and args.quantization:
        parser.error("--quantization requires --model")
    if args.threads is None:
        args.threads = 4 if args.preset == "edge" else 8
    if args.providers is None:
        args.providers = ["CUDAExecutionProvider" if args.preset == "gpu" else "CPUExecutionProvider"]
    if (
        args.batch_size < 1
        or (args.warmup is not None and args.warmup < 0)
        or args.threads < 0
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("Invalid batch size, warmup, threads or limit")
    if len(set(args.providers)) != len(args.providers):
        parser.error("Duplicate providers")
    if not isinstance(args.provider_options, dict) or not all(
        name in args.providers and isinstance(options, dict) for name, options in args.provider_options.items()
    ):
        parser.error("--provider-options must map selected provider names to JSON objects")
    return args


def main() -> None:
    """Run all selected splits and report failures after the last model."""
    import onnxruntime as ort

    args = parse_args()
    dataset_cache = configure_model_cache(Path("models/onnx-asr"))
    for module in args.plugins:
        ep = importlib.import_module(module)
        if hasattr(ep, "register_execution_provider_library"):
            ep.register_execution_provider_library()
        else:
            ort.register_execution_provider_library(ep.get_ep_name(), ep.get_library_path())
    env = environment()
    available = set(env["providers"]) | {d["provider"] for d in env["devices"]}
    if missing := set(args.providers) - available:
        msg = f"Unavailable providers {sorted(missing)}. Found {sorted(available)}"
        raise SystemExit(msg)
    if args.preset and not args.name:
        device = args.providers[0].removesuffix("ExecutionProvider").lower()
        args.name = device_label(env, device) if device in ("cpu", "cuda") else device
    failures: list[str] = []
    datasets = [args.dataset] if args.dataset else ["fleurs/en", "fleurs/ru"]
    for dataset in datasets:
        args.dataset = dataset
        failures.extend(run_split(args, env, dataset_cache))
    if failures:
        raise SystemExit("Failed benchmarks:\n" + "\n".join(failures))


def log_error(folder: Path) -> None:
    """Keep the full traceback beside the results and print a short diagnostic."""
    path = folder / "error.log"
    path.write_text(traceback.format_exc())
    exc = sys.exception()
    message = str(exc).strip().partition("\n")[0]
    print(f"{type(exc).__name__}: {message[:200]} (see {path})", file=sys.stderr)


def missing_fp16_export(exc: Exception) -> bool:
    """Older onnx-asr versions expose the missing filename only in the error message."""
    from onnx_asr.utils import ModelFileNotFoundError

    return isinstance(exc, ModelFileNotFoundError) and str(exc).partition("'")[2].partition("'")[0].endswith(
        "fp16.onnx"
    )


def run_split(args: argparse.Namespace, env: Record, dataset_cache: str) -> list[str]:
    """Share session settings and component measurements within one split."""
    import onnxruntime as ort

    from onnx_asr.manager import Manager
    from onnx_asr.utils import InvalidModelTypeInConfigError, ModelNotSupportedError

    data, rows, digest = load_dataset(args, cache_dir=dataset_cache)
    max_ms = 1000 * max(30, math.ceil(max(r["samples"] for r in rows) / RATE))
    if args.quick:
        rows = quick_sample(rows, args.limit or DEFAULT_LIMIT)
    options = ort.SessionOptions()
    options.log_severity_level = 3  # Errors and fatal messages only.
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = args.threads
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    manager = Manager(
        onnx_config={  # type: ignore[arg-type]  # ORT accepts enable_fallback as an extra session option.
            "providers": args.providers,
            "provider_options": [args.provider_options.get(name, {}) for name in args.providers],
            "sess_options": options,
            "enable_fallback": False,
            "tensorrt_profile": {"max": {"batch": args.batch_size, "waveform_len_ms": max_ms}},
        }
    )
    root, timestamp = start_run(args, "onnx-asr")
    metadata = {
        "timestamp": timestamp,
        "environment": env,
        "manifest_sha256": digest,
        "profile_max_ms": max_ms,
    }
    cache: dict[Any, Any] = {}
    summaries: list[str] = []
    failures: list[str] = []
    skipped = 0
    plan = list(jobs(args))
    print_run_info(args, env, max(len(rows[:limit]) for _, _, limit in plan), root)
    with ZipFile(data / "audio.zip") as archive:
        for index, (name, variant, limit) in enumerate(plan, 1):
            label = name if name == "onnx-community/whisper-base" else Path(name).name
            folder = result_directory(root, f"{label}_{variant}")
            selected = rows[:limit]
            model_header(index, len(plan), label, variant, len(selected))
            metadata["sampling"] = (
                {"method": "duration_stratified", "seed": QUICK_SEED}
                if args.quick
                else {"method": "all" if limit is None else "prefix"}
            )
            metadata["settings"] = {**vars(args), "limit": limit}
            try:
                summary = benchmark(name, variant, manager, args, selected, archive, folder, cache, metadata)
            except Exception as exc:  # noqa: BLE001
                unsupported = isinstance(
                    exc, (ModelNotSupportedError, InvalidModelTypeInConfigError, ProviderExcludedError)
                )
                missing_fp16 = variant == "fp16" and missing_fp16_export(exc)
                if args.preset and (unsupported or missing_fp16):
                    message = f"Skipped {label} ({variant}) with onnx-asr {env['packages']['onnx-asr']}: {exc}"
                    if not any(folder.iterdir()):
                        folder.rmdir()
                    print(message, file=sys.stderr)
                    skipped += 1
                    continue
                log_error(folder)
                failures.append(f"{args.dataset} {folder.name}")
            else:
                summaries.append(summary)
    archive_run(root)
    print("\nSummary")
    print(*summaries, sep="\n")
    print(f"Completed: {len(summaries)}/{len(plan)} | skipped: {skipped} | failed: {len(failures)}")
    return failures


if __name__ == "__main__":
    main()
