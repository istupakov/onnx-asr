# ASR benchmarks

## Quick start

Run these commands with [uv](https://docs.astral.sh/uv/) without cloning the repository.

```sh
uv run --with onnxruntime https://raw.githubusercontent.com/istupakov/onnx-asr/main/benchmarks/run.py --preset cpu --quick
uv run --with onnxruntime-gpu --with nvidia-ml-py https://raw.githubusercontent.com/istupakov/onnx-asr/main/benchmarks/run.py --preset gpu --quick
uv run --with onnxruntime https://raw.githubusercontent.com/istupakov/onnx-asr/main/benchmarks/run.py --preset edge
```

## Supported models

For CPU and GPU, **Full** shows the default languages and **Quick** shows the languages used with `--quick`.
Edge uses the same models with or without `--quick`.

| Model | Full | Quick | Edge | Reference group | Sherpa |
| --- | --- | --- | --- | --- | --- |
| TinyASR en-ru-uk | EN, RU | RU | RU | `tinyasr`, `tinyasr-native` (CPU) | — |
| Qwen3-ASR 0.6B | EN, RU | EN | — | `qwen` | INT8 |
| Qwen3-ASR 1.7B | — | — | — | `qwen` (EN, RU) | — |
| Cohere Transcribe 2 Nano | EN | EN | EN | `cohere` | INT8 with [v2 support](#reference-implementations) |
| Cohere Transcribe 2 | — | — | — | `cohere` (EN) | — |
| SenseVoiceSmall | EN | EN | EN | `funasr` | FP32, INT8 |
| FastConformer RU CTC | RU | RU | RU | `nemo` | — |
| FastConformer RU RNN-T | RU | — | — | `nemo` | — |
| Parakeet CTC and TDT v2 | EN | — | — | `nemo` | TDT only, FP32 and INT8 |
| Parakeet TDT v3 | EN, RU | EN | EN | `nemo` | FP32, INT8 |
| Canary 180M Flash | EN | EN | EN | `nemo` | FP32, INT8 |
| Canary 1B v2 | EN, RU | EN | — | `nemo` | — |
| GigaAM v3 | RU | — | — | `gigaam` | E2E CTC (INT8), E2E RNN-T (INT8 encoder) |
| GigaAM v4 CTC and RNN-T | RU | RU | RU | `gigaam` | — |
| GigaAM v4 E2E | RU | — | — | `gigaam` | RNN-T (INT8 encoder) |
| GigaAM Multilingual | RU | — | — | `gigaam` | — |
| Vosk RU and Small RU | RU | RU | RU | — | FP32, INT8 |
| T-one (CPU only) | RU | RU | RU | `tone` | Mixed |
| Whisper Base (both exports) | EN, RU | EN | EN | `whisper`, `faster-whisper` | FP32, INT8 |
| Whisper Large v3 Turbo | EN, RU | EN | — | `whisper`, `faster-whisper` | FP32, INT8 |
| Podlodka Turbo | RU | — | — | `whisper` | — |
| Lite Whisper | EN | — | — | `whisper` | — |
| CrisperWhisper | EN | — | — | `crisper` | — |

## Presets

Both [FLEURS](https://huggingface.co/datasets/istupakov/onnx-asr-benchmarks) splits run by default.
Select one with `--dataset fleurs/en` or `--dataset fleurs/ru`.

| Preset | Precision | Threads | Recordings per model | Download | With `--quick` |
| --- | --- | ---: | --- | ---: | ---: |
| `cpu` | FP32, 8-bit and TinyASR INT4 | 8 | Full split, first 100 for slow models | 49.5 GB | 23.7 GB |
| `gpu` | FP32 and FP16 | 8 | Full split | 54.8 GB | 28.2 GB |
| `edge` | 8-bit and TinyASR INT4 | 4 | First 100 from a reduced model set | 3.2 GB | 3.2 GB |

Sizes include both audio splits and shared weights once, excluding Python packages.
Allow an additional 49 MB for TinyASR INT4 on `cpu` and `edge`.
`--limit N` reduces inference work but still downloads the full split.
For local audio, `--data-dir DIR` expects `manifest.jsonl` and `audio.zip` under `DIR/fleurs/en/` or `DIR/fleurs/ru/`.

The CPU preset limits Canary 1B v2, Qwen3-ASR, Whisper Large v3 Turbo, Podlodka Turbo,
Lite Whisper and CrisperWhisper to 100 recordings by default.

`--quick` samples 100 clips per split by duration with seed 42. All models share the sample before duration filtering.

8-bit exports use UINT8 for `onnx-community` and INT8 elsewhere. Presets skip Lite Whisper UINT8.
T-one runs once with mixed weights. Presets report and skip unsupported models and missing GPU FP16 exports.

## Running individual models

Run these commands from the repository root.

```sh
uv run --with onnxruntime benchmarks/run.py \
  --model nemo-parakeet-tdt-0.6b-v3 --quantization fp32 \
  --batch-size 2 --dataset fleurs/en --limit 10
```

Add `--with-editable .` to use your local copy of `onnx-asr` instead of the published release.

```sh
uv run --with onnxruntime --with-editable . benchmarks/run.py --dataset fleurs/en --limit 10 \
  --model istupakov/tinyasr-onnx istupakov/qwen3-asr-0.6b-onnx istupakov/cohere-transcribe-2.0-nano-onnx
```

- `--model` accepts multiple model names or local directories. TinyASR defaults to `--subfolder en-ru-uk`.
- `--quantization fp32 int8` runs both variants. Omit it for model defaults. Explicit requests fail if unavailable.
- `--revision` selects a Hugging Face revision. A missing revision falls back to the model default and sets `revision_fallback` in `metadata.json`. Local paths ignore it.
- Both runners warm up for at least 10 clips, 3 batches and 2 seconds of inference, repeating clips as needed. `--warmup N` runs up to N eligible clips once. Use `0` to disable it.
- For comparisons, use `--batch-size 1` (default), the same `--limit` and no `--quick`. Check recording IDs after duration filtering.

## Execution providers

The GPU preset defaults to CUDA. Other runs default to CPU. List providers in priority order.
If a model excludes the first provider, presets skip that model before downloading its weights.
An explicit `--model` request fails in this case. For example, Whisper and Vosk exclude TensorRT.
If the model allows the first provider but ONNX Runtime assigns it no ASR nodes, the run fails in both modes.
See [Hardware acceleration](../docs/installation.md#hardware-acceleration) for prerequisites.

| Provider | Before `benchmarks/run.py` | After the model and dataset arguments |
| --- | --- | --- |
| CPU (default) | `--with onnxruntime` | `--providers CPUExecutionProvider` |
| CUDA | `--with onnxruntime-gpu` | `--providers CUDAExecutionProvider` |
| TensorRT | `--with onnxruntime-gpu` | `--providers TensorrtExecutionProvider CUDAExecutionProvider` |

<details>
<summary>Other execution providers</summary>

| Provider | Before `benchmarks/run.py` | After the model and dataset arguments |
| --- | --- | --- |
| TensorRT RTX | `--with onnxruntime --with onnxruntime-ep-nv-tensorrt-rtx` | `--plugins onnxruntime_ep_nv_tensorrt_rtx --providers NvTensorRTRTXExecutionProvider` |
| CoreML | `--with onnxruntime` | `--providers CoreMLExecutionProvider` |
| MLX | `--with onnxruntime --with onnxruntime-ep-mlx` | `--plugins onnxruntime_ep_mlx --providers MLXExecutionProvider` |
| DirectML | `--with onnxruntime-windowsml` | `--providers DmlExecutionProvider` |
| WebGPU | `--with onnxruntime --with onnxruntime-ep-webgpu` | `--plugins onnxruntime_ep_webgpu --providers WebGpuExecutionProvider` |
| OpenVINO | `--with onnxruntime --with onnxruntime-ep-openvino` | `--plugins onnxruntime_ep_openvino --providers OpenVINOExecutionProvider` |
| QNN | `--with onnxruntime --with onnxruntime-qnn` | `--plugins onnxruntime_qnn --providers QNNExecutionProvider` |
| MIGraphX | `--with onnxruntime-migraphx` | `--providers MIGraphXExecutionProvider` |
| CANN | `--with onnxruntime-cann` | `--providers CANNExecutionProvider` |
| ROCm (legacy) | `--with onnxruntime-rocm` | `--providers ROCMExecutionProvider` |

</details>

Use `--provider-options '{"CUDAExecutionProvider":{"device_id":0}}'` to select a CUDA device.

## Reference implementations

```sh
./benchmarks/run_reference.sh cpu
./benchmarks/run_reference.sh cuda
```

The script uses Python 3.14 except for T-one, which needs Python 3.12 for KenLM.
NeMo 3.1 uses PyTorch 2.15 because it calls `torch.jit.script`, removed in PyTorch 2.16.
It runs one recording at a time and logs to `benchmarks/results/reference_*.log`.
On CPU it passes `--slow-limit 100` for both Qwen3-ASR sizes, Cohere Transcribe 2, Cohere Nano (Sherpa only), Canary 1B v2
and Whisper Turbo variants. Direct group runs use the full split. For a short run, append `--limit 10 --warmup 1`.

faster-whisper runs Base and Large v3 Turbo in FP32 and INT8 on CPU, and FP32 and FP16 on CUDA.
The script includes cuBLAS 12 for CTranslate2 on CUDA.

Sherpa runs all available precisions on CPU and only FP32 on CUDA. Versions through 2.0.4
skip Cohere Nano because they lack [v2 support](https://github.com/k2-fsa/sherpa-onnx/pull/4481).
An explicit request for Nano fails on these versions.

<details>
<summary>TinyASR Native on CPU</summary>

Build the pinned [Rust library](https://github.com/dkaraush/tinyasr) once with Git and a recent Rust toolchain.
The build requires Cargo on your PATH. After the build, `run_reference.sh cpu` includes the native group.

```sh
./benchmarks/build_tinyasr.sh
uv run --no-project --python 3.14 --with psutil --with-editable '.[cpu,hub]' \
  python -m benchmarks.reference --group tinyasr-native --dataset fleurs/ru --threads 1 --limit 10 --warmup 1
```

The runner downloads the INT4 `en-ru-uk` pack and Silero VAD from Hugging Face.
It reuses the loaded models for full-context greedy decoding (beam 1) and beam search (beam 4).
Each result records the engine commit in `version` and the model revision in `revision`.
Use `--dataset fleurs/en` for English or omit `--limit` for the full split.

</details>

<details>
<summary>Sherpa CUDA setup</summary>

The default GPU wheel targets CUDA 13 and cuDNN 9. On Linux it requires `libasound.so.2`.
On Ubuntu 24.04, including the CUDA dev container, install it if missing.

```sh
sudo apt-get update && sudo apt-get install libasound2t64
```

To use another build, set `SHERPA_ONNX`
to a compatible [GPU wheel](https://k2-fsa.github.io/sherpa/onnx/cuda.html) URL or absolute path.

</details>

<details>
<summary>Run individual groups and checkpoints</summary>

Add `--device cuda` for GPU inference. The `cpu` extra installs ONNX Runtime independently.
To run one model, replace `--group nemo` with `--model parakeet-tdt-0.6b-v3`.
See `python -m benchmarks.reference --help` for model names.

```sh
uv run --no-project --python 3.14 --with psutil --with-editable '.[cpu,hub]' --with torch --with 'transformers>=5.27.1' \
  python -m benchmarks.reference --group qwen --dataset fleurs/ru --limit 10
uv run --no-project --python 3.14 --with psutil --with-editable '.[cpu,hub]' --with torch --with 'transformers>=5.27.1' \
  python -m benchmarks.reference --group cohere --dataset fleurs/en --limit 10

uv run --no-project --python 3.14 --with psutil --with-editable '.[cpu,hub]' --with torch --with safetensors \
  python -m benchmarks.reference --group tinyasr --dataset fleurs/ru --limit 10

uv run --no-project --python 3.14 --with psutil --with-editable '.[cpu,hub]' --with funasr --with torch --with torchaudio --with onnx \
  python -m benchmarks.reference --group funasr --dataset fleurs/en --limit 10

uv run --no-project --python 3.14 --with psutil --with-editable '.[cpu,hub]' --with 'nemo-toolkit[asr]>=3' --with 'torch>=2.15,<2.16' \
  python -m benchmarks.reference --group nemo --dataset fleurs/en --limit 10

uv run --no-project --python 3.14 --with psutil --with-editable '.[cpu,hub]' --with 'transformers<5' --with torch --with torchaudio \
  --with hydra-core --with pyannote-core --with sentencepiece --with soundfile \
  python -m benchmarks.reference --group gigaam --dataset fleurs/ru --limit 10

uv run --no-project --python 3.14 --with psutil --with-editable '.[cpu,hub]' --with torch --with transformers \
  python -m benchmarks.reference --group whisper --dataset fleurs/en --limit 10

uv run --no-project --python 3.14 --with psutil --with-editable '.[cpu,hub]' --with faster-whisper \
  python -m benchmarks.reference --group faster-whisper --dataset fleurs/en --limit 10

uv run --no-project --python 3.14 --with psutil --with-editable '.[cpu,hub]' --with 'crisperwhisper[transformers]' \
  python -m benchmarks.reference --group crisper --dataset fleurs/en --limit 10

uv run --no-project --python 3.12 --with psutil --with-editable '.[cpu,hub]' --with git+https://github.com/voicekit-team/T-one.git \
  python -m benchmarks.reference --group tone --dataset fleurs/ru --limit 10

uv run --no-project --python 3.14 --with psutil --with-editable '.[cpu,hub]' --with sherpa-onnx \
  python -m benchmarks.reference --group sherpa --dataset fleurs/en --limit 10
```

- Qwen and Cohere use greedy FP32 decoding. Cohere uses verbatim mode. To load local weights, pass `--checkpoint DIR` with `--model` and the model name, e.g. `Qwen3-ASR-1.7B-hf` or `cohere-transcribe-2.0`.
- Qwen allows 512 new tokens in Transformers and Sherpa, with 1024 total tokens in Sherpa. The ONNX runner uses a duration-dependent limit.
- The `tinyasr` group uses PyTorch FP32 and full-context greedy TDT decoding. [The wrapper](../wrappers/tinyasr.py) pins code and weights to one revision.
- All SenseVoice runners enable inverse text normalization. For local weights use `--model SenseVoiceSmall --checkpoint DIR`.
- GigaAM supports `--device cuda --fp16` for its encoder. Local checkpoints require `gigaam` and `onnx-asr`.
- GigaAM and Lite Whisper run code pinned in [reference.py](reference.py). Lite Whisper normalizes quiet recordings.
- faster-whisper uses greedy decoding without timestamps or VAD. Select one precision with `--quantization`. For CUDA on Linux add `--with nvidia-cublas-cu12` to `uv run` and `--device cuda` to the benchmark.
- Sherpa accepts `--quantization fp32`, `int8` or `mixed`. For CUDA replace `sherpa-onnx` with the GPU wheel described above.

</details>

## Results

Example output for 10 Russian recordings on an RTX 5070 Ti with `--batch-size 4`

```text
tinyasr-onnx_fp32  10 clips  0 skipped  0 empty  358.18 RTFx
tinyasr-onnx_fp16  10 clips  0 skipped  0 empty  360.58 RTFx
qwen3-asr-0.6b-onnx_fp32  10 clips  0 skipped  0 empty  44.04 RTFx
qwen3-asr-0.6b-onnx_fp16  10 clips  0 skipped  0 empty  57.62 RTFx
Completed: 4/4 | skipped: 0 | failed: 0
```

**RTFx** measures seconds of audio processed per second of inference. Higher is faster.
Both runners exclude warm-up, audio loading and resampling.

Models are cached in `models/onnx-asr/` and `models/reference/`. Each completed language run
writes a directory and ZIP under `benchmarks/results/` (override with `--output DIR`).
[Published archives](https://huggingface.co/datasets/istupakov/onnx-asr-benchmarks/tree/main/results) use the same layout.

| File | Contents |
| --- | --- |
| `metadata.json` | Settings, environment, warm-up, RTFx, P50/P95 batch latency, process memory, empty count and skipped IDs |
| `predictions.jsonl` | Recording ID and transcript |
| `timings.jsonl` | Batch IDs, audio duration, start offset and inference time |
| `error.log` | Traceback for a failed model or decoder |

Both runners sample the current process every 100 ms and at phase boundaries.
In `metadata.json`, `memory.rss_mib` records resident RAM (working set on Windows).
For NVIDIA GPUs, add `--with nvidia-ml-py` to `uv run` to record `memory.vram_mib`.
The CUDA reference script includes this dependency. VRAM is `null` when NVML cannot report
per-process usage, including on some WSL and Windows setups. On macOS, RSS may exclude Metal allocations.

Each measurement has an absolute `value` and a `delta` in MiB relative to `before`.
`loaded` is a snapshot after loading. `load_peak`, `warmup_peak` and `inference_peak` are sampled maxima.
Skipping warm-up omits `warmup_peak`. Short spikes may fall between samples.
The process can retain memory from earlier models. When reference strategies reuse a model,
the next baseline already includes its weights. Run a single model in a fresh process for comparisons.

Reference metadata records Python in `hardware.python` and installed dependency versions in
`packages`, including PyTorch, torchaudio and Transformers when present.
For Sherpa, `onnxruntime_version` identifies its bundled runtime.

ONNX stage timings cover preprocessing and, when available, encoding and decoding.
Cohere generation and the combined Whisper ORT graph count as decoding.
Wall time includes loading audio, resampling and writing results.

If every measured transcript is empty, the run fails and retains predictions and timings.
Both runners continue after model failures and exit with a nonzero status at the end.
The shell script also continues with later groups. Interrupted runs leave partial files.
