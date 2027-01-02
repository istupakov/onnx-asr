# ONNX ASR

[![PyPI](https://img.shields.io/pypi/v/onnx-asr)](https://pypi.org/project/onnx-asr)
[![Python](https://img.shields.io/pypi/pyversions/onnx-asr)](https://pypi.org/project/onnx-asr)
[![Downloads](https://img.shields.io/pypi/dm/onnx-asr)](https://pypistats.org/packages/onnx-asr)
[![Typing](https://img.shields.io/pypi/types/onnx-asr)](https://pypi.org/project/onnx-asr)
[![License](https://img.shields.io/pypi/l/onnx-asr)](https://github.com/istupakov/onnx-asr/blob/main/LICENSE)<br>
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue?logo=zensical)](https://istupakov.github.io/onnx-asr/)
[![Models](https://img.shields.io/badge/models-Hugging%20Face-blue?logo=huggingface)](https://huggingface.co/collections/istupakov/onnx-asr)
[![CI](https://img.shields.io/github/actions/workflow/status/istupakov/onnx-asr/python-package.yml?label=CI&logo=github)](https://github.com/istupakov/onnx-asr/actions/workflows/python-package.yml)
[![Codecov](https://img.shields.io/codecov/c/github/istupakov/onnx-asr?logo=codecov)](https://codecov.io/github/istupakov/onnx-asr)
[![Scorecard](https://img.shields.io/ossf-scorecard/github.com/istupakov/onnx-asr?label=scorecard)](https://scorecard.dev/viewer/?uri=github.com/istupakov/onnx-asr)

**onnx-asr** is a Python package for Automatic Speech Recognition using ONNX models. It's a lightweight, fast, and easy-to-use pure Python package with minimal dependencies (no need for PyTorch, Transformers, or FFmpeg):

[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows%20%7C%20macOS-blue)](https://istupakov.github.io/onnx-asr/installation/)
[![NumPy](https://img.shields.io/badge/numpy-%E2%89%A51.23.5-blue?logo=numpy)](https://pypi.org/project/numpy/)
[![ONNX Runtime](https://img.shields.io/badge/onnxruntime-%E2%89%A51.18.1-blue?logo=onnx)](https://pypi.org/project/onnxruntime/)
[![Hugging Face Hub](https://img.shields.io/badge/huggingface--hub-optional-blue?logo=huggingface)](https://pypi.org/project/huggingface-hub/)

Key features of **onnx-asr** include:

* Runs speech recognition on-device
* Supports many modern ASR [models](https://istupakov.github.io/onnx-asr/supported-models/#supported-model-names) and loads them from Hugging Face or local directories, including quantized versions
* Closely matches [transcripts from the original implementations](https://istupakov.github.io/onnx-asr/comparison/#output-fidelity), including punctuation and capitalization
* Supports custom ONNX exports (see the [Conversion Guide](https://istupakov.github.io/onnx-asr/conversion/))
* Accepts PCM WAV files or NumPy arrays, with built-in file reading and resampling
* Supports batch processing
* Supports long-form recognition using [voice activity detection (VAD)](https://istupakov.github.io/onnx-asr/usage/#vad-voice-activity-detection)
* Returns token-level timestamps and log probabilities on request
* Runs on x86 and Arm systems with Windows, Linux, or macOS, from small IoT/edge devices to servers with powerful GPUs ([benchmarks](https://istupakov.github.io/onnx-asr/benchmarks/))
* Supports [hardware acceleration](https://istupakov.github.io/onnx-asr/installation/#hardware-acceleration) via CUDA/TensorRT, CoreML/MLX, ROCm/MIGraphX, OpenVINO, DirectML, and WebGPU
* Supports NumPy 1.23.5 through 2.x and Python 3.11–3.14
* Provides a fully typed and documented [Python API](https://istupakov.github.io/onnx-asr/reference/) and a simple [CLI](https://istupakov.github.io/onnx-asr/usage/#cli)

### Model Highlights

* **Cohere Transcribe [2](https://huggingface.co/istupakov/cohere-transcribe-2.0-onnx) / [Nano](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx)** (14 languages, word timestamps, verbatim and cleaned transcripts)
* **NVIDIA Parakeet TDT [v2](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx)** (English) / **[v3](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx)** (25 European languages)
* **NVIDIA Canary 1B [v2](https://huggingface.co/istupakov/canary-1b-v2-onnx)** (25 European languages, speech translation)
* **GigaAM [v4](https://huggingface.co/istupakov/gigaam-v4-onnx)** (Russian and English) / **[Multilingual v2](https://huggingface.co/istupakov/gigaam-multilingual-v2-onnx)** (21 languages)
* **Telegram [TinyASR](https://huggingface.co/istupakov/tinyasr-onnx)** (all TinyASR languages, `int4` quantization)
* **[Orukeet and Fluid Speech Pro](https://istupakov.github.io/onnx-asr/supported-models/#parakeet-based-models)** (community adaptations of Parakeet)

> [!TIP]
> Try the onnx-asr demo on Hugging Face Spaces:
> 
> [![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-xl-dark.svg)](https://istupakov-onnx-asr.hf.space/)


## Quick Start

Install onnx-asr for CPU inference with Hugging Face model downloads:
```sh
pip install "onnx-asr[cpu,hub]"
```

Transcribe a short PCM WAV file:
```py
import onnx_asr

# Load the Parakeet TDT v3 model from Hugging Face (may take a few minutes)
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")

# Recognize speech and print the result
print(model.recognize("test.wav"))
```

- **Audio and examples:** See the [Usage Guide](https://istupakov.github.io/onnx-asr/usage/), including [VAD for long recordings](https://istupakov.github.io/onnx-asr/usage/#vad-voice-activity-detection).
- **Installation and GPU setup:** See [Installation](https://istupakov.github.io/onnx-asr/installation/) for requirements and hardware setup, and [Inference Configuration](https://istupakov.github.io/onnx-asr/inference-configuration/) for providers, session options, and quantization.
- **Offline setup:** See [Privacy and Offline Use](https://istupakov.github.io/onnx-asr/privacy/) to learn how to run fully offline.

## Supported Model Architectures

See [Supported Models](https://istupakov.github.io/onnx-asr/supported-models/#supported-model-names) for available checkpoints and [Comparison](https://istupakov.github.io/onnx-asr/comparison/) for accuracy and performance.

* NVIDIA NeMo QuartzNet/Jasper/Conformer/FastConformer/Parakeet/Canary (with CTC, RNN-T, TDT, and Transformer decoders)
* GigaChat GigaAM v2/v3/v4 and Multilingual v1/v2 (with CTC and RNN-T decoders, including E2E versions)
* FunAudioLLM SenseVoiceSmall (with a CTC decoder)
* Cohere Transcribe 2 (with a Transformer decoder and word timestamps)
* Qwen3-ASR (with a Transformer decoder and optional word timestamps)
* Telegram TinyASR (Zipformer with RNN-T or TDT decoders, Zapformer with a TDT decoder)
* Kaldi Icefall Zipformer (with a stateless RNN-T decoder), including Alpha Cephei Vosk 0.52+
* T-Tech T-one (with a CTC decoder; streaming is not yet supported)
* Hugging Face Wav2Vec2 / XLS-R (with a CTC decoder)
* OpenAI Whisper, including Lite Whisper and CrisperWhisper

The package provides model-specific audio preprocessing and greedy decoding alongside ONNX inference.

## Supported VAD Models

Supported VAD models include Silero, GigaAM VAD, NeMo MarbleNet, FireRed VAD, TEN VAD, and pyannote Segmentation 3.0. See the [VAD model catalog](https://istupakov.github.io/onnx-asr/supported-models/#supported-vad-names) for model names and download links.

## Community Models

The Hugging Face community publishes additional onnx-asr-compatible language fine-tunes, model families, and optimized exports, including integrations from model authors. See the [curated community models](https://istupakov.github.io/onnx-asr/community-models/) or [browse models for the `onnx-asr` library](https://huggingface.co/models?library=onnx-asr&sort=trending). Community models are maintained by their publishers and may not be tested by this project.

## Benchmarks

**Inverse Real-Time Factor (RTFx)** measures seconds of audio processed per second of inference. Higher is faster.

| Model | 9800X3D CPU | Cortex-A53 CPU | T4 CUDA | RTX 5070 Ti TensorRT |
|---|---:|---:|---:|---:|
| NeMo Parakeet TDT v2/v3 | 37 | 1.2 | 46 | 282 |
| NeMo Canary 1B v2 | 12 | — | 25 | 93 |
| Cohere Transcribe 2 Nano | 25 | 1.1 | 44 | 160 |
| GigaAM v3/v4 CTC | 70 | 2.3 | 271 | 1369 |
| GigaAM v3/v4 RNN-T | 54 | 1.9 | 84 | 169 |

For a detailed breakdown of these simplified results, see [Benchmarks](https://istupakov.github.io/onnx-asr/benchmarks/).

## Troubleshooting and FAQ

See the [Troubleshooting Guide](https://istupakov.github.io/onnx-asr/troubleshooting/) for common issues and solutions.

For questions, use [GitHub Discussions](https://github.com/istupakov/onnx-asr/discussions); for bugs and feature requests, use [GitHub Issues](https://github.com/istupakov/onnx-asr/issues). See the [contributing guide](https://github.com/istupakov/onnx-asr/blob/main/CONTRIBUTING.md) and [security policy](https://github.com/istupakov/onnx-asr/blob/main/SECURITY.md) for pull requests and private vulnerability reports, respectively.

## License

[MIT License](https://github.com/istupakov/onnx-asr/blob/main/LICENSE)

Model weights are subject to their respective licenses.
