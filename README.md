# ONNX ASR

[![PyPI](https://img.shields.io/pypi/v/onnx-asr)](https://pypi.org/project/onnx-asr)
[![Conda](https://img.shields.io/conda/vn/conda-forge/onnx-asr)](https://anaconda.org/conda-forge/onnx-asr)
[![Python](https://img.shields.io/pypi/pyversions/onnx-asr)](https://pypi.org/project/onnx-asr)
[![Downloads](https://img.shields.io/pypi/dm/onnx-asr)](https://pypistats.org/packages/onnx-asr)
[![Typing](https://img.shields.io/pypi/types/onnx-asr)](https://pypi.org/project/onnx-asr)
[![License](https://img.shields.io/pypi/l/onnx-asr)](https://github.com/istupakov/onnx-asr/blob/main/LICENSE)<br>
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue?logo=zensical&logoColor=FFA656)](https://istupakov.github.io/onnx-asr/)
[![Models](https://img.shields.io/badge/models-Hugging%20Face-blue?logo=huggingface)](https://huggingface.co/collections/istupakov/onnx-asr)
[![mypy](https://img.shields.io/badge/mypy-strict-blue)](https://mypy-lang.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![CI](https://img.shields.io/github/actions/workflow/status/istupakov/onnx-asr/python-package.yml?label=CI&logo=github)](https://github.com/istupakov/onnx-asr/actions/workflows/python-package.yml)
[![Codecov](https://img.shields.io/codecov/c/github/istupakov/onnx-asr?logo=codecov)](https://codecov.io/github/istupakov/onnx-asr)
<!-- TODO: Enable once OpenSSF Scorecard results are available.
[![Scorecard](https://img.shields.io/ossf-scorecard/github.com/istupakov/onnx-asr?label=scorecard)](https://scorecard.dev/viewer/?uri=github.com/istupakov/onnx-asr)
-->

**onnx-asr** is a Python package for Automatic Speech Recognition using ONNX models. It's a lightweight, fast, and easy-to-use pure Python package with minimal dependencies (no need for PyTorch, Transformers, or FFmpeg):

[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows%20%7C%20macOS-blue)](https://istupakov.github.io/onnx-asr/installation/)
[![NumPy](https://img.shields.io/badge/numpy-%E2%89%A51.23.5-blue?logo=numpy)](https://pypi.org/project/numpy/)
[![ONNX Runtime](https://img.shields.io/badge/onnxruntime-%E2%89%A51.18.1-blue?logo=onnx)](https://pypi.org/project/onnxruntime/)
[![Hugging Face Hub](https://img.shields.io/badge/huggingface--hub-optional-blue?logo=huggingface)](https://pypi.org/project/huggingface-hub/)

Key features of **onnx-asr** include:

* Runs speech recognition on-device
* Supports many modern ASR [models](https://istupakov.github.io/onnx-asr/supported-models/#supported-model-names) and loads them from Hugging Face or local directories, including quantized versions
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

* NeMo: **Parakeet [v2](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx) (En) / [v3](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) (Multilingual)**, **Canary [v1](https://huggingface.co/istupakov/canary-1b-flash-onnx)/[v2](https://huggingface.co/istupakov/canary-1b-v2-onnx) (Multilingual)**
* GigaAM: **GigaAM [v2](https://huggingface.co/istupakov/gigaam-v2-onnx)/[v3](https://huggingface.co/istupakov/gigaam-v3-onnx)/[v4](https://huggingface.co/istupakov/gigaam-v4-onnx) (Ru)**, **GigaAM Multilingual [v1](https://huggingface.co/istupakov/gigaam-multilingual-ctc-onnx)/[v2](https://huggingface.co/istupakov/gigaam-multilingual-v2-onnx)**
* [Community Parakeet adaptations](https://istupakov.github.io/onnx-asr/supported-models/#parakeet-based-models): **Orukeet**, **Fluid Speech Pro**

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

The package supports the following modern ASR model architectures. See [supported model names](https://istupakov.github.io/onnx-asr/supported-models/#supported-model-names) for a complete list and the [model comparison](https://istupakov.github.io/onnx-asr/comparison/) for comparisons with the original implementations.

* NVIDIA NeMo QuartzNet/Jasper/Conformer/FastConformer/Parakeet/Canary (with CTC, RNN-T, TDT, and Transformer decoders)
* GigaChat GigaAM v2/v3/v4 and Multilingual v1/v2 (with CTC and RNN-T decoders, including E2E versions)
* FunAudioLLM SenseVoiceSmall (with a CTC decoder)
* Kaldi Icefall Zipformer (with a stateless RNN-T decoder), including Alpha Cephei Vosk 0.52+
* T-Tech T-one (with a CTC decoder; streaming is not yet supported)
* Hugging Face Wav2Vec2 / XLS-R (with a CTC decoder)
* OpenAI Whisper, including Lite Whisper and CrisperWhisper

The package provides model-specific audio preprocessing and greedy decoding alongside ONNX inference.

## Supported VAD Models

Supported VAD models include Silero, GigaAM VAD, NeMo MarbleNet, FireRed VAD, TEN VAD, and pyannote Segmentation 3.0. See the [VAD model catalog](https://istupakov.github.io/onnx-asr/supported-models/#supported-vad-names) for model names and download links.

## Community Models

The Hugging Face community publishes additional onnx-asr-compatible language fine-tunes, model families, and optimized exports, including integrations from model authors. See the [curated community models](https://istupakov.github.io/onnx-asr/community-models/) or [browse all models tagged `onnx-asr`](https://huggingface.co/models?other=onnx-asr&sort=trending). Community models are maintained by their publishers and may not be tested by this project.

## Benchmarks

**Inverse Real-Time Factor (RTFx)** is the ratio of audio duration to processing time. An RTFx greater than 1 indicates faster-than-real-time processing; higher values indicate better performance.

| Model                 | 9800X3D CPU (RTFx) | Cortex A53 CPU (RTFx) | T4 CUDA (RTFx) | RTX 5070 Ti TensorRT (RTFx) |
|-----------------------|---------|---------|---------|-------------|
| NeMo Parakeet v2/v3   | 36      | 1.0     | 57      | 320         |
| NeMo Canary v2        | 8       | N/A     | 21      | 36          |
| GigaAM v2/v3/v4 CTC   | 55      | 1.6     | 84      | 1370        |
| GigaAM v2/v3/v4 RNN-T | 38      | 1.5     | 40      | 122–166     |

See the [Benchmarks](https://istupakov.github.io/onnx-asr/benchmarks/) page for detailed performance benchmarks.

## Troubleshooting and FAQ

See the [Troubleshooting Guide](https://istupakov.github.io/onnx-asr/troubleshooting/) for common issues and solutions.

For questions, use [GitHub Discussions](https://github.com/istupakov/onnx-asr/discussions); for bugs and feature requests, use [GitHub Issues](https://github.com/istupakov/onnx-asr/issues). See the [contributing guide](https://github.com/istupakov/onnx-asr/blob/main/CONTRIBUTING.md) and [security policy](https://github.com/istupakov/onnx-asr/blob/main/SECURITY.md) for pull requests and private vulnerability reports, respectively.

## License

[MIT License](https://github.com/istupakov/onnx-asr/blob/main/LICENSE)

Model weights are subject to their respective licenses.
