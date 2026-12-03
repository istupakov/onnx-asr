# ONNX ASR

[![PyPI - Version](https://img.shields.io/pypi/v/onnx-asr)](https://pypi.org/project/onnx-asr)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/onnx-asr)](https://pypi.org/project/onnx-asr)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/onnx-asr)](https://pypi.org/project/onnx-asr)
[![PyPI - Types](https://img.shields.io/pypi/types/onnx-asr)](https://pypi.org/project/onnx-asr)
[![PyPI - License](https://img.shields.io/pypi/l/onnx-asr)](https://github.com/istupakov/onnx-asr/blob/main/LICENSE)<br>
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/mypy-checked-blue)](https://mypy-lang.org/)
[![Zensical](https://img.shields.io/badge/docs-zensical-FF9100.svg?style=flat&logo=zensical&logoColor=FFA656)](https://zensical.org/)
[![CodeFactor Grade](https://img.shields.io/codefactor/grade/github/istupakov/onnx-asr)](https://www.codefactor.io/repository/github/istupakov/onnx-asr/overview/main)
[![Codecov](https://img.shields.io/codecov/c/github/istupakov/onnx-asr)](https://codecov.io/github/istupakov/onnx-asr)
[![GitHub - CI](https://github.com/istupakov/onnx-asr/actions/workflows/python-package.yml/badge.svg)](https://github.com/istupakov/onnx-asr/actions/workflows/python-package.yml)

**onnx-asr** is a Python package for Automatic Speech Recognition using ONNX models. It's a lightweight, fast, and easy-to-use pure Python package with minimal dependencies (no need for PyTorch, Transformers, or FFmpeg):

[![numpy](https://img.shields.io/badge/numpy-required-blue?logo=numpy)](https://pypi.org/project/numpy/)
[![onnxruntime](https://img.shields.io/badge/onnxruntime-required-blue?logo=onnx)](https://pypi.org/project/onnxruntime/)
[![huggingface-hub](https://img.shields.io/badge/huggingface--hub-optional-blue?logo=huggingface)](https://pypi.org/project/huggingface-hub/)

Key features of **onnx-asr** include:

* Supports many modern ASR [models](https://istupakov.github.io/onnx-asr/usage/#supported-model-names)
* Runs on a wide range of devices, from small IoT/edge devices to servers with powerful GPUs ([benchmarks](https://istupakov.github.io/onnx-asr/benchmarks/))
* Runs on x86 and Arm systems with Windows, Linux, or macOS
* Supports [hardware acceleration](https://istupakov.github.io/onnx-asr/installation/#hardware-acceleration) via CUDA/TensorRT, CoreML/MLX, ROCm/MIGraphX, OpenVINO, DirectML, and WebGPU
* Supports NumPy 1.23.5 through 2.x and Python 3.11–3.14
* Loads models from Hugging Face or local directories, including quantized versions
* Accepts PCM WAV files or NumPy arrays, with built-in file reading and resampling
* Supports custom models (see the [Conversion Guide](https://istupakov.github.io/onnx-asr/conversion/) for instructions)
* Supports batch processing
* Supports long-form recognition using [VAD](https://istupakov.github.io/onnx-asr/usage/#vad-voice-activity-detection) (Voice Activity Detection)
* Can return token-level timestamps and log probabilities
* Provides a fully typed and well-documented [Python API](https://istupakov.github.io/onnx-asr/reference/)
* Provides a simple command-line interface ([CLI](https://istupakov.github.io/onnx-asr/usage/#cli))

### Model Highlights

* NeMo: **Parakeet [v2](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx) (En) / [v3](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) (Multilingual)**, **Canary [v1](https://huggingface.co/istupakov/canary-1b-flash-onnx)/[v2](https://huggingface.co/istupakov/canary-1b-v2-onnx) (Multilingual)**
* GigaAM: **GigaAM [v2](https://huggingface.co/istupakov/gigaam-v2-onnx)/[v3](https://huggingface.co/istupakov/gigaam-v3-onnx)/[v4](https://huggingface.co/istupakov/gigaam-v4-onnx) (Ru)**, **GigaAM Multilingual [v1](https://huggingface.co/istupakov/gigaam-multilingual-ctc-onnx)/[v2](https://huggingface.co/istupakov/gigaam-multilingual-v2-onnx)**
* Community Parakeet adaptations: **[Orukeet](https://istupakov.github.io/onnx-asr/community-models/#orukeet)** and **[Fluid Speech Pro](https://istupakov.github.io/onnx-asr/community-models/#fluid-speech-pro)**

> [!TIP]
> Try the onnx-asr demo on Hugging Face Spaces:
> 
> [![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-xl-dark.svg)](https://istupakov-onnx-asr.hf.space/)


## Quick Start

Install onnx-asr for CPU inference with Hugging Face model downloads:
```sh
pip install "onnx-asr[cpu,hub]"
```

Load a model and recognize a PCM WAV file:
```py
import onnx_asr

# Load the Parakeet TDT v3 model from Hugging Face (may take a few minutes)
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")

# Recognize speech and print the result
print(model.recognize("test.wav"))
```

> [!WARNING]
> Most models comfortably handle 20–30-second audio segments; longer inputs depend on the model and available memory. For long recordings, use [VAD](https://istupakov.github.io/onnx-asr/usage/#vad-voice-activity-detection). See [audio length guidelines](https://istupakov.github.io/onnx-asr/troubleshooting/#common-issues) for details.

For more examples, see the [Usage Guide](https://istupakov.github.io/onnx-asr/usage/).

See the [Installation Guide](https://istupakov.github.io/onnx-asr/installation/) for more installation options and system requirements. For GPU setup, see [Hardware Acceleration](https://istupakov.github.io/onnx-asr/installation/#hardware-acceleration).

## Supported Model Architectures

The package supports the following modern ASR model architectures. See [supported model names](https://istupakov.github.io/onnx-asr/usage/#supported-model-names) for a complete list and the [model comparison](https://istupakov.github.io/onnx-asr/comparison/) for comparisons with the original implementations.

* NVIDIA NeMo QuartzNet/Jasper/Conformer/FastConformer/Parakeet/Canary (with CTC, RNN-T, TDT, and Transformer decoders)
* GigaChat GigaAM v2/v3/v4 and Multilingual v1/v2 (with CTC and RNN-T decoders, including E2E versions)
* Kaldi Icefall Zipformer (with a stateless RNN-T decoder), including Alpha Cephei Vosk 0.52+
* T-Tech T-one (with a CTC decoder; streaming is not yet supported)
* Hugging Face Wav2Vec2 / XLS-R (with a CTC decoder)
* OpenAI Whisper

The package provides model-specific audio preprocessing and greedy decoding alongside ONNX inference.

## Community Models

The Hugging Face community publishes additional onnx-asr-compatible language fine-tunes, model families, and optimized exports, including integrations from model authors. See the [curated community models](https://istupakov.github.io/onnx-asr/community-models/) or [browse all models tagged `onnx-asr`](https://huggingface.co/models?other=onnx-asr&sort=trending). Community models are maintained by their publishers and may not be tested by this project.

## Benchmarks

**Inverse Real-Time Factor (RTFx)** is the ratio of audio duration to processing time. An RTFx greater than 1 indicates faster-than-real-time processing; higher values indicate better performance.

| Model                 | 9800X3D CPU (RTFx) | Cortex A53 CPU (RTFx) | T4 CUDA (RTFx) | RTX 5070 Ti TensorRT (RTFx) |
|-----------------------|---------|---------|---------|-------------|
| NeMo Parakeet v2/v3   | 36      | 1.0     | 57      | 320         |
| NeMo Canary v2        | 8       | N/A     | 21      | 36          |
| GigaAM v2/v3/v4 CTC   | 55      | 1.6     | 84      | 1370        |
| GigaAM v2/v3/v4 RNN-T | 38      | 1.5     | 40      | 122/166(v4) |

See the [Benchmarks](https://istupakov.github.io/onnx-asr/benchmarks/) page for detailed performance benchmarks.

## Troubleshooting and FAQ

See the [Troubleshooting Guide](https://istupakov.github.io/onnx-asr/troubleshooting/) for common issues and solutions.

For more help, check the [GitHub Issues](https://github.com/istupakov/onnx-asr/issues) or open a new one.

## License

[MIT License](https://github.com/istupakov/onnx-asr/blob/main/LICENSE)

Model weights are subject to their respective licenses.
