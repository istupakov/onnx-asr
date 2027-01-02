# Installation

## Quick Install

Install onnx-asr for CPU inference with automatic model downloads from Hugging Face.

=== "pip"

    [![PyPI](https://img.shields.io/pypi/v/onnx-asr)](https://pypi.org/project/onnx-asr)

    Install the latest release from [PyPI](https://pypi.org/project/onnx-asr/):

    ```sh
    pip install "onnx-asr[cpu,hub]"
    ```

    Or install the development version directly from GitHub:

    ```sh
    pip install "onnx-asr[cpu,hub] @ git+https://github.com/istupakov/onnx-asr"
    ```

=== "uv"

    [![PyPI](https://img.shields.io/pypi/v/onnx-asr)](https://pypi.org/project/onnx-asr)

    Install the latest release from [PyPI](https://pypi.org/project/onnx-asr/):

    ```sh
    uv pip install "onnx-asr[cpu,hub]"
    ```

    Or install the development version directly from GitHub:

    ```sh
    uv pip install "onnx-asr[cpu,hub] @ git+https://github.com/istupakov/onnx-asr"
    ```

=== "conda-forge"

    [![Conda](https://img.shields.io/conda/vn/conda-forge/onnx-asr)](https://anaconda.org/conda-forge/onnx-asr)

    The conda-forge package is maintained by the community. Install `huggingface_hub` alongside it to download models automatically.

    ```sh
    conda install -c conda-forge onnx-asr huggingface_hub
    ```

After installation, load a model to check that onnx-asr is working. This example downloads Parakeet on the first run and loads it on the CPU:

```python
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", providers=["CPUExecutionProvider"])
```

To load model files from a local directory, pass `path="models/parakeet-v3"` to `load_model()`. For local CPU inference, `onnx-asr[cpu]` is sufficient, but the `hub` extra also lets you read model card metadata.

For local models, `pip install onnx-asr` is enough if you already have a compatible version of ONNX Runtime installed.

See [Privacy and Offline Use](privacy.md#offline-use) for local and cached model loading.

## Hardware Acceleration

For provider priority, session options, and per-component settings, see
[Inference Configuration](inference-configuration.md#execution-providers-and-session-options).

onnx-asr uses ONNX Runtime to run speech recognition models. [Execution providers (EPs)](https://onnxruntime.ai/docs/execution-providers/) let ONNX Runtime run model operations on different hardware, such as a CPU, GPU, or NPU.

Not every model works with every execution provider. See [Benchmarks](benchmarks.md) for tested combinations.

Different ONNX Runtime packages come with different built-in providers. For example, `onnxruntime` supports CPU inference, while `onnxruntime-gpu` adds CUDA support for NVIDIA GPUs. Install **only one** ONNX Runtime package per Python environment: they all provide the same `onnxruntime` module.

Some providers are now available as [standalone plugins](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/usage.html). Install those alongside a compatible ONNX Runtime package, not in place of it.

=== "NVIDIA RTX GPU"

    [![onnxruntime version](https://img.shields.io/pypi/v/onnxruntime?label=onnxruntime)](https://pypi.org/project/onnxruntime/)
    [![onnxruntime-ep-nv-tensorrt-rtx version](https://img.shields.io/pypi/v/onnxruntime-ep-nv-tensorrt-rtx?label=onnxruntime-ep-nv-tensorrt-rtx)](https://pypi.org/project/onnxruntime-ep-nv-tensorrt-rtx/)
    [![onnxruntime-ep-nv-tensorrt-rtx-cu12 version](https://img.shields.io/pypi/v/onnxruntime-ep-nv-tensorrt-rtx-cu12?label=onnxruntime-ep-nv-tensorrt-rtx-cu12)](https://pypi.org/project/onnxruntime-ep-nv-tensorrt-rtx-cu12/)

    Use the standalone TensorRT RTX plugin to run models on NVIDIA RTX 30-series or newer GPUs. It bundles the TensorRT RTX runtime and works with the standard `onnxruntime` package. Install both with onnx-asr:

    ```sh
    pip install "onnx-asr[cpu,hub]" onnxruntime-ep-nv-tensorrt-rtx
    ```

    This command installs the CUDA 13 variant. If you need CUDA 12, replace `onnxruntime-ep-nv-tensorrt-rtx` with `onnxruntime-ep-nv-tensorrt-rtx-cu12`. See [NVIDIA's installation guide](https://nvidia.github.io/TensorRT-RTX-EP-ABI/installation.html) for driver and platform requirements.

    Register the TensorRT RTX plugin before selecting its provider in `load_model()`:

    ```python
    import onnx_asr
    import onnxruntime as ort
    import onnxruntime_ep_nv_tensorrt_rtx as ep

    ort.register_execution_provider_library(ep.get_ep_name(), ep.get_library_path())

    model = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3", providers=["NvTensorRTRTXExecutionProvider", "CPUExecutionProvider"]
    )
    ```

    TensorRT RTX takes up less disk space than either setup in the **NVIDIA GPU** tab. It takes some extra time to prepare the model on the first run, but after that the model can process audio noticeably faster than with CUDA. The speedup depends on the model and the length of the audio.

    On WSL2, the plugin may not detect the GPU. See [NVIDIA/TensorRT-RTX-EP-ABI#13](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/issues/13). If this happens, try CUDA or standard TensorRT in the **NVIDIA GPU** tab.

=== "NVIDIA GPU"

    [![onnxruntime-gpu version](https://img.shields.io/pypi/v/onnxruntime-gpu?label=onnxruntime-gpu)](https://pypi.org/project/onnxruntime-gpu/)

    **CUDA.** If the compatible CUDA and cuDNN libraries are already installed:

    ```sh
    pip install "onnx-asr[gpu,hub]"
    ```

    Or install the CUDA and cuDNN runtime dependencies from PyPI as well:

    ```sh
    pip install "onnx-asr[gpu,hub]" "onnxruntime-gpu[cuda,cudnn]"
    ```

    Standard PyPI wheels use CUDA 13 starting with ONNX Runtime 1.27. For CUDA 12, see the [CUDA EP requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) for compatible versions and builds.

    Load the model with CUDA first and CPU as a fallback:

    ```python
    import onnx_asr

    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    ```

    If ONNX Runtime cannot find the CUDA or cuDNN libraries, use [`onnxruntime.preload_dlls()`](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#preload-dlls) before loading the model (ORT 1.21+). Set `directory=""` to look in NVIDIA's Python packages, or pass the path to the directory containing the libraries.

    **TensorRT.** The `onnxruntime-gpu` package also provides `TensorrtExecutionProvider`. It needs a [compatible](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html#requirements) TensorRT installation in addition to CUDA and cuDNN. For example, ORT 1.32's standard CUDA 13 wheel uses TensorRT 10. To install those libraries with pip:

    ```sh
    pip install "tensorrt-cu13-libs>=10,<11"
    ```

    On Ubuntu or Debian, you can also install the matching libraries with `apt` by following [NVIDIA's Debian package installation guide](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/installing-tensorrt/install-debian.html).

    Make sure the TensorRT libraries are visible to the system loader. You can list CUDA and CPU as fallbacks:

    ```python
    import onnx_asr
    # import tensorrt_libs  # Uncomment only if you installed the TensorRT libraries with pip.

    model = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    ```

=== "WebGPU"

    [![onnxruntime version](https://img.shields.io/pypi/v/onnxruntime?label=onnxruntime)](https://pypi.org/project/onnxruntime/)
    [![onnxruntime-ep-webgpu version](https://img.shields.io/pypi/v/onnxruntime-ep-webgpu?label=onnxruntime-ep-webgpu)](https://pypi.org/project/onnxruntime-ep-webgpu/)

    The [WebGPU plugin](https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html) requires a GPU and driver that support Direct3D 12 or Vulkan on Windows, Vulkan on Linux, or Metal on macOS. Linux also requires a Vulkan loader.

    ```sh
    pip install "onnx-asr[cpu,hub]" onnxruntime-ep-webgpu
    ```

    Register the WebGPU plugin, then select WebGPU with CPU as a fallback:

    ```python
    import onnx_asr
    import onnxruntime as ort
    import onnxruntime_ep_webgpu as ep

    ort.register_execution_provider_library(ep.get_ep_name(), ep.get_library_path())

    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", providers=["WebGpuExecutionProvider", "CPUExecutionProvider"])
    ```

=== "CoreML/MLX"

    [![onnxruntime version](https://img.shields.io/pypi/v/onnxruntime?label=onnxruntime)](https://pypi.org/project/onnxruntime/)
    [![onnxruntime-ep-mlx version](https://img.shields.io/pypi/v/onnxruntime-ep-mlx?label=onnxruntime-ep-mlx)](https://pypi.org/project/onnxruntime-ep-mlx/)

    On macOS, try [CPU inference](#quick-install) first. Depending on the model, it may be faster than CoreML or MLX.

    **CoreML.** The standard macOS wheel includes `CoreMLExecutionProvider`.

    ```sh
    pip install "onnx-asr[cpu,hub]"
    ```

    Select CoreML first and keep CPU as a fallback:

    ```python
    import onnx_asr

    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", providers=["CoreMLExecutionProvider", "CPUExecutionProvider"])
    ```

    **MLX.** The [MLX plugin](https://pypi.org/project/onnxruntime-ep-mlx/) requires Apple Silicon, macOS 14+, and ONNX Runtime 1.31 or later.

    ```sh
    pip install "onnx-asr[cpu,hub]" onnxruntime-ep-mlx
    ```

    Register the MLX plugin before loading the model:

    ```python
    import onnx_asr
    import onnxruntime_ep_mlx

    onnxruntime_ep_mlx.register_execution_provider_library()

    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", providers=["MLXExecutionProvider", "CPUExecutionProvider"])
    ```

=== "Windows ML"

    [![onnxruntime-windowsml version](https://img.shields.io/pypi/v/onnxruntime-windowsml?label=onnxruntime-windowsml)](https://pypi.org/project/onnxruntime-windowsml/)

    !!! warning
        DirectML may fail to load some recent model exports. Until [ONNX Runtime #34107](https://github.com/microsoft/onnxruntime/issues/34107) is fixed, use an older export tagged `onnx-asr-v0.13` on Hugging Face if available.

    Use [Windows ML](https://onnxruntime.ai/docs/get-started/with-windows.html) for DirectML on Windows:

    ```sh
    pip install "onnx-asr[hub]" onnxruntime-windowsml
    ```

    Select DirectML to run the model on the GPU, with CPU as a fallback:

    ```python
    import onnx_asr

    model = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        revision="onnx-asr-v0.13",
        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    ```

=== "OpenVINO"

    [![onnxruntime version](https://img.shields.io/pypi/v/onnxruntime?label=onnxruntime)](https://pypi.org/project/onnxruntime/)
    [![onnxruntime-ep-openvino version](https://img.shields.io/pypi/v/onnxruntime-ep-openvino?label=onnxruntime-ep-openvino)](https://pypi.org/project/onnxruntime-ep-openvino/)

    Use the [OpenVINO plugin](https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html) to run models on Intel CPUs, GPUs, or NPUs on x86-64 systems running Windows or Linux.

    ```sh
    pip install "onnx-asr[cpu,hub]" onnxruntime-ep-openvino
    ```

    Register the plugin, then use OpenVINO AUTO for automatic device selection with CPU as a fallback. To target a specific Intel GPU or NPU, see the [OpenVINO device selection example](https://github.com/onnxruntime/onnxruntime-ep-openvino/blob/main/docs/UserGuide.md#python-api).

    ```python
    import onnx_asr
    import onnxruntime as ort
    import onnxruntime_ep_openvino as ep

    ort.register_execution_provider_library(ep.get_ep_name(), ep.get_library_path())

    model = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        providers=["OpenVINOExecutionProvider.AUTO", "CPUExecutionProvider"],
    )
    ```

=== "QNN"

    [![onnxruntime version](https://img.shields.io/pypi/v/onnxruntime?label=onnxruntime)](https://pypi.org/project/onnxruntime/)
    [![onnxruntime-qnn version](https://img.shields.io/pypi/v/onnxruntime-qnn?label=onnxruntime-qnn)](https://pypi.org/project/onnxruntime-qnn/)

    Install the [QNN plugin](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md) alongside ONNX Runtime.

    ```sh
    pip install "onnx-asr[cpu,hub]" onnxruntime-qnn
    ```

    Register the plugin, then select QNN with CPU as a fallback.

    ```python
    import onnx_asr
    import onnxruntime as ort
    import onnxruntime_qnn as ep

    ort.register_execution_provider_library(ep.get_ep_name(), ep.get_library_path())

    model = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        providers=["QNNExecutionProvider", "CPUExecutionProvider"],
    )
    ```

=== "Other"

    Choose a package for your hardware and follow the linked setup instructions. Install it alongside `onnx-asr[hub]` for automatic model downloads.

    | Package | Provider | Hardware | Status | PyPI |
    |---|---|---|---|---|
    | [`onnxruntime-migraphx`](https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html) | `MIGraphXExecutionProvider` | AMD GPUs | Current | [![onnxruntime-migraphx version](https://img.shields.io/pypi/v/onnxruntime-migraphx?label=onnxruntime-migraphx)](https://pypi.org/project/onnxruntime-migraphx/) |
    | [`onnxruntime-cann`](https://onnxruntime.ai/docs/execution-providers/community-maintained/CANN-ExecutionProvider.html) | `CANNExecutionProvider` | Huawei Ascend NPUs | Current | [![onnxruntime-cann version](https://img.shields.io/pypi/v/onnxruntime-cann?label=onnxruntime-cann)](https://pypi.org/project/onnxruntime-cann/) |
    | [`onnxruntime-rocm`](https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html) | `ROCMExecutionProvider` | AMD GPUs | Legacy; use [`onnxruntime-migraphx`](https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html) | [![onnxruntime-rocm version](https://img.shields.io/pypi/v/onnxruntime-rocm?label=onnxruntime-rocm)](https://pypi.org/project/onnxruntime-rocm/) |
    | [`onnxruntime-directml`](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) | `DmlExecutionProvider` | Windows GPUs | Maintenance mode; prefer [`onnxruntime-windowsml`](https://onnxruntime.ai/docs/get-started/with-windows.html) for new installations | [![onnxruntime-directml version](https://img.shields.io/pypi/v/onnxruntime-directml?label=onnxruntime-directml)](https://pypi.org/project/onnxruntime-directml/) |

## Requirements

### Supported Platforms

The supported platforms are primarily determined by available ONNX Runtime wheels.

| OS / CPU | Python 3.11 | Python 3.12 | Python 3.13 | Python 3.14 | Python 3.13t | Python 3.14t |
|----------|-------------|-------------|-------------|-------------|--------------|--------------|
| Linux x86_64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Linux Arm64 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Windows x86_64 | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| Windows Arm64 | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| macOS Arm64 (Apple Silicon) | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| macOS x86_64 | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ |

### Minimum Dependency Versions

| Package | Minimum Version |
|---------|-----------------|
| numpy | 1.23.5 |
| onnxruntime | 1.18.1 |
| huggingface-hub | 0.25.0 (optional, for model downloads and reading model card metadata) |

> [!NOTE]
> CI tests these minimum versions. Some models may require a newer ONNX Runtime.
