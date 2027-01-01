# Inference Configuration

Use keyword arguments to configure [`load_model()`][onnx_asr.load_model] and
[`load_vad()`][onnx_asr.load_vad]. For per-call options, see
[`batch_size`](usage.md#batch-processing) and [`language`](usage.md#language-selection).

## Default settings

Load a model without optional arguments to use the default export and runtime settings:

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
```

Load from a [local directory](usage.md#load-an-onnx-model-from-a-local-directory)
or pass a [Hugging Face repository ID](usage.md#load-a-custom-onnx-model-from-hugging-face)
directly to `load_model()`. Use [`repo_id`](usage.md#override-the-model-repository-with-repo_id)
to override the repository for a known model name. Optionally select a
[`revision`](usage.md#model-revisions) or a [`subfolder`](usage.md#model-subfolders).

## Quantized models

[`quantization`][onnx_asr.load_model(quantization)] selects an existing export variant; it does not convert the
model at load time. Omit it (or pass `None`) to load the default files. Values
such as `"int8"`, `"int4"` and `"fp16"` work only if the selected export supplies the
corresponding files.

```py
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")
```

`quantization` selects the model files, not the execution provider. Not every
execution provider supports every quantized export. If you load a TensorRT
EPContext export, explicitly select the provider that compiled it.

## Execution providers and session options

> [!WARNING]
> **Breaking change in v0.13:** onnx-asr no longer tries to use all available
> execution providers when `providers` is omitted. To use hardware acceleration,
> select your providers explicitly.

If you omit [`providers`][onnx_asr.load_model(providers)] or pass an empty list,
ONNX Runtime uses the providers selected in `sess_options`, if any, and otherwise
defaults to CPU. Pass `providers` to set the priority explicitly; for example,
CUDA first and CPU for operations not assigned to CUDA. See
[Hardware Acceleration](installation.md#hardware-acceleration) for installation.

```py
model = onnx_asr.load_model(
    "nemo-parakeet-tdt-0.6b-v3",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
```

For provider-specific settings, use `(name, options)` pairs:

```py
model = onnx_asr.load_model(
    "nemo-parakeet-tdt-0.6b-v3",
    providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
)
```

Alternatively, pass a list of names and a separate
[`provider_options`][onnx_asr.load_model(provider_options)] list with one dictionary
per provider in the same order. Use only names in `providers` with this form.
`provider_options` is ignored without an explicit provider list.

Pass an [`onnxruntime.SessionOptions`][onnxruntime.SessionOptions] object as
[`sess_options`][onnx_asr.load_model(sess_options)] for settings such as CPU thread
counts and graph optimization:

```py
import onnxruntime as ort

options = ort.SessionOptions()
options.intra_op_num_threads = 2
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", sess_options=options)
```

Prefer `providers` to setting providers on the top-level `sess_options`:
automatic provider filtering and TensorRT shape profiles do not apply to
providers selected on that object.

## Settings per component

Top-level session settings are defaults. Use
[`OnnxSessionOptions`][onnx_asr.onnx.OnnxSessionOptions] to set options for a
specific component. Feature extraction also accepts the additional settings in
[`PreprocessorRuntimeConfig`][onnx_asr.manager.PreprocessorRuntimeConfig].

| Argument | Scope | Default behavior |
| --- | --- | --- |
| [`asr_config`][onnx_asr.load_model(asr_config)] / [`vad_config`][onnx_asr.load_vad(vad_config)] | ASR or VAD model sessions, respectively | Uses the top-level settings with unsupported providers filtered out. A supplied dictionary replaces those settings rather than merging with them. |
| [`decoder_config`][onnx_asr.load_model(decoder_config)] | Decoding graphs separate from the encoder | Inherits the ASR model settings unless explicitly overridden. |
| [`preprocessor_config`][onnx_asr.load_model(preprocessor_config)] | Feature extraction backend, ASR padding, worker count, and ONNX session | Inherits session settings when omitted, empty, or containing only preprocessing options. Any session option replaces the inherited session settings. |
| [`resampler_config`][onnx_asr.load_model(resampler_config)] | Audio resampling | Uses the top-level settings with unsupported providers filtered out. A supplied dictionary replaces those settings. |

TensorRT profiles are inherited separately. If a component omits
[`tensorrt_profile`][onnx_asr.onnx.OnnxSessionOptions(tensorrt_profile)] or sets it to
`None`, it inherits the profile passed to the loader, even if it supplies its
own session settings. A component profile replaces the loader's profile
entirely: missing fields use the global defaults, and `{}` uses only those
defaults.

In `preprocessor_config`, `tensorrt_profile` counts as a session option. If
you supply only that key, the preprocessor has no explicit providers and uses
NumPy by default. To set a separate profile for an ONNX preprocessor running
on TensorRT, specify its providers together with the profile:

```py
preprocessor_config = {
    "providers": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    "tensorrt_profile": {"max": {"batch": 8}},
}
```

For example, run the encoder on CUDA and the other components on CPU:

```py
import onnx_asr

model = onnx_asr.load_model(
    "nemo-parakeet-tdt-0.6b-v3",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    decoder_config={"providers": ["CPUExecutionProvider"]},
    preprocessor_config={"providers": ["CPUExecutionProvider"]},
    resampler_config={"providers": ["CPUExecutionProvider"]},
)
```

By default, feature extraction uses NumPy when its first provider is CPU or
when it has no selected providers. Set
[`use_numpy_preprocessors=False`][onnx_asr.manager.PreprocessorRuntimeConfig.use_numpy_preprocessors]
in `preprocessor_config` to use ONNX instead. When using ONNX, the convolution-based
preprocessor is selected by default; set
[`use_conv_preprocessors=False`][onnx_asr.manager.PreprocessorRuntimeConfig.use_conv_preprocessors]
to use the standard ONNX graph.
[`max_concurrent_workers`][onnx_asr.manager.PreprocessorRuntimeConfig.max_concurrent_workers]
defaults to `1` (no parallel preprocessing); use a larger count or `None` for automatic selection.

By default, feature extraction prefers CUDA over TensorRT and TensorRT RTX.
FireRed uses STFT when preprocessing runs on TensorRT.

The old `cpu_preprocessing` argument is deprecated and ignored. Use
`preprocessor_config` and `resampler_config` instead.

### ASR padding

[`pad_to_multiple_of_ms`][onnx_asr.manager.PreprocessorRuntimeConfig.pad_to_multiple_of_ms]
pads each batch with silence before feature extraction, preserving each recording's
original length. This reduces the number of input shapes but can affect recognition.

- `None` (default) rounds up to a multiple of 15 seconds if the ASR provider list
  includes TensorRT RTX or MLX, even with CPU or CUDA preprocessing. Otherwise, padding is off.
- `0` disables extra padding.
- A positive integer sets the step in milliseconds on any provider. For example,
  `preprocessor_config={"pad_to_multiple_of_ms": 5000}` pads an 8-second recording to 10 seconds.

The ASR model and its generated TensorRT profile limit the padded duration.
If you specify a separate preprocessor profile, choose a step that fits both profiles.
T-one ignores this setting because it already processes fixed 300 ms chunks.

## TensorRT

For installation and plugin setup, see [Hardware Acceleration](installation.md#hardware-acceleration).
To run with the default TensorRT settings, select the provider without any provider options:

=== "TensorRT RTX"

    Register the TensorRT RTX plugin, then select its execution provider with CPU as a fallback:

    ```py
    import onnx_asr
    import onnxruntime as ort
    import onnxruntime_ep_nv_tensorrt_rtx as ep

    ort.register_execution_provider_library("nv_tensorrt_rtx_ep_registration", ep.get_library_path())

    model = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        providers=["NvTensorRTRTXExecutionProvider", "CPUExecutionProvider"],
    )
    print(model.recognize("test.wav"))
    ```

    See the [TensorRT RTX provider options](https://nvidia.github.io/TensorRT-RTX-EP-ABI/_generated/provider-options.html).

=== "TensorRT"

    ```py
    import onnx_asr
    # import tensorrt_libs  # Uncomment if you installed the TensorRT libraries with pip.

    model = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    print(model.recognize("test.wav"))
    ```

    See the [TensorRT provider options](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html#configurations).

### Shape profiles

> [!WARNING]
> **Breaking change in v0.13:** The default TensorRT profile reduces the maximum
> batch size from 16 to 4. If you send larger batches, reduce the batch
> size or set a higher limit with `tensorrt_profile`, for example
> `tensorrt_profile={"max": {"batch": 16}}`.

Pass `tensorrt_profile` to [`load_model()`][onnx_asr.load_model(tensorrt_profile)]
or [`load_vad()`][onnx_asr.load_vad(tensorrt_profile)] to set a profile for that load
without changing other models' settings. A [profile][onnx_asr.onnx.TensorRtProfile]
has three points: `min` and `max` bound the input shapes, and `opt` is the shape
TensorRT optimizes for. At each point, `batch` is the number of recordings or
segments processed together, and `waveform_len_ms` is the audio duration per item
in milliseconds. Specify only the values you want to override.

```py
import onnx_asr

providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
asr = onnx_asr.load_model(
    "nemo-parakeet-tdt-0.6b-v3",
    providers=providers,
    tensorrt_profile={"max": {"batch": 8, "waveform_len_ms": 25_000}},
)
vad = onnx_asr.load_vad(
    "firered-vad",
    providers=providers,
    tensorrt_profile={"max": {"batch": 1}},
)
```

The profile does not select an execution provider. It applies only to sessions
where TensorRT or TensorRT RTX is explicitly selected in `providers` and
onnx-asr generates shape options for the graph. Explicit provider shape options
take precedence over generated ones.

Missing values come from the mutable, process-wide
[`TensorRtOptions`][onnx_asr.onnx.TensorRtOptions] defaults. The default maximum
audio duration is 30 seconds per item unless the session has its own input limits.
For both dimensions, `min` and `max` must be positive and `min` must not exceed `max`.
If you omit `opt`, onnx-asr clamps its default to that range. For example, setting
only `max.waveform_len_ms` to 5000 also lowers the default `opt` to 5000 ms.
An explicit `opt` outside the range raises `ValueError` for standard ASR profiles.
Choose the actual batch size in the recognition or segmentation call.

Generated RNN-T and TDT decoder profiles use a minimum batch size of one
because recordings finish at different times. They ignore `waveform_len_ms`.

FireRed and MarbleNet derive their TensorRT input limits from the
[VAD window](usage.md#run-vad-separately). Changing the window does not require
a profile override, and batch limits can still be set separately. If you set
`max.waveform_len_ms` manually, it must cover the full input, including the
extra 15 ms needed by FireRed's preprocessor.

### Execution precision

For TensorRT (not TensorRT RTX), set `trt_fp16_enable=True` to enable FP16 execution.
For BF16, use [`trt_bf16_enable=True`](https://github.com/microsoft/onnxruntime/blob/main/include/onnxruntime/core/providers/tensorrt/tensorrt_provider_options.h)
in place of `trt_fp16_enable` in the example below. BF16 requires support from
your GPU and ONNX Runtime/TensorRT build. Neither option selects a different export:

```py
model = onnx_asr.load_model(
    "nemo-parakeet-tdt-0.6b-v3",
    providers=[
        ("TensorrtExecutionProvider", {"trt_fp16_enable": True}),
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ],
)
```
