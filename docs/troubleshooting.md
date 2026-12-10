# Troubleshooting / FAQ

## Common Issues

- **Model download fails**: Ensure Hugging Face is accessible. To improve download speed set the `HF_TOKEN` environment variable.
- **Model loading fails**: Ensure you have the latest `onnxruntime` version compatible with your setup. For GPU, verify CUDA / TensorRT installation. Try a different provider (not all models compatible with all providers).
- **Audio loading issues**: Check the [WAV formats supported by your Python version](usage.md#supported-wav-formats). For other formats, [read the audio with `soundfile`](usage.md#using-soundfile).
- **Audio recognition fails**: Most models can handle 30-second audio segments (`alphacep/vosk-model-small-ru`: 20 seconds). These are practical guidelines rather than strict limits: longer segments may also work, depending on the model and available memory. For long recordings, use [VAD](usage.md#vad-voice-activity-detection) to split the audio into manageable segments.
- **Slow performance**: Try quantized models (e.g., `quantization="int8"`) on CPU or TensorRT for GPU acceleration.
- **Incorrect segmentation with VAD**: Adjust VAD parameters like `threshold` or `min_speech_duration_ms` for your audio.

## External weights in the Hugging Face cache

If ONNX Runtime reports `External data path validation failed` and says the path escapes the model directory, it may be rejecting cache symlinks to the model's external weights. [Hugging Face Hub 1.32.0](https://github.com/huggingface/huggingface_hub/releases/tag/v1.32.0) introduced a shared blob store that can put the ONNX file and its external weights in different directories.

For the shared cache, use ONNX Runtime **1.32.0 or later**, or **older than 1.24** if your model and platform support it. For example, Parakeet TDT v3 was tested with both 1.23.2 and 1.32.0.

If you need to keep your current ONNX Runtime version:

- **Download directly to a model directory.** Pass a path that does not exist yet. The Hub downloads the model files into that directory, without the shared cache symlinks. On later calls, use the same path to load the files locally. If the directory already exists on the first call, `load_model()` treats it as local and does not download missing files.

    ```python
    import onnx_asr

    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", path="models/parakeet-v3")
    ```

    From the CLI, use `onnx-asr nemo-parakeet-tdt-0.6b-v3 input.wav -p models/parakeet-v3`.

- **Keep using the Hub cache without shared blobs.** On ONNX Runtime 1.24.2 through 1.31.x, set [`HF_HUB_DISABLE_SHARED_BLOBS=1`](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hf_hub_disable_shared_blobs) and point `HF_HUB_CACHE` at a fresh cache directory before starting Python. This does not rewrite existing cache links. ONNX Runtime **1.24.1** also rejects the repository-local cache symlinks, so use the direct model directory or switch ONNX Runtime versions instead.

## Quantized graph optimization

Quantized Whisper models from `onnx-community` can fail to load on ONNX Runtime 1.25.x and 1.26.0 with `TransposeDQWeightsForMatMulNBits: Missing required scale`.

Use ONNX Runtime **1.27.0 or later**, or a compatible older release outside the affected range. If you must keep the affected version, set `SessionOptions.graph_optimization_level` to `GraphOptimizationLevel.ORT_DISABLE_ALL` and pass the options to `load_model()` via `sess_options`.

## Getting Help

For more help, check the [GitHub Issues](https://github.com/istupakov/onnx-asr/issues) or open a new one.
