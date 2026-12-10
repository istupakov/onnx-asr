# Privacy and Offline Use

## Local inference

onnx-asr runs speech recognition on your device. It does not upload audio or
transcripts and does not collect its own telemetry. Hugging Face is used to
download model files, not to process audio.

## Dependency telemetry

To disable telemetry in the dependencies, set these environment variables
before starting Python or the CLI:

| Environment variable | Effect |
| --- | --- |
| [`HF_HUB_DISABLE_TELEMETRY=1`](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hf_hub_disable_telemetry) | Disables Hugging Face Hub telemetry. Model downloads still work. |
| [`ORT_DISABLE_TELEMETRY=1`](https://github.com/microsoft/onnxruntime/blob/v1.32.0/docs/Privacy.md#disabling-telemetry) | Disables telemetry in ONNX Runtime builds that use the 1DS backend. The legacy Windows TraceLogging backend does not read this variable. |

You can also call [`onnxruntime.disable_telemetry_events()`][onnxruntime.disable_telemetry_events]
before loading a model to suppress ONNX Runtime telemetry events. An
initialization event may already have been emitted by then, so use the
environment variable when your build supports it.

## Offline use

### Load from a local directory

Pass an existing model directory as `path` to
[`load_model()`][onnx_asr.load_model] or [`load_vad()`][onnx_asr.load_vad].
onnx-asr reads the model files directly from disk, whether or not the `hub`
extra is installed.

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", path="models/parakeet-v3")
print(model.recognize("test.wav"))
```

### Load from the Hugging Face cache

When loading by model name or repository ID, onnx-asr checks the Hugging Face
cache first. If all required files are cached, onnx-asr loads them without
contacting the Hub, but still requires the `hub` extra.

If any required files are missing, onnx-asr tries to download them. Set
[`HF_HUB_OFFLINE=1`](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hf_hub_offline)
before starting Python or the CLI to make loading fail instead of contacting
the Hub.
