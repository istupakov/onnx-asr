# Usage Examples

## Load ONNX model from Hugging Face

Load ONNX model from Hugging Face and recognize WAV file:

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
print(model.recognize("test.wav"))
```

API reference: [onnx_asr.load_model][], [recognize][onnx_asr.adapters.AsrAdapter.recognize]

> [!WARNING]
> Supported WAV file formats: PCM_U8, PCM_16, PCM_24, and PCM_32 formats. For other formats, you either need to convert them first, or use a library that can read them into a NumPy array.

### Supported model names

* `gigaam-v2-ctc` for GigaChat GigaAM v2 CTC ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-v2-onnx))
* `gigaam-v2-rnnt` for GigaChat GigaAM v2 RNN-T ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-v2-onnx))
* `gigaam-v3-ctc` for GigaChat GigaAM v3 CTC ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-v3-onnx))
* `gigaam-v3-rnnt` for GigaChat GigaAM v3 RNN-T ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-v3-onnx))
* `gigaam-v3-e2e-ctc` for GigaChat GigaAM v3 E2E CTC ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-v3-onnx))
* `gigaam-v3-e2e-rnnt` for GigaChat GigaAM v3 E2E RNN-T ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-v3-onnx))
* `gigaam-v4-ctc` for GigaChat GigaAM v4 CTC ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-v4-onnx))
* `gigaam-v4-rnnt` for GigaChat GigaAM v4 RNN-T ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-v4-onnx))
* `gigaam-v4-e2e-ctc` for GigaChat GigaAM v4 E2E CTC ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-v4-onnx))
* `gigaam-v4-e2e-rnnt` for GigaChat GigaAM v4 E2E RNN-T ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-v4-onnx))
* `gigaam-multilingual-ctc` for GigaChat GigaAM Multilingual CTC ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-multilingual-ctc-onnx))
* `gigaam-multilingual-large-ctc` for GigaChat GigaAM Multilingual Large CTC ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-multilingual-large-ctc-onnx))
* `gigaam-multilingual-v2-rnnt` for GigaChat GigaAM Multilingual v2 RNN-T ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-multilingual-v2-onnx))
* `gigaam-multilingual-v2-e2e-rnnt` for GigaChat GigaAM Multilingual v2 E2E RNN-T ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-multilingual-v2-onnx))
* `nemo-fastconformer-ru-ctc` for Nvidia FastConformer-Hybrid Large (ru) with CTC decoder ([origin](https://huggingface.co/nvidia/stt_ru_fastconformer_hybrid_large_pc), [onnx](https://huggingface.co/istupakov/stt_ru_fastconformer_hybrid_large_pc_onnx))
* `nemo-fastconformer-ru-rnnt` for Nvidia FastConformer-Hybrid Large (ru) with RNN-T decoder ([origin](https://huggingface.co/nvidia/stt_ru_fastconformer_hybrid_large_pc), [onnx](https://huggingface.co/istupakov/stt_ru_fastconformer_hybrid_large_pc_onnx))
* `nemo-parakeet-ctc-0.6b` for Nvidia Parakeet CTC 0.6B (en) ([origin](https://huggingface.co/nvidia/parakeet-ctc-0.6b), [onnx](https://huggingface.co/istupakov/parakeet-ctc-0.6b-onnx))
* `nemo-parakeet-rnnt-0.6b` for Nvidia Parakeet RNNT 0.6B (en) ([origin](https://huggingface.co/nvidia/parakeet-rnnt-0.6b), [onnx](https://huggingface.co/istupakov/parakeet-rnnt-0.6b-onnx))
* `nemo-parakeet-tdt-0.6b-v2` for Nvidia Parakeet TDT 0.6B V2 (en) ([origin](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), [onnx](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx))
* `nemo-parakeet-tdt-0.6b-v3` for Nvidia Parakeet TDT 0.6B V3 (multilingual) ([origin](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), [onnx](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx))
* `nemo-canary-1b-v2` for Nvidia Canary 1B V2 (multilingual) ([origin](https://huggingface.co/nvidia/canary-1b-v2), [onnx](https://huggingface.co/istupakov/canary-1b-v2-onnx))
* `istupakov/canary-180m-flash-onnx` for Nvidia Canary 180M Flash (multilingual) ([origin](https://huggingface.co/nvidia/canary-180m-flash), [onnx](https://huggingface.co/istupakov/canary-180m-flash-onnx))
* `istupakov/canary-1b-flash-onnx` for Nvidia Canary 1B Flash (multilingual) ([origin](https://huggingface.co/nvidia/canary-1b-flash), [onnx](https://huggingface.co/istupakov/canary-1b-flash-onnx))
* `whisper-base` for OpenAI Whisper Base exported with onnxruntime ([origin](https://huggingface.co/openai/whisper-base), [onnx](https://huggingface.co/istupakov/whisper-base-onnx))
* `alphacep/vosk-model-ru` for Alpha Cephei Vosk 0.54-ru ([origin](https://huggingface.co/alphacep/vosk-model-ru))
* `alphacep/vosk-model-small-ru` for Alpha Cephei Vosk 0.52-small-ru ([origin](https://huggingface.co/alphacep/vosk-model-small-ru))
* `t-tech/t-one` for T-Tech T-one ([origin](https://huggingface.co/t-tech/T-one))
* `onnx-community/whisper-tiny`, `onnx-community/whisper-base`, `onnx-community/whisper-small`, `onnx-community/whisper-large-v3-turbo`, etc. for OpenAI Whisper exported with Hugging Face optimum ([onnx-community](https://huggingface.co/onnx-community?search_models=whisper))

> [!WARNING]
> Some long-ago converted `onnx-community` models have a broken `fp16` precision version.

## Using soundfile

```py
import onnx_asr
import soundfile as sf

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")

waveform, sample_rate = sf.read("test.wav", dtype="float32")
model.recognize(waveform, sample_rate=sample_rate)
```

API reference: [onnx_asr.load_model][], [recognize][onnx_asr.adapters.AsrAdapter.recognize]

## Batch processing

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
print(model.recognize(["test1.wav", "test2.wav", "test3.wav", "test4.wav"]))
```

Pass a positive `batch_size` to get an iterator instead of a list. As you consume it, audio is
loaded, resampled, and recognized in batches of at most `batch_size` recordings. Results follow
the input order. A batch also ends when the input sample rate changes, even when `batch_size` is omitted.

```py
for text in model.recognize(["test1.wav", "test2.wav", "test3.wav", "test4.wav"], batch_size=2):
    print(text)
```

API reference: [onnx_asr.load_model][], [recognize][onnx_asr.adapters.AsrAdapter.recognize]

## Language selection

Pass a language code such as `"ru"` or `"en"` to `recognize(..., language=...)`. The same setting applies to every recording in a batch. Supported codes and defaults depend on the model. An unsupported code raises [LanguageNotSupportedError][onnx_asr.utils.LanguageNotSupportedError].

=== "Whisper"

    Whisper detects the language when `language` is omitted. To specify it explicitly:

    ```py
    import onnx_asr

    model = onnx_asr.load_model("whisper-base")
    print(model.recognize("test.wav", language="en"))
    ```

=== "Canary"

    Canary defaults to English as the source language. Set `language` to specify the source language and add `target_language` to translate. An unsupported target language also raises `LanguageNotSupportedError`.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("nemo-canary-1b-v2")
    # Transcribe French speech.
    print(model.recognize("test.wav", language="fr"))
    # Translate French speech into English.
    print(model.recognize("test.wav", language="fr", target_language="en"))
    ```

=== "GigaAM Multilingual v2"

    GigaAM Multilingual v2 uses `"auto"` by default. Both raw and E2E models accept individual languages or combinations separated by a hyphen:

    ```py
    import onnx_asr

    model = onnx_asr.load_model("gigaam-multilingual-v2-e2e-rnnt")
    print(model.recognize("test.wav", language="ru"))
    print(model.recognize("test.wav", language="ru-en"))
    ```

API reference: [recognize][onnx_asr.adapters.AsrAdapter.recognize], [RecognizeOptions][onnx_asr.adapters.RecognizeOptions]

## Quantized models

Most models have quantized versions:

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")
print(model.recognize("test.wav"))
```

API reference: [onnx_asr.load_model][], [recognize][onnx_asr.adapters.AsrAdapter.recognize]

## Timestamps and log probabilities

Return tokens, timestamps and log probabilities:

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3").with_timestamps()
print(model.recognize("test1.wav"))
```

API reference: [onnx_asr.load_model][], [with_timestamps][onnx_asr.adapters.TextResultsAsrAdapter.with_timestamps],
[recognize][onnx_asr.adapters.TimestampedResultsAsrAdapter.recognize], [TimestampedResult][onnx_asr.asr.TimestampedResult]

## TensorRT

For installation instructions, see [Hardware Acceleration](installation.md#hardware-acceleration). The examples below show how to transcribe a WAV file with either TensorRT provider.

The generated profiles for TensorRT and TensorRT RTX default to a maximum batch size of 4 and a maximum audio length of 30 seconds per item. To change either limit for new sessions in the current process, set it before calling `load_model()`:

```py
from onnx_asr.onnx import TensorRtOptions

TensorRtOptions.profile_max_shapes["batch"] = 8
TensorRtOptions.profile_max_shapes["waveform_len_ms"] = 25_000  # 25 seconds
```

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

    Enable FP16 on GPUs that support it:

    ```py
    import onnx_asr
    # import tensorrt_libs  # Uncomment if you installed the TensorRT libraries with pip.

    model = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        providers=[("TensorrtExecutionProvider", {"trt_fp16_enable": True})],
    )
    print(model.recognize("test.wav"))
    ```

    See the [TensorRT provider options](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html#configurations).

API reference: [onnx_asr.load_model][], [recognize][onnx_asr.adapters.AsrAdapter.recognize], [TensorRtOptions][onnx_asr.onnx.TensorRtOptions]

## VAD (Voice Activity Detection)

Load a VAD ONNX model from Hugging Face and recognize a WAV file:

```py
import onnx_asr

vad = onnx_asr.load_vad("silero-vad")
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3").with_vad(vad)
for res in model.recognize("test.wav"):
    print(res)
```

API reference: [onnx_asr.load_vad][], [onnx_asr.load_model][], [with_vad][onnx_asr.adapters.TextResultsAsrAdapter.with_vad],
[recognize][onnx_asr.adapters.SegmentResultsAsrAdapter.recognize], [SegmentResult][onnx_asr.adapters.SegmentResult],
[SegmentationOptions][onnx_asr.vad.SegmentationOptions], [VadRecognizeOptions][onnx_asr.adapters.VadRecognizeOptions]

> [!TIP]
> You will most likely need to adjust VAD parameters to get the correct results.
> Set defaults when calling `with_vad(vad, threshold=0.5)` above. Override them for one recording or batch
> with `model.recognize("test.wav", threshold=0.7)`; later calls retain the defaults.

### Recognize a batch with VAD

> [!WARNING]
> **Breaking change in v0.13:** For a list of recordings, VAD-assisted recognition now returns
> a single iterator of `(index, segment)` pairs instead of a list of per-recording iterators.
> The index is the recording's zero-based position in the input list. Results from different
> recordings can interleave, and recordings without detected speech yield no results.
> Move `batch_size` from `with_vad()` to `recognize()`. The result for a single recording
> is still an iterator of segments, without indices.

Using the VAD-assisted model from above:

```py
recordings = ["test1.wav", "test2.wav", "test3.wav"]

for index, segment in model.recognize(recordings, batch_size=4, vad_batch_size=2):
    print(recordings[index], segment.start, segment.end, segment.text)
```

`vad_batch_size` limits recordings per VAD batch (default: one; `None` removes the limit).
`batch_size` limits segments per ASR call (default: four), even across VAD batches.

### Supported VAD names

* `silero-vad` (or `silero`) for Silero VAD ([origin](https://github.com/snakers4/silero-vad), [onnx](https://huggingface.co/istupakov/silero-vad-onnx))
* `gigaam-vad` for GigaAM VAD ([origin](https://github.com/salute-developers/GigaAM), [onnx](https://huggingface.co/istupakov/gigaam-vad-onnx))
* `nemo-marblenet-vad` for Frame-VAD Multilingual MarbleNet v2.0 ([origin](https://huggingface.co/nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0), [onnx](https://huggingface.co/istupakov/marblenet-vad-onnx))
* `firered-vad` for offline FireRed VAD ([origin](https://github.com/FireRedTeam/FireRedVAD), [onnx](https://huggingface.co/istupakov/firered-vad-onnx))
* `ten-vad` for TEN VAD without pitch estimation ([origin](https://github.com/TEN-framework/ten-vad), [onnx](https://huggingface.co/istupakov/ten-vad-onnx))
* `onnx-community/pyannote-segmentation-3.0` for PyAnnote VAD ([origin](https://github.com/pyannote/pyannote-audio), [onnx](https://huggingface.co/onnx-community/pyannote-segmentation-3.0))

### Run VAD separately

Use `segment` to iterate over `(start, end)` pairs in seconds without loading an ASR model.
Pass a WAV path or a NumPy waveform (with its input `sample_rate`). A batch yields
`(index, (start, end))` pairs, where `index` is the zero-based position of the recording in the input list.
A recording without speech yields no intervals.
By default, VAD processes one recording per batch. Use `batch_size` to change this limit,
or set it to `None` for no limit.

```py
vad = onnx_asr.load_vad("silero-vad")
spans = list(vad.segment("test.wav"))  # Save intervals for reuse; otherwise iterate directly.

# Optionally recognize the same intervals without running VAD again.
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
for result in model.recognize_segments("test.wav", spans):
    print(result.text)
```

API reference: [onnx_asr.load_vad][], [segment][onnx_asr.adapters.VadAdapter.segment],
[SegmentationOptions][onnx_asr.vad.SegmentationOptions], [onnx_asr.load_model][],
[recognize_segments][onnx_asr.adapters.AsrAdapter.recognize_segments]

### Recognize supplied intervals without VAD

If you already have intervals from diarization or another VAD, pass them directly to ASR.
Use `(start, end)` pairs in seconds within the original recording. Intervals are not merged or reordered.

```py
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
for result in model.recognize_segments("test.wav", [(0.5, 1.8), (1.6, 2.4)]):
    print(result.start, result.end, result.text)
```

For a batch, supply one iterable of intervals per recording. In both this mode and VAD-assisted recognition,
each ASR call can include up to `batch_size` segments from different recordings (default: four). Both yield
`(index, result)` pairs for batch input; recordings with no segments yield no results.
When supplying intervals, use `read_batch_size` to control how many recordings are loaded and
resampled per batch (default: one, `None` for no limit). This does not limit how many segments ASR
processes together.
Use `model.with_timestamps().recognize_segments(...)` for token timestamps relative to each segment.

API reference: [onnx_asr.load_model][], [recognize_segments][onnx_asr.adapters.AsrAdapter.recognize_segments],
[with_timestamps][onnx_asr.adapters.TextResultsAsrAdapter.with_timestamps],
[SegmentResult][onnx_asr.adapters.SegmentResult], [TimestampedSegmentResult][onnx_asr.adapters.TimestampedSegmentResult]

## CLI

The package has a simple CLI interface:

```sh
onnx-asr nemo-parakeet-tdt-0.6b-v3 test.wav
```

For full usage parameters, see help:

```sh
onnx-asr -h
```

## Gradio

Create simple web interface with Gradio:

```py
import onnx_asr
import gradio as gr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")


def recognize(audio):
    if not audio:
        return None

    sample_rate, waveform = audio
    waveform = waveform.astype("float32")
    waveform /= 2**15
    return model.recognize(waveform, sample_rate=sample_rate, channel="mean")


demo = gr.Interface(fn=recognize, inputs="audio", outputs="text")
demo.launch()
```

API reference: [onnx_asr.load_model][], [recognize][onnx_asr.adapters.AsrAdapter.recognize]

## Load an ONNX model from a local directory

Pass the model name or type followed by the directory containing the model files:

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", "models/parakeet-v3")
print(model.recognize("test.wav"))
```

If the directory's `config.json` specifies a supported `model_type`, you can shorten the call by passing just
the directory path, starting with `./`:

```py
model = onnx_asr.load_model("./models/parakeet-v3")
```

API reference: [onnx_asr.load_model][], [recognize][onnx_asr.adapters.AsrAdapter.recognize]

## Download an ONNX model to a specific directory

To download a model from Hugging Face into a directory of your choice, pass a destination that doesn't exist yet.
`load_model` creates the directory, downloads the model files into it, and returns the loaded model:

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", "downloads/parakeet-v3")
```

If the directory already exists, `load_model` uses it as a local model directory instead.

API reference: [onnx_asr.load_model][]

## Model revisions

Use `revision` to select a Hugging Face branch, tag, or full commit hash.
This works with both supported model names and custom repository IDs:

```py
model = onnx_asr.load_model(
    "nemo-parakeet-tdt-0.6b-v3",
    revision="main",
)
```

Use a full commit hash to pin a specific version of the model files.
`revision` also works with `load_vad`.
It is ignored when loading existing local files.

API reference: [onnx_asr.load_model][], [onnx_asr.load_vad][]

## Load a custom ONNX model from Hugging Face

Load the Canary 180M Flash model from Hugging Face [repo](https://huggingface.co/istupakov/canary-180m-flash-onnx) and recognize the WAV file:

```py
import onnx_asr

model = onnx_asr.load_model("istupakov/canary-180m-flash-onnx")
print(model.recognize("test.wav"))
```

API reference: [onnx_asr.load_model][], [recognize][onnx_asr.adapters.AsrAdapter.recognize]


### Override the model repository with `repo_id`

Use `repo_id` to load a supported model from a different Hugging Face repository. The repository must
contain the files expected by that model.

For example, load GigaAM v4 E2E RNN-T from [Sh1man/gigaam-v4-onnx](https://huggingface.co/Sh1man/gigaam-v4-onnx):

```py
import onnx_asr

model = onnx_asr.load_model("gigaam-v4-e2e-rnnt", repo_id="Sh1man/gigaam-v4-onnx")
print(model.recognize("test.wav"))
```

API reference: [onnx_asr.load_model][], [recognize][onnx_asr.adapters.AsrAdapter.recognize]


### Model subfolders

Use `subfolder` to load a model from a directory within a repository:

```py
import onnx_asr

model = onnx_asr.load_model(
    "oruk/orukeet",
    subfolder="onnx/combined-v0.1.0-int8",
    quantization="int8",
)
print(model.recognize("test.wav"))
```

API reference: [onnx_asr.load_model][], [recognize][onnx_asr.adapters.AsrAdapter.recognize]

`subfolder` also supports glob patterns such as `"*"` and `"**"`, which must
match exactly one `config.json`. For local models, the path is relative to
the model directory.

### Supported model types

* All models from [supported model names](#supported-model-names)
* `kaldi-rnnt` or `vosk` for Kaldi Icefall Zipformer with stateless RNN-T decoder
* `nemo-conformer-ctc` for NeMo QuartzNet/Jasper/Conformer/FastConformer/Parakeet with CTC decoder
* `nemo-conformer-rnnt` for NeMo Conformer/FastConformer/Parakeet with RNN-T decoder
* `nemo-conformer-tdt` for NeMo Conformer/FastConformer/Parakeet with TDT decoder
* `nemo-conformer-aed` for NeMo Canary with Transformer decoder
* `t-one-ctc` for T-Tech T-one with CTC decoder
* `wav2vec2-ctc` for HuggingFace Wav2Vec2 with CTC decoder (see [conversion](conversion.md#huggingface-wav2vec2-ctc))
* `whisper-ort` for Whisper (exported with [onnxruntime](conversion.md#openai-whisper-with-onnxruntime-export))
* `whisper` for Whisper (exported with [optimum](conversion.md#openai-whisper-with-optimum-export))
