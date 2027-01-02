# Usage Examples

## Load ONNX model from Hugging Face

Use [`load_model()`][onnx_asr.load_model] to load an ONNX model from Hugging Face,
then call [`recognize()`][onnx_asr.adapters.AsrAdapter.recognize] on a WAV file:

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
print(model.recognize("test.wav"))
```

Hugging Face supplies the model files; onnx-asr runs transcription on your device.
For setup without an internet connection, see [Privacy and Offline Use](privacy.md).

WAV files are read using Python's standard `wave` module:
{: #supported-wav-formats }

- **Python 3.11+:** integer PCM (`PCM_U8`, `PCM_16`, `PCM_24`, `PCM_32`).
- **Python 3.12+:** those PCM formats also work with `WAVE_FORMAT_EXTENSIBLE` headers.
- **Python 3.15+:** standard IEEE float WAV (`FLOAT` and `DOUBLE`), not extensible float WAV.

For other audio formats, convert the file first or [read it into a NumPy array](#using-soundfile).

See [supported model names](supported-models.md#supported-model-names) for more models.
{: #supported-model-names }

## Audio input

### Using soundfile

Use `soundfile` to read formats such as MP3, FLAC, Ogg Vorbis, Ogg Opus,
AIFF, and WAV into a NumPy array, then pass the samples to
[`recognize()`][onnx_asr.adapters.AsrAdapter.recognize].
The available formats depend on your [libsndfile build](https://libsndfile.github.io/libsndfile/formats.html).

For a mono file:

```py
import onnx_asr
import soundfile as sf

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")

waveform, sample_rate = sf.read("test.mp3", dtype="float32")
print(model.recognize(waveform, sample_rate=sample_rate))
```

For NumPy input, pass the recording's actual
[`sample_rate`][onnx_asr.adapters.AsrAdapter.recognize(sample_rate)] in Hz (default: 16,000).
See [supported sample rates][onnx_asr.utils.SampleRates]. WAV paths use the rate
from the file header.

### Channel selection

By default, `recognize()` expects mono audio. For a multichannel WAV file or
a NumPy array shaped `(samples, channels)`, set
[`channel`][onnx_asr.adapters.AsrAdapter.recognize(channel)]:

- `channel=0` selects the first channel, `channel=1` the second, and so on.
- `channel="mean"` averages all channels into one mono signal.

For example, to average the channels of a stereo MP3:

```py
import onnx_asr
import soundfile as sf

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")

waveform, sample_rate = sf.read("stereo.mp3", dtype="float32")
print(model.recognize(waveform, sample_rate=sample_rate, channel="mean"))
```

The same selection applies to every recording in a batch. For WAV files and
arrays shaped `(samples, channels)`, the selected channel index must exist
in every recording. Otherwise, recognition raises `IndexError`.

## Recognition options

### Batch processing

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
print(model.recognize(["test1.wav", "test2.wav", "test3.wav", "test4.wav"]))
```

Pass a positive [`batch_size`][onnx_asr.adapters.AsrAdapter.recognize(batch_size)]
to get an iterator instead of a list. As you consume it, audio is
loaded, resampled, and recognized in batches of at most `batch_size` recordings. Results follow
the input order. A batch also ends when the input sample rate changes, even when `batch_size` is omitted.

```py
for text in model.recognize(["test1.wav", "test2.wav", "test3.wav", "test4.wav"], batch_size=2):
    print(text)
```

### Supported languages

[`model.supported_languages`][onnx_asr.adapters.AsrAdapter.supported_languages]
returns a sorted tuple of input language codes or `None` if unknown.

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
print(model.supported_languages)
```

Reading language codes from model card metadata requires the [`hub` extra](installation.md#quick-install).
Accessing the property never triggers a download.

### Language selection

Pass a language code such as `"ru"` or `"en"` as
[`language`][onnx_asr.adapters.AsrAdapter.recognize(language)] to `recognize()`.
The same setting applies to every recording in a batch. Supported codes and defaults
depend on the model. Models without language selection ignore `language`.
For models with language selection, an unrecognized code raises
[`LanguageNotSupportedError`][onnx_asr.utils.LanguageNotSupportedError].

Use `model.with_timestamps().recognize(...)` to get a result whose `language`
property reports the detected or configured speech language when available.

=== "Canary"

    Canary defaults to English. Set `language` to select another source language.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("nemo-canary-1b-v2").with_timestamps()
    result = model.recognize("english.wav")
    print(result.text, result.language)
    print(model.recognize("french.wav", language="fr").text)
    ```

    `result.language` gives the source language. To translate, set
    [`target_language`][onnx_asr.adapters.AsrAdapter.recognize(target_language)].
    An unsupported target language raises `LanguageNotSupportedError`.

    ```py
    result = model.recognize("french.wav", language="fr", target_language="en")
    print(result.text, result.metadata["target_language"])
    ```

=== "Cohere Transcribe 2"

    Cohere detects the language by default. Set `language` to select one explicitly.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("istupakov/cohere-transcribe-2.0-nano-onnx").with_timestamps()
    result = model.recognize("test.wav")
    print(result.text, result.language)
    print(model.recognize("english.wav", language="en").text)
    ```

    `result.language` gives the selected code or `None` with automatic detection.

=== "GigaAM Multilingual v2"

    GigaAM detects the language by default (`language="auto"`). Both raw and E2E
    models accept a single code or a hyphen-separated combination.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("gigaam-multilingual-v2-e2e-rnnt").with_timestamps()
    result = model.recognize("test.wav")
    print(result.text, result.language)
    print(model.recognize("russian.wav", language="ru").text)
    print(model.recognize("bilingual.wav", language="ru-en").text)
    ```

    `result.language` gives the selected code or `None` for `"auto"` and combinations
    such as `"ru-en"`.

=== "Qwen3-ASR"

    Qwen3-ASR detects the language by default. Set `language` to select one explicitly.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("istupakov/qwen3-asr-0.6b-onnx").with_timestamps()
    result = model.recognize("test.wav")
    print(result.text, result.language)
    print(model.recognize("english.wav", language="en").text)
    ```

=== "SenseVoice"

    SenseVoice detects the language by default (`language="auto"`). Set `language`
    to `"zh"`, `"en"`, `"yue"`, `"ja"` or `"ko"` to select one explicitly.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("istupakov/sensevoice-small-onnx").with_timestamps()
    result = model.recognize("test.wav")
    print(result.text, result.language)
    print(model.recognize("english.wav", language="en").text)
    ```

    `result.language` gives the model's prediction or `None` for `nospeech`.

=== "TinyASR"

    Set `language` to one of the [codes supported by the selected subfolder](supported-models.md#telegram-tinyasr).
    You can omit it if the subfolder has only one code, as in `ko` for Korean.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("istupakov/tinyasr-onnx", subfolder="en-ru-uk").with_timestamps()
    result = model.recognize("english.wav", language="en")
    print(result.text, result.language)
    ```

=== "Whisper"

    Whisper detects the language by default. Set `language` to select one explicitly.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("whisper-base").with_timestamps()
    result = model.recognize("test.wav")
    print(result.text, result.language)
    print(model.recognize("english.wav", language="en").text)
    ```

    `result.language` gives the detected or explicitly selected language.

### Text formatting

The available options depend on the model.

- [`pnc`][onnx_asr.adapters.AsrAdapter.recognize(pnc)] controls punctuation and capitalization.
- [`itn`][onnx_asr.adapters.AsrAdapter.recognize(itn)] controls inverse text normalization,
  which can turn spoken numbers such as "fifty" into "50".
- [`verbatim`][onnx_asr.adapters.AsrAdapter.recognize(verbatim)] controls whether to
  preserve disfluencies such as hesitations and repetitions.

=== "Canary"

    Canary defaults to `pnc=True` and `itn=False`. Use `pnc=False` to request
    lowercase text without punctuation and `itn=True` to request digits.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("nemo-canary-1b-v2")
    print(model.recognize("test.wav", pnc=False, itn=True))
    ```

    Canary 1B v2 may still include punctuation and capitals.
    On Canary 180M Flash, `itn=True` can cause repeated characters or truncated output.

=== "Cohere Transcribe 2"

    Cohere defaults to `verbatim=True`. Use `verbatim=False` to request a
    cleaned transcript (`clean` mode).

    ```py
    import onnx_asr

    model = onnx_asr.load_model("istupakov/cohere-transcribe-2.0-nano-onnx")
    print(model.recognize("test.wav", verbatim=False))
    ```

=== "CrisperWhisper 2.0"

    CrisperWhisper 2.0 defaults to `verbatim=True`. Use `verbatim=False` to
    request a cleaned transcript (`intended` mode).

    ```py
    import onnx_asr

    model = onnx_asr.load_model("onnx-community/CrisperWhisper2.0_turbo-ONNX")
    print(model.recognize("test.wav", verbatim=False))
    ```

=== "SenseVoice"

    SenseVoice defaults to `itn=True`. Use `itn=False` to keep numbers as words.
    SenseVoice ignores `pnc`.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("istupakov/sensevoice-small-onnx")
    print(model.recognize("test.wav", itn=False))
    ```

### Timestamps and log probabilities

Use [`with_timestamps()`][onnx_asr.adapters.TextResultsAsrAdapter.with_timestamps]
to get a [`TimestampedResult`][onnx_asr.asr.TimestampedResult].
The lists `tokens`, `timestamps`, `end_timestamps` and `logprobs` use the same
token indices. Times are in seconds. Unavailable fields are `None`.

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3").with_timestamps()
result = model.recognize("test.wav")
print(result.tokens, result.timestamps, result.end_timestamps, result.logprobs)
```

=== "Canary"

    For Canary v2 token timestamps, use `nemo-canary-1b-v2-timestamps` to load
    the alignment model alongside the ASR model.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("nemo-canary-1b-v2-timestamps")
    result = model.with_timestamps().recognize("test.wav")
    print(result.tokens, result.timestamps, result.end_timestamps)
    ```

    Canary Flash returns word intervals. Tokens in the same word share the
    same start and end times. Translations have no timestamps.

=== "Cohere Transcribe 2"

    Cohere returns word intervals. Tokens in the same word share the same
    start and end times. Chinese and Japanese use token intervals instead.
    If alignment fails, both `timestamps` and `end_timestamps` are `None`.

=== "Qwen3-ASR"

    Use `qwen3-asr-timestamps` to load Qwen3-ForcedAligner for word timestamps.
    Tokens in the same word share its start and end times.

    ```py
    import onnx_asr

    model = onnx_asr.load_model("qwen3-asr-timestamps", repo_id="istupakov/qwen3-asr-0.6b-onnx")
    result = model.with_timestamps().recognize("test.wav")
    print(result.tokens, result.timestamps, result.end_timestamps)
    ```

=== "Whisper"

    Whisper returns token start times when the export includes cross-attention
    outputs and `alignment_heads` in `generation_config.json`. One example is
    `onnx-community/whisper-base_timestamped`. The `end_timestamps` field is
    always `None`.

For Cohere, Qwen3-ASR and Whisper, a token can be an empty string when a UTF-8 character
spans multiple tokens.

### Minimum audio duration

Each recording or ASR segment must be at least 100 ms long after resampling.
If any item in a batch is shorter, recognition raises
[`AudioTooShortError`][onnx_asr.utils.AudioTooShortError] for that batch.

### Maximum audio duration

[`model.max_audio_duration_s`][onnx_asr.adapters.AsrAdapter.max_audio_duration_s]
returns the maximum duration of a single ASR segment in seconds or `None` if unknown.
With [VAD](#vad-voice-activity-detection), this limit applies to each segment.
Exceeding a known limit raises [`AudioTooLongError`][onnx_asr.utils.AudioTooLongError].

Some models may produce incomplete transcripts on long recordings even when
recognition succeeds. Check the model card for recommended segment durations.
Use [VAD](#vad-voice-activity-detection) to split longer recordings.

## Long recordings and speech intervals { #vad-voice-activity-detection }

> [!WARNING]
> **Breaking changes in v0.13**
>
> - To load Silero, call [`load_vad("silero-vad")`][onnx_asr.load_vad] explicitly.
>   A call to `load_vad()` with no arguments now raises an error.
> - For a list of recordings, update loops that consumed a list of per-recording
>   iterators to consume a single iterator of `(index, segment)` pairs. The
>   zero-based index identifies the recording in the input list. Recordings
>   without detected speech yield no results. Move `batch_size` from
>   `with_vad()` to `recognize()`.
>   For a single recording, `recognize()` still yields segments directly.

Use [`load_vad("silero-vad")`][onnx_asr.load_vad] to load Silero and
attach it with [`with_vad()`][onnx_asr.adapters.TextResultsAsrAdapter.with_vad].
Then [`recognize()`][onnx_asr.adapters.SegmentResultsAsrAdapter.recognize] yields
[`SegmentResult`][onnx_asr.adapters.SegmentResult] objects:

```py
import onnx_asr

vad = onnx_asr.load_vad("silero-vad")
asr = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
model = asr.with_vad(vad)
for segment in model.recognize("test.wav"):
    print(segment)
```

> [!TIP]
> Tune the [VAD segmentation parameters][onnx_asr.vad.SegmentationOptions] for your audio.
> Set defaults when calling `with_vad()`, or override them for one recording or batch:
>
> ```py
> tuned_model = asr.with_vad(vad, threshold=0.6)
> for segment in tuned_model.recognize("test.wav", threshold=0.7):
>     print(segment)
> ```
>
> Later calls without an override retain the defaults set by `with_vad()`.

To get token-level details for each detected segment, call
[`with_timestamps()`][onnx_asr.adapters.SegmentResultsAsrAdapter.with_timestamps]
on the VAD-assisted adapter:

```py
for segment in asr.with_vad(vad).with_timestamps().recognize("test.wav"):
    print(segment.start, segment.text, segment.timestamps)
```

Segment boundaries are relative to the recording. Token timestamps, when
available, are relative to the start of the segment.

### Recognize a batch with VAD

```py
import onnx_asr

vad = onnx_asr.load_vad("silero-vad")
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3").with_vad(vad)
recordings = ["test1.wav", "test2.wav", "test3.wav"]

for index, segment in model.recognize(recordings):
    print(recordings[index], segment.start, segment.end, segment.text)
```

[`vad_batch_size`][onnx_asr.adapters.SegmentResultsAsrAdapter.recognize(vad_batch_size)]
limits recordings per VAD batch (default: one; `None` removes the limit).
With the default, results follow the input recording order. Results can
interleave when a VAD batch contains multiple recordings.
[`batch_size`][onnx_asr.adapters.SegmentResultsAsrAdapter.recognize(batch_size)]
limits segments per ASR call (default: four), even across VAD batches.

```py
for index, segment in model.recognize(recordings, batch_size=8, vad_batch_size=2):
    print(recordings[index], segment.start, segment.end, segment.text)
```

See [supported VAD names](supported-models.md#supported-vad-names) for other detectors.
{: #supported-vad-names }

### Run VAD separately

Use [`segment()`][onnx_asr.adapters.VadAdapter.segment] to iterate over
`(start, end)` pairs in seconds without loading an ASR model.
Pass a WAV path or a NumPy waveform (with its input `sample_rate`). A batch yields
`(index, (start, end))` pairs, where `index` is the zero-based position of the recording in the input list.
A recording without speech yields no intervals.
By default, VAD processes one recording per batch. Use
[`batch_size`][onnx_asr.adapters.VadAdapter.segment(batch_size)] to change this
limit, or set it to `None` for no limit.

```py
import onnx_asr

vad = onnx_asr.load_vad("silero-vad")
for start, end in vad.segment("test.wav"):
    print(start, end)
```

To reuse the detected intervals, save them and pass them to
[`recognize_segments()`][onnx_asr.adapters.AsrAdapter.recognize_segments]:

```py
spans = list(vad.segment("test.wav"))
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
for result in model.recognize_segments("test.wav", spans):
    print(result.text)
```

For FireRed and MarbleNet, set `window_duration_ms` in the model's `config.json`
to change the nominal inference window (default: `10000`). This does not limit
recording length. Use multiples of 10 ms for FireRed or 20 ms for MarbleNet;
the current MarbleNet export supports at most `19980` ms.

### Reuse VAD probabilities

> [!NOTE]
> [`VadAdapter.process()`][onnx_asr.adapters.VadAdapter.process] and
> [`VadResult`][onnx_asr.adapters.VadResult] are experimental. Their API
> may change in a future release.

Run VAD once to get frame-level speech probabilities and apply different
segmentation options to the same result.

```py
import onnx_asr

vad = onnx_asr.load_vad("silero-vad")
result = vad.process("test.wav")
probabilities = result.probabilities
segments = list(result.segment(threshold=0.5))
segments_high_threshold = list(result.segment(threshold=0.7))
```

Frame times start at `result.first_frame_time` and advance by `result.frame_step`
seconds. For a list of recordings, `process()` yields `(index, result)` pairs
as recordings finish.

### Recognize supplied intervals without VAD

If you already have intervals from diarization or another VAD, pass them directly to
[`recognize_segments()`][onnx_asr.adapters.AsrAdapter.recognize_segments].
Use `(start, end)` pairs in seconds within the original recording. Intervals are not merged or reordered.

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
for result in model.recognize_segments("test.wav", [(0.5, 1.8), (1.6, 2.4)]):
    print(result.start, result.end, result.text)
```

For a batch, supply one iterable of intervals per recording. In both this mode and VAD-assisted recognition,
each ASR call can include up to `batch_size` segments from different recordings (default: four). Both yield
`(index, result)` pairs for batch input; recordings with no segments yield no results.
When supplying intervals, use [`read_batch_size`][onnx_asr.adapters.AsrAdapter.recognize_segments(read_batch_size)]
to control how many recordings are loaded and
resampled per batch (default: one, `None` for no limit). This does not limit how many segments ASR
processes together.
Use `model.with_timestamps().recognize_segments(...)` to get
[`TimestampedSegmentResult`][onnx_asr.adapters.TimestampedSegmentResult] objects
with token timestamps relative to each segment.

## Model loading

### Load an ONNX model from a local directory

If the directory's `config.json` specifies a supported `model_type`, pass the
directory path starting with `./`:

```py
import onnx_asr

model = onnx_asr.load_model("./models/parakeet-v3")
print(model.recognize("test.wav"))
```

Both [`load_model()`][onnx_asr.load_model] and [`load_vad()`][onnx_asr.load_vad]
read the model type from `config.json` when you pass only
[`path`][onnx_asr.load_model(path)].

```py
model = onnx_asr.load_model(path="models/parakeet-v3")
vad = onnx_asr.load_vad(path="models/firered-vad")
```

To select the model name or type explicitly, pass it together with
[`path`][onnx_asr.load_model(path)]:

```py
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", path="models/parakeet-v3")
```

### Download an ONNX model to a specific directory

To download a model from Hugging Face into a directory of your choice, pass a destination that doesn't exist yet.
[`load_model()`][onnx_asr.load_model] creates the directory, downloads the
model files into it, and returns the loaded model:

```py
import onnx_asr

model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", path="downloads/parakeet-v3")
```

If the directory already exists, `load_model` reads from it without downloading.

### Load a custom ONNX model from Hugging Face

Pass the [Canary 180M Flash repository ID](https://huggingface.co/istupakov/canary-180m-flash-onnx)
to [`load_model()`][onnx_asr.load_model] and recognize a WAV file:

```py
import onnx_asr

model = onnx_asr.load_model("istupakov/canary-180m-flash-onnx")
print(model.recognize("test.wav"))
```

#### Override the model repository with `repo_id`

Use [`repo_id`][onnx_asr.load_model(repo_id)] to load a supported model from a
different Hugging Face repository. The repository must contain the files expected
by that model.

For example, load GigaAM v4 E2E RNN-T from [Sh1man/gigaam-v4-onnx](https://huggingface.co/Sh1man/gigaam-v4-onnx):

```py
import onnx_asr

model = onnx_asr.load_model("gigaam-v4-e2e-rnnt", repo_id="Sh1man/gigaam-v4-onnx")
print(model.recognize("test.wav"))
```

#### Model subfolders

Set [`subfolder`][onnx_asr.load_model(subfolder)] to a directory relative to the
repository root or local `path`. Omit it to use the model's default subfolder,
or pass `""` to select the root.

For example, select the French and German [TinyASR model](supported-models.md#telegram-tinyasr).

```py
import onnx_asr

model = onnx_asr.load_model("istupakov/tinyasr-onnx", subfolder="fr-de")
print(model.recognize("german.wav", language="de"))
```

See [supported model types](supported-models.md#supported-model-types) for custom exports.
{: #supported-model-types }

### Model revisions

Use [`revision`][onnx_asr.load_model(revision)] to select a Hugging Face branch,
tag, or full commit hash. For example, to pin the Parakeet export:

```py
import onnx_asr

model = onnx_asr.load_model(
    "nemo-parakeet-tdt-0.6b-v3",
    revision="8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce",
)
```

This works with supported model names and custom repository IDs.
[`load_vad()`][onnx_asr.load_vad] also accepts `revision`.
The argument is ignored when loading existing local files.

## Inference settings

### Quantized models

For available export variants and quantization settings, see [Quantized models](inference-configuration.md#quantized-models).

### TensorRT

See [TensorRT and TensorRT RTX](inference-configuration.md#tensorrt) for configuration examples.

## CLI and Gradio

### CLI

```sh
onnx-asr nemo-parakeet-tdt-0.6b-v3 test.wav
```

The CLI expects mono [WAV files](#supported-wav-formats) by default. For
multichannel audio, use `--channel 0` to select the first channel or
`--channel mean` to average all channels.

Use `--lang LANG` to set the [input speech language](#language-selection)
for models that support language selection.

To split multiple recordings into speech segments with VAD:

```sh
onnx-asr nemo-parakeet-tdt-0.6b-v3 test1.wav test2.wav --vad silero-vad
```

Use `--provider NAME` to select an ONNX Runtime execution provider for ASR
and, when enabled, VAD. Repeat the flag in priority order. Without it, the CLI
uses the [default provider settings](inference-configuration.md#execution-providers-and-session-options).

```sh
onnx-asr nemo-parakeet-tdt-0.6b-v3 test.wav --provider CUDAExecutionProvider --provider CPUExecutionProvider
```

Run `onnx-asr --help` for all options.

### Gradio

Create a simple Gradio interface for mono audio:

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
    return model.recognize(waveform, sample_rate=sample_rate)


demo = gr.Interface(fn=recognize, inputs="audio", outputs="text")
demo.launch()
```

To also accept stereo audio, pass `channel="mean"` to
[`recognize()`][onnx_asr.adapters.AsrAdapter.recognize]
or [select a specific channel](#channel-selection).
