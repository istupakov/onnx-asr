# Supported Models

## Supported model names

Pass a name below to [load_model][onnx_asr.load_model] to download an ONNX export.
For examples, see [ASR usage](usage.md#load-onnx-model-from-hugging-face).
Entries containing `/` are full Hugging Face repository IDs. For more compatible
exports, see [Community Models](community-models.md).

Model IDs link to the ONNX repositories. Omit
[`quantization`](inference-configuration.md#quantized-models) to use the default
export, or pass one of the values listed for that model.

### GigaChat GigaAM

See the [GigaAM repository](https://github.com/salute-developers/GigaAM) for the original models.
The models and ONNX exports listed below are licensed under the [MIT License](https://github.com/salute-developers/GigaAM/blob/42436bfb68ae62061bd19cdefe7e062329ca3b84/LICENSE).

| Model ID | Original model | Languages | ONNX exports |
|---|---|---|---|
| [`gigaam-v2-ctc`](https://huggingface.co/istupakov/gigaam-v2-onnx) | [v2 CTC](https://github.com/salute-developers/GigaAM#gigaam-overview) | Russian | **FP32** (default), `int8` |
| [`gigaam-v2-rnnt`](https://huggingface.co/istupakov/gigaam-v2-onnx) | [v2 RNN-T](https://github.com/salute-developers/GigaAM#gigaam-overview) | Russian | **FP32** (default), `int8` |
| [`gigaam-v3-ctc`](https://huggingface.co/istupakov/gigaam-v3-onnx) | [v3 CTC](https://huggingface.co/ai-sage/GigaAM-v3) | Russian | **FP32** (default), `int8` |
| [`gigaam-v3-rnnt`](https://huggingface.co/istupakov/gigaam-v3-onnx) | [v3 RNN-T](https://huggingface.co/ai-sage/GigaAM-v3) | Russian | **FP32** (default), `int8` |
| [`gigaam-v3-e2e-ctc`](https://huggingface.co/istupakov/gigaam-v3-onnx) | [v3 E2E CTC](https://huggingface.co/ai-sage/GigaAM-v3) | Russian | **FP32** (default), `int8` |
| [`gigaam-v3-e2e-rnnt`](https://huggingface.co/istupakov/gigaam-v3-onnx) | [v3 E2E RNN-T](https://huggingface.co/ai-sage/GigaAM-v3) | Russian | **FP32** (default), `int8` |
| [`gigaam-v4-ctc`](https://huggingface.co/istupakov/gigaam-v4-onnx) | [v4 CTC](https://huggingface.co/ai-sage/GigaAM-v4) | Russian, English | **FP32** (default), `int8`, `fp16` |
| [`gigaam-v4-rnnt`](https://huggingface.co/istupakov/gigaam-v4-onnx) | [v4 RNN-T](https://huggingface.co/ai-sage/GigaAM-v4) | Russian, English | **FP32** (default), `int8`, `fp16` |
| [`gigaam-v4-e2e-ctc`](https://huggingface.co/istupakov/gigaam-v4-onnx) | [v4 E2E CTC](https://huggingface.co/ai-sage/GigaAM-v4) | Russian, English | **FP32** (default), `int8`, `fp16` |
| [`gigaam-v4-e2e-rnnt`](https://huggingface.co/istupakov/gigaam-v4-onnx) | [v4 E2E RNN-T](https://huggingface.co/ai-sage/GigaAM-v4) | Russian, English | **FP32** (default), `int8`, `fp16` |
| [`gigaam-multilingual-ctc`](https://huggingface.co/istupakov/gigaam-multilingual-ctc-onnx) | [Multilingual CTC](https://huggingface.co/ai-sage/GigaAM-Multilingual) | [5 languages](https://huggingface.co/ai-sage/GigaAM-Multilingual#model-performance) | **FP32** (default), `int8` |
| [`gigaam-multilingual-large-ctc`](https://huggingface.co/istupakov/gigaam-multilingual-large-ctc-onnx) | [Multilingual Large CTC](https://huggingface.co/ai-sage/GigaAM-Multilingual) | [5 languages](https://huggingface.co/ai-sage/GigaAM-Multilingual#model-performance) | **FP32** (default), `int8` |
| [`gigaam-multilingual-v2-rnnt`](https://huggingface.co/istupakov/gigaam-multilingual-v2-onnx) | [Multilingual v2 RNN-T](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) | [21 languages](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2#multilingual-wer-) | **FP32** (default), `int8`, `fp16` |
| [`gigaam-multilingual-v2-e2e-rnnt`](https://huggingface.co/istupakov/gigaam-multilingual-v2-onnx) | [Multilingual v2 E2E RNN-T](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) | [21 languages](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2#multilingual-wer-) | **FP32** (default), `int8`, `fp16` |

### NVIDIA NeMo

These models are based on [NVIDIA NeMo](https://github.com/NVIDIA-NeMo/Speech).
The models and ONNX exports listed below are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).

| Model ID | Original model | Languages | ONNX exports |
|---|---|---|---|
| [`nemo-fastconformer-ru-ctc`](https://huggingface.co/istupakov/stt_ru_fastconformer_hybrid_large_pc_onnx) | [FastConformer-Hybrid Large (CTC)](https://huggingface.co/nvidia/stt_ru_fastconformer_hybrid_large_pc) | Russian | **FP32** (default), `int8`, `fp16` |
| [`nemo-fastconformer-ru-rnnt`](https://huggingface.co/istupakov/stt_ru_fastconformer_hybrid_large_pc_onnx) | [FastConformer-Hybrid Large (RNN-T)](https://huggingface.co/nvidia/stt_ru_fastconformer_hybrid_large_pc) | Russian | **FP32** (default), `int8`, `fp16` |
| [`nemo-parakeet-ctc-0.6b`](https://huggingface.co/istupakov/parakeet-ctc-0.6b-onnx) | [Parakeet CTC 0.6B](https://huggingface.co/nvidia/parakeet-ctc-0.6b) | English | **FP32** (default), `int8`, `fp16` |
| [`nemo-parakeet-rnnt-0.6b`](https://huggingface.co/istupakov/parakeet-rnnt-0.6b-onnx) | [Parakeet RNNT 0.6B](https://huggingface.co/nvidia/parakeet-rnnt-0.6b) | English | **FP32** (default), `int8` |
| [`nemo-parakeet-tdt-0.6b-v2`](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx) | [Parakeet TDT 0.6B V2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | English | **FP32** (default), `int8`, `fp16` |
| [`nemo-parakeet-tdt-0.6b-v3`](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) | [Parakeet TDT 0.6B V3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | [25 European languages](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#description) | **FP32** (default), `int8`, `fp16` |
| [`nemo-canary-1b-v2`](https://huggingface.co/istupakov/canary-1b-v2-onnx) <br> [`nemo-canary-1b-v2-timestamps`](https://huggingface.co/istupakov/canary-1b-v2-onnx) | [Canary 1B V2](https://huggingface.co/nvidia/canary-1b-v2) | [25 European languages](https://huggingface.co/nvidia/canary-1b-v2) | **FP32** (default), `int8`, `fp16` |
| [`istupakov/canary-180m-flash-onnx`](https://huggingface.co/istupakov/canary-180m-flash-onnx) | [Canary 180M Flash](https://huggingface.co/nvidia/canary-180m-flash) | English, French, German, Spanish | **FP32** (default), `int8`, `fp16` |
| [`istupakov/canary-1b-flash-onnx`](https://huggingface.co/istupakov/canary-1b-flash-onnx) | [Canary 1B Flash](https://huggingface.co/nvidia/canary-1b-flash) | English, French, German, Spanish | **FP32** (default), `int8`, `fp16` |

### Parakeet-based models

Both models are based on Parakeet TDT v3.

| Model ID | Original model | Languages | ONNX exports | License |
|---|---|---|---|---|
| [`FluidVoice-Labs/fluid-speech-pro-onnx`](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx) | [Fluid Speech Pro](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro) | [25 European languages](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#description) | **FP32** (default), `int8` | [CC BY 4.0](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx/blob/main/LICENSE) |
| [`oruk/orukeet`](https://huggingface.co/oruk/orukeet) | Orukeet | [25 European languages](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#description) | **INT8** (default) | [CC BY-SA 4.0](https://huggingface.co/oruk/orukeet/blob/main/onnx/combined-v0.1.0-int8/LICENSE-WEIGHTS) |

For Fluid Speech Pro's optional clean mode (`clean` or `clean.int8`), follow the model card's
[local download instructions](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx#clean-mode).

### OpenAI Whisper

[Whisper](https://github.com/openai/whisper) is OpenAI's multilingual speech recognition model.
Licenses: [MIT](https://github.com/openai/whisper/blob/main/LICENSE) / [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).

| Model ID | Original model | Languages | ONNX exports |
|---|---|---|---|
| [`whisper-base`](https://huggingface.co/istupakov/whisper-base-onnx) | [Whisper Base](https://huggingface.co/openai/whisper-base) (ONNX Runtime export) | 99 languages | **FP32** (default), `int8`, `fp16` |
| [`onnx-community/whisper-tiny`](https://huggingface.co/onnx-community/whisper-tiny) | [Whisper Tiny](https://huggingface.co/openai/whisper-tiny) | 99 languages | **FP32** (default), `int8`, `fp16`, `bnb4`, `q4`, `quantized`, `uint8` |
| [`onnx-community/whisper-base`](https://huggingface.co/onnx-community/whisper-base) | [Whisper Base](https://huggingface.co/openai/whisper-base) | 99 languages | **FP32** (default), `int8`, `fp16`, `bnb4`, `q4`, `quantized`, `uint8` |
| [`onnx-community/whisper-small`](https://huggingface.co/onnx-community/whisper-small) | [Whisper Small](https://huggingface.co/openai/whisper-small) | 99 languages | **FP32** (default), `int8`, `fp16`, `bnb4`, `q4`, `quantized`, `uint8` |
| [`onnx-community/whisper-large-v3-turbo`](https://huggingface.co/onnx-community/whisper-large-v3-turbo) | [Whisper Large v3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | 100 languages | **FP32** (default), `int8`, `fp16`, `bnb4`, `q4`, `q4f16`, `quantized`, `uint8` |
| [`onnx-community/whisper-large-v3-turbo_timestamped`](https://huggingface.co/onnx-community/whisper-large-v3-turbo_timestamped) | [Whisper Large v3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | 100 languages | **FP32** (default), `int8`, `fp16`, `bnb4`, `q4`, `q4f16`, `quantized`, `uint8` |
| [`onnx-community/whisper-podlodka-turbo-ONNX`](https://huggingface.co/onnx-community/whisper-podlodka-turbo-ONNX) | [Whisper Podlodka Turbo](https://huggingface.co/bond005/whisper-podlodka-turbo) | Russian, English (fine-tuning focus) | **FP32** (default), `int8`, `fp16`, `bnb4`, `q4`, `q4f16`, `quantized`, `uint8` |
| [`onnx-community/lite-whisper-large-v3-turbo-ONNX`](https://huggingface.co/onnx-community/lite-whisper-large-v3-turbo-ONNX) | [Lite Whisper Turbo](https://huggingface.co/efficient-speech/lite-whisper-large-v3-turbo) | 100 languages | **FP32** (default), `int8`, `fp16`, `bnb4`, `q4`, `q4f16`, `quantized`, `uint8` |
| [`onnx-community/CrisperWhisper2.0_turbo-ONNX`](https://huggingface.co/onnx-community/CrisperWhisper2.0_turbo-ONNX) | [CrisperWhisper 2.0 Turbo](https://huggingface.co/nyralabs/CrisperWhisper2.0_turbo) | Multilingual | **FP32** (default), `int8`, `bnb4`, `q4`, `q4f16`, `quantized`, `uint8` |

For [token timestamps](usage.md#timestamps-and-log-probabilities), use a Whisper export with cross-attention outputs,
such as `onnx-community/whisper-large-v3-turbo_timestamped`.

CrisperWhisper ONNX exports use the `whisper` model type. CrisperWhisper 2.0 defaults to
[verbatim mode](usage.md#text-formatting).
Its weights use the [Nyra Health Non-Commercial Research License](https://huggingface.co/nyralabs/CrisperWhisper2.0_turbo/blob/main/LICENSE.md).

See the [Whisper language list](https://github.com/openai/whisper/blob/main/whisper/tokenizer.py#L10).
The Large v3 Turbo tokenizer includes Cantonese (`yue`).

Other [ONNX Community Whisper exports](https://huggingface.co/onnx-community/models?search=whisper)
may provide different variants. The `fp16` variant does not work in some older exports.

### Cohere Transcribe

Cohere Transcribe 2 supports [verbatim and cleaned transcripts](usage.md#text-formatting)
and [word-level timestamps](usage.md#timestamps-and-log-probabilities).

| Model ID | Original model | Languages | ONNX exports | License |
|---|---|---|---|---|
| [`istupakov/cohere-transcribe-2.0-onnx`](https://huggingface.co/istupakov/cohere-transcribe-2.0-onnx) | [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | [14 languages](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | **FP32** (default), `int8`, `fp16` | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [`istupakov/cohere-transcribe-2.0-nano-onnx`](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx) | [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | [14 languages](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | **FP32** (default), `int8`, `fp16` | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |

### Qwen3-ASR

Qwen3-ASR supports automatic language detection, [language selection](usage.md#language-selection)
and optional [word-level timestamps](usage.md#timestamps-and-log-probabilities).

| Model ID | Original model | Languages | ONNX exports | License |
|---|---|---|---|---|
| [`istupakov/qwen3-asr-0.6b-onnx`](https://huggingface.co/istupakov/qwen3-asr-0.6b-onnx) | [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) | 30 languages | **FP32** (default), `int8`, `fp16` | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |

### SenseVoice

SenseVoiceSmall combines multilingual speech recognition with language detection,
emotion recognition and audio event detection. Use [`with_timestamps()`](usage.md#timestamps-and-log-probabilities)
to access these predictions in `result.metadata`.

| Model ID | Original model | Languages | ONNX exports | License |
|---|---|---|---|---|
| [`istupakov/sensevoice-small-onnx`](https://huggingface.co/istupakov/sensevoice-small-onnx) | [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) | Mandarin, Cantonese, English, Japanese, Korean | **FP32** (default), `int8`, `fp16` | [FunASR Model License](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE) |

### Telegram TinyASR

ONNX-ASR supports all languages available in Telegram TinyASR.
Select a [model subfolder](usage.md#model-subfolders) when loading the model.
If the subfolder supports multiple language codes, [specify the language](usage.md#language-selection)
when transcribing audio.

| Model ID | Original model | Languages | ONNX exports | License |
|---|---|---|---|---|
| [`istupakov/tinyasr-onnx`](https://huggingface.co/istupakov/tinyasr-onnx) | [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) | Multilingual | **FP32** (default), `int4`, `int8`, `fp16` | [Apache-2.0](https://huggingface.co/TelegramMessenger/TinyASR#license) |

| Subfolder | Supported languages |
|---|---|
| `en-ru-uk` | English (`en`), Russian (`ru`), Ukrainian (`uk`) |
| `am` | Amharic (`am`) |
| `ar` | Arabic (`ar`, `ar-eg`, `ar-levantine`, `ar-gulf`, `ar-iq`, `ar-ma`, `ar-dz`, `ar-tn`, `ar-ly`, `ar-sd`, `ar-ye`, `ar-mr`) |
| `be` | Belarusian (`be`) |
| `bg-sr-hr-bs-sl-mk` | Bulgarian (`bg`), Serbian (`sr`, `sr_latn`), Croatian (`hr`), Bosnian (`bs`), Slovenian (`sl`), Macedonian (`mk`) |
| `bn` | Bengali (`bn`) |
| `el` | Greek (`el`) |
| `en-es-it-pt` | English (`en`), Spanish (`es`), Italian (`it`), Portuguese (`pt`) |
| `en-fa` | English (`en`), Persian (`fa`) |
| `en-km` | English (`en`), Khmer (`km`) |
| `fa` | Persian (`fa`) |
| `fr-de` | French (`fr`), German (`de`) |
| `gu-bn-pa-si-or-as` | Gujarati (`gu`), Bengali (`bn`), Punjabi (`pa`), Sinhala (`si`), Odia (`or`), Assamese (`as`) |
| `he` | Hebrew (`he`) |
| `hi-mr-ur` | Hindi (`hi`, `hi-deva`), Marathi (`mr`, `mr-deva`), Urdu (`ur`) |
| `hu-fi-et` | Hungarian (`hu`), Finnish (`fi`), Estonian (`et`) |
| `id-ms` | Indonesian (`id`), Malay (`ms`) |
| `ja` | Japanese (`ja`, `ja-hira`, `ja-kana`) |
| `ka-hy` | Georgian (`ka`), Armenian (`hy`) |
| `kk-ky` | Kazakh (`kk`), Kyrgyz (`ky`) |
| `ko` | Korean (`ko`) |
| `ku` | Kurdish (`ku-kurmanji`, `ku-sorani`) |
| `lt-lv` | Lithuanian (`lt`), Latvian (`lv`) |
| `mn` | Mongolian (`mn`) |
| `my` | Burmese (`my`) |
| `nl-sv-no-da-is-af` | Dutch (`nl`), Swedish (`sv`), Norwegian (`no-bokmål`, `no-nynorsk`), Danish (`da`), Icelandic (`is`), Afrikaans (`af`) |
| `pl-cs-sk` | Polish (`pl`), Czech (`cs`), Slovak (`sk`) |
| `ro-sq` | Romanian (`ro`), Albanian (`sq`) |
| `ta-te-kn-ml` | Tamil (`ta`), Telugu (`te`), Kannada (`kn`), Malayalam (`ml`) |
| `tg` | Tajik (`tg`) |
| `th-lo` | Thai (`th`), Lao (`lo`) |
| `tk` | Turkmen (`tk`) |
| `tr-az` | Turkish (`tr`), Azerbaijani (`az`) |
| `tt-ba` | Tatar (`tt`), Bashkir (`ba`) |
| `uz` | Uzbek (`uz-latn`, `uz-cyrl`, `uz-latin-russian`), English (`en`) |
| `vi` | Vietnamese (`vi`) |
| `yue` | Cantonese (`yue`) |
| `zh` | Simplified Chinese (`zh-hans`), Traditional Chinese (`zh-hant`) |

### Vosk and T-one

The Vosk models listed here and T-one are published under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).

| Model ID | Original model | Languages | ONNX exports |
|---|---|---|---|
| [`alphacep/vosk-model-ru`](https://huggingface.co/alphacep/vosk-model-ru) | Alpha Cephei Vosk 0.54-ru | Russian | **FP32** (default), `int8` |
| [`alphacep/vosk-model-small-ru`](https://huggingface.co/alphacep/vosk-model-small-ru) | Alpha Cephei Vosk 0.52-small-ru | Russian | **FP32** (default), `int8` |
| [`alphacep/vosk-model-tajik`](https://huggingface.co/alphacep/vosk-model-tajik) | Alpha Cephei Vosk 0.63 | Tajik | **FP32** (default) |
| [`t-tech/t-one`](https://huggingface.co/t-tech/T-one) | T-Tech T-one | Russian | **Mixed FP16/FP32** (default) |

## Supported model types

Use these architecture identifiers as `model_type` in the export's `config.json`,
or pass one explicitly to [load_model][onnx_asr.load_model] along with a local
directory or `repo_id`. The [model names above](#supported-model-names) without
a slash also work as `model_type`; full Hugging Face repository IDs do not.

* `nemo-conformer-ctc` for NeMo QuartzNet/Jasper/Conformer/FastConformer/Parakeet with CTC decoder
* `nemo-conformer-rnnt` for NeMo Conformer/FastConformer/Parakeet with RNN-T decoder
* `nemo-conformer-tdt` for NeMo Conformer/FastConformer/Parakeet with TDT decoder
* `nemo-conformer-aed` for NeMo Canary with Transformer decoder
* `whisper-ort` for Whisper (exported with [onnxruntime](conversion.md#openai-whisper-with-onnxruntime-export))
* `whisper` for Whisper (exported with [optimum](conversion.md#openai-whisper-with-optimum-export))
* `lite-whisper` for Lite Whisper (alias of `whisper`)
* `cohere-transcribe-2` for Cohere Transcribe 2 with Transformer decoder
* `qwen3-asr` for Qwen3-ASR with Transformer decoder
* `qwen3-asr-timestamps` for Qwen3-ASR with Qwen3-ForcedAligner
* `sensevoice` for SenseVoice with CTC decoder
* `tinyasr` for Telegram TinyASR Zipformer (RNN-T or TDT) and Zapformer (TDT)
* `kaldi-rnnt` or `vosk` for Kaldi Icefall Zipformer with stateless RNN-T decoder
* `t-one-ctc` for T-Tech T-one with CTC decoder
* `wav2vec2-ctc` for Hugging Face Wav2Vec2 with CTC decoder (see [conversion](conversion.md#hugging-face-wav2vec2-ctc))

## Supported VAD names

Pass one of these names to [load_vad][onnx_asr.load_vad].
For examples, see [VAD usage](usage.md#vad-voice-activity-detection).
For custom exports, use one of the names without a slash, or `pyannote`, as `model_type`.

| Model ID | Original model | License |
|---|---|---|
| [`silero-vad`](https://huggingface.co/istupakov/silero-vad-onnx) (or `silero`) | [Silero VAD](https://github.com/snakers4/silero-vad) | [MIT](https://huggingface.co/istupakov/silero-vad-onnx/blob/main/LICENSE.txt) |
| [`firered-vad`](https://huggingface.co/istupakov/firered-vad-onnx) | [FireRed VAD (offline)](https://github.com/FireRedTeam/FireRedVAD) | [Apache-2.0](https://huggingface.co/istupakov/firered-vad-onnx/blob/main/LICENSE) |
| [`gigaam-vad`](https://huggingface.co/istupakov/gigaam-vad-onnx) | [GigaAM VAD](https://github.com/salute-developers/GigaAM) | [MIT](https://huggingface.co/istupakov/gigaam-vad-onnx/blob/main/LICENSE) |
| [`nemo-marblenet-vad`](https://huggingface.co/istupakov/marblenet-vad-onnx) | [Frame-VAD Multilingual MarbleNet v2.0](https://huggingface.co/nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0) | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |
| [`onnx-community/pyannote-segmentation-3.0`](https://huggingface.co/onnx-community/pyannote-segmentation-3.0) | [PyAnnote Segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0) | [MIT](https://huggingface.co/pyannote/segmentation-3.0/blob/main/LICENSE) |
| [`ten-vad`](https://huggingface.co/istupakov/ten-vad-onnx) | [TEN VAD](https://github.com/TEN-framework/ten-vad) (without pitch estimation) | [TEN VAD License](https://huggingface.co/istupakov/ten-vad-onnx/blob/main/LICENSE) (Apache-2.0 with additional terms) |
