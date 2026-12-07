# Community Models

Beyond the [supported model names](usage.md#supported-model-names), the community
publishes language fine-tunes, additional model families, and optimized ONNX exports.

[Browse models tagged `onnx-asr`](https://huggingface.co/models?other=onnx-asr&sort=trending)

Use the full Hugging Face repository ID to load a compatible export.

> [!NOTE]
> Reviewed on **December 2, 2026** using current model cards, configs, and file
> listings for every linked model repository. This review checks metadata and file
> layouts, not model execution or recognition quality. Loading exceptions are noted
> below. Models are maintained by their publishers. Check each repository
> and upstream model for licenses, attribution, and usage requirements.

## Author-maintained integrations

These ONNX exports are published by the authors or teams behind the source models.

### Orukeet

[Orukeet](https://huggingface.co/oruk/orukeet) adapts Parakeet TDT v3 for 25 European
languages. The authors provide a combined INT8 ONNX export; select its directory
with [`subfolder`](usage.md#model-subfolders).

```py
import onnx_asr

model = onnx_asr.load_model(
    "oruk/orukeet",
    subfolder="onnx/combined-v0.1.0-int8",
    quantization="int8",
)
print(model.recognize("test.wav"))
```

License: CC BY-SA 4.0.

### Fluid Speech Pro

[Fluid Speech Pro](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx),
from FluidVoice Labs, is based on Parakeet TDT v3 and covers 25 European languages.
The repository provides FP32 and INT8 exports with direct onnx-asr loading, plus
an optional clean mode for removing fillers and repetitions. Its model card
includes loading instructions and the authors' comparisons with NeMo.

```py
import onnx_asr

model = onnx_asr.load_model("FluidVoice-Labs/fluid-speech-pro-onnx", quantization="int8")
print(model.recognize("test.wav"))
```

Omit `quantization="int8"` to load the FP32 export.

License: CC BY 4.0.

### Koyal

Adalat AI publishes ONNX exports of its 120M-parameter Koyal models for
[Hindi](https://huggingface.co/adalat-ai/koyal-hi-120m-1.0-onnx) and
[Malayalam](https://huggingface.co/adalat-ai/koyal-ml-120m-1.0-onnx).
Both use NeMo TDT and provide FP32, FP16, and INT8 variants, with punctuation and
written numerals. Their model cards include direct onnx-asr loading examples.
License: CC BY 4.0.

## Language models and fine-tunes

These exports make additional languages or adapted source models available to onnx-asr.

| Model | Languages | Architecture | Notes |
|---|---|---|---|
| [Basque Parakeet](https://huggingface.co/xezpeleta/parakeet-tdt-0.6b-v3-basque-onnx-asr) | Basque | NeMo TDT | Export of itzune's fine-tune; FP32 pair and an additional INT8 encoder. Use default precision for direct loading; INT8 requires local preparation with the FP32 decoder. |
| [TAGARELA](https://huggingface.co/alefiury/parakeet-tdt-0.6b-v3-ptBR-TAGARELA-onnx) / [v2](https://huggingface.co/alefiury/parakeet-tdt-tagarela-v2-onnx) | Brazilian Portuguese | NeMo TDT | Exports of alexandreacff's fine-tunes; v2 provides FP32 and INT8. |
| [Primeline Parakeet](https://huggingface.co/Buttermilk03/parakeet-primeline-onnx) | German | NeMo TDT | FP32 and INT8 export of primeline's model. |
| [SpeD ParakeetRo 110M](https://huggingface.co/AlinClaudiu/SpeD-ParakeetRo-110M-onnx) | Romanian | NeMo CTC | FP32 export of gabrielpirlo's hybrid TDT-CTC model, using its CTC branch. |
| [GigaAM Bashkir](https://huggingface.co/AigizK/GigaAM-Bashkir-CV25-ONNX) | Bashkir | GigaAM Multilingual CTC | Common Voice fine-tune; FP32 and INT8. |
| [Armenian FastConformer](https://huggingface.co/Vana-Labs/stt-fastconformer-armenian) | Armenian | NeMo RNN-T | Export of NVIDIA's Armenian model; FP32 and INT8. Publisher reports matching NeMo transcripts on three test clips. |
| [LT_ausys](https://huggingface.co/RobertasTa/lt-ausys) | Lithuanian | NeMo RNN-T | Export of Datolabs' Upelis model, based on Nemotron unified ASR; FP32 and INT8, with the Lithuanian language prompt built in. |

## Optimized exports

These retain an existing source model while changing precision or quantization.
The entries below are multilingual Parakeet TDT v3 exports.

| Model | Languages | Architecture | Notes |
|---|---|---|---|
| [grikdotnet FP16](https://huggingface.co/grikdotnet/parakeet-tdt-0.6b-fp16) | Parakeet v3 language set | NeMo TDT | FP16 encoder and decoder; use `quantization="fp16"`. Supporting config and vocabulary files are included. |
| [Olicorne optimized](https://huggingface.co/Olicorne/parakeet-tdt-0.6b-v3-optimized-onnx) | Multilingual | NeMo TDT | FP32, FP16, INT8, and W4A8 files in separate directories; SmoothQuant files under `istupakov_smoothquant/`. Requires local file-layout preparation; direct repository-ID loading is insufficient. See the publisher's instructions. |
| [gvij static QDQ](https://huggingface.co/gvij/parakeet-tdt-0.6b-v3-onnx-static-qdq-pc) | Multilingual | NeMo TDT | Static per-channel INT8 quantization; use `quantization="int8"`. |

## Model collections

[OpenVoiceOS](https://huggingface.co/OpenVoiceOS) publishes coordinated conversion
families. The links below are representative repositories; browse its
[ASR collection](https://huggingface.co/collections/OpenVoiceOS/stt-asr-onnx-699321e8732462509c642fbe)
for more languages and sizes. Not every model in the collection necessarily uses
an architecture supported by onnx-asr.

| Family | Languages | Architecture | Notes |
|---|---|---|---|
| [QuartzNet](https://huggingface.co/OpenVoiceOS/stt_en_quartznet15x5_onnx) / [Jasper](https://huggingface.co/OpenVoiceOS/stt_en_jasper10x5dr_onnx) | Multiple languages; English Jasper representative | NeMo CTC | 64-band preprocessing; requires onnx-asr with QuartzNet/Jasper support. |
| [AI4Bharat IndicConformer](https://huggingface.co/OpenVoiceOS/ai4bharat-indicconformer-hi-onnx) | Indic languages | NeMo CTC | Representative Hindi export includes FP32 and INT8. |
| [IISc Vaani FastConformer](https://huggingface.co/OpenVoiceOS/artpark-iisc-vaani-fastconformer-multi-onnx) | Multilingual and individual Indic languages | NeMo TDT | ARTPARK-IISc models; representative includes FP32 and INT8. |
| [NVIDIA monolingual Conformer](https://huggingface.co/OpenVoiceOS/nvidia-en-conformer-ctc-large-onnx) | Multiple languages | NeMo CTC/RNN-T | Conformer and FastConformer exports; precision varies. |
| [Localized Parakeet](https://huggingface.co/OpenVoiceOS/yuriyvnv-parakeet-tdt-0.6b-pl-onnx) | Polish, Estonian, Dutch, Slovenian, Portuguese, and others | NeMo TDT | Exports of community language fine-tunes. |
| [Wav2Vec2](https://huggingface.co/OpenVoiceOS/wav2vec2-xlsr-300m-finnish-onnx) | Multiple languages | Wav2Vec2 CTC | Language-specific models from several upstream publishers. |

## Selection criteria

This is a curated selection, not an exhaustive registry. Entries must identify their
source model and license, declare a supported model type, and provide the expected
config, graphs, and vocabulary in a public, ungated repository. Exports requiring
local file preparation are identified explicitly. A meaningful change
in language, source model, architecture, or optimization distinguishes an entry from
an unchanged mirror. Large conversion sets are grouped by family.

Metadata checks cannot establish graph integrity or recognition quality. For loading
issues, consult the publisher and the [troubleshooting guide](troubleshooting.md).
