# Community Models

This curated list covers public community ONNX exports, including language
fine-tunes and optimized variants. See also the
[supported model catalog](supported-models.md#supported-model-names) and
[models tagged `onnx-asr` on Hugging Face](https://huggingface.co/models?other=onnx-asr&sort=trending).

Pass the full Hugging Face repository ID to [`load_model()`][onnx_asr.load_model].
The **ONNX exports** column lists variants that do not require local file
preparation; any preparation needed is described in **Notes**.

The review covers model cards, configs, and file layouts only. Model loading
and inference were not tested, and recognition quality was not evaluated.
Check the export and upstream licenses before use. For loading issues, see
[Troubleshooting](troubleshooting.md).

## Language models and fine-tunes

These exports make additional languages or adapted source models available to onnx-asr.

| Model ID | Original model | Languages | ONNX exports | Notes |
|---|---|---|---|---|
| [`adalat-ai/koyal-hi-120m-1.0-onnx`](https://huggingface.co/adalat-ai/koyal-hi-120m-1.0-onnx) | [Adalat AI Koyal 120M](https://huggingface.co/adalat-ai/koyal-hi-120m-1.0) (NeMo TDT) | Hindi | **FP32** (default), `fp16`, `int8` | Punctuation and written numerals; CC BY 4.0. |
| [`adalat-ai/koyal-ml-120m-1.0-onnx`](https://huggingface.co/adalat-ai/koyal-ml-120m-1.0-onnx) | [Adalat AI Koyal 120M](https://huggingface.co/adalat-ai/koyal-ml-120m-1.0) (NeMo TDT) | Malayalam | **FP32** (default), `fp16`, `int8` | Punctuation and written numerals; CC BY 4.0. |
| [`adalat-ai/koyal-kn-120m-1.0-onnx`](https://huggingface.co/adalat-ai/koyal-kn-120m-1.0-onnx) | [Adalat AI Koyal 120M](https://huggingface.co/adalat-ai/koyal-kn-120m-1.0) (NeMo TDT) | Kannada | **FP32** (default), `fp16`, `int8` | Punctuation and written numerals; CC BY 4.0. |
| [`adalat-ai/koyal-te-120m-1.0-onnx`](https://huggingface.co/adalat-ai/koyal-te-120m-1.0-onnx) | [Adalat AI Koyal 120M](https://huggingface.co/adalat-ai/koyal-te-120m-1.0) (NeMo TDT) | Telugu | **FP32** (default), `fp16`, `int8` | Punctuation and written numerals; CC BY 4.0. |
| [`amazake13/Haas-ja-v1.0-onnx`](https://huggingface.co/amazake13/Haas-ja-v1.0-onnx) | [Haas-ja v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) (NeMo TDT) | Japanese | **FP32** (default), `int8` | Unofficial ONNX export. |
| [`saya6k/stt_kr_conformer_ctc_medium-onnx-int8`](https://huggingface.co/saya6k/stt_kr_conformer_ctc_medium-onnx-int8) | [Korean Conformer CTC Medium](https://huggingface.co/SungBeom/stt_kr_conformer_ctc_medium) (NeMo CTC) | Korean | **INT8** (default) | — |
| [`xezpeleta/parakeet-tdt-0.6b-v3-basque-onnx-asr`](https://huggingface.co/xezpeleta/parakeet-tdt-0.6b-v3-basque-onnx-asr) | [Basque Parakeet](https://huggingface.co/itzune/parakeet-tdt-0.6b-v3-basque) (NeMo TDT) | Basque | **FP32** (default) | To use the INT8 encoder, prepare a local export with the FP32 decoder. |
| [`alefiury/parakeet-tdt-0.6b-v3-ptBR-TAGARELA-onnx`](https://huggingface.co/alefiury/parakeet-tdt-0.6b-v3-ptBR-TAGARELA-onnx) | [TAGARELA](https://huggingface.co/alexandreacff/parakeet-tdt-0.6b-v3-ptBR-plus) (NeMo TDT) | Brazilian Portuguese | **FP32** (default), `int8` | — |
| [`alefiury/parakeet-tdt-tagarela-v2-onnx`](https://huggingface.co/alefiury/parakeet-tdt-tagarela-v2-onnx) | [TAGARELA v2](https://huggingface.co/alexandreacff/parakeet-tdt-tagarela-v2) (NeMo TDT) | Brazilian Portuguese | **FP32** (default), `int8` | — |
| [`Buttermilk03/parakeet-primeline-onnx`](https://huggingface.co/Buttermilk03/parakeet-primeline-onnx) | [Primeline Parakeet](https://huggingface.co/primeline/parakeet-primeline) (NeMo TDT) | German | **FP32** (default), `int8` | — |
| [`AlinClaudiu/SpeD-ParakeetRo-110M-onnx`](https://huggingface.co/AlinClaudiu/SpeD-ParakeetRo-110M-onnx) | [SpeD ParakeetRo 110M](https://huggingface.co/gabrielpirlo/SpeD_ParakeetRo_110M_TDT-CTC) (NeMo CTC) | Romanian | **FP32** (default) | CTC branch of the hybrid TDT-CTC model. |
| [`AigizK/GigaAM-Bashkir-CV25-ONNX`](https://huggingface.co/AigizK/GigaAM-Bashkir-CV25-ONNX) | [GigaAM Bashkir](https://huggingface.co/AigizK/GigaAM-Bashkir-CV25) (GigaAM Multilingual CTC) | Bashkir | **FP32** (default), `int8` | Common Voice fine-tune. |
| [`Vana-Labs/stt-fastconformer-armenian`](https://huggingface.co/Vana-Labs/stt-fastconformer-armenian) | [Armenian FastConformer](https://huggingface.co/nvidia/stt_hy_fastconformer_hybrid_large_pc) (NeMo RNN-T) | Armenian | **FP32** (default), `int8` | The publisher reports matching NeMo transcripts on three test clips. |
| [`RobertasTa/lt-ausys`](https://huggingface.co/RobertasTa/lt-ausys) | [Datolabs Upelis](https://huggingface.co/datolabs/upelis-0.6b-lt-v1) (NeMo RNN-T) | Lithuanian | **FP32** (default), `int8` | The Lithuanian prompt is built in; the `int8` export uses an FP32 decoder. |

## Optimized exports

These exports optimize existing models through reduced precision or changes to
the ONNX graphs.

| Model ID | Original model | Languages | ONNX exports | Notes |
|---|---|---|---|---|
| [`grikdotnet/parakeet-tdt-0.6b-fp16`](https://huggingface.co/grikdotnet/parakeet-tdt-0.6b-fp16) | [Parakeet TDT v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | [25 European languages](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#description) | `fp16` | FP16 encoder and decoder. |
| [`Olicorne/parakeet-tdt-0.6b-v3-ultra-onnx`](https://huggingface.co/Olicorne/parakeet-tdt-0.6b-v3-ultra-onnx) | [Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra) | [25 European languages](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#description) | — | FP32, FP16, INT8, and W4A8 files are in separate directories and require local preparation. |
| [`gvij/parakeet-tdt-0.6b-v3-onnx-static-qdq-pc`](https://huggingface.co/gvij/parakeet-tdt-0.6b-v3-onnx-static-qdq-pc) | [Parakeet TDT v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | [25 European languages](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#description) | `int8` | Static per-channel INT8 encoder (QDQ). |
| [`rhasspy/fluid-speech-pro-onnx-int8`](https://huggingface.co/rhasspy/fluid-speech-pro-onnx-int8) | [Fluid Speech Pro](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro) | [25 European languages](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#description) | `int8` | Optimized CPU graphs with unchanged weights; requires ONNX Runtime 1.23 or newer. |

## Model collections

[OpenVoiceOS](https://huggingface.co/OpenVoiceOS) publishes an
[ONNX ASR collection](https://huggingface.co/collections/OpenVoiceOS/stt-asr-onnx).
The table links to subsets by model family. Not every model in the full
collection uses an architecture supported by onnx-asr.

| Family | Languages | Architecture | Notes |
|---|---|---|---|
| [QuartzNet](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&other=quartznet) / [Jasper](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&other=jasper) | QuartzNet: multiple languages; Jasper: English | NeMo CTC | 64-band preprocessing; requires onnx-asr with QuartzNet/Jasper support. |
| [AI4Bharat IndicConformer](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&search=indicconformer) | Indic languages | NeMo CTC | The Hindi export includes FP32 and INT8. |
| [IISc Vaani FastConformer](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&search=vaani) | Multilingual and individual Indic languages | NeMo TDT | The multilingual export includes FP32 and INT8. |
| [NeMo Conformer family](https://huggingface.co/collections/OpenVoiceOS/stt-asr-onnx-nemo-conformer) | Multiple languages | NeMo CTC/RNN-T/TDT/AED | Includes Conformer, FastConformer, Parakeet, and Canary. |
| [YuriyVNV's Parakeet fine-tunes](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&search=yuriyvnv-parakeet) | Polish, Estonian, Dutch, Slovenian, Portuguese | NeMo TDT | Language-specific Parakeet exports. |
| [Wav2Vec2](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&other=wav2vec2-ctc) | Multiple languages | Wav2Vec2 CTC | Language-specific models from several upstream publishers. |
