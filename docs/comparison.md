# Comparison with Other Implementations

These FLEURS tests used an AMD Ryzen 7 9800X3D (CPU) and an NVIDIA GeForce RTX 5070 Ti (CUDA)
with a batch size of 1. Lower character and word error rates (CER and WER) are better.
CPU and GPU columns show RTFx, where higher is faster. See [Benchmarks](benchmarks.md) for other devices.

† marks a smaller sample. On a precision label it applies to the whole row. On a CPU value it applies only to speed.

??? info "Methodology and reproducibility"

    The [published archives](https://huggingface.co/datasets/istupakov/onnx-asr-benchmarks/tree/a4a889311b9a61abd23a24e670ec31e4e189ed9c/results) contain predictions, decoding settings, package versions
    and timings for each implementation.
    The [benchmark runners](https://github.com/istupakov/onnx-asr/tree/main/benchmarks) used 8 threads and excluded warm-up time.

    - **Output fidelity** uses FP32 CPU predictions on matching recording IDs across all three implementations.
      Each model-recording pair counts once. Whisper Large v3 Turbo used the first 100 recordings per
      language, with 99 remaining for Russian after duration filtering.
    - **CER and WER** use CUDA predictions for FP32 and FP16 when available, and CPU predictions otherwise.
      Each model uses matching recording IDs across implementations for each precision and sample size.
      Compare rows with the same sample size. Empty predictions count as deletions.
    - **FP16** results appear only for Whisper Base and Whisper Large v3 Turbo, where faster-whisper
      also ran in FP16. Across all tested ONNX-ASR models with both precisions, CUDA WER differed by
      less than 0.1 percentage points between FP16 and FP32. See [Benchmarks](benchmarks.md#cuda) for speed comparisons.
    - **Scoring** uses the [FLEURS test transcripts](https://huggingface.co/datasets/istupakov/onnx-asr-benchmarks) and jiwer 4.0.0. For both reference and prediction,
      lowercase the text, replace Russian `ё` with `е`, remove punctuation, collapse repeated spaces and trim whitespace.
      Numbers retain their original format, so writing a number in words can affect both scores.
      Sum substitutions, insertions and deletions across recordings, then divide by the total number of
      reference words (WER) or characters including spaces (CER).
    - **RTFx** divides audio duration by inference time for each original run. CPU and CUDA can use
      different recording counts. A dash means no result was recorded.
    - **Decoding** uses greedy search unless indicated. NeMo uses `greedy_batch` for Parakeet
      and FastConformer, and beam size 1 for Canary. SenseVoice uses inverse text normalization.
      Cohere and CrisperWhisper use verbatim mode. Whisper Base includes both the ONNX Runtime
      and onnx-community exports. Mixed or encoder-only quantization is labeled separately.

## Output Fidelity

Similar WER scores can hide substantial differences between transcripts. We compared ONNX-ASR and
Sherpa-ONNX predictions directly with those of the original implementations in NeMo, Transformers and FunASR.

| Exact match with the original implementation | ONNX-ASR | Sherpa-ONNX |
| --- | ---: | ---: |
| After the same normalization used for WER | **99.98%** | 75.62% |
| After trimming only leading and trailing whitespace | **99.98%** | 69.32% |

ONNX-ASR matched the original transcripts for 4,982 of 4,983 model-recording pairs, including
punctuation and capitalization. The only difference was how Parakeet TDT v3 represented an unknown
token in one Russian recording. NeMo returned `⁇` with an extra space before it, and ONNX-ASR returned `<unk>`.

??? info "Normalized exact match by model and language"

    | Model | FLEURS | Recordings | ONNX-ASR | Sherpa-ONNX |
    | --- | --- | ---: | ---: | ---: |
    | Canary 180M Flash | EN | 647 | 100% | 79.91% |
    | Parakeet TDT v2 | EN | 647 | 100% | 88.87% |
    | Parakeet TDT v3 | EN | 647 | 100% | 80.68% |
    | Parakeet TDT v3 | RU | 775 | 99.87% | 80.77% |
    | SenseVoiceSmall | EN | 647 | 100% | 100% |
    | Whisper Base | EN | 647 | 100% | 66.77% |
    | Whisper Base | RU | 774 | 100% | 36.05% |
    | Whisper Large v3 Turbo | EN | 100 | 100% | 82.00% |
    | Whisper Large v3 Turbo | RU | 99 | 100% | 88.89% |

    The reference implementations are NeMo for Canary and Parakeet, FunASR for SenseVoiceSmall
    and Transformers for Whisper. ONNX-ASR used the ONNX Runtime export of Whisper Base.

## English

647 recordings. † First 100 recordings.

### NeMo

#### Parakeet 0.6B

| Model | Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **CTC** | NeMo | FP32 | 4.89% | 9.11% | 26.5 | 319 |
|  | ONNX-ASR | FP32 | 4.89% | 9.11% | 41.3 | 295 |
|  | ONNX-ASR | INT8 | 4.87% | 9.06% | 75.1 | — |
| **TDT v2** | NeMo | FP32 | 2.03% | 4.98% | 23.1 | 295 |
|  | Sherpa-ONNX | FP32 | 2.00% | 4.96% | 33.7 | 138 |
|  | ONNX-ASR | FP32 | 2.04% | 4.98% | 36.8 | 142 |
|  | Sherpa-ONNX | INT8 | 2.33% | 5.36% | 41.9 | — |
|  | ONNX-ASR | INT8 | 2.04% | 5.01% | 62.0 | — |
| **TDT v3** | NeMo | FP32 | 2.33% | 5.68% | 21.3 | 306 |
|  | Sherpa-ONNX | FP32 | 2.27% | 5.60% | 33.9 | 138 |
|  | ONNX-ASR | FP32 | 2.33% | 5.70% | 36.3 | 148 |
|  | Sherpa-ONNX | INT8 | 2.46% | 5.88% | 57.8 | — |
|  | ONNX-ASR | INT8 | 2.34% | 5.65% | 61.6 | — |

#### Canary

| Model | Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **180M Flash** | NeMo | FP32 | 5.24% | 8.99% | 9.77 | 56.9 |
|  | Sherpa-ONNX | FP32 | 4.86% | 8.76% | 15.8 | 49.6 |
|  | ONNX-ASR | FP32 | 5.24% | 8.99% | 23.8 | 76.5 |
|  | Sherpa-ONNX | INT8 | 5.00% | 9.06% | 29.1 | — |
|  | ONNX-ASR | INT8 | 5.36% | 9.12% | 59.3 | — |
| **1B v2** | NeMo | FP32 | 2.14% | 5.45% | 5.30† | 43.2 |
|  | ONNX-ASR | FP32 | 2.15% | 5.44% | 11.6† | 54.6 |
|  | ONNX-ASR | INT8† | 1.97% | 5.63% | 27.4 | — |

### Whisper

#### Whisper Base

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| Transformers | FP32 | 5.66% | 11.84% | 20.2 | 91.7 |
| faster-whisper | FP32 | 5.19% | 11.29% | 29.9 | 121 |
| Sherpa-ONNX | FP32 | 4.74% | 10.69% | 26.7 | 50.7 |
| ONNX-ASR | FP32 | 5.66% | 11.84% | 40.5 | 125 |
| ONNX-ASR (community) | FP32 | 5.65% | 11.81% | 33.7 | 128 |
| faster-whisper | FP16 | 5.18% | 11.27% | — | 130 |
| ONNX-ASR | FP16 | 5.65% | 11.82% | — | 169 |
| ONNX-ASR (community) | FP16 | 5.65% | 11.82% | — | 126 |
| faster-whisper | INT8 | 5.18% | 11.39% | 41.3 | — |
| Sherpa-ONNX | INT8 | 5.24% | 11.42% | 32.8 | — |
| ONNX-ASR | INT8 | 5.07% | 11.22% | 84.7 | — |
| ONNX-ASR (community) | UINT8 | 6.14% | 12.72% | 33.5 | — |

#### Whisper Large v3 Turbo

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| Transformers | FP32 | 2.16% | 5.24% | 2.12† | 44.2 |
| faster-whisper | FP32 | 2.20% | 5.30% | 2.90† | 45.6 |
| Sherpa-ONNX | FP32 | 2.17% | 5.31% | 4.39† | 45.3 |
| ONNX-ASR | FP32 | 2.16% | 5.24% | 3.49† | 64.3 |
| faster-whisper | FP16 | 2.20% | 5.30% | — | 83.3 |
| ONNX-ASR | FP16 | 2.16% | 5.24% | — | 95.4 |
| faster-whisper | INT8† | 1.98% | 5.67% | 4.56 | — |
| Sherpa-ONNX | INT8† | 1.98% | 5.67% | 7.99 | — |
| ONNX-ASR | UINT8† | 2.08% | 6.04% | 4.35 | — |

#### Lite Whisper Large v3 Turbo

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| Transformers | FP32 | 2.65% | 6.30% | 2.75† | 52.1 |
| ONNX-ASR | FP32 | 2.63% | 6.27% | 4.45† | 68.5 |

#### CrisperWhisper 2.0 Turbo

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| CrisperWhisper | FP32 | 4.82% | 8.00% | 0.900† | 24.2 |
| ONNX-ASR | FP32 | 4.82% | 8.00% | 3.39† | 61.9 |
| ONNX-ASR | UINT8† | 4.25% | 8.05% | 4.55 | — |

### Qwen3-ASR

| Model | Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **0.6B** | Transformers | FP32 | 2.27% | 5.31% | 3.53† | 24.2 |
|  | ONNX-ASR | FP32 | 2.27% | 5.31% | 5.81† | 31.5 |
|  | Sherpa-ONNX | INT8† | 3.21% | 7.55% | 11.8 | — |
|  | ONNX-ASR | INT8† | 2.00% | 5.67% | 13.5 | — |
| **1.7B** | Transformers | FP32 | 1.69% | 4.23% | 1.46† | 18.5 |

### Cohere Transcribe

| Model | Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **2 Nano** | Transformers | FP32 | 2.17% | 5.14% | 17.8 | 67.8 |
|  | ONNX-ASR | FP32 | 2.17% | 5.14% | 24.8 | 80.7 |
|  | ONNX-ASR | INT8 | 2.16% | 5.14% | 44.3 | — |
| **2** | Transformers | FP32 | 1.69% | 3.97% | 5.92† | 35.8 |
|  | ONNX-ASR | FP32 | 1.69% | 3.97% | 10.2† | 48.0 |
|  | ONNX-ASR | INT8† | 1.29% | 4.25% | 17.9 | — |

### SenseVoiceSmall

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| FunASR | FP32 | 3.47% | 8.71% | 50.8 | 332 |
| Sherpa-ONNX | FP32 | 3.47% | 8.71% | 73.5 | 314 |
| ONNX-ASR | FP32 | 3.47% | 8.71% | 69.2 | 492 |
| Sherpa-ONNX | INT8 | 3.55% | 8.67% | 99.3 | — |
| ONNX-ASR | INT8 | 3.47% | 8.66% | 106 | — |

### TinyASR

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| PyTorch | FP32 | 3.83% | 9.27% | 53.7 | 53.4 |
| ONNX-ASR | FP32 | 3.82% | 9.25% | 71.6 | 145 |
| ONNX-ASR | INT8 | 3.83% | 9.30% | 79.7 | — |
| Native (beam 4) | INT4 | 3.57% | 8.41% | 133 | — |
| Native (greedy) | INT4 | 3.62% | 8.87% | 218 | — |
| ONNX-ASR | INT4 | 3.85% | 9.27% | 74.9 | — |

## Russian

775 recordings. † First 100 recordings (99 for Whisper after duration filtering).
GigaAM and Whisper scores use 774 common recordings per model. Vosk Small uses 744.
GigaAM speeds cover 775 recordings for ONNX-ASR and 774 for the other implementations.

### NeMo

#### Parakeet TDT 0.6B v3

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| NeMo | FP32 | 1.59% | 5.79% | 21.4 | 316 |
| Sherpa-ONNX | FP32 | 1.57% | 5.63% | 39.5 | 137 |
| ONNX-ASR | FP32 | 1.59% | 5.80% | 37.8 | 149 |
| Sherpa-ONNX | INT8 | 1.73% | 6.11% | 61.4 | — |
| ONNX-ASR | INT8 | 1.56% | 5.65% | 65.7 | — |

#### Canary 1B v2

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| NeMo | FP32 | 2.24% | 6.82% | 4.82† | 39.4 |
| ONNX-ASR | FP32 | 2.24% | 6.81% | 11.2† | 51.2 |
| ONNX-ASR | INT8† | 2.48% | 6.99% | 25.8 | — |

#### FastConformer RU

| Model | Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **CTC** | NeMo | FP32 | 5.52% | 12.75% | 113 | 578 |
|  | ONNX-ASR | FP32 | 5.53% | 12.77% | 129 | 417 |
|  | ONNX-ASR | INT8 | 5.63% | 13.07% | 162 | — |
| **RNN-T** | NeMo | FP32 | 5.25% | 11.58% | 75.3 | 420 |
|  | ONNX-ASR | FP32 | 5.25% | 11.59% | 90.0 | 89.6 |
|  | ONNX-ASR | INT8 | 5.34% | 11.80% | 111 | — |

### GigaAM

#### GigaAM v4

| Model | Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **CTC** | GigaAM | FP32 | 4.09% | 7.32% | 56.0 | 582 |
|  | ONNX-ASR | FP32 | 4.09% | 7.32% | 73.5 | 704 |
|  | ONNX-ASR | INT8 | 4.10% | 7.36% | 126 | — |
| **RNN-T** | GigaAM | FP32 | 4.03% | 6.99% | 51.7 | 259 |
|  | ONNX-ASR | FP32 | 4.03% | 6.99% | 55.6 | 130 |
|  | ONNX-ASR | INT8 | 4.03% | 7.00% | 86.7 | — |
| **E2E CTC** | GigaAM | FP32 | 1.25% | 3.91% | 55.7 | 631 |
|  | ONNX-ASR | FP32 | 1.25% | 3.91% | 73.2 | 703 |
|  | ONNX-ASR | INT8 | 1.26% | 3.97% | 126 | — |
| **E2E RNN-T** | GigaAM | FP32 | 1.21% | 3.49% | 51.4 | 251 |
|  | ONNX-ASR | FP32 | 1.21% | 3.49% | 55.1 | 125 |
|  | ONNX-ASR | INT8 | 1.20% | 3.51% | 86.9 | — |
|  | Sherpa-ONNX | INT8 encoder | 1.23% | 3.82% | 86.8 | — |

#### GigaAM v3

| Model | Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **CTC** | GigaAM | FP32 | 4.37% | 7.61% | 49.3 | 622 |
|  | ONNX-ASR | FP32 | 4.37% | 7.59% | 67.5 | 531 |
|  | ONNX-ASR | INT8 | 4.38% | 7.62% | 89.6 | — |
| **RNN-T** | GigaAM | FP32 | 4.33% | 7.25% | 37.0 | 112 |
|  | ONNX-ASR | FP32 | 4.33% | 7.25% | 53.3 | 82.3 |
|  | ONNX-ASR | INT8 | 4.32% | 7.24% | 68.5 | — |
| **E2E CTC** | GigaAM | FP32 | 1.45% | 4.45% | 48.5 | 644 |
|  | ONNX-ASR | FP32 | 1.45% | 4.44% | 67.1 | 537 |
|  | Sherpa-ONNX | INT8 | 1.45% | 4.50% | 79.5 | — |
|  | ONNX-ASR | INT8 | 1.47% | 4.51% | 89.1 | — |
| **E2E RNN-T** | GigaAM | FP32 | 1.41% | 4.43% | 37.7 | 128 |
|  | ONNX-ASR | FP32 | 1.41% | 4.45% | 51.9 | 118 |
|  | ONNX-ASR | INT8 | 1.43% | 4.47% | 67.4 | — |
|  | Sherpa-ONNX | INT8 encoder | 1.45% | 4.61% | 68.3 | — |

#### GigaAM Multilingual

| Model | Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **CTC** | GigaAM | FP32 | 4.57% | 9.00% | 48.1 | 611 |
|  | ONNX-ASR | FP32 | 4.57% | 9.01% | 60.6 | 432 |
|  | ONNX-ASR | INT8 | 4.59% | 9.12% | 78.3 | — |
| **Large CTC** | GigaAM | FP32 | 4.37% | 7.75% | 19.3 | 326 |
|  | ONNX-ASR | FP32 | 4.37% | 7.75% | 24.5 | 329 |
|  | ONNX-ASR | INT8 | 4.37% | 7.72% | 39.1 | — |
| **v2 RNN-T** | GigaAM | FP32 | 3.85% | 6.68% | 17.2 | 160 |
|  | ONNX-ASR | FP32 | 3.85% | 6.68% | 24.0 | 99.1 |
|  | ONNX-ASR | INT8 | 3.95% | 6.78% | 50.5 | — |
| **v2 E2E RNN-T** | GigaAM | FP32 | 1.13% | 3.08% | 17.1 | 166 |
|  | ONNX-ASR | FP32 | 1.13% | 3.09% | 23.8 | 101 |
|  | ONNX-ASR | INT8 | 1.12% | 3.16% | 49.1 | — |

### Whisper

#### Whisper Base

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| Transformers | FP32 | 5.82% | 22.11% | 16.9 | 68.6 |
| faster-whisper | FP32 | 5.88% | 22.38% | 29.8 | 100 |
| Sherpa-ONNX | FP32 | 5.75% | 21.98% | 20.7 | 38.5 |
| ONNX-ASR | FP32 | 5.82% | 22.10% | 37.0 | 93.0 |
| ONNX-ASR (community) | FP32 | 5.82% | 22.09% | 31.0 | 96.0 |
| faster-whisper | FP16 | 5.88% | 22.44% | — | 109 |
| ONNX-ASR | FP16 | 5.85% | 22.15% | — | 158 |
| ONNX-ASR (community) | FP16 | 5.83% | 22.14% | — | 92.4 |
| faster-whisper | INT8 | 5.98% | 22.54% | 47.3 | — |
| Sherpa-ONNX | INT8 | 6.61% | 24.17% | 25.5 | — |
| ONNX-ASR | INT8 | 7.33% | 24.28% | 89.1 | — |
| ONNX-ASR (community) | UINT8 | 7.71% | 25.13% | 28.8 | — |

#### Whisper Large v3 Turbo

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| Transformers | FP32 | 1.28% | 4.40% | 2.22† | 40.6 |
| faster-whisper | FP32 | 1.27% | 4.39% | 3.55† | 47.1 |
| Sherpa-ONNX | FP32 | 1.31% | 4.42% | 4.28† | 37.0 |
| ONNX-ASR | FP32 | 1.28% | 4.40% | 3.76† | 59.6 |
| faster-whisper | FP16 | 1.27% | 4.39% | — | 81.1 |
| ONNX-ASR | FP16 | 1.27% | 4.40% | — | 81.3 |
| faster-whisper | INT8† | 1.77% | 4.66% | 5.58 | — |
| Sherpa-ONNX | INT8† | 1.50% | 4.39% | 7.39 | — |
| ONNX-ASR | UINT8† | 1.57% | 4.55% | 4.50 | — |

#### Podlodka Turbo

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| Transformers | FP32 | 1.45% | 4.74% | 2.35† | 40.3 |
| ONNX-ASR | FP32 | 1.45% | 4.72% | 3.77† | 58.2 |
| ONNX-ASR | UINT8† | 1.87% | 5.32% | 4.45 | — |

### Qwen3-ASR

| Model | Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **0.6B** | Transformers | FP32 | 2.86% | 9.31% | 2.65† | 17.4 |
|  | ONNX-ASR | FP32 | 2.86% | 9.31% | 4.40† | 22.6 |
|  | Sherpa-ONNX | INT8† | 5.46% | 17.56% | 9.62 | — |
|  | ONNX-ASR | INT8† | 3.09% | 9.87% | 10.4 | — |
| **1.7B** | Transformers | FP32 | 1.60% | 5.04% | 1.05† | 13.3 |

### TinyASR

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| PyTorch | FP32 | 1.79% | 5.99% | 58.5 | 55.9 |
| ONNX-ASR | FP32 | 1.79% | 5.98% | 80.0 | 160 |
| ONNX-ASR | INT8 | 1.85% | 6.09% | 89.7 | — |
| Native (beam 4) | INT4 | 1.76% | 5.84% | 148 | — |
| Native (greedy) | INT4 | 1.93% | 6.27% | 270 | — |
| ONNX-ASR | INT4 | 1.66% | 5.76% | 83.0 | — |

### Vosk

| Model | Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **RU** | Sherpa-ONNX (greedy) | FP32 | 4.79% | 9.39% | 152 | 205 |
|  | Sherpa-ONNX (modified beam) | FP32 | 4.76% | 9.35% | 103 | 120 |
|  | ONNX-ASR | FP32 | 4.79% | 9.39% | 94.9 | 216 |
|  | Sherpa-ONNX (greedy) | INT8 | 4.83% | 9.56% | 185 | — |
|  | Sherpa-ONNX (modified beam) | INT8 | 4.82% | 9.51% | 120 | — |
|  | ONNX-ASR | INT8 | 4.83% | 9.60% | 106 | — |
| **Small RU** | Sherpa-ONNX (greedy) | FP32 | 5.21% | 11.23% | 196 | 217 |
|  | Sherpa-ONNX (modified beam) | FP32 | 5.15% | 11.09% | 122 | 126 |
|  | ONNX-ASR | FP32 | 5.21% | 11.23% | 110 | 231 |
|  | Sherpa-ONNX (greedy) | INT8 | 5.27% | 11.52% | 225 | — |
|  | Sherpa-ONNX (modified beam) | INT8 | 5.22% | 11.38% | 137 | — |
|  | ONNX-ASR | INT8 | 5.27% | 11.51% | 117 | — |

### T-one

| Implementation | Precision | CER | WER | CPU | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| T-one (beam) | Mixed | 5.25% | 11.74% | 35.9 | — |
| T-one (greedy) | Mixed | 5.72% | 14.55% | 36.8 | — |
| Sherpa-ONNX | Mixed | 5.71% | 14.53% | 37.6 | — |
| ONNX-ASR | Mixed | 5.72% | 14.57% | 35.4 | — |
