# Benchmarks

**RTFx** measures seconds of audio processed per second of inference. Higher is faster.
All tests used [FLEURS](https://huggingface.co/datasets/istupakov/onnx-asr-benchmarks) English and Russian recordings with batch size 1.
See [Comparison with Other Implementations](comparison.md) for accuracy.

??? info "Methodology and reproducibility"

    RTFx includes preprocessing and decoding. It excludes model loading, audio loading, resampling and warm-up.
    Sample sizes vary by device, which can affect comparisons.

    - **RTX 5070 Ti (CUDA)** used the full test splits (647 EN, 775 RU).
    - **Ryzen** used the full splits except for Canary 1B v2, Cohere Transcribe 2 (full model),
      Qwen3-ASR, Whisper Large v3 Turbo, Podlodka Turbo, Lite Whisper and CrisperWhisper,
      which used the first 100 recordings.
    - **Orange Pi** used the first 100 recordings per language.
    - **T4, TensorRT, TensorRT RTX and WebGPU** used the same 100 recordings per language, sampled by duration
      with seed 42 (`--quick`).

    After duration filtering, Vosk Small used 744 recordings on Ryzen and RTX CUDA, 93 on Orange Pi
    and 96 on T4 and WebGPU. Podlodka Turbo used 99 on Ryzen and 774 on RTX CUDA.

    See the [runner guide](https://github.com/istupakov/onnx-asr/tree/main/benchmarks) and
    [published results](https://huggingface.co/datasets/istupakov/onnx-asr-benchmarks/tree/main/results)
    for commands, settings and raw timings.

## CPU

AMD Ryzen 7 9800X3D (8 threads) and Orange Pi Zero 3 with Arm Cortex-A53 (4 threads).
Quantized models use INT8 unless marked otherwise.

| Model | Lang | Ryzen FP32 | Ryzen quantized | Orange Pi quantized |
| --- | --- | ---: | ---: | ---: |
| Parakeet CTC 0.6B | EN | 41.3 | 75.1 | — |
| Parakeet TDT 0.6B v2 | EN | 36.8 | 62.0 | — |
| Parakeet TDT 0.6B v3 | EN | 36.3 | 61.6 | 1.19 |
| Canary 180M Flash | EN | 23.8 | 59.3 | 1.91 |
| Canary 1B v2 | EN | 11.6 | 27.4 | — |
| FastConformer RU CTC | RU | 129 | 162 | 4.92 |
| FastConformer RU RNN-T | RU | 90.0 | 111 | — |
| GigaAM v4 CTC | RU | 73.5 | 126 | 2.30 |
| GigaAM v4 RNN-T | RU | 55.6 | 86.7 | 1.93 |
| GigaAM v4 E2E CTC | RU | 73.2 | 126 | — |
| GigaAM v4 E2E RNN-T | RU | 55.1 | 86.9 | — |
| GigaAM v3 CTC | RU | 67.5 | 89.6 | — |
| GigaAM v3 RNN-T | RU | 53.3 | 68.5 | — |
| GigaAM v3 E2E CTC | RU | 67.1 | 89.1 | — |
| GigaAM v3 E2E RNN-T | RU | 51.9 | 67.4 | — |
| GigaAM Multilingual CTC | RU | 60.6 | 78.3 | — |
| GigaAM Multilingual Large CTC | RU | 24.5 | 39.1 | — |
| GigaAM Multilingual v2 RNN-T | RU | 24.0 | 50.5 | — |
| GigaAM Multilingual v2 E2E RNN-T | RU | 23.8 | 49.1 | — |
| Whisper Base | EN | 40.5 | 84.7 | 1.41 |
| Whisper Base (community, UINT8) | EN | 33.7 | 33.5 | 0.930 |
| Whisper Large v3 Turbo (UINT8) | EN | 3.49 | 4.35 | — |
| Podlodka Turbo (UINT8) | RU | 3.77 | 4.45 | — |
| Lite Whisper Large v3 Turbo | EN | 4.45 | — | — |
| CrisperWhisper 2.0 Turbo (UINT8) | EN | 3.39 | 4.55 | — |
| Qwen3-ASR 0.6B | EN | 5.81 | 13.5 | — |
| Cohere Transcribe 2 Nano | EN | 24.8 | 44.3 | 1.11 |
| Cohere Transcribe 2 | EN | 10.2 | 17.9 | — |
| SenseVoiceSmall | EN | 69.2 | 106 | 2.31 |
| TinyASR | RU | 80.0 | 89.7 | 3.42 |
| TinyASR (INT4) | RU | — | 83.0 | 3.01 |
| Vosk RU | RU | 94.9 | 106 | 3.83 |
| Vosk Small RU | RU | 110 | 117 | 5.08 |
| T-one (mixed) | RU | — | 35.4 | 1.31 |

## CUDA

NVIDIA GeForce RTX 5070 Ti and NVIDIA Tesla T4.

| Model | Lang | RTX FP32 | RTX FP16 | T4 FP32 | T4 FP16 |
| --- | --- | ---: | ---: | ---: | ---: |
| Parakeet CTC 0.6B | EN | 295 | 290 | — | — |
| Parakeet TDT 0.6B v2 | EN | 142 | 141 | — | — |
| Parakeet TDT 0.6B v3 | EN | 148 | 146 | 45.8 | 45.3 |
| Canary 180M Flash | EN | 76.5 | 79.8 | 36.3 | 39.2 |
| Canary 1B v2 | EN | 54.6 | 56.9 | 24.8 | 28.8 |
| FastConformer RU CTC | RU | 417 | 409 | 52.6 | 59.9 |
| FastConformer RU RNN-T | RU | 89.6 | 90.0 | — | — |
| GigaAM v4 CTC | RU | 704 | 788 | 271 | 572 |
| GigaAM v4 RNN-T | RU | 130 | 131 | 83.8 | 89.5 |
| GigaAM v4 E2E CTC | RU | 703 | 805 | — | — |
| GigaAM v4 E2E RNN-T | RU | 125 | 130 | — | — |
| GigaAM v3 CTC | RU | 531 | — | — | — |
| GigaAM v3 RNN-T | RU | 82.3 | — | — | — |
| GigaAM v3 E2E CTC | RU | 537 | — | — | — |
| GigaAM v3 E2E RNN-T | RU | 118 | — | — | — |
| GigaAM Multilingual CTC | RU | 432 | — | — | — |
| GigaAM Multilingual Large CTC | RU | 329 | — | — | — |
| GigaAM Multilingual v2 RNN-T | RU | 99.1 | 105 | — | — |
| GigaAM Multilingual v2 E2E RNN-T | RU | 101 | 107 | — | — |
| Whisper Base | EN | 125 | 169 | 79.3 | 169 |
| Whisper Base (community) | EN | 128 | 126 | 72.3 | 82.6 |
| Whisper Large v3 Turbo | EN | 64.3 | 95.4 | 11.3 | 30.5 |
| Podlodka Turbo | RU | 58.2 | 76.3 | — | — |
| Lite Whisper Large v3 Turbo | EN | 68.5 | 100 | — | — |
| CrisperWhisper 2.0 Turbo | EN | 61.9 | — | — | — |
| Qwen3-ASR 0.6B | EN | 31.5 | 35.3 | 19.2 | 25.4 |
| Cohere Transcribe 2 Nano | EN | 80.7 | 81.1 | 43.5 | 46.0 |
| Cohere Transcribe 2 | EN | 48.0 | 48.3 | — | — |
| SenseVoiceSmall | EN | 492 | 495 | 213 | 235 |
| TinyASR | RU | 160 | 161 | 99.2 | 92.0 |
| Vosk RU | RU | 216 | — | 114 | — |
| Vosk Small RU | RU | 231 | — | 126 | — |

## TensorRT, TensorRT RTX and WebGPU

NVIDIA GeForce RTX 5070 Ti.

| Model | Lang | TensorRT FP32 | TensorRT FP16 | TensorRT RTX FP32 | TensorRT RTX FP16 | WebGPU FP32 | WebGPU FP16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parakeet TDT 0.6B v3 | EN | 282 | 282 | 356 | 416 | 65.1 | 66.0 |
| Canary 180M Flash | EN | 126 | 113 | 105 | 86.0 | 28.4 | 36.2 |
| Canary 1B v2 | EN | 87.1 | 92.6 | 79.7 | 67.7 | — | — |
| FastConformer RU CTC | RU | 1790 | 2000 | 2150 | 3000 | 547 | 550 |
| GigaAM v4 CTC | RU | 1370 | 1370 | 1180 | 2450 | 413 | 448 |
| GigaAM v4 RNN-T | RU | 168 | 169 | 187 | 210 | 57.1 | 57.3 |
| Whisper Base (community) | EN | — | — | — | — | 70.8 | 73.5 |
| Whisper Large v3 Turbo | EN | — | — | — | — | 26.2 | 32.1 |
| Qwen3-ASR 0.6B | EN | 44.8 | 44.7 | 46.6 | 57.5 | 11.2 | 16.2 |
| Cohere Transcribe 2 Nano | EN | 160 | 150 | 151 | 134 | 40.5 | 45.6 |
| Cohere Transcribe 2 | EN | 85.5 | 77.6 | 86.8 | 78.0 | — | — |
| SenseVoiceSmall | EN | 731 | 747 | 916 | 1390 | 232 | 271 |
| TinyASR | RU | 272 | 272 | 343 | 367 | 76.6 | 77.4 |
| Vosk RU | RU | — | — | — | — | 84.8 | — |
| Vosk Small RU | RU | — | — | — | — | 91.3 | — |
