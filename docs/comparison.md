# Comparison with Original Implementations

Packages with original implementations:

* `gigaam` for GigaAM models ([GitHub](https://github.com/salute-developers/GigaAM))
* `nemo-toolkit` for NeMo models ([GitHub](https://github.com/nvidia/nemo))
* `transformers` for Whisper models ([GitHub](https://github.com/huggingface/transformers))
* `crisperwhisper` with the Transformers backend for CrisperWhisper ([GitHub](https://github.com/nyrahealth/CrisperWhisper))
* `sherpa-onnx` for Vosk models ([GitHub](https://github.com/k2-fsa/sherpa-onnx), [Docs](https://k2-fsa.github.io/sherpa/onnx/index.html))
* `T-one` for T-Tech T-one model ([GitHub](https://github.com/voicekit-team/T-one))

## Test Hardware

1. CPU tests were run on AMD Ryzen™ 7 9800X3D processor.
2. GPU tests were run on NVIDIA GeForce RTX 5070 Ti GPU.

## Russian ASR Models

Tests of Russian ASR models were performed on a *test* subset of the [Russian LibriSpeech](https://huggingface.co/datasets/istupakov/russian_librispeech) dataset.

| Model                         | Package / decoding     | CER      | WER      | RTFx (CPU)   | RTFx (GPU)     |
| ----------------------------- | ---------------------- | -------- | -------- | ------------ | -------------- |
| GigaAM v3 CTC                 | default                | 0.98%    | 4.72%    | 43.2         | 487.1          |
| GigaAM v3 CTC                 | onnx-asr               | 0.99%    | 4.74%    | 54.9         | 915.9          |
| GigaAM v3 RNN-T               | default                | 0.93%    | 4.39%    | 39.6         | 152.5          |
| GigaAM v3 RNN-T               | onnx-asr               | 0.92%    | 4.37%    | 38.3         | 119.0          |
| GigaAM v3 E2E CTC             | default                | 1.50%    | 7.10%    | 44.0         | 464.3          |
| GigaAM v3 E2E CTC             | onnx-asr               | 1.50%    | 7.13%    | 54.5         | 918.8          |
| GigaAM v3 E2E RNN-T           | default                | 1.61%    | 6.94%    | 40.3         | 220.8          |
| GigaAM v3 E2E RNN-T           | onnx-asr               | 1.61%    | 6.96%    | 37.8         | 156.1          |
| GigaAM Multilingual CTC       | default                | 1.66%    | 8.48%    | 42.9         | 473.6          |
| GigaAM Multilingual CTC       | onnx-asr               | 1.66%    | 8.48%    | 51.8         | 872.8          |
| GigaAM Multilingual Large CTC | default                | 1.06%    | 5.55%    | 17.0         | 326.7          |
| GigaAM Multilingual Large CTC | onnx-asr               | 1.06%    | 5.55%    | 28.2         | 443.8          |
| GigaAM v4 CTC                 | default                | 0.94%    | 4.60%    | 49.4         | 388.2          |
| GigaAM v4 CTC                 | onnx-asr               | 0.94%    | 4.60%    | 57.0         | 1025.3         |
| GigaAM v4 RNN-T               | default                | 0.94%    | 4.17%    | 43.9         | 202.6          |
| GigaAM v4 RNN-T               | onnx-asr               | 0.94%    | 4.17%    | 39.0         | 163.6          |
| GigaAM v4 E2E CTC             | default                | 1.06%    | 5.12%    | 47.7         | 390.7          |
| GigaAM v4 E2E CTC             | onnx-asr               | 1.06%    | 5.12%    | 57.5         | 1033.9         |
| GigaAM v4 E2E RNN-T           | default                | 1.09%    | 4.67%    | 43.9         | 196.3          |
| GigaAM v4 E2E RNN-T           | onnx-asr               | 1.09%    | 4.67%    | 39.3         | 158.0          |
| GigaAM Multilingual v2 RNN-T  | default                | 0.94%    | 3.58%    | 15.9         | 132.6          |
| GigaAM Multilingual v2 RNN-T  | onnx-asr               | 0.94%    | 3.58%    | 22.8         | 131.4          |
| GigaAM Multilingual v2 E2E RNN-T | default                | 1.01%    | 4.23%    | 15.6         | 132.0          |
| GigaAM Multilingual v2 E2E RNN-T | onnx-asr               | 1.01%    | 4.23%    | 22.4         | 130.8          |
| Nemo FastConformer CTC        | default                | 3.11%    | 13.06%   | 92.6         | 329.8          |
| Nemo FastConformer CTC        | onnx-asr               | 3.13%    | 13.10%   | 96.1         | 1270.0         |
| Nemo FastConformer RNN-T      | default                | 2.62%    | 11.60%   | 66.4         | 181.2          |
| Nemo FastConformer RNN-T      | onnx-asr               | 2.62%    | 11.57%   | 59.0         | 158.8          |
| Nemo Parakeet TDT 0.6B V3     | default                | 2.34%    | 10.95%   | 20.5         | 178.1          |
| Nemo Parakeet TDT 0.6B V3     | onnx-asr               | 2.38%    | 10.95%   | 34.1         | 237.7          |
| Nemo Canary 1B V2             | default                | 4.89%    | 20.00%   | 4.5          | 32.3           |
| Nemo Canary 1B V2             | onnx-asr               | 5.01%    | 19.97%   | 7.4          | 27.3           |
| T-Tech T-one                  | default                | 1.28%    | 6.56%    | 27.6         | N/A            |
| T-Tech T-one                  | onnx-asr               | 1.28%    | 6.57%    | 25.4         | 77.0           |
| Vosk 0.52 small               | greedy_search          | 3.64%    | 14.53%   | 94.4         | 135.8          |
| Vosk 0.52 small               | modified_beam_search   | 3.57%    | 14.41%   | 83.0         | 81.4           |
| Vosk 0.52 small               | onnx-asr               | 3.64%    | 14.53%   | 72.6         | 148.0          |
| Vosk 0.54                     | greedy_search          | 2.21%    | 9.89%    | 66.7         | 121.2          |
| Vosk 0.54                     | modified_beam_search   | 2.21%    | 9.84%    | 61.5         | 76.6           |
| Vosk 0.54                     | onnx-asr               | 2.21%    | 9.89%    | 62.3         | 130.9          |
| Whisper Base                  | default                    | 10.64%  | 38.31%  | 13.0         | 53.9           |
| Whisper Base                  | onnx-asr[^1]               | 10.64%  | 38.31%  | 26.8         | 80.0           |
| Whisper Large v3 Turbo        | default                    | 2.64%   | 10.10%  | N/A          | 27.7/59.2[^2]  |
| Whisper Large v3 Turbo        | onnx-asr                   | 2.64%   | 10.10%  | N/A          | 34.6/62.3[^2]  |
| Whisper Podlodka Turbo        | default                    | 2.24%   | 9.93%   | N/A          | 27.6           |
| Whisper Podlodka Turbo        | onnx-asr                   | 2.24%   | 9.93%   | N/A          | 34.3           |

[^1]: `whisper-ort` model.
[^2]: GPU RTFx for FP32/FP16. CER and WER are measured in FP32.

## English ASR Models

Tests of English ASR models were performed on a *test* subset of the [Voxpopuli](https://huggingface.co/datasets/facebook/voxpopuli) dataset.

| Model                     | Package / decoding   | CER    | WER    | RTFx (CPU) | RTFx (GPU)    |
|---------------------------|----------------------|--------|--------|------------|---------------|
|  Nemo Parakeet CTC 0.6B   |        default       | 4.10%  | 7.21%  | 26.3       | 290.9         |
|  Nemo Parakeet CTC 0.6B   |       onnx-asr       | 4.10%  | 7.22%  | 48.2       | 829.6         |
| Nemo Parakeet RNN-T 0.6B  |        default       | 3.64%  | 6.34%  | 23.1       | 181.6         |
| Nemo Parakeet RNN-T 0.6B  |       onnx-asr       | 3.64%  | 6.34%  | 36.6       | 146.6         |
| Nemo Parakeet TDT 0.6B V2 |        default       | 3.87%  | 6.52%  | 23.0       | 228.2         |
| Nemo Parakeet TDT 0.6B V2 |       onnx-asr       | 3.87%  | 6.51%  | 40.6       | 298.8         |
| Nemo Parakeet TDT 0.6B V3 |        default       | 3.97%  | 6.76%  | 21.4       | 234.3         |
| Nemo Parakeet TDT 0.6B V3 |       onnx-asr       | 3.97%  | 6.75%  | 41.2       | 294.8         |
|     Nemo Canary 1B V2     |        default       | 4.62%  | 7.42%  | 5.2        | 42.6          |
|     Nemo Canary 1B V2     |       onnx-asr       | 4.62%  | 7.42%  | 9.8        | 36.7          |
| Whisper Base                  | default                    | 7.14%   | 12.42%  | 20.4         | 87.9           |
| Whisper Base                  | onnx-asr[^1]               | 7.14%   | 12.42%  | 41.2         | 132.0          |
| Whisper Large v3 Turbo        | default                    | 10.13%  | 14.48%  | N/A          | 41.9/92.5[^2]  |
| Whisper Large v3 Turbo        | onnx-asr                   | 10.13%  | 14.48%  | N/A          | 51.6/97.3[^2]  |
| Lite Whisper Turbo            | default                    | 5.97%   | 10.47%  | N/A          | 54.6           |
| Lite Whisper Turbo            | onnx-asr                   | 5.97%   | 10.47%  | N/A          | 58.3           |
| CrisperWhisper 2.0 Turbo      | verbatim                   | 9.89%   | 16.25%  | N/A          | 22.8           |
| CrisperWhisper 2.0 Turbo      | onnx-asr                   | 9.89%   | 16.25%  | N/A          | 50.1           |
