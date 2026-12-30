"""Run sherpa-onnx models on individual recordings."""

from pathlib import Path

import numpy as np
import sherpa_onnx
from huggingface_hub import snapshot_download


def _files(kind: str, precision: str) -> dict[str, str]:
    """Select the published graphs, including external weights."""
    suffix = ".int8" if precision == "int8" else ""
    if kind == "qwen":
        return {
            "conv_frontend": "conv_frontend.onnx",
            "encoder": "encoder.int8.onnx",
            "decoder": "decoder.int8.onnx",
            "tokenizer": "tokenizer/*",
        }
    if kind == "vosk":
        return {
            "encoder": f"*/encoder{suffix}.onnx",
            "decoder": f"*/decoder{suffix}.onnx",
            "joiner": f"*/joiner{suffix}.onnx",
            "tokens": "*/tokens.txt",
            "bpe_vocab": "*/unigram_500.vocab",
        }
    if kind in ("tone", "giga_ctc", "sensevoice"):
        return {"model": f"model{suffix}.onnx", "tokens": "tokens.txt"}
    prefix = {"base": "base-", "turbo": "turbo-", "cohere": "cohere-"}.get(kind, "")
    encoder = ".int8" if precision == "int8_encoder" else suffix
    files = {
        "encoder": f"{prefix}encoder{encoder}.onnx",
        "decoder": f"{prefix}decoder{suffix}.onnx",
        "tokens": "tokens.txt" if kind == "cohere" else f"{prefix}tokens.txt",
    }
    if kind in ("parakeet", "giga_rnnt"):
        files["joiner"] = f"joiner{suffix}.onnx"
    if kind in ("parakeet", "turbo") and precision == "fp32":
        files["weights"] = f"{prefix}encoder.weights"
    return files


def _download(repo: str, kind: str, precision: str) -> dict[str, str]:
    """Resolve recognizer arguments, including directories and external weights."""
    patterns = _files(kind, precision)
    root = Path(snapshot_download(repo, allow_patterns=list(patterns.values())))
    files = {}
    for key, pattern in patterns.items():
        path = next(root.glob(pattern), None)
        if path is None:
            raise FileNotFoundError(root / pattern)
        if key != "weights":
            files[key] = str(path.parent if key == "tokenizer" else path)
    return files


class SherpaASR:
    """Decode a single waveform with a published Sherpa export."""

    def __init__(
        self,
        repo: str,
        *,
        kind: str,
        language: str,
        precision: str,
        provider: str,
        num_threads: int,
        decoding_method: str,
        **generation: int,
    ):
        """Download the selected graphs and create the recognizer."""
        files = _download(repo, kind, precision)
        options = dict(files, provider=provider, num_threads=num_threads, decoding_method=decoding_method)
        self.qwen_language = {"en": "English", "ru": "Russian"}[language] if kind == "qwen" else None
        self.streaming = kind == "tone"
        if self.streaming:
            self.model = sherpa_onnx.OnlineRecognizer.from_t_one_ctc(**options)
        elif kind == "qwen":
            self.model = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(**options, **generation)
        elif kind == "cohere":
            self.model = sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(**options, language=language)
        elif kind == "canary":
            self.model = sherpa_onnx.OfflineRecognizer.from_nemo_canary(**options, src_lang=language, tgt_lang=language)
        elif kind == "giga_ctc":
            self.model = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(**options, feature_dim=64)
        elif kind == "sensevoice":
            self.model = sherpa_onnx.OfflineRecognizer.from_sense_voice(**options, language=language, use_itn=True)
        elif kind in ("base", "turbo"):
            self.model = sherpa_onnx.OfflineRecognizer.from_whisper(**options, language=language)
        elif kind == "vosk":
            self.model = sherpa_onnx.OfflineRecognizer.from_transducer(**options, modeling_unit="bpe")
        else:
            self.model = sherpa_onnx.OfflineRecognizer.from_transducer(**options, model_type="nemo_transducer")

    def transcribe(self, audio: np.ndarray) -> str:
        """Decode a 16 kHz clip or an 8 kHz clip for T-one."""
        stream = self.model.create_stream()
        if self.qwen_language:
            stream.set_option("language", self.qwen_language)
        if not self.streaming:
            stream.accept_waveform(16000, audio)
            self.model.decode_stream(stream)
            return str(stream.result.text)
        # T-one needs 300 ms of left padding and 660 ms of right padding.
        stream.accept_waveform(8000, np.pad(audio, (2400, 5280)))
        stream.input_finished()
        while self.model.is_ready(stream):
            self.model.decode_stream(stream)
        return str(self.model.get_result(stream))
