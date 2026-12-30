"""Full-context TinyASR inference using the Rust library's C API."""

import ctypes
import gzip
import json
from ctypes import c_char_p, c_size_t, c_uint32, c_void_p
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download


class TinyAsrNative:
    """Share one INT4 model across recordings and decoding strategies."""

    def __init__(self, library: Path, repo: str, revision: str, model: str, threads: int):
        """Load the speech recognizer and Silero VAD from the same snapshot."""
        lib = self.lib = ctypes.CDLL(str(library))
        lib.tinyasr_load.argtypes = [c_char_p, c_size_t, c_char_p, c_size_t, c_char_p, c_size_t]
        lib.tinyasr_load.restype = c_void_p
        lib.tinyasr_set_threads.argtypes = [c_void_p, c_uint32]
        lib.tinyasr_free.argtypes = [c_void_p]
        lib.tinyasr_file_new.argtypes = [c_void_p, c_char_p, c_uint32, c_char_p, c_size_t]
        lib.tinyasr_file_new.restype = c_void_p
        lib.tinyasr_file_push.argtypes = [c_void_p, c_void_p, c_size_t]
        lib.tinyasr_file_finish.argtypes = [c_void_p]
        lib.tinyasr_file_next.argtypes = [c_void_p]
        lib.tinyasr_file_next.restype = c_char_p
        lib.tinyasr_file_free.argtypes = [c_void_p]
        for func in (
            lib.tinyasr_set_threads,
            lib.tinyasr_free,
            lib.tinyasr_file_push,
            lib.tinyasr_file_finish,
            lib.tinyasr_file_free,
        ):
            func.restype = None

        files = [f"models/{model}.tzf.gz", "models/silero_vad.onnx.gz"]
        root = Path(snapshot_download(repo, revision=revision, allow_patterns=files))
        asr, vad = (gzip.decompress((root / name).read_bytes()) for name in files)
        self.error = ctypes.create_string_buffer(1024)
        self.model = lib.tinyasr_load(asr, len(asr), vad, len(vad), self.error, len(self.error))
        if not self.model:
            raise RuntimeError(self.error.value.decode())
        lib.tinyasr_set_threads(self.model, threads)

    def close(self) -> None:
        """Release both models after the last variant."""
        self.lib.tinyasr_free(self.model)
        self.model = None

    def transcribe(self, audio: np.ndarray, *, language: str, beam: int) -> str:
        """Recognize one 16 kHz mono recording with a fresh file decoder."""
        lib = self.lib
        stream = lib.tinyasr_file_new(self.model, language.encode(), beam, self.error, len(self.error))
        if not stream:
            raise RuntimeError(self.error.value.decode())
        try:
            samples = np.ascontiguousarray(audio, dtype=np.float32)
            lib.tinyasr_file_push(stream, samples.ctypes.data, samples.size)
            lib.tinyasr_file_finish(stream)
            words: list[str] = []
            while piece := lib.tinyasr_file_next(stream):
                words.extend(word["text"] for word in json.loads(piece))
            return " ".join(words).strip()
        finally:
            lib.tinyasr_file_free(stream)
