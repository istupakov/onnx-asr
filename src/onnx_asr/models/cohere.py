"""Cohere Transcribe 2 model implementation."""

from collections.abc import Callable, Iterator
from functools import cached_property
from pathlib import Path

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import TimestampedResult
from onnx_asr.models.cohere_alignment import CohereAlignment
from onnx_asr.models.nemo import _ConformerAED, _NemoConfig
from onnx_asr.onnx import OnnxSessionOptions
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.utils import LanguageNotSupportedError, decode_utf8


class _CohereConfig(_NemoConfig):
    language_slots: dict[str, int]


class CohereTranscribe(_ConformerAED):
    """Cohere Transcribe 2 and Nano."""

    config: _CohereConfig

    def __init__(
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        """Initialize the transcriber and defer loading the alignment tables."""
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._alignment_path = model_files["alignment"]

    @cached_property
    def _alignment(self) -> CohereAlignment:
        return CohereAlignment(self._alignment_path, self._subsampling_factor)

    def _get_supported_languages(self) -> tuple[str, ...]:
        return tuple(sorted(self.config["language_slots"]))

    @cached_property
    def _pieces(self) -> dict[int, bytes]:
        return {
            i: bytes.fromhex(piece[3:5]) if piece.startswith("<0x") and len(piece) == 6 else piece.encode()
            for i, piece in self._vocab.items()
            if not piece.startswith("<|") and piece not in ("<unk>", "<pad>")
        }

    def _get_prompt(self, language: str | None, *, verbatim: bool) -> list[int]:
        languages = self.config["language_slots"]
        if language is not None and language not in languages:
            raise LanguageNotSupportedError(language, sorted(languages))

        return [
            self._tokens[" "],
            self._tokens["<|startofcontext|>"],
            self._tokens["<|startoftranscript|>"],
            self._tokens["<|pnc|>"],
            self._tokens["<|verbatim|>" if verbatim else "<|clean|>"],
            languages[language] if language is not None else self._tokens["<|unklang|>"],
        ]

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Transcribe with an explicit language or automatic language detection."""
        language = str(code) if (code := kwargs.get("language")) is not None else None
        verbatim = kwargs.get("verbatim") is not False
        prompt = self._get_prompt(language, verbatim=verbatim)
        self._check_audio_duration(waveforms_len)
        alignment = self._alignment if kwargs.get("need_timestamps") else None
        outputs = ("alignment_logits", "word_boundary_logits") if alignment else ()
        features, lengths = self._preprocessor(waveforms, waveforms_len)
        embeddings, mask, *extra = self._encode(features, lengths, outputs)
        if alignment:
            logits, boundaries = (value.numpy() for value in extra)

        pieces: list[list[bytes]] = [[] for _ in waveforms_len]
        logprobs: list[list[float]] = [[] for _ in waveforms_len]
        need_logprobs = kwargs.get("need_logprobs")
        for i, token, logprob in self._generate(embeddings, mask, prompt):
            if token in self._pieces:
                pieces[i].append(self._pieces[token])
                if need_logprobs:
                    logprobs[i].append(logprob)

        for i, (row, probs) in enumerate(zip(pieces, logprobs, strict=True)):
            tokens = decode_utf8(row)
            starts = ends = None
            if alignment:
                length = int(lengths[i])
                frames = (length - 1) // self._subsampling_factor + 1
                starts, ends = alignment.align(tokens, language, logits[i, :frames], boundaries[i, :length])
            yield TimestampedResult(
                "".join(tokens).strip(),
                timestamps=starts,
                end_timestamps=ends,
                tokens=tokens,
                logprobs=probs if need_logprobs else None,
                metadata={"language": language} if language is not None else None,
            )
