"""SenseVoice CTC model implementation."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NotRequired

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import AsrConfig, TimestampedResult, _AsrWithVocab, _ctc_decode
from onnx_asr.onnx import OnnxSessionOptions, create_onnx_session
from onnx_asr.preprocessors.preprocessor import Preprocessor, ScaledPreprocessor
from onnx_asr.utils import LanguageNotSupportedError, is_float32_array, is_int64_array

_PROMPTS = ("language", "emotion", "event", "textnorm")


class _SenseVoiceConfig(AsrConfig):
    features_size: NotRequired[int]
    subsampling_factor: int
    language_slots: dict[str, int]
    default_language: NotRequired[str]
    textnorm: dict[str, int]


class SenseVoice(_AsrWithVocab):
    """SenseVoice model with per-recording prompts and frame-level top-1 predictions."""

    config: _SenseVoiceConfig

    def __init__(  # noqa: D107
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._languages = self.config["language_slots"].copy()
        self._languages.pop("nospeech", None)
        self._textnorm = self.config["textnorm"]
        self._preprocessor = ScaledPreprocessor(self._preprocessor, 32768.0)
        self._model = create_onnx_session(model_files["model"], onnx_options, transform_shapes=self._encoder_shapes)

    def _encoder_shapes(self, batch: int, waveform_len_ms: int) -> str:
        # Kaldi keeps only complete 25 ms windows with a 10 ms step.
        frames = max(1, 1 + (waveform_len_ms - 25) // 10)
        size = self.config.get("features_size", 80)
        return f"features:{batch}x{frames}x{size},features_lens:{batch},language:{batch},textnorm:{batch}"

    @property
    def _preprocessor_name(self) -> str:
        return "kaldi_hamming"

    @property
    def _subsampling_factor(self) -> int:
        return self.config["subsampling_factor"]

    def _get_supported_languages(self) -> tuple[str, ...]:
        return tuple(sorted(self._languages.keys() - {"auto"}))

    def _metadata(self, prompts: npt.NDArray[np.int64]) -> dict[str, str]:
        metadata = {}
        for key, token_id in zip(_PROMPTS, prompts, strict=True):
            token = self._vocab[token_id]
            if token.startswith("<|") and token.endswith("|>") and token != "<|nospeech|>":
                metadata[key] = token[2:-2].lower()
        return metadata

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Decode the four prompt positions separately from the speech frames."""
        self._check_audio_duration(waveforms_len)
        language = kwargs.get("language")
        if language is None:
            language = self.config.get("default_language", "auto")
        if not isinstance(language, str) or language not in self._languages:
            raise LanguageNotSupportedError(str(language), sorted(self._languages))
        textnorm = "woitn" if kwargs.get("itn") is False else "withitn"
        features, lengths = self._preprocessor(waveforms, waveforms_len)
        tokens, scores, output_lengths = self._model.run(
            ["token_ids", "token_logprobs", "logprobs_lens"],
            {
                "features": features,
                "features_lens": lengths,
                "language": np.full(lengths.shape, self._languages[language], dtype=np.int64),
                "textnorm": np.full(lengths.shape, self._textnorm[textnorm], dtype=np.int64),
            },
        )
        assert is_int64_array(tokens)
        assert is_float32_array(scores)
        assert is_int64_array(output_lengths)
        n = len(_PROMPTS)
        decoded = _ctc_decode(tokens[:, n:], scores[:, n:], output_lengths - n, self._blank_idx)
        for prompts, result in zip(tokens[:, :n], decoded, strict=True):
            yield self._decode_tokens(*result, metadata=self._metadata(prompts))
