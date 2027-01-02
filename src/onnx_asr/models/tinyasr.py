"""Full-context TinyASR inference for Zipformer and Zapformer with greedy RNN-T or TDT decoding."""

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import compress
from typing import NotRequired

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import AsrConfig, TimestampedResult, _AsrWithTransducerDecoding, _concat_batch
from onnx_asr.onnx import OnnxSessionOptions, create_onnx_session
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import LanguageNotSupportedError, is_float32_array, is_int64_array


class _TinyAsrConfig(AsrConfig):
    language_slots: dict[str, int]
    shared_vocab_size: int
    language_vocab_size: int
    first_block_all: NotRequired[bool]
    language_characters: NotRequired[dict[str, str]]
    context_size: int
    joiner_hidden_size: int
    decoder_hidden_size: int
    blank_idx: int
    eou_idx: int
    subsampling_factor: int
    max_tokens_per_step: int


def _language_masks(tokens: list[str], config: _TinyAsrConfig) -> npt.NDArray[np.bool_]:
    """Mask foreign vocabulary blocks and pieces containing another language's exclusive characters."""
    languages = config["language_slots"]
    shared = config["shared_vocab_size"]
    block_size = config["language_vocab_size"]
    characters = config.get("language_characters", {})
    reserved = set("".join(characters.values()))
    masks = np.ones((len(languages), len(tokens)), dtype=np.bool_)
    masks[:, : shared + (block_size if config.get("first_block_all", True) else 0)] = False
    for code, i in languages.items():
        mask = masks[i]
        start = shared + i * block_size
        mask[start : start + block_size] = False
        forbidden = reserved.difference(characters.get(code, ""))
        if forbidden:
            for j, piece in enumerate(tokens):
                if not forbidden.isdisjoint(piece):
                    mask[j] = True
    return masks


def _token_context(tokens: list[int], size: int, blank: int) -> list[int]:
    """Prepend one start blank and use zero embeddings for any earlier positions."""
    if len(tokens) >= size:
        return tokens[-size:]
    return [-1] * (size - len(tokens) - 1) + [blank, *tokens]


@dataclass
class _State:
    mask: npt.NDArray[np.bool_]
    lstm: tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]] | None = None
    prediction: npt.NDArray[np.float32] | None = None


class TinyAsr(_AsrWithTransducerDecoding[_State]):
    """TinyASR with a language-conditioned encoder and an optional recurrent prediction network."""

    config: _TinyAsrConfig
    _preprocessor_name = "kaldi_vosk"

    def __init__(  # noqa: D107
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        hidden = self.config["decoder_hidden_size"]
        self._state_shape = (1, 1, hidden) if hidden else None
        self._encoder = create_onnx_session(
            model_files.paths["encoder"], onnx_options, transform_shapes=self._encoder_shapes
        )
        self._decoder = create_onnx_session(
            model_files.paths["decoder"], self.decoder_config, transform_shapes=self._decoder_shapes
        )
        self._joiner = create_onnx_session(
            model_files.paths["joiner"], self.decoder_config, transform_shapes=self._joiner_shapes
        )
        self._blank_idx = self.config["blank_idx"]
        tokens = json.loads(model_files.paths["tokens"].read_text(encoding="utf-8"))
        self._vocab = {i: token.replace("▁", " ") for i, token in enumerate(tokens)}
        self._vocab_size = len(tokens)
        self._masks = _language_masks(tokens, self.config)

    @staticmethod
    def _encoder_shapes(batch: int, waveform_len_ms: int) -> str:
        # Kaldi rounds to the nearest 10 ms. The 100 ms ASR minimum gives ten frames.
        frames = max(10, (waveform_len_ms + 5) // 10)
        return f"features:{batch}x{frames}x80,features_lens:{batch},language_id:{batch}"

    def _decoder_shapes(self, batch: int, point: str, **_kwargs: int) -> str:
        batch = 1 if point == "min" else batch
        shapes = f"tokens:{batch}x{self.config['context_size']}"
        if hidden := self.config["decoder_hidden_size"]:
            state = f"1x{batch}x{hidden}"
            shapes += f",h:{state},c:{state}"
        return shapes

    def _joiner_shapes(self, batch: int, point: str, **_kwargs: int) -> str:
        batch = 1 if point == "min" else batch
        dim = self.config["joiner_hidden_size"]
        return f"encoder_out:{batch}x{dim},decoder_out:{batch}x{dim}"

    @property
    def _subsampling_factor(self) -> int:
        return self.config["subsampling_factor"]

    @property
    def _max_tokens_per_step(self) -> int:
        return self.config["max_tokens_per_step"]

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Select one language for this batch and report it with each result."""
        languages = self.config["language_slots"]
        language = kwargs.get("language")
        if language is None:
            if len(languages) != 1:
                msg = f"TinyASR requires a language. Supported codes: {', '.join(languages)}."
                raise ValueError(msg)
            language = next(iter(languages))
        code = str(language).strip().lower()
        if code not in languages:
            raise LanguageNotSupportedError(code, sorted(languages))
        kwargs["language_id"] = languages[code]
        for result in super().recognize_batch(waveforms, waveforms_len, **kwargs):
            result.metadata = {"language": code}
            yield result

    def _encode(
        self, features: npt.NDArray[np.float32], features_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        inputs = {
            "features": features,
            "features_lens": features_lens,
            "language_id": np.full(len(features), kwargs["language_id"], dtype=np.int64),
        }
        frames, lengths = self._encoder.run(["encoder_out", "encoder_out_lens"], inputs)
        assert is_float32_array(frames)
        assert is_int64_array(lengths)
        return frames, lengths

    def _create_state(self, **kwargs: object | None) -> _State:
        lang = kwargs["language_id"]
        assert isinstance(lang, int)
        state = _State(self._masks[lang])
        if self._state_shape is not None:
            zeros = np.zeros(self._state_shape, dtype=np.float32)
            state.lstm = (zeros, zeros)
        return state

    def _predict(self, tokens: list[list[int]], states: list[_State]) -> None:
        pending = [i for i, state in enumerate(states) if state.prediction is None]
        if not pending:
            return
        size = self.config["context_size"]
        contexts = [_token_context(tokens[i], size, self._blank_idx) for i in pending]
        inputs: dict[str, npt.NDArray[np.int64] | npt.NDArray[np.float32]] = {
            "tokens": np.asarray(contexts, dtype=np.int64)
        }
        if self._state_shape is None:
            (prediction,) = self._decoder.run(["decoder_out"], inputs)
        else:
            recurrent = [state for i in pending if (state := states[i].lstm) is not None]
            inputs["h"] = _concat_batch([h for h, _ in recurrent], axis=1)
            inputs["c"] = _concat_batch([c for _, c in recurrent], axis=1)
            prediction, h, c = self._decoder.run(["decoder_out", "h_out", "c_out"], inputs)
            assert is_float32_array(h)
            assert is_float32_array(c)
            for row, i in enumerate(pending):
                states[i].lstm = h[:, row : row + 1], c[:, row : row + 1]
        assert is_float32_array(prediction)
        for row, i in enumerate(pending):
            states[i].prediction = prediction[row : row + 1]

    def _decode(
        self, tokens: list[list[int]], states: list[_State], encoder_out: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], list[int] | None, list[_State]]:
        self._predict(tokens, states)
        decoder_out = _concat_batch([s.prediction for s in states if s.prediction is not None])
        logits, *outputs = self._joiner.run(None, {"encoder_out": encoder_out, "decoder_out": decoder_out})
        assert is_float32_array(logits)
        logits[:, states[0].mask] = -np.inf
        steps = None
        if outputs:
            (durations,) = outputs
            assert is_float32_array(durations)
            durations[logits.argmax(axis=1) == self._blank_idx, 0] = -np.inf
            steps = durations.argmax(axis=1).tolist()
        # The base loop retains the cached state on blank and commits a fresh one on emission.
        return logits, steps, [_State(s.mask, s.lstm) for s in states]

    def _decode_text(self, tokens: list[str]) -> str:
        return "".join(tokens).strip()

    def _decoding(
        self, encoder_out: npt.NDArray[np.float32], encoder_out_lens: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[tuple[Iterable[int], Iterable[int], Iterable[float] | None, Iterable[int]]]:
        # EOU participates in prediction, but has no corresponding text or timestamps.
        for ids, starts, scores, ends in super()._decoding(encoder_out, encoder_out_lens, **kwargs):
            keep = [token != self.config["eou_idx"] for token in ids]
            yield (
                list(compress(ids, keep)),
                list(compress(starts, keep)),
                None if scores is None else list(compress(scores, keep)),
                list(compress(ends, keep)),
            )
