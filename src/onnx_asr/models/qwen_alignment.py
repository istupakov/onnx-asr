"""Qwen3 forced alignment of ASR tokens against log-Mel features."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from itertools import pairwise
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import numpy.typing as npt

from onnx_asr.utils import is_int64_array

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

_Group = tuple[int, int, str]
_Times = tuple[list[float], list[float]] | tuple[None, None]

_CJK = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002a6df\U0002a700-\U0002b73f"
    r"\U0002b740-\U0002b81f\U0002b820-\U0002ceaf]"
)
_CONTRACTION = re.compile(r"'(?:s|t|re|ve|m|ll|d)", re.IGNORECASE)


def _groups(tokens: list[str]) -> list[_Group]:
    """Return inclusive ASR token spans and cleaned words using Qwen's default segmentation."""
    groups: list[_Group] = []
    word: list[str] = []
    first = last = start = 0
    for i, token in enumerate(tokens):
        # Empty UTF-8 fragments belong to the next completed character.
        for ch in token:
            ideograph = _CJK.fullmatch(ch)
            if ch.isspace() or ideograph:
                if word:
                    groups.append((first, last, "".join(word)))
                    word.clear()
                if ideograph:
                    groups.append((start, i, ch))
            elif ch.isalnum() or ch == "'":
                if not word:
                    first = start
                word.append(ch)
                last = i
            start = i
        if token:
            start = i + 1
    if word:
        groups.append((first, last, "".join(word)))
    return groups


def _pieces(word: str) -> Iterator[str]:
    """Apply Qwen's pre-tokenization to cleaned words containing letters, numbers and apostrophes."""
    text = unicodedata.normalize("NFC", word)
    i = 0
    while i < len(text):
        j = i + 1
        if match := _CONTRACTION.match(text, i):
            j = match.end()
        elif text.startswith("''", i):
            while j < len(text) and text[j] == "'":
                j += 1
        elif text[i].isalpha() or text[i] == "'":
            while j < len(text) and text[j].isalpha():
                j += 1
        yield text[i:j]
        i = j


class _QwenTokenizer:
    def __init__(self, vocab: dict[int, bytes]):
        # Qwen numbers merged tokens in BPE priority order after the 256 single bytes.
        self._ranks = {token: index for index, token in vocab.items()}

    def _encode(self, data: bytes) -> list[int]:
        if (index := self._ranks.get(data)) is not None:
            return [index]

        parts = [bytes([byte]) for byte in data]
        missing = len(self._ranks)
        while len(parts) > 1:
            rank, i = min((self._ranks.get(a + b, missing), i) for i, (a, b) in enumerate(pairwise(parts)))
            if rank == missing:
                break
            parts[i : i + 2] = [parts[i] + parts[i + 1]]
        return [self._ranks[part] for part in parts]

    def encode(self, word: str) -> list[int]:
        """Encode one cleaned alignment word without a leading space or special tokens."""
        return [index for piece in _pieces(word) for index in self._encode(piece.encode())]


def _fix_timestamps(ms: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Keep Qwen's earliest longest nondecreasing subsequence and repair the gaps in milliseconds."""
    if np.all(ms[:-1] <= ms[1:]):
        return ms

    lengths = np.ones(len(ms), dtype=np.int64)
    parent = np.full(len(ms), -1, dtype=np.int64)
    for i in range(1, len(ms)):
        # argmax picks the first valid predecessor in a tie, as in the reference implementation.
        candidates = np.where(ms[:i] <= ms[i], lengths[:i], 0)
        j = candidates.argmax()
        if candidates[j]:
            parent[i] = j
            lengths[i] += candidates[j]

    fixed = ms.copy()
    right = int(lengths.argmax())
    fixed[right + 1 :] = ms[right]
    while parent[right] >= 0:
        left = int(parent[right])
        gap = right - left - 1
        if gap > 2:
            step = (ms[right] - ms[left]) / (gap + 1)
            fixed[left + 1 : right] = ms[left] + step * np.arange(1, gap + 1)
        elif gap:
            fixed[left + 1] = ms[left]
            if gap == 2:
                fixed[right - 1] = ms[right]
        right = left
    fixed[:right] = ms[right]
    return fixed


def _token_times(groups: list[_Group], size: int, ms: npt.NDArray[np.int64]) -> _Times:
    if not groups:
        return None, None
    intervals = _fix_timestamps(ms).reshape(-1, 2) / 1000
    first, last, _ = zip(*groups, strict=True)
    positions = np.arange(size)
    # A token may span several words. Attach punctuation in gaps to the preceding word.
    right = np.maximum(0, np.searchsorted(first, positions, side="right") - 1)
    left = np.minimum(right, np.searchsorted(last, positions))
    return intervals[left, 0].tolist(), intervals[right, 1].tolist()


class QwenAlignmentConfig(TypedDict):
    """Forced aligner settings from alignment.json."""

    audio_start_token_id: int
    audio_end_token_id: int
    timestamp_token_id: int
    pad_token_id: int
    timestamp_segment_time: int
    max_sequence_length: int
    max_audio_samples: int


class QwenAlignment:
    """Align a batch of transcripts while preserving the original ASR token positions."""

    def __init__(self, session: InferenceSession, settings: QwenAlignmentConfig, vocab: dict[int, bytes]):
        """Use the alignment session and the ASR byte vocabulary."""
        self._prefix = [settings["audio_start_token_id"], settings["audio_end_token_id"]]
        self._timestamp: int = settings["timestamp_token_id"]
        self._pad: int = settings["pad_token_id"]
        self._step_ms: int = settings["timestamp_segment_time"]
        self._max_sequence: int = settings["max_sequence_length"]
        self._tokenizer = _QwenTokenizer(vocab)
        self._session = session

    def _prompt(self, groups: list[_Group]) -> list[int]:
        ids = self._prefix.copy()
        for _, _, word in groups:
            ids.extend(self._tokenizer.encode(word))
            ids.extend((self._timestamp, self._timestamp))
        return ids

    def align(
        self,
        features: npt.NDArray[np.float32],
        features_lens: npt.NDArray[np.int64],
        tokens: list[list[str]],
    ) -> list[_Times]:
        """Return token starts and ends in seconds, or no intervals for transcripts without words."""
        if features.shape[0] != len(tokens) or len(features_lens) != len(tokens):
            msg = "Qwen alignment requires one transcript and feature length per recording"
            raise ValueError(msg)

        groups = [_groups(row) for row in tokens]
        if not any(groups):
            return [(None, None)] * len(tokens)

        prompts = [self._prompt(row) for row in groups]
        ids = np.full((len(prompts), max(map(len, prompts))), self._pad, dtype=np.int64)
        for i, prompt in enumerate(prompts):
            # Each 100-frame CNN window contributes 13 audio tokens, including a rounded-up tail.
            full, tail = divmod(int(features_lens[i]), 100)
            if full * 13 + (tail + 7) // 8 + len(prompt) > self._max_sequence:
                msg = "Qwen alignment exceeds the context window. Use with_vad() to split the recording."
                raise ValueError(msg)
            ids[i, : len(prompt)] = prompt

        (output,) = self._session.run(
            ["timestamp_ids"], {"features": features, "features_lens": features_lens, "input_ids": ids}
        )
        assert is_int64_array(output)
        markers = ids[:, 2:] == self._timestamp
        return [
            _token_times(row, len(tokens[i]), output[i, markers[i]] * self._step_ms) for i, row in enumerate(groups)
        ]
