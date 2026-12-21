"""Cohere word alignment from CTC and word boundary logits."""

import json
import re
import unicodedata as ud
from itertools import pairwise
from pathlib import Path

import numpy as np
import numpy.typing as npt

from onnx_asr.models.ctc_alignment import align_tokens

_CJK = re.compile(
    r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f"
    r"\U00020000-\U0002a6df\U0002a700-\U0002b73f\U0002b740-\U0002b81f\U0002b820-\U0002ceaf\U0002f800-\U0002fa1f]"
)


def _groups(tokens: list[str], language: str | None) -> list[tuple[int, str]]:
    separate = language in ("zh", "ja")
    if language is None:
        letters = [ch for token in tokens for ch in token if ch.isalpha()]
        separate = 2 * sum(_CJK.match(ch) is not None for ch in letters) > len(letters)
    groups: list[tuple[int, str]] = []
    start = 0
    for i, token in enumerate(tokens):
        # Empty UTF-8 fragments belong to the character completed by the next token.
        if not token:
            continue
        if separate or not groups or token.startswith(" "):
            groups.append((start, token.removeprefix(" ")))
        else:
            first, word = groups[-1]
            groups[-1] = first, word + token
        start = i + 1
    return groups


def _normalize_word(word: str) -> str:
    text = ud.normalize("NFKC", word).casefold()

    def numeric(c: str) -> bool:
        return ud.category(c) in ("Nd", "No")

    clean = []
    for i, ch in enumerate(text):
        if ch in ".\u066b" and 0 < i < len(text) - 1 and numeric(text[i - 1]) and numeric(text[i + 1]):
            clean.append(".")
        elif ch.isspace():
            clean.append(" ")
        elif ud.category(ch)[0] not in "CPS":
            clean.append(ch)
    return " ".join("".join(clean).split())


class CohereAlignment:
    """Map decoder tokens to word intervals using the encoder's alignment heads."""

    def __init__(self, path: Path, subsampling_factor: int):
        """Read the alignment vocabulary, BPE merges and boundary parameters."""
        config = json.loads(path.read_text(encoding="utf-8"))
        self.subsampling_factor = subsampling_factor
        self.vocab: dict[str, int] = config["vocab"]
        self.ranks = {(a, b): i for i, (a, b) in enumerate(config["merges"])}
        self.blank: int = config["blank_id"]
        self.radius: int = config["word_boundary_window_frames"]
        self.cost: float = config["word_boundary_penalty"]
        self.duration: int = config["word_boundary_min_duration_frames"]

    def _labels(self, word: str) -> list[int]:
        text = _normalize_word(word)
        parts = []
        for ch in "▁" + text.replace(" ", "▁"):
            if ch in self.vocab:
                parts.append(ch)
            else:
                parts.extend(f"<0x{v:02X}>" for v in ch.encode())
        missing = len(self.ranks)
        while len(parts) > 1:
            rank, i = min((self.ranks.get(pair, missing), i) for i, pair in enumerate(pairwise(parts)))
            if rank == missing:
                break
            parts[i : i + 2] = [parts[i] + parts[i + 1]]
        return [self.vocab[p] for p in parts if self.vocab[p] != self.blank]

    def _refine(
        self, anchors: npt.NDArray[np.int64], boundary: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.int64] | None:
        # Optimize alternating starts and ends, subject to non-overlap and minimum duration.
        logp = -np.logaddexp(0.0, -boundary).astype(np.float64)
        logp = np.vstack([logp, logp[-1]])
        trace = []
        prev_grid = np.empty(0, dtype=np.int64)
        prev = np.empty(0, dtype=np.float64)
        for j, center in enumerate(map(int, anchors.ravel())):
            grid = np.arange(max(0, center - self.radius), min(len(logp), center + self.radius + 1))
            is_end = j % 2
            value = logp[grid, is_end] - self.cost * np.abs(grid - center)
            if j:
                # Break ties in favor of the latest feasible predecessor.
                # For each possible cutoff, keep the best score and its frame index.
                best = np.maximum.accumulate(prev)
                back = np.maximum.accumulate(np.where(prev == best, np.arange(len(prev)), 0))
                limit = grid - (self.duration if is_end else 0)
                last_allowed = np.searchsorted(prev_grid, limit, side="right") - 1
                value += np.where(last_allowed >= 0, best[last_allowed], -np.inf)
                trace.append((prev_grid, back[last_allowed]))
            if not np.isfinite(value).any():
                return None
            prev_grid, prev = grid, value

        k = int(prev.argmax())
        path = [prev_grid[k]]
        for grid, back in reversed(trace):
            k = back[k]
            path.append(grid[k])
        return np.array(path[::-1]).reshape(-1, 2)

    def align(
        self,
        tokens: list[str],
        language: str | None,
        logits: npt.NDArray[np.float32],
        boundary: npt.NDArray[np.float32],
    ) -> tuple[list[float], list[float]] | tuple[None, None]:
        """Return one interval per decoder token in seconds, or no alignment."""
        first, ids, offsets = [], [], [0]
        for pos, word in _groups(tokens, language):
            if ids_for_word := self._labels(word):
                first.append(pos)
                ids.extend(ids_for_word)
                offsets.append(len(ids))

        required = len(ids) + sum(a == b for a, b in pairwise(ids))
        if not ids or not len(boundary) or required > 2 * len(logits):
            return None, None
        # Repeat frames once if adjacent equal labels or a long transcript need extra steps.
        factor = 2 if required > len(logits) else 1
        if factor == 2:
            logits = np.repeat(logits, 2, axis=0)
        # Each Viterbi path uses every frame once, so log-softmax adds the same total to all paths.
        starts, ends = align_tokens(logits, ids, self.blank)
        if starts is None or ends is None:
            return None, None

        anchors = np.array([(starts[i], ends[j - 1]) for i, j in pairwise(offsets)], dtype=np.int64)
        anchors *= self.subsampling_factor // factor
        intervals = self._refine(anchors, boundary)
        if intervals is None:
            intervals = np.minimum(anchors, len(boundary))

        # Attach punctuation without labels to the preceding word, or the first word at the start.
        owners = np.maximum(0, np.searchsorted(first, np.arange(len(tokens)), side="right") - 1)
        times = intervals[owners] / 100
        return times[:, 0].tolist(), times[:, 1].tolist()
