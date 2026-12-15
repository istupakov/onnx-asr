"""CTC forced alignment using the Viterbi algorithm."""

import numpy as np
import numpy.typing as npt


def align_tokens(
    logprobs: npt.NDArray[np.float32], ids: list[int], blank: int
) -> tuple[list[int], list[int]] | tuple[None, None]:
    """Return half-open frame intervals, or no timestamps if the transcript cannot fit."""
    if not ids:
        return [], []
    if len(logprobs) < len(ids):
        return None, None

    labels = np.full(len(ids) * 2 + 1, blank, dtype=np.int64)
    labels[1::2] = ids
    frames = len(logprobs)
    states = len(labels)
    # A transition over a blank is legal only between different tokens.
    skip = np.zeros(states, bool)
    skip[2:] = labels[2:] != labels[:-2]
    scores = np.full(states, -np.inf, dtype=np.float32)
    scores[:2] = logprobs[0, labels[:2]]
    steps = np.zeros((frames, states), np.uint8)
    candidates = np.full((3, states), -np.inf, dtype=np.float32)
    for t in range(1, frames):
        candidates[0] = scores
        candidates[1, 1:] = scores[:-1]
        candidates[2, 2:] = scores[:-2]
        candidates[2, ~skip] = -np.inf
        candidates += logprobs[t, labels]
        steps[t] = candidates.argmax(axis=0)
        scores = candidates.max(axis=0)
    state = states - 2 + int(scores[-2:].argmax())
    if not np.isfinite(scores[state]):
        return None, None
    path = np.empty(frames, dtype=np.int64)
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state -= int(steps[t, state])
    bounds = np.searchsorted(path, np.arange(1, states))
    return bounds[::2].tolist(), bounds[1::2].tolist()
