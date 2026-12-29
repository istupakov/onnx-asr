"""Align Whisper tokens to encoder frames using decoder cross-attention."""

import numpy as np
import numpy.typing as npt


def _dtw(cost: npt.NDArray[np.float32]) -> npt.NDArray[np.int64]:
    """Return the first frame visited for each token on the minimum-cost path."""
    tokens, frames = cost.shape
    previous = np.full(frames + 1, np.inf)
    previous[0] = 0
    trace = np.empty(cost.shape, dtype=np.int8)
    for i, row in enumerate(cost):
        # Subtract the cost of moving horizontally to compute each row with a running minimum.
        prefix = np.cumsum(row, dtype=np.float64)
        diagonal, up = previous[:-1], previous[1:]
        entry = np.minimum(diagonal, up)
        # Transformers always moves left when diagonal and up tie.
        entry[diagonal == up] = np.inf
        entry[1:] -= prefix[:-1]
        current = np.empty_like(previous)
        current[0] = np.inf
        current[1:] = prefix + np.minimum.accumulate(entry)

        left = current[:-1]
        trace[i] = np.where((diagonal < up) & (diagonal < left), 0, np.where((up < diagonal) & (up < left), 1, 2))
        previous = current

    starts = np.zeros(tokens, dtype=np.int64)
    j = frames - 1
    for i in range(tokens - 1, 0, -1):
        while j > 0 and trace[i, j] == 2:
            j -= 1
        starts[i] = j
        if j > 0 and trace[i, j] == 0:
            j -= 1
    return starts


def align_tokens(steps: list[npt.NDArray[np.float32]], samples: int, filter_width: int) -> list[float]:
    """Convert per-token cross-attention to start times in seconds."""
    if len(steps) <= 1:
        return [0.0] * len(steps)

    # Whisper uses a 160-sample hop and halves the frame count in the encoder.
    frames = max(1, ((samples + 159) // 160) // 2)
    attention = np.stack([step[:, :frames] for step in steps], axis=1).astype(np.float32, copy=False)
    weights = attention - attention.mean(axis=1, keepdims=True)
    weights /= np.maximum(attention.std(axis=1, keepdims=True), 1e-12)

    if filter_width <= 0 or filter_width % 2 == 0:
        msg = "median_filter_width must be a positive odd number."
        raise ValueError(msg)
    radius = filter_width // 2
    if radius and weights.shape[-1] > radius:
        padded = np.pad(weights, ((0, 0), (0, 0), (radius, radius)), mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(padded, filter_width, axis=-1)
        # Partition one head at a time so the temporary only holds that head's windows.
        for i, head in enumerate(windows):
            weights[i] = np.partition(head, radius, axis=-1)[..., radius]

    return [int(frame) * 0.02 for frame in _dtw(-weights.mean(axis=0))]
