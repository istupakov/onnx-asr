from unittest.mock import Mock

import numpy as np
import pytest

from onnx_asr.models.nemo import NemoConformerCtc, NemoConformerRnnt, NemoConformerTdt


@pytest.fixture
def ctc() -> NemoConformerCtc:
    model = NemoConformerCtc.__new__(NemoConformerCtc)
    model.config = {}
    model._vocab = {0: "<blk>", 1: "a", 2: " b"}
    model._vocab_size = 3
    model._blank_idx = 0
    return model


@pytest.mark.parametrize(
    ("labels", "length", "tokens", "starts", "ends"),
    [
        ([0, 1, 1, 0, 1, 2, 2, 0], 8, [1, 1, 2], [1, 4, 5], [3, 5, 7]),
        ([1, 1, 2, 2], 4, [1, 2], [0, 2], [2, 4]),
        ([1, 1, 1, 1], 2, [1], [0], [2]),
        ([1, 1, 2, 2], 2, [1], [0], [2]),
        ([0, 0, 1, 1], 2, [], [], []),
        ([1, 1, 1, 1], 0, [], [], []),
        ([1], 1, [1], [0], [1]),
        ([0], 1, [], [], []),
    ],
    ids=[
        "repeats-and-blanks",
        "adjacent-labels",
        "same-padding",
        "different-padding",
        "blank",
        "empty",
        "one-token",
        "one-blank",
    ],
)
def test_ctc_token_intervals(
    ctc: NemoConformerCtc, labels: list[int], length: int, tokens: list[int], starts: list[int], ends: list[int]
) -> None:
    encoder_out = np.eye(3, dtype=np.float32)[[labels]]

    ids, indices, _, end_indices = next(ctc._decoding(encoder_out, np.array([length])))

    np.testing.assert_array_equal(ids, tokens)
    np.testing.assert_array_equal(indices, starts)
    np.testing.assert_array_equal(end_indices, ends)


def test_ctc_intervals_respect_batch_lengths(ctc: NemoConformerCtc) -> None:
    labels = [[1, 1, 0, 2, 2, 0], [2, 2, 2, 2, 2, 2], [0, 0, 1, 1, 1, 1]]
    encoder_out = np.eye(3, dtype=np.float32)[labels]
    expected = [([1, 2], [0, 3], [2, 5]), ([2], [0], [3]), ([], [], [])]

    results = list(ctc._decoding(encoder_out, np.array([6, 3, 2])))

    for (ids, starts, _, ends), (expected_ids, expected_starts, expected_ends) in zip(results, expected, strict=True):
        np.testing.assert_array_equal(ids, expected_ids)
        np.testing.assert_array_equal(starts, expected_starts)
        np.testing.assert_array_equal(ends, expected_ends)


def test_ctc_intervals_in_seconds_preserve_logprobs(ctc: NemoConformerCtc) -> None:
    labels = [0, 1, 1, 0, 2, 2, 0]
    scores = np.array([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7], dtype=np.float32)
    encoder_out = np.full((1, len(labels), 3), -10.0, dtype=np.float32)
    encoder_out[0, np.arange(len(labels)), labels] = scores

    result = ctc._decode_tokens(*next(ctc._decoding(encoder_out, np.array([len(labels)]))))

    assert result.text == "a b"
    assert result.tokens == ["a", " b"]
    assert result.timestamps == pytest.approx([0.08, 0.32])
    assert result.end_timestamps == pytest.approx([0.24, 0.48])
    assert result.logprobs == pytest.approx([-0.5, -1.1])


@pytest.mark.parametrize(
    ("script", "length", "max_tokens", "tokens", "starts", "ends"),
    [
        ([(1, 0), (2, 2), (0, 2), (1, 1)], 5, 10, [1, 2, 1], [0, 0, 4], [0, 2, 5]),
        ([(1, 0), (2, 0), (0, 2), (1, 3)], 5, 2, [1, 2, 1], [0, 0, 3], [0, 0, 6]),
        ([(0, 2)], 2, 10, [], [], []),
        ([], 0, 10, [], [], []),
    ],
    ids=["zero-duration-and-blank-gap", "token-limit-and-final-overshoot", "blank-only", "empty"],
)
@pytest.mark.parametrize("need_logprobs", [False, True])
def test_tdt_token_intervals(
    monkeypatch: pytest.MonkeyPatch,
    script: list[tuple[int, int]],
    length: int,
    max_tokens: int,
    tokens: list[int],
    starts: list[int],
    ends: list[int],
    need_logprobs: bool,
) -> None:
    model = NemoConformerTdt.__new__(NemoConformerTdt)
    model.clamp_encoder_out_lens = False
    model.config = {"max_tokens_per_step": max_tokens}
    model._vocab_size = 3
    model._blank_idx = 0
    model._vocab = {0: "<blk>", 1: "a", 2: " b"}
    decoder = Mock(side_effect=[(np.eye(3, dtype=np.float32)[[token]], [step], [None]) for token, step in script])
    monkeypatch.setattr(model, "_create_state", lambda **_: None)
    monkeypatch.setattr(model, "_decode", decoder)

    decoded = next(
        model._decoding(np.zeros((1, length, 1), dtype=np.float32), np.array([length]), need_logprobs=need_logprobs)
    )
    ids, indices, logprobs, end_indices = decoded

    assert ids == tokens
    assert indices == starts
    assert end_indices == ends
    assert decoder.call_count == len(script)
    if need_logprobs:
        assert logprobs == pytest.approx([-np.log1p(2 / np.e)] * len(tokens))
    else:
        assert logprobs is None
    result = model._decode_tokens(*decoded)
    assert result.timestamps == pytest.approx(np.array(starts) * 0.08)
    assert result.end_timestamps == pytest.approx(np.array(ends) * 0.08)


@pytest.mark.parametrize(
    ("script", "length", "tokens", "starts", "ends"),
    [
        ([1, 0, 2, 0], 2, [1, 2], [0, 1], [1, 2]),
        ([1, 2], 1, [1, 2], [0, 0], [1, 1]),
        ([1, 0, 0, 2, 0], 3, [1, 2], [0, 2], [1, 3]),
        ([0], 1, [], [], []),
        ([], 0, [], [], []),
    ],
    ids=["consecutive-frames", "same-frame-token-limit", "blank-gap", "blank-only", "empty"],
)
def test_rnnt_token_intervals(
    monkeypatch: pytest.MonkeyPatch,
    script: list[int],
    length: int,
    tokens: list[int],
    starts: list[int],
    ends: list[int],
) -> None:
    model = NemoConformerRnnt.__new__(NemoConformerRnnt)
    model.clamp_encoder_out_lens = False
    model.config = {"max_tokens_per_step": 2}
    model._vocab_size = 3
    model._blank_idx = 0
    model._vocab = {0: "<blk>", 1: "a", 2: " b"}
    decoder = Mock(side_effect=[(np.eye(3, dtype=np.float32)[[token]], None, [None]) for token in script])
    monkeypatch.setattr(model, "_create_state", lambda **_: None)
    monkeypatch.setattr(model, "_decode", decoder)

    decoded = next(model._decoding(np.zeros((1, length, 1), dtype=np.float32), np.array([length])))

    assert decoded == (tokens, starts, None, ends)
    assert decoder.call_count == len(script)
    result = model._decode_tokens(*decoded)
    assert result.timestamps == pytest.approx(np.array(starts) * 0.08)
    assert result.end_timestamps == pytest.approx(np.array(ends) * 0.08)
