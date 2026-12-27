from unittest.mock import Mock

import numpy as np
import pytest

from onnx_asr.models.qwen_alignment import (
    QwenAlignment,
    _fix_timestamps,
    _groups,
    _pieces,
    _QwenTokenizer,
    _token_times,
)
from onnx_asr.utils import decode_utf8


def test_word_spans() -> None:
    tokens = ["При", "вет", ",", " don't", " re-enter", "42中文!"]
    assert _groups(tokens) == [
        (0, 1, "Привет"),
        (3, 3, "don't"),
        (4, 5, "reenter42"),
        (5, 5, "中"),
        (5, 5, "文"),
    ]


def test_split_utf8_character() -> None:
    tokens = decode_utf8([b"abc", b" ", b"\xe4", b"\xb8", b"\xad"])
    assert _groups(tokens) == [(0, 0, "abc"), (2, 4, "中")]
    times = _token_times(_groups(tokens), len(tokens), np.array([80, 160, 320, 400], dtype=np.int64))
    assert times == ([0.08, 0.08, 0.32, 0.32, 0.32], [0.16, 0.16, 0.4, 0.4, 0.4])


def test_token_spanning_multiple_words() -> None:
    tokens = ["(", "中文", ")", " abc", "!"]
    times = _token_times(_groups(tokens), len(tokens), np.array([80, 160, 240, 400, 480, 560], dtype=np.int64))
    assert times == ([0.08, 0.08, 0.24, 0.48, 0.48], [0.16, 0.4, 0.4, 0.56, 0.56])


def test_pretokenization() -> None:
    assert list(_pieces("WE'RE42")) == ["WE", "'RE", "4", "2"]
    assert list(_pieces("Cafe\u0301'''abc")) == ["Café", "'''", "abc"]


def test_bpe_merge_priority_and_byte_fallback() -> None:
    vocab = dict(enumerate([b"a", b"b", b"c", b"bc", b"ab", b"aa", b"\xc3", b"\xa9"]))
    tokenizer = _QwenTokenizer(vocab)
    assert tokenizer.encode("abc") == [0, 3]  # bc outranks ab.
    assert tokenizer.encode("aaa") == [5, 0]  # Equal ranks merge from the left.
    assert tokenizer.encode("é") == [6, 7]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ([0, 80, 80, 160], [0, 80, 80, 160]),
        ([400, 80, 160, 0], [80, 80, 160, 160]),
        ([0, 160, 80, 240], [0, 160, 160, 240]),
        ([0, 800, 720, 240, 320], [0, 0, 240, 240, 320]),
        ([0, 800, 720, 640, 320, 400], [0, 80, 160, 240, 320, 400]),
    ],
    ids=["monotone", "both-edges", "earliest-tie", "two-missing", "interpolation"],
)
def test_fix_timestamps(raw: list[int], expected: list[int]) -> None:
    np.testing.assert_array_equal(_fix_timestamps(np.array(raw, dtype=np.int64)), expected)


@pytest.fixture
def session() -> Mock:
    return Mock()


@pytest.fixture
def alignment(session: Mock) -> QwenAlignment:
    return QwenAlignment(
        session,
        {
            "audio_start_token_id": 10,
            "audio_end_token_id": 11,
            "timestamp_token_id": 12,
            "pad_token_id": 13,
            "timestamp_segment_time": 80,
            "max_sequence_length": 19,
            "max_audio_samples": 6_400_000,
        },
        {0: b"hi", 1: b"a"},
    )


def test_mixed_batch(alignment: QwenAlignment, session: Mock) -> None:
    features = np.zeros((3, 128, 200), dtype=np.float32)
    lengths = np.array([108, 100, 64], dtype=np.int64)
    # Only timestamp positions contribute. Ignore class 99 on text and padding.
    session.run.return_value = (np.array([[99, 1, 3, 99, 99, 99], [99] * 6, [99, 0, 2, 99, 4, 5]], dtype=np.int64),)
    times = alignment.align(features, lengths, [["h", "i"], ["!"], ["a", " hi"]])
    assert times == [([0.08, 0.08], [0.24, 0.24]), (None, None), ([0.0, 0.32], [0.16, 0.4])]
    session.run.assert_called_once()
    outputs, inputs = session.run.call_args.args
    assert outputs == ["timestamp_ids"]
    assert inputs["features"] is features
    assert inputs["features_lens"] is lengths
    assert inputs["input_ids"].dtype == np.int64
    np.testing.assert_array_equal(
        inputs["input_ids"],
        [[10, 11, 0, 12, 12, 13, 13, 13], [10, 11, 13, 13, 13, 13, 13, 13], [10, 11, 1, 12, 12, 0, 12, 12]],
    )


def test_no_words_skips_inference(alignment: QwenAlignment, session: Mock) -> None:
    features = np.zeros((2, 128, 100), dtype=np.float32)
    assert alignment.align(features, np.array([50, 80], dtype=np.int64), [[], [" ..."]]) == [(None, None)] * 2
    session.run.assert_not_called()


@pytest.mark.parametrize(("batch", "lengths"), [(2, [100]), (1, [100, 100])])
def test_mismatched_batch(alignment: QwenAlignment, batch: int, lengths: list[int]) -> None:
    with pytest.raises(ValueError, match="one transcript and feature length"):
        alignment.align(np.zeros((batch, 128, 100), dtype=np.float32), np.array(lengths, dtype=np.int64), [["a"]])


def test_context_overflow(alignment: QwenAlignment, session: Mock) -> None:
    # 109 frames need 13 + 2 audio tokens. The five-token prompt exceeds the limit by one.
    with pytest.raises(ValueError, match="context window"):
        alignment.align(np.zeros((1, 128, 200), dtype=np.float32), np.array([109], dtype=np.int64), [["hi"]])
    session.run.assert_not_called()
