from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from onnx_asr.models.gigaam import GigaamV2Rnnt
from onnx_asr.models.kaldi import KaldiTransducer
from onnx_asr.models.nemo import NemoConformerTdt
from onnx_asr.resolver import ModelFiles


def test_tdt_batch_independent_positions_and_states() -> None:
    model = NemoConformerTdt.__new__(NemoConformerTdt)
    model.config = {}
    model.clamp_encoder_out_lens = True
    model._vocab_size = 3
    model._blank_idx = 0
    session = Mock()
    model._decoder_joint = session
    session.get_inputs.return_value = [
        SimpleNamespace(shape=[2, None, 1], name=name) for name in ("input_states_1", "input_states_2")
    ]

    def step(tokens: list[int], durations: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits = np.concatenate([np.eye(3)[tokens], np.eye(3)[durations]], axis=1)
        state = np.array([tokens, tokens], dtype=np.float32)[:, :, None] + 10
        return logits.astype(np.float32)[:, None, None, :], state, -state

    session.run.side_effect = [step([1, 0], [2, 0]), step([0, 2], [1, 1]), step([1], [1])]
    frames = np.arange(9, dtype=np.float32).reshape(3, 3, 1)
    results = list(model._decoding(frames, np.array([4, 0, 3]), need_logprobs=True))

    assert results == [
        ([1], [0], pytest.approx([-np.log1p(2 / np.e)]), [2]),
        ([], [], [], []),
        ([2, 1], [1, 2], pytest.approx([-np.log1p(2 / np.e)] * 2), [2, 3]),
    ]
    feeds = [call.args[1] for call in session.run.call_args_list]
    assert [feed["encoder_outputs"].ravel().tolist() for feed in feeds] == [[0, 6], [2, 7], [8]]
    assert [feed["targets"] for feed in feeds] == [[[0], [0]], [[1], [0]], [[2]]]
    assert [feed["input_states_1"][0].ravel().tolist() for feed in feeds] == [[0, 0], [11, 0], [12]]


@pytest.mark.parametrize("model_type", [GigaamV2Rnnt, KaldiTransducer])
def test_rnnt_batch_reuses_predictor_after_blank(model_type: type[GigaamV2Rnnt | KaldiTransducer]) -> None:
    model = model_type.__new__(model_type)
    model.config = {"max_tokens_per_step": 1}
    model.clamp_encoder_out_lens = False
    model._vocab_size = 3
    model._blank_idx = 0
    decoder = Mock()
    joiner = Mock()
    model._decoder = decoder
    model._joiner = joiner
    first = np.array([[10], [20]], dtype=np.float32)
    second = np.array([[30]], dtype=np.float32)
    if isinstance(model, GigaamV2Rnnt):
        h = np.zeros((1, 2, 320), dtype=np.float32)
        decoder.run.side_effect = [(first[:, None], h, h), (second[:, None], h[:, :1], h[:, :1])]
        key = "dec"
    else:
        decoder.run.side_effect = [(first,), (second,)]
        key = "decoder_out"
    joiner.run.side_effect = [(np.eye(3, dtype=np.float32)[ids],) for ids in ([0, 1], [0, 0], [2])]

    results = list(model._decoding(np.zeros((2, 3, 1), dtype=np.float32), np.array([3, 2])))

    assert results == [([2], [2], None, [3]), ([1], [0], None, [1])]
    assert decoder.run.call_count == 2
    assert [call.args[1][key].ravel().tolist() for call in joiner.run.call_args_list] == [[10, 20], [10, 30], [10]]


@pytest.mark.parametrize(("decoder_batch", "joint_batch"), [(1, 1), (1, "B"), ("B", 1)])
def test_gigaam_fixed_batch_heads(
    decoder_batch: int | str, joint_batch: int | str, monkeypatch: pytest.MonkeyPatch
) -> None:
    decoder, joint = Mock(), Mock()
    decoder.get_inputs.return_value = [Mock(shape=[decoder_batch, 1])]
    joint.get_inputs.return_value = [Mock(shape=[joint_batch, 1, 1])]
    monkeypatch.setattr("onnx_asr.models.gigaam.create_onnx_session", Mock(side_effect=[Mock(), decoder, joint]))
    model = GigaamV2Rnnt(ModelFiles({name: Path(name) for name in ("encoder", "decoder", "joint")}), Mock(), {})
    model.config = {"max_tokens_per_step": 1}
    model._vocab_size = 3
    model._blank_idx = 0
    state = np.zeros((1, 1, 320), dtype=np.float32)
    decoder.run.return_value = (state, state, state)
    joint.run.side_effect = [(np.eye(3, dtype=np.float32)[[token]],) for token in (1, 0, 2)]

    frames = np.arange(6, dtype=np.float32).reshape(3, 2, 1)
    results = list(model._decoding(frames, np.array([2, 0, 1]), need_logprobs=True))

    assert [r[0] for r in results] == [[1], [], [2]]
    assert [r[1] for r in results] == [[0], [], [0]]
    assert [r[2] for r in results] == [pytest.approx([-np.log1p(2 / np.e)]), [], pytest.approx([-np.log1p(2 / np.e)])]
    assert [call.args[1]["x"] for call in decoder.run.call_args_list] == [[[0]], [[1]], [[0]]]
    assert [call.args[1]["enc"].item() for call in joint.run.call_args_list] == [0, 1, 4]
