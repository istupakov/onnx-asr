from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from onnx_asr.manager import Manager
from onnx_asr.models.tone import TOneCtc
from onnx_asr.resolver import ModelFiles


@pytest.mark.parametrize("padding_ms", [None, 0, 5000])
def test_tone_keeps_fixed_chunks(monkeypatch: pytest.MonkeyPatch, padding_ms: int | None) -> None:
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(name="signal", shape=[1, 2400, 1]),
        SimpleNamespace(name="state", shape=[1, 1]),
    ]
    session.run.return_value = np.zeros((1, 1, 2), np.float32), np.zeros((1, 1), np.float16)
    monkeypatch.setattr("onnx_asr.models.tone.create_onnx_session", Mock(return_value=session))
    resolver = Mock(model_type=TOneCtc)
    resolver.resolve_model.return_value = ModelFiles(
        {"model": Path("unused.onnx")},
        config={
            "encoder_params": {"reduction_kernel_size": 3},
            "decoder_params": {"vocabulary": ["a"]},
            "pad_token_id": 1,
        },
    )
    manager = Manager(
        {"providers": ["NvTensorRTRTXExecutionProvider"]},
        preprocessor_config={"pad_to_multiple_of_ms": padding_ms},
    )
    model = manager.create_asr(resolver).asr
    list(model.recognize_batch(np.zeros((1, 8000), np.float32), np.array([8000], np.int64)))

    # One second needs four audio chunks plus one context chunk on each side.
    assert session.run.call_count == 6


def test_pcm_rounding_and_saturation() -> None:
    model = TOneCtc.__new__(TOneCtc)
    state = np.zeros((2, 1), dtype=np.float16)
    model._model = Mock()
    model._model.run.return_value = (np.zeros((2, 1, 35), dtype=np.float32), state)
    audio = np.array([[-1.1, -1, -0.5, 0], [1.5 / 32768, 0.5, 1, 1.1]], dtype=np.float32)

    model._encode_chunk(audio, state)

    signal = model._model.run.call_args.args[1]["signal"]
    expected = np.array([[-32768, -32768, -16384, 0], [2, 16384, 32767, 32767]], dtype=np.int32)
    assert signal.dtype == expected.dtype
    assert signal.shape == expected[..., None].shape
    np.testing.assert_array_equal(signal, expected[..., None])
