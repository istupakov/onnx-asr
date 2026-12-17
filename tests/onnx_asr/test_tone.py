from unittest.mock import Mock

import numpy as np

from onnx_asr.models.tone import TOneCtc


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
