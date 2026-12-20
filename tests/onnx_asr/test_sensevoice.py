import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import onnx_asr
from onnx_asr.utils import LanguageNotSupportedError


@pytest.fixture
def session_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    config = {
        "model_type": "sensevoice",
        "features_size": 80,
        "language_slots": {"auto": 0, "zh": 3, "en": 4, "nospeech": 13},
        "textnorm": {"withitn": 14, "woitn": 15},
        "subsampling_factor": 6,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "model.onnx").touch()
    (tmp_path / "vocab.txt").write_text(
        "<blk> 0\n<|en|> 1\n<|HAPPY|> 2\n<|Speech|> 3\n<|withitn|> 4\n▁Hi 5\n<|nospeech|> 6\n<|woitn|> 7\n",
        encoding="utf-8",
    )
    factory = Mock()
    monkeypatch.setattr("onnx_asr.onnx.rt.InferenceSession", factory)
    return factory


@pytest.fixture
def session(session_factory: Mock) -> Mock:
    model = Mock()
    session_factory.return_value = model
    return model


@pytest.mark.parametrize(
    ("provider", "prefix"),
    [("TensorrtExecutionProvider", "trt"), ("NvTensorRTRTXExecutionProvider", "nv")],
)
def test_sensevoice_profiles(tmp_path: Path, session_factory: Mock, provider: str, prefix: str) -> None:
    onnx_asr.load_model(
        path=tmp_path,
        providers=[provider],
        preprocessor_config={"use_numpy_preprocessors": True},
        tensorrt_profile={"opt": {"batch": 2, "waveform_len_ms": 1005}, "max": {"batch": 3}},
    )
    encoder = next(call for call in session_factory.call_args_list if call.args[0] == tmp_path / "model.onnx")
    options = encoder.kwargs["provider_options"][0]
    assert options[f"{prefix}_profile_min_shapes"] == "features:1x1x80,features_lens:1,language:1,textnorm:1"
    assert options[f"{prefix}_profile_opt_shapes"] == "features:2x99x80,features_lens:2,language:2,textnorm:2"
    assert options[f"{prefix}_profile_max_shapes"] == "features:3x2998x80,features_lens:3,language:3,textnorm:3"


def test_sensevoice_batch(tmp_path: Path, session: Mock) -> None:
    model = onnx_asr.load_model(path=tmp_path, preprocessor_config={"use_numpy_preprocessors": True}).with_timestamps()
    assert model.supported_languages == ("en", "zh")
    ids = np.array([[1, 2, 3, 4, 5, 5, 0, 5], [6, 0, 0, 4, 0, 0, 5, 5]], dtype=np.int64)
    session.run.return_value = [ids, np.full(ids.shape, -0.5, np.float32), np.array([8, 6], np.int64)]
    speech, silence = model.recognize([np.zeros(n, np.float32) for n in (4000, 2000)])
    outputs, inputs = session.run.call_args.args
    assert outputs == ["token_ids", "token_logprobs", "logprobs_lens"]
    np.testing.assert_array_equal(inputs["language"], [0, 0])
    np.testing.assert_array_equal(inputs["textnorm"], [14, 14])
    assert speech.metadata == {"language": "en", "emotion": "happy", "event": "speech", "textnorm": "withitn"}
    assert speech.text == "Hi Hi"
    assert speech.tokens == [" Hi", " Hi"]
    assert speech.timestamps == pytest.approx([0.0, 0.18])
    assert speech.end_timestamps == pytest.approx([0.12, 0.24])
    assert speech.logprobs == [-1.0, -0.5]
    assert silence.language is None
    assert silence.metadata == {"textnorm": "withitn"}
    assert silence.text == ""


def test_sensevoice_options(tmp_path: Path, session: Mock) -> None:
    model = onnx_asr.load_model("sensevoice", tmp_path, preprocessor_config={"use_numpy_preprocessors": True})
    audio = np.zeros(1600, np.float32)
    for code in ("fr", "nospeech"):
        with pytest.raises(LanguageNotSupportedError):
            model.recognize(audio, language=code)
    session.run.assert_not_called()
    session.run.return_value = [
        np.array([[1, 2, 3, 7, 5, 0]], np.int64),
        np.zeros((1, 6), np.float32),
        np.array([6], np.int64),
    ]
    result = model.with_timestamps().recognize(audio, language="zh", itn=False)
    inputs = session.run.call_args.args[1]
    np.testing.assert_array_equal(inputs["language"], [3])
    np.testing.assert_array_equal(inputs["textnorm"], [15])
    assert result.language == "en"
    assert result.metadata is not None
    assert result.metadata["textnorm"] == "woitn"
