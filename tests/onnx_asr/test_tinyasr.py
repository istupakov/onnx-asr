import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import onnx_asr
from onnx_asr.adapters import TextResultsAsrAdapter
from onnx_asr.models.tinyasr import _language_masks, _TinyAsrConfig
from onnx_asr.utils import AudioTooLongError, LanguageNotSupportedError


def _config(languages: list[str], *, rnnt: bool = False) -> _TinyAsrConfig:
    return {
        "model_type": "tinyasr",
        "max_audio_samples": 640_000,
        "language_slots": {code: i for i, code in enumerate(languages)},
        "shared_vocab_size": 2,
        "language_vocab_size": 1,
        "context_size": 2,
        "joiner_hidden_size": 7,
        "decoder_hidden_size": 0 if rnnt else 3,
        "blank_idx": 0,
        "eou_idx": 1,
        "subsampling_factor": 4,
        "max_tokens_per_step": 3 if rnnt else 5,
    }


def _model_files(tmp_path: Path, languages: list[str], *, rnnt: bool = False) -> Path:
    path = tmp_path / "-".join(languages)
    path.mkdir()
    for graph in ("encoder", "decoder", "joiner"):
        (path / f"{graph}.onnx").touch()
    config = _config(languages, rnnt=rnnt)
    # Slot IDs, not JSON key order, determine encoder inputs and vocabulary masks.
    config["language_slots"] = dict(reversed(config["language_slots"].items()))
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "tokens.json").write_text(
        json.dumps(["<blk>", '"', "▁hi", "▁да", "▁так"][: 2 + len(languages)]), encoding="utf-8"
    )
    return path


def _load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, languages: list[str], *, rnnt: bool = False
) -> tuple[TextResultsAsrAdapter, Mock, Mock, Mock]:
    path = _model_files(tmp_path, languages, rnnt=rnnt)
    enc, dec, join = Mock(), Mock(), Mock()
    monkeypatch.setattr("onnx_asr.models.tinyasr.create_onnx_session", Mock(side_effect=[enc, dec, join]))
    model = onnx_asr.load_model(path=path, preprocessor_config={"use_numpy_preprocessors": True})
    return model, enc, dec, join


@pytest.mark.parametrize(
    ("provider", "prefix"),
    [("TensorrtExecutionProvider", "trt"), ("NvTensorRTRTXExecutionProvider", "nv")],
)
@pytest.mark.parametrize("rnnt", [False, True])
def test_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, prefix: str, rnnt: bool) -> None:
    path = _model_files(tmp_path, ["en", "ru", "uk"], rnnt=rnnt)
    factory = Mock()
    monkeypatch.setattr("onnxruntime.InferenceSession", factory)
    onnx_asr.load_model(
        path=path,
        providers=[provider],
        preprocessor_config={"use_numpy_preprocessors": True},
        tensorrt_profile={
            "min": {"batch": 2},
            "opt": {"batch": 3, "waveform_len_ms": 1005},
            "max": {"batch": 4, "waveform_len_ms": 34000},
        },
    )
    profiles = {
        call.args[0].stem: call.kwargs["provider_options"][0]
        for call in factory.call_args_list
        if isinstance(call.args[0], Path)
    }
    encoder = profiles["encoder"]
    assert encoder[f"{prefix}_profile_min_shapes"] == "features:2x10x80,features_lens:2,language_id:2"
    assert encoder[f"{prefix}_profile_opt_shapes"] == "features:3x101x80,features_lens:3,language_id:3"
    assert encoder[f"{prefix}_profile_max_shapes"] == "features:4x3400x80,features_lens:4,language_id:4"
    for point, batch in (("min", 1), ("opt", 3), ("max", 4)):
        key = f"{prefix}_profile_{point}_shapes"
        state = "" if rnnt else f",h:1x{batch}x3,c:1x{batch}x3"
        assert profiles["decoder"][key] == f"tokens:{batch}x2{state}"
        assert profiles["joiner"][key] == f"encoder_out:{batch}x7,decoder_out:{batch}x7"


def test_audio_duration_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, enc, _, _ = _load(tmp_path, monkeypatch, ["en", "ru", "uk"])
    assert model.max_audio_duration_s == 40
    audio = np.zeros(640_001, dtype=np.float32)
    with pytest.raises(AudioTooLongError):
        model.recognize(audio, language="ru")
    enc.run.assert_not_called()

    enc.run.return_value = np.empty((1, 0, 2), np.float32), np.array([0], np.int64)
    assert model.recognize(audio[:-1], language="ru") == ""
    enc.run.assert_called_once()


def test_language_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, enc, dec, join = _load(tmp_path, monkeypatch, ["en", "ru", "uk"])
    assert model.supported_languages == ("en", "ru", "uk")
    audio = np.zeros(1600, dtype=np.float32)
    with pytest.raises(ValueError, match="requires a language"):
        model.recognize(audio)
    for code in ("auto", "de"):
        with pytest.raises(LanguageNotSupportedError):
            model.recognize(audio, language=code)
    enc.run.assert_not_called()
    enc.run.return_value = np.zeros((1, 1, 2), np.float32), np.array([1], np.int64)
    h = np.zeros((1, 1, 3), np.float32)
    dec.run.return_value = h[0], h, h
    for i, (code, text) in enumerate([("en", "hi"), (" RU ", "да"), ("uk", "так")]):
        join.run.return_value = np.arange(5, dtype=np.float32)[None], np.array([[0, 1]], np.float32)
        result = model.with_timestamps().recognize(audio, language=code)
        assert result.text == text
        assert result.language == code.strip().lower()
        assert enc.run.call_args.args[1]["language_id"].tolist() == [i]
        allowed = [0, 1, 2] if i == 0 else [0, 1, 2, 2 + i]
        assert result.logprobs == pytest.approx([allowed[-1] - np.log(np.exp(allowed).sum())])


def test_batch_cache_and_eou(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, enc, dec, join = _load(tmp_path, monkeypatch, ["en"])
    enc.run.return_value = np.arange(6, dtype=np.float32).reshape(2, 3, 1), np.array([3, 2], np.int64)
    first = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
    second = first[:, :1] + 10
    dec.run.side_effect = [(first[0], first, -first), (second[0], second, -second)]
    # Blank must advance by two, EOU must advance the prediction network.
    join.run.side_effect = [
        (np.eye(3, dtype=np.float32)[[0, 1]], np.array([[3, 0, 2], [0, 2, 0]], np.float32)),
        (np.eye(3, dtype=np.float32)[[2, 2]], np.array([[0, 1, 0], [0, 1, 0]], np.float32)),
    ]
    audio = np.zeros(1600, dtype=np.float32)
    a, b = model.with_timestamps().recognize([audio, audio])
    assert enc.run.call_args.args[1]["language_id"].tolist() == [0, 0]
    assert a.text == b.text == "hi"
    assert a.language == b.language == "en"
    assert a.tokens == b.tokens == [" hi"]
    assert a.timestamps == [0.08]
    assert a.end_timestamps == [0.12]
    assert b.timestamps == [0.04]
    assert b.end_timestamps == [0.08]
    assert a.logprobs == b.logprobs == pytest.approx([-np.log1p(2 / np.e)])
    assert dec.run.call_count == 2
    assert dec.run.call_args_list[0].args[1]["tokens"].tolist() == [[-1, 0], [-1, 0]]
    inputs = dec.run.call_args.args[1]
    assert inputs["tokens"].tolist() == [[0, 1]]
    np.testing.assert_array_equal(inputs["h"], first[:, 1:])
    np.testing.assert_array_equal(inputs["c"], -first[:, 1:])
    np.testing.assert_array_equal(join.run.call_args.args[1]["decoder_out"], np.vstack([first[0, 0], second[0, 0]]))


def test_private_first_block() -> None:
    config = _config(["fr", "de"])
    config["shared_vocab_size"] = 1
    config["first_block_all"] = False
    fr, de = _language_masks(["<blk>", "▁oui", "▁ja"], config)
    assert fr.tolist() == [False, False, True]
    assert de.tolist() == [False, True, False]


def test_language_characters() -> None:
    # Characters owned by multiple languages stay available to each owner.
    config = _config(["pl", "cs", "sk"])
    config["shared_vocab_size"] = 4
    config["language_vocab_size"] = 0
    config["language_characters"] = {"pl": "ą", "cs": "č", "sk": "č"}
    pl, cs, sk = _language_masks(["<blk>", "▁kąt", "▁čas", "▁dom"], config)
    assert pl.tolist() == [False, False, True, False]
    assert cs.tolist() == sk.tolist() == [False, True, False, False]


def test_rnnt_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, enc, dec, join = _load(tmp_path, monkeypatch, ["en"], rnnt=True)
    enc.run.return_value = np.zeros((2, 2, 2), np.float32), np.array([2, 1], np.int64)
    dec.run.side_effect = [(np.zeros((n, 2), np.float32),) for n in (2, 1, 2)]
    join.run.side_effect = [(np.eye(3, dtype=np.float32)[ids],) for ids in ([0, 2], [2, 2], [0, 2])]
    audio = np.zeros(1600, np.float32)
    a, b = model.with_timestamps().recognize([audio, audio])
    assert a.text == "hi"
    assert a.timestamps == [0.04]
    assert b.text == "hi hi hi"
    assert b.timestamps == [0.0] * 3
    assert b.end_timestamps == [0.04] * 3
    feeds = [call.args[1] for call in dec.run.call_args_list]
    assert all(list(feed) == ["tokens"] for feed in feeds)
    assert [feed["tokens"].tolist() for feed in feeds] == [[[-1, 0], [-1, 0]], [[0, 2]], [[0, 2], [2, 2]]]
