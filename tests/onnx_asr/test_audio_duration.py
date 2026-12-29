from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import onnx_asr
from onnx_asr.adapters import TextResultsAsrAdapter, VadAdapter
from onnx_asr.models.kaldi import KaldiTransducer
from onnx_asr.models.tone import TOneCtc
from onnx_asr.models.whisper import WhisperHf, WhisperOrt
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import AudioTooLongError, AudioTooShortError
from onnx_asr.vad import VadModelInfo


def test_max_audio_duration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "config.json").write_text('{"max_audio_samples": 6399999}', encoding="utf-8")
    (tmp_path / "model.onnx").touch()
    (tmp_path / "vocab.txt").write_text("<blk> 0\n", encoding="utf-8")
    session = Mock()
    session.get_inputs.return_value = []
    monkeypatch.setattr("onnx_asr.models.nemo.create_onnx_session", Mock(return_value=session))
    model = onnx_asr.load_model("nemo-conformer-ctc", path=tmp_path)
    vad = VadAdapter(Mock(model_info=VadModelInfo()), Mock())
    expected = 6_399_999 / 16_000
    assert model.max_audio_duration_s == expected
    assert model.with_timestamps().max_audio_duration_s == expected
    assert model.with_vad(vad).max_audio_duration_s == expected
    assert model.with_vad(vad).with_timestamps().max_audio_duration_s == expected


def _tone_model() -> TOneCtc:
    asr = TOneCtc.__new__(TOneCtc)
    asr.config = {
        "encoder_params": {"reduction_kernel_size": 3},
        "decoder_params": {"vocabulary": ["a"]},
        "pad_token_id": 1,
    }
    asr.model_info = TOneCtc.default_model_info
    return asr


def test_max_audio_duration_uses_model_sample_rate() -> None:
    asr = _tone_model()
    assert asr.max_audio_duration_s is None
    assert TOneCtc.get_model_info(ModelFiles({}, config={"max_audio_samples": 8_000})).max_audio_duration_s == 1.0


@pytest.mark.parametrize("cls", [WhisperHf, WhisperOrt])
def test_whisper_max_audio_duration(cls: type[WhisperHf] | type[WhisperOrt]) -> None:
    asr = cls.__new__(cls)
    asr.model_info = cls.default_model_info
    assert TextResultsAsrAdapter(asr, Mock()).max_audio_duration_s == 30.0


@pytest.mark.parametrize(("cls", "minimum"), [(TOneCtc, 800), (WhisperHf, 1600)])
def test_min_audio_duration(cls: type[TOneCtc] | type[WhisperHf], minimum: int) -> None:
    asr = cls.__new__(cls)
    asr.model_info = cls.default_model_info
    asr._check_audio_duration(np.array([minimum], dtype=np.int64))
    with pytest.raises(AudioTooShortError, match=r"minimum .*0\.1 s"):
        asr._check_audio_duration(np.array([minimum, minimum - 1], dtype=np.int64))


def test_audio_limit_after_resampling(monkeypatch: pytest.MonkeyPatch) -> None:
    asr = _tone_model()
    asr.model_info = TOneCtc.get_model_info(ModelFiles({}, config={"max_audio_samples": 8_000}))
    preprocess = Mock(return_value=(None, None))
    asr._preprocessor = preprocess
    monkeypatch.setattr(asr, "_encode", Mock(return_value=(None, None)))
    monkeypatch.setattr(asr, "_decoding", Mock(return_value=[([], None, None, None)]))
    model = TextResultsAsrAdapter(asr, Mock(side_effect=lambda audio, lengths, _rate: (audio[:, ::2], lengths // 2)))
    audio = np.zeros(16_002, dtype=np.float32)
    with pytest.raises(AudioTooShortError, match=r"0\.099875 s"):
        model.recognize([audio[:1600], audio[:1598]])
    preprocess.assert_not_called()
    assert model.recognize(audio[:16_000]) == ""
    with pytest.raises(AudioTooLongError, match=r"1.000125 s.*1.0 s.*with_vad"):
        model.with_timestamps().recognize([audio[:16_000], audio])
    preprocess.assert_called_once()


@pytest.mark.parametrize("cls", [WhisperHf, WhisperOrt])
def test_whisper_rejects_long_audio(cls: type[WhisperHf] | type[WhisperOrt]) -> None:
    asr = cls.__new__(cls)
    asr.model_info = cls.default_model_info
    with pytest.raises(AudioTooLongError, match=r"30.0000625 s.*30.0 s"):
        asr.recognize_batch(np.zeros((1, 480_001), dtype=np.float32), np.array([480_001], dtype=np.int64))


@pytest.mark.parametrize(
    ("model_type", "limit", "expected"),
    [("zipformer", None, 321_359), ("zipformer", 160_000, 160_000), ("zipformer2", None, None)],
)
def test_vosk_audio_limit(
    model_type: str, limit: int | None, expected: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder = Mock()
    encoder.get_modelmeta.return_value.custom_metadata_map = {"model_type": model_type}
    monkeypatch.setattr("onnx_asr.models.kaldi.create_onnx_session", Mock(side_effect=[encoder, Mock(), Mock()]))
    files = ModelFiles({name: Path(name) for name in ("encoder", "decoder", "joiner")})
    if limit is not None:
        files.config["max_audio_samples"] = limit
    asr = KaldiTransducer(files, Mock(), {})
    assert asr.model_info.max_audio_samples == expected
