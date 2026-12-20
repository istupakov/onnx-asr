import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import onnx_asr
from onnx_asr.adapters import TextResultsAsrAdapter, VadAdapter
from onnx_asr.asr import TimestampedResult
from onnx_asr.models.gigaam import GigaamMultilingualV2Rnnt
from onnx_asr.models.nemo import NemoConformerAED
from onnx_asr.models.whisper import WhisperHf


def test_result_language() -> None:
    result = TimestampedResult("hello")
    assert result.metadata is None
    assert result.language is None
    result.metadata = {"event": "Speech"}
    assert result.language is None
    result.metadata["language"] = "en"
    assert result.language == "en"


@pytest.mark.parametrize("with_hub", [True, False])
def test_local_model_languages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_hub: bool) -> None:
    (tmp_path / "README.md").write_text("---\nlanguage: [fr, en]\n---\n", encoding="utf-8")
    export = tmp_path / "export"
    export.mkdir()
    (export / "model.onnx").touch()
    (export / "vocab.txt").write_text("<blk> 0\n", encoding="utf-8")
    session = Mock()
    session.get_inputs.return_value = []
    monkeypatch.setattr("onnx_asr.models.nemo.create_onnx_session", Mock(return_value=session))
    if not with_hub:
        monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    model = onnx_asr.load_model(
        "nemo-conformer-ctc", path=tmp_path, subfolder="export", preprocessor_config={"use_numpy_preprocessors": True}
    )
    assert model.supported_languages == (("en", "fr") if with_hub else None)


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ("language: en", ("en",)),
        ("language: [ru, EN, ru, '', '  ']", ("en", "ru")),
        ("language: []", None),
        ("language: [", None),
        ("license: mit", None),
    ],
)
def test_canary_languages(tmp_path: Path, metadata: str, expected: tuple[str, ...] | None) -> None:
    asr = NemoConformerAED.__new__(NemoConformerAED)
    asr._tokens = {"<|ja|>": 1, "<|pnc|>": 2}
    asr._readme = tmp_path / "README.md"
    asr._readme.write_text(f"---\n{metadata}\n---\n", encoding="utf-8")
    assert asr.supported_languages == expected


def test_language_adapters_and_cache(tmp_path: Path) -> None:
    asr = WhisperHf.__new__(WhisperHf)
    asr._readme = tmp_path / "README.md"
    asr._readme.write_text("---\nlanguage: en\n---\n", encoding="utf-8")
    asr._language_tokens = {"ru": 1, "en": 2}
    model = TextResultsAsrAdapter(asr, Mock())
    vad = VadAdapter(Mock(supported_sample_rates=(16_000,)), Mock())
    assert model.supported_languages == ("en",)
    asr._readme.unlink()
    assert model.with_timestamps().supported_languages == ("en",)
    assert model.with_vad(vad).supported_languages == ("en",)
    assert model.with_vad(vad).with_timestamps().supported_languages == ("en",)


@pytest.mark.parametrize("with_readme", [False, True])
def test_whisper_languages_without_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_readme: bool) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    asr = WhisperHf.__new__(WhisperHf)
    asr._readme = tmp_path / "README.md" if with_readme else None
    if asr._readme:
        asr._readme.write_text("---\nlanguage: en\n---\n", encoding="utf-8")
    asr._language_tokens = {"ru": 1, "haw": 2}
    assert asr.supported_languages == ("haw", "ru")


def test_gigaam_languages() -> None:
    asr = GigaamMultilingualV2Rnnt.__new__(GigaamMultilingualV2Rnnt)
    asr._language_vectors = dict.fromkeys(["ru", "auto", "en"], np.zeros(3, dtype=np.float32))
    assert asr.supported_languages == ("en", "ru")


@pytest.mark.parametrize(
    ("language", "expected"), [(None, None), ("auto", None), (" RU ", "ru"), ("ru-en", None), ("en-en", None)]
)
def test_gigaam_result_language(language: str | None, expected: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    asr = GigaamMultilingualV2Rnnt.__new__(GigaamMultilingualV2Rnnt)
    monkeypatch.setattr(
        "onnx_asr.models.gigaam.GigaamV2Rnnt.recognize_batch", Mock(return_value=[TimestampedResult("")])
    )
    result = next(asr.recognize_batch(np.zeros((1, 160), np.float32), np.array([160]), language=language))
    assert result.language == expected
