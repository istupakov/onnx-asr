import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import onnx_asr
from onnx_asr.adapters import TextResultsAsrAdapter, VadAdapter
from onnx_asr.asr import TimestampedResult
from onnx_asr.manager import Manager
from onnx_asr.model_specs import create_asr_resolver
from onnx_asr.models.gigaam import GigaamMultilingualV2Rnnt
from onnx_asr.models.whisper import WhisperHf
from onnx_asr.resolver import ModelFiles
from onnx_asr.vad import VadModelInfo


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
    resolver = create_asr_resolver("nemo-conformer-ctc", local_dir=tmp_path, subfolder="export")
    info = resolver.model_type.get_model_info(resolver.resolve_model())
    (tmp_path / "README.md").unlink()
    assert model.asr.model_info == info
    assert model.supported_languages == (("en", "fr") if with_hub else None)


@pytest.mark.parametrize("offline", [True, False])
def test_cached_model_missing_readme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline: bool) -> None:
    (tmp_path / "model.onnx").touch()
    (tmp_path / "vocab.txt").write_text("<blk> 0\n", encoding="utf-8")
    session = Mock()
    session.get_inputs.return_value = []
    monkeypatch.setattr("onnx_asr.models.nemo.create_onnx_session", Mock(return_value=session))
    resolver = create_asr_resolver("nemo-conformer-ctc", repo_id="example/model", offline=offline)
    download = Mock(return_value=tmp_path)
    monkeypatch.setattr(resolver, "_download", download)
    manager = Manager(preprocessor_config={"use_numpy_preprocessors": True})
    model = manager.create_asr(resolver)
    download.assert_called_once()
    assert download.call_args.kwargs["local_files_only"]
    assert model.supported_languages is None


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
    (tmp_path / "README.md").write_text(f"---\n{metadata}\n---\n", encoding="utf-8")
    resolver = create_asr_resolver("nemo-conformer-aed", local_dir=tmp_path)
    info = resolver.model_type.get_model_info(ModelFiles({}, resolver.resolve_config(), resolver.resolve_metadata()))
    assert info.supported_languages == expected


def _whisper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> WhisperHf:
    (tmp_path / "encoder_model.onnx").touch()
    (tmp_path / "decoder_model_merged.onnx").touch()
    (tmp_path / "vocab.json").write_text('{"<|startoftranscript|>": 0, "<|endoftext|>": 1}', encoding="utf-8")
    (tmp_path / "added_tokens.json").write_text(
        '{"<|transcribe|>": 2, "<|notimestamps|>": 3, "<|ru|>": 4, "<|haw|>": 5}', encoding="utf-8"
    )
    monkeypatch.setattr("onnx_asr.models.whisper.create_onnx_session", Mock())
    monkeypatch.setattr("onnx_asr.models.whisper.get_onnx_device", Mock(return_value=("cpu", 0)))
    files = create_asr_resolver("whisper", local_dir=tmp_path).resolve_model()
    return WhisperHf(files, Mock(), {})


def test_language_adapters_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("---\nlanguage: en\n---\n", encoding="utf-8")
    asr = _whisper(tmp_path, monkeypatch)
    model = TextResultsAsrAdapter(asr, Mock())
    vad = VadAdapter(Mock(model_info=VadModelInfo()), Mock())
    assert model.supported_languages == ("en",)
    readme.unlink()
    assert model.with_timestamps().supported_languages == ("en",)
    assert model.with_vad(vad).supported_languages == ("en",)
    assert model.with_vad(vad).with_timestamps().supported_languages == ("en",)
    assert model.with_vad(vad).with_timestamps().asr is model.asr


@pytest.mark.parametrize("with_readme", [False, True])
def test_whisper_languages_without_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_readme: bool) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    if with_readme:
        (tmp_path / "README.md").write_text("---\nlanguage: en\n---\n", encoding="utf-8")
    asr = _whisper(tmp_path, monkeypatch)
    assert asr.supported_languages == ("haw", "ru")


def test_gigaam_languages() -> None:
    info = GigaamMultilingualV2Rnnt.get_model_info(
        ModelFiles({}, config={"language_slots": {"ru": 0, "auto": 1, "en": 2}})
    )
    assert info.supported_languages == ("en", "ru")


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
