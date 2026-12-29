import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, assert_type, get_args
from unittest.mock import Mock

import huggingface_hub
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError
from huggingface_hub.utils._paths import filter_repo_objects

from onnx_asr.asr import Asr, AsrModelInfo, BaseAsr
from onnx_asr.loader import load_model, load_vad
from onnx_asr.model_specs import (
    _ASR_MODELS,
    _VAD_MODELS,
    AsrNames,
    AsrTypeNames,
    VadNames,
    VadTypeNames,
    VadTypes,
    create_asr_resolver,
    create_se_resolver,
    create_vad_resolver,
)
from onnx_asr.models.kaldi import KaldiTransducer
from onnx_asr.models.nemo import NemoConformerAED, NemoConformerTdt
from onnx_asr.models.tone import TOneCtc
from onnx_asr.models.wespeaker import WespeakerEmbeddings
from onnx_asr.models.whisper import WhisperHf
from onnx_asr.resolver import ModelFiles, ModelSpec, OptionalFile, Resolver
from onnx_asr.se import SeModelInfo
from onnx_asr.utils import (
    InvalidModelTypeInConfigError,
    ModelFileNotFoundError,
    ModelNotSupportedError,
    ModelPathNotDirectoryError,
    MoreThanOneModelFileFoundError,
    NoModelNameOrPathSpecifiedError,
)
from onnx_asr.vad import VadModelInfo

NEMO_FILES = {
    "encoder": "encoder-model.int8.onnx",
    "decoder_joint": "decoder_joint-model.int8.onnx",
    "vocab": "vocab.txt",
}


def write_files(root: Path, files: dict[str, str]) -> dict[str, Path]:
    paths = {}
    for key, filename in files.items():
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if path.name == "config.json" else "test")
        paths[key] = path
    return paths


def mock_snapshot_download(root: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, str]) -> None:
    def download(_repo_id: str, **kwargs: Any) -> str:
        if kwargs["local_files_only"]:
            msg = "cache miss"
            raise LocalEntryNotFoundError(msg)
        selected = set(filter_repo_objects(files.values(), allow_patterns=kwargs["allow_patterns"]))
        destination = kwargs.get("local_dir") or root
        write_files(destination, {key: file for key, file in files.items() if file in selected})
        return str(destination)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)


# Model selection.


@pytest.mark.parametrize(
    ("catalog", "model_names", "type_names", "extra_model_names"),
    [
        pytest.param(_ASR_MODELS, get_args(AsrNames), get_args(AsrTypeNames), set(), id="asr"),
        pytest.param(
            _VAD_MODELS,
            get_args(VadNames),
            get_args(VadTypeNames),
            # This repository is resolved through its config, not a catalog entry.
            {"onnx-community/pyannote-segmentation-3.0"},
            id="vad",
        ),
    ],
)
def test_model_name_literals_match_catalog(
    catalog: Mapping[str, ModelSpec[object]],
    model_names: tuple[str, ...],
    type_names: tuple[str, ...],
    extra_model_names: set[str],
) -> None:
    downloadable_names = {name for name, spec in catalog.items() if "/" in name or spec.repo_id is not None}

    assert set(model_names) == downloadable_names | extra_model_names
    assert set(type_names) == catalog.keys() - downloadable_names


@pytest.mark.parametrize("model", get_args(AsrNames))
def test_model_names(model: AsrNames) -> None:
    resolver = create_asr_resolver(model)
    assert issubclass(resolver.model_type, BaseAsr)
    assert not resolver.offline
    assert resolver.local_dir is None
    assert isinstance(resolver.repo_id, str)


@pytest.mark.parametrize("model", get_args(AsrNames))
def test_model_names_with_path(model: AsrNames, tmp_path: Path) -> None:
    resolver = create_asr_resolver(model, local_dir=tmp_path)
    assert issubclass(resolver.model_type, BaseAsr)
    assert resolver.offline
    assert resolver.local_dir == tmp_path
    assert isinstance(resolver.repo_id, str)


@pytest.mark.parametrize(
    ("model", "expected_type"),
    [
        ("alphacep/vosk-model-ru", KaldiTransducer),
        ("alphacep/vosk-model-small-ru", KaldiTransducer),
        ("t-tech/t-one", TOneCtc),
    ],
)
def test_model_repos_with_path(model: str, tmp_path: Path, expected_type: type[Asr]) -> None:
    resolver = create_asr_resolver(model, local_dir=tmp_path)
    assert resolver.model_type == expected_type
    assert resolver.offline
    assert resolver.local_dir == tmp_path
    assert resolver.repo_id == model


def test_repository_defaults_and_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = "oruk/orukeet"
    subfolder = "onnx/combined-v0.1.0-int8"
    spec = replace(_ASR_MODELS[model], revision="release")
    export = {key: f"{subfolder}/{filename}" for key, filename in NEMO_FILES.items()}
    mock_snapshot_download(tmp_path, monkeypatch, export)

    resolver = Resolver.from_model(model, {model: spec})
    assert resolver.revision == "release"
    files = resolver.resolve_model()
    assert files.paths == {key: tmp_path / filename for key, filename in export.items()}

    destination = tmp_path / "download"
    downloaded = create_asr_resolver(model, local_dir=destination).resolve_model()
    assert downloaded.paths == {key: destination / filename for key, filename in export.items()}
    reopened = create_asr_resolver(model, local_dir=destination)
    assert reopened.offline
    assert reopened.resolve_model() == downloaded
    assert create_asr_resolver(model, local_dir=destination / subfolder, subfolder="").resolve_model() == downloaded

    overrides = Resolver(spec, revision="preview", subfolder="", offline=True)
    assert overrides.revision == "preview"
    assert overrides.subfolder == Path()

    other_repo = Resolver(spec, repo_id="example/model")
    assert other_repo.revision is None
    assert other_repo.subfolder == Path()


@pytest.mark.parametrize("model", get_args(AsrTypeNames))
def test_model_types(model: AsrTypeNames, tmp_path: Path) -> None:
    resolver = create_asr_resolver(model, local_dir=tmp_path)
    assert issubclass(resolver.model_type, BaseAsr)
    assert resolver.offline
    assert resolver.local_dir == tmp_path
    assert resolver.repo_id is None


def test_custom_model_type() -> None:
    resolver = Resolver.from_model("alphacep/vosk-model-ru", _ASR_MODELS["kaldi-rnnt"])
    assert resolver.model_type == KaldiTransducer
    assert not resolver.offline
    assert resolver.local_dir is None
    assert resolver.repo_id == "alphacep/vosk-model-ru"


def test_custom_model_type_with_path(tmp_path: Path) -> None:
    resolver = Resolver(_ASR_MODELS["kaldi-rnnt"], local_dir=tmp_path)
    assert resolver.model_type == KaldiTransducer
    assert resolver.offline
    assert resolver.local_dir == tmp_path
    assert resolver.repo_id is None


@pytest.mark.parametrize("model", [name for name, spec in _VAD_MODELS.items() if spec.repo_id is not None])
def test_vad_with_path(model: str, tmp_path: Path) -> None:
    resolver = create_vad_resolver(model, local_dir=tmp_path)
    assert resolver.model_type in get_args(VadTypes)
    assert resolver.offline
    assert resolver.local_dir == tmp_path
    assert isinstance(resolver.repo_id, str)


@pytest.mark.parametrize("model", get_args(VadTypeNames))
def test_vad_types(model: VadTypeNames, tmp_path: Path) -> None:
    resolver = create_vad_resolver(model, local_dir=tmp_path)
    assert resolver.model_type in get_args(VadTypes)
    assert resolver.offline
    assert resolver.local_dir == tmp_path
    assert resolver.repo_id is None


def test_se() -> None:
    resolver = create_se_resolver("wespeaker/wespeaker-voxceleb-resnet34")
    assert issubclass(resolver.model_type, WespeakerEmbeddings)
    assert not resolver.offline
    assert resolver.local_dir is None
    assert isinstance(resolver.repo_id, str)


def test_se_with_path(tmp_path: Path) -> None:
    resolver = create_se_resolver(local_dir=tmp_path)
    assert issubclass(resolver.model_type, WespeakerEmbeddings)
    assert resolver.offline
    assert resolver.local_dir == tmp_path
    assert resolver.repo_id is None


# Argument and configuration validation.


def test_model_not_supported_error(tmp_path: Path) -> None:
    with pytest.raises(ModelNotSupportedError):
        create_asr_resolver("xxx", local_dir=tmp_path)

    with pytest.raises(ModelNotSupportedError):
        create_asr_resolver("owner/unknown", repo_id="me/export")


@pytest.mark.parametrize("model", get_args(AsrTypeNames))
def test_no_model_name_or_path_specified_error(model: AsrTypeNames) -> None:
    with pytest.raises(NoModelNameOrPathSpecifiedError):
        create_asr_resolver(model)


@pytest.mark.parametrize("model", get_args(AsrTypeNames))
def test_missing_model_and_nonexistent_local_dir_error(model: AsrTypeNames, tmp_path: Path) -> None:
    with pytest.raises(NoModelNameOrPathSpecifiedError):
        create_asr_resolver(model, local_dir=Path(tmp_path, "model"))


@pytest.mark.parametrize("model", get_args(AsrTypeNames))
def test_local_dir_is_file_error(model: AsrTypeNames, tmp_path: Path) -> None:
    Path(tmp_path, "model").write_text("test")
    with pytest.raises(ModelPathNotDirectoryError):
        create_asr_resolver(model, local_dir=Path(tmp_path, "model"))


@pytest.mark.parametrize("subfolder", ["..", "../export", "export/../model", "/export"])
def test_invalid_subfolder(subfolder: str) -> None:
    with pytest.raises(ValueError, match="Subfolder must be a relative path"):
        create_asr_resolver("example/model", subfolder=subfolder)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path semantics")
@pytest.mark.parametrize("subfolder", [r"\export", "C:export", "C:/export", r"\\server\share\export"])
def test_invalid_windows_subfolder(subfolder: str) -> None:
    with pytest.raises(ValueError, match="Subfolder must be a relative path"):
        create_asr_resolver("example/model", subfolder=subfolder)


@pytest.mark.parametrize("subfolder", ["*", "**", "exports/**/int8", "export?", "export[12]"])
def test_subfolder_rejects_glob_patterns(subfolder: str) -> None:
    with pytest.raises(ValueError, match="glob patterns"):
        create_asr_resolver("example/model", subfolder=subfolder)


@pytest.mark.parametrize(
    "config_json",
    [
        '{"model_type": "xxx"}',
        '{"model_type": "alphacep/vosk-model-ru"}',
        "{}",
        '{"model_type": null}',
        '{"model_type": 1}',
        '{"model_type": false}',
        '{"model_type": []}',
        '{"model_type": {}}',
        "[]",
        "null",
        '"text"',
        "1",
        "false",
    ],
)
def test_invalid_model_type_in_config_error(tmp_path: Path, config_json: str) -> None:
    Path(tmp_path, "config.json").write_text(config_json)
    with pytest.raises(InvalidModelTypeInConfigError):
        create_asr_resolver("onnx-community/whisper-tiny", local_dir=tmp_path)


# Local model resolution.


@pytest.mark.parametrize("directory", ["", "onnx/combined-v0.1.0-int8"])
def test_config_selects_complete_export(tmp_path: Path, directory: str) -> None:
    model_dir = tmp_path / directory
    expected = write_files(model_dir, NEMO_FILES)
    config_path = model_dir / "config.json"
    config_path.write_text('{"model_type": "nemo-conformer-tdt"}')
    write_files(tmp_path / "other", NEMO_FILES)
    resolver = create_asr_resolver("example/model", local_dir=model_dir, revision="release")
    assert resolver.offline
    assert resolver.model_type is NemoConformerTdt
    assert resolver.resolve_config() == {"model_type": "nemo-conformer-tdt"}
    resolved = resolver.resolve_model(quantization="int8")
    assert resolved.paths == expected | {"config": config_path}
    assert resolved.config == {"model_type": "nemo-conformer-tdt"}


@pytest.mark.parametrize(
    ("model", "graph_dir", "quantization"),
    [
        ("alphacep/vosk-model-ru", "am-onnx", "int8"),
        ("alphacep/vosk-model-small-ru", "am", "int8"),
        ("alphacep/vosk-model-tajik", "am-onnx", None),
        ("kaldi-rnnt", "am", "int8"),
    ],
)
@pytest.mark.parametrize("subfolder", ["", "export"])
def test_kaldi_file_layout(
    tmp_path: Path, model: str, graph_dir: str, quantization: str | None, subfolder: str
) -> None:
    suffix = f".{quantization}" if quantization else ""
    expected = write_files(
        tmp_path / subfolder,
        {
            "encoder": f"{graph_dir}/encoder{suffix}.onnx",
            "decoder": f"{graph_dir}/decoder{suffix}.onnx",
            "joiner": f"{graph_dir}/joiner{suffix}.onnx",
            "vocab": "lang/tokens.txt",
        },
    )
    resolver = create_asr_resolver(model, local_dir=tmp_path / subfolder)
    assert resolver.resolve_model(quantization=quantization).paths == expected


@pytest.mark.parametrize("subfolder", ["", "export"])
@pytest.mark.parametrize("has_generation_config", [False, True])
def test_whisper_file_layout(tmp_path: Path, subfolder: str, has_generation_config: bool) -> None:
    expected = write_files(
        tmp_path / subfolder,
        {
            "encoder": "onnx/encoder_model.int8.onnx",
            "decoder": "onnx/decoder_model_merged.int8.onnx",
            "vocab": "vocab.json",
            "added_tokens": "added_tokens.json",
            "config": "config.json",
        },
    )
    expected["config"].write_text('{"model_type": "whisper"}')
    if has_generation_config:
        expected["generation_config"] = tmp_path / subfolder / "generation_config.json"
        expected["generation_config"].write_text("{}", encoding="utf-8")
    resolver = create_asr_resolver("onnx-community/whisper-tiny", local_dir=tmp_path / subfolder)
    assert resolver.resolve_model(quantization="int8").paths == expected


@pytest.mark.parametrize("subfolder", ["", "export"])
def test_pyannote_file_layout(tmp_path: Path, subfolder: str) -> None:
    expected = write_files(tmp_path / subfolder, {"model": "onnx/model.int8.onnx", "config": "config.json"})
    expected["config"].write_text('{"model_type": "pyannote"}')
    resolver = create_vad_resolver("onnx-community/pyannote-segmentation-3.0", local_dir=tmp_path / subfolder)
    assert resolver.resolve_model(quantization="int8").paths == expected


@pytest.mark.parametrize("subfolder", ["", "export"])
def test_custom_model_without_config(tmp_path: Path, subfolder: str) -> None:
    spec = ModelSpec(object, lambda _quantization: {"model": "model.onnx"})
    expected = write_files(tmp_path / subfolder, {"model": "model.onnx"})
    resolver = Resolver(spec, local_dir=tmp_path / subfolder)
    resolved = resolver.resolve_model()
    assert resolved.paths == expected
    assert resolved.metadata == resolved.config == {}


def test_resolved_model_files(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    config.write_text('{"model_type": "nemo-conformer-ctc"}', encoding="utf-8")
    (tmp_path / "README.md").write_text("---\nlanguage: en\n---\n", encoding="utf-8")
    write_files(tmp_path, {"model": "model.onnx", "vocab": "vocab.txt"})
    resolver = create_asr_resolver(local_dir=tmp_path)
    config.write_text('{"model_type": "nemo-conformer-ctc", "language_slots": {"en": 1}}', encoding="utf-8")
    files = resolver.resolve_model()
    assert files.config["language_slots"] == {"en": 1}
    assert files.metadata["language"] == "en"
    assert files.paths["config"] == config
    assert files.paths["readme"] == tmp_path / "README.md"


def test_model_info_without_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    (tmp_path / "README.md").write_text("---\nlanguage: en\n---\n", encoding="utf-8")
    (tmp_path / "config.json").write_text('{"max_audio_samples": 8000}', encoding="utf-8")
    asr = create_asr_resolver("t-one-ctc", local_dir=tmp_path)
    files = ModelFiles({}, asr.resolve_config(), asr.resolve_metadata())
    info = assert_type(asr.model_type.get_model_info(files), AsrModelInfo)
    assert info == AsrModelInfo(sample_rate=8000, max_audio_samples=8000)
    assert info.max_audio_duration_s == 1
    vad = create_vad_resolver("silero", local_dir=tmp_path)
    assert assert_type(vad.model_type.get_model_info(ModelFiles({})), VadModelInfo).supported_sample_rates == (
        16000,
        8000,
    )
    se = create_se_resolver(local_dir=tmp_path)
    assert assert_type(se.model_type.get_model_info(ModelFiles({})), SeModelInfo).sample_rate == 16000


def test_missing_optional_metadata(tmp_path: Path) -> None:
    resolver = create_asr_resolver("whisper", local_dir=tmp_path)
    assert resolver.resolve_config() == {}
    with pytest.raises(ModelFileNotFoundError):
        resolver.resolve_config(required=True)
    assert resolver.resolve_metadata() == {}


@pytest.mark.parametrize("metadata", ["language: [", "language: ru\ntags: 1"])
def test_invalid_metadata(tmp_path: Path, metadata: str) -> None:
    (tmp_path / "README.md").write_text(f"---\n{metadata}\n---\n", encoding="utf-8")
    (tmp_path / "model.onnx").touch()
    resolver = Resolver(ModelSpec(WhisperHf, lambda _: {"model": "model.onnx"}), local_dir=tmp_path)
    assert resolver.resolve_model().metadata == {}
    assert resolver.resolve_metadata() == {}


def test_metadata_resolution_error(monkeypatch: pytest.MonkeyPatch) -> None:
    resolver = create_asr_resolver("gigaam-v3-ctc")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", Mock(side_effect=TypeError))
    with pytest.raises(TypeError):
        resolver.resolve_metadata()


def test_local_model_info_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    download = Mock()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    (tmp_path / "README.md").write_text("---\nlanguage: EN\nlicense: mit\n---\n", encoding="utf-8")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    spec = ModelSpec(WhisperHf, lambda _: {"model": "model.onnx"})
    resolver = Resolver(spec, local_dir=tmp_path, repo_id="example/model", offline=False)
    assert resolver.resolve_config() == {}
    metadata = resolver.resolve_metadata()
    assert metadata["language"] == "EN"
    assert metadata["license"] == "mit"
    download.assert_not_called()


@pytest.mark.parametrize("offline", [True, False])
def test_optional_files_in_partial_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline: bool) -> None:
    requests = []

    def download(_repo_id: str, **kwargs: Any) -> str:
        if not kwargs["local_files_only"]:
            (name,) = kwargs["allow_patterns"]
            requests.append(name)
            content = '{"version": 3}' if name == "config.json" else "---\nlanguage: ru\n---\n"
            (tmp_path / name).write_text(content, encoding="utf-8")
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    resolver = create_asr_resolver("gigaam-v3-ctc", offline=offline)
    assert resolver.resolve_config() == ({} if offline else {"version": 3})
    assert resolver.resolve_metadata().get("language") == (None if offline else "ru")
    assert requests == ([] if offline else ["config.json", "README.md"])


def test_model_info_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def download(repo_id: str, **kwargs: Any) -> str:
        assert repo_id == "example/model"
        assert kwargs["revision"] == "release"
        assert kwargs["allow_patterns"] in (["export/config.json"], ["README.md"])
        if kwargs["local_files_only"]:
            msg = "cache miss"
            raise LocalEntryNotFoundError(msg)
        if kwargs["allow_patterns"] == ["export/config.json"]:
            (tmp_path / "export").mkdir()
            (tmp_path / "export/config.json").write_text('{"max_audio_samples": 32000}', encoding="utf-8")
        else:
            (tmp_path / "README.md").write_text("---\nlanguage: [fr, EN]\n---\n", encoding="utf-8")
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    resolver = create_asr_resolver("gigaam-v3-ctc", repo_id="example/model", revision="release", subfolder="export")
    info = resolver.model_type.get_model_info(ModelFiles({}, resolver.resolve_config(), resolver.resolve_metadata()))
    assert info == AsrModelInfo(supported_languages=("en", "fr"), max_audio_samples=32000)


@pytest.mark.parametrize(
    ("model", "config", "expected"),
    [
        ("qwen3-asr", '{"language_slots": {"zh": [], "en": []}}', ("en", "zh")),
        ("tinyasr", '{"language_slots": {"ru": 0, "en": 1}}', ("en", "ru")),
        ("sensevoice", '{"language_slots": {"auto": 0, "nospeech": 1, "zh": 2}}', ("zh",)),
        ("cohere-transcribe-2", '{"language_slots": {"fr": 1}}', ("fr",)),
    ],
)
def test_model_info_config_languages(tmp_path: Path, model: str, config: str, expected: tuple[str, ...]) -> None:
    (tmp_path / "README.md").write_text("---\nlanguage: pl\n---\n", encoding="utf-8")
    (tmp_path / "config.json").write_text(config, encoding="utf-8")
    resolver = create_asr_resolver(model, local_dir=tmp_path)
    info = resolver.model_type.get_model_info(ModelFiles({}, resolver.resolve_config(), resolver.resolve_metadata()))
    assert info.supported_languages == expected


def test_without_onnxruntime(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {"model": "v3_ctc.int8.onnx", "vocab": "v3_vocab.txt", "vad": "silero_vad.onnx", "se": "se/speaker.onnx"},
    )
    # Start with a fresh import graph because the test suite already imports ONNX Runtime.
    code = """
import sys
from pathlib import Path

sys.modules["onnxruntime"] = None
from onnx_asr.manager import Manager
from onnx_asr.model_specs import create_asr_resolver, create_se_resolver, create_vad_resolver

try:
    Manager()
except ModuleNotFoundError as exc:
    assert "onnx-asr[cpu]" in str(exc)
else:
    raise AssertionError("Expected missing ONNX Runtime")

root = Path(sys.argv[1])
asr = create_asr_resolver("gigaam-v3-ctc", local_dir=root)
files = asr.resolve_model(quantization="int8")
assert asr.model_type.get_model_info(files).sample_rate == 16000
assert files.paths["model"] == root / "v3_ctc.int8.onnx"
assert create_vad_resolver("silero", local_dir=root).resolve_model().paths["model"] == root / "silero_vad.onnx"
assert create_se_resolver(local_dir=root / "se").resolve_model().paths["model"] == root / "se/speaker.onnx"
"""
    subprocess.run([sys.executable, "-c", code, tmp_path], check=True)  # noqa: S603


def test_without_huggingface_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = write_files(tmp_path, NEMO_FILES)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    resolver = create_asr_resolver("nemo-conformer-tdt", local_dir=tmp_path)
    assert resolver.offline
    assert resolver.resolve_model(quantization="int8").paths == expected

    with pytest.raises(NoModelNameOrPathSpecifiedError):
        create_asr_resolver("nemo-conformer-tdt", local_dir=tmp_path, offline=False)

    config_path = tmp_path / "config.json"
    config_path.write_text('{"model_type": "nemo-conformer-tdt"}')
    monkeypatch.chdir(tmp_path.parent)
    relative_path = f"./{tmp_path.name}"
    resolver = create_asr_resolver(relative_path)
    assert resolver.model_type is NemoConformerTdt
    assert resolver.resolve_model(quantization="int8").paths == {
        key: path.relative_to(tmp_path.parent) for key, path in (expected | {"config": config_path}).items()
    }

    with pytest.raises(ValueError, match=r"Specify the local directory .* not both"):
        load_model(relative_path, path=tmp_path)


def test_missing_config_for_model_type_detection(tmp_path: Path) -> None:
    with pytest.raises(ModelFileNotFoundError):
        create_asr_resolver("onnx-community/whisper-tiny", local_dir=tmp_path)


def test_missing_vocabulary_does_not_fall_back_to_root(tmp_path: Path) -> None:
    expected = write_files(tmp_path / "export", NEMO_FILES)
    expected["vocab"].rename(tmp_path / "vocab.txt")
    resolver = create_asr_resolver("nemo-conformer-tdt", local_dir=tmp_path / "export")
    with pytest.raises(ModelFileNotFoundError):
        resolver.resolve_model(quantization="int8")


# Model file search.


def test_missing_optional_file_skips_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = ModelSpec(object, lambda _: {"model": "model.onnx", "generation": OptionalFile("generation_config.json")})
    expected = write_files(tmp_path, {"model": "model.onnx"})
    download = Mock()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    resolver = Resolver(spec, local_dir=tmp_path, repo_id="example/model", offline=False)
    assert resolver.resolve_model().paths == expected
    download.assert_not_called()


@pytest.mark.parametrize("has_metadata", [False, True])
def test_cached_model_with_optional_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_metadata: bool
) -> None:
    spec = ModelSpec(object, lambda _: {"model": "model.onnx", "generation": OptionalFile("generation_config.json")})
    expected = write_files(tmp_path / "export", {"model": "model.onnx"})
    if has_metadata:
        expected.update(write_files(tmp_path, {"readme": "README.md", "generation": "export/generation_config.json"}))

    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    resolver = Resolver(spec, repo_id="example/model", subfolder="export", offline=True)
    assert resolver.resolve_model().paths == expected
    download.assert_called_once()
    assert download.call_args.kwargs["local_files_only"]
    patterns = download.call_args.kwargs["allow_patterns"]
    assert "README.md" not in patterns
    assert "export/generation_config.json" not in patterns


def test_optional_file_pattern_ambiguity(tmp_path: Path) -> None:
    spec = ModelSpec(object, lambda _: {"generation": OptionalFile("*/generation_config.json")})
    for directory in ("first", "second"):
        write_files(tmp_path / directory, {"generation": "generation_config.json"})
    with pytest.raises(MoreThanOneModelFileFoundError):
        Resolver(spec, local_dir=tmp_path).resolve_model()


@pytest.mark.parametrize("suffix", ["onnx", "ort"])
def test_model_file_pattern_ambiguity(tmp_path: Path, suffix: str) -> None:
    for directory in ("first", "second"):
        write_files(
            tmp_path / directory,
            {"encoder": f"onnx/encoder_model.int8.{suffix}", "decoder": f"onnx/decoder_model_merged.int8.{suffix}"},
        )
    resolver = create_asr_resolver("whisper", local_dir=tmp_path)
    with pytest.raises(MoreThanOneModelFileFoundError):
        resolver.resolve_model(quantization="int8")


@pytest.mark.parametrize(
    ("pattern", "filename"),
    [("**/config.json", "config.json"), ("**/model.onnx", "model.onnx"), ("**/model.onnx", "model.ort")],
)
def test_file_search_ignores_directories(tmp_path: Path, pattern: str, filename: str) -> None:
    for name in {Path(pattern).name, filename}:
        (tmp_path / "decoy" / name).mkdir(parents=True, exist_ok=True)
    expected = write_files(tmp_path / "export", {"file": filename})
    resolver = Resolver(ModelSpec(object, lambda _: {"file": pattern}), local_dir=tmp_path)
    assert resolver.resolve_model().paths["file"] == expected["file"]


def test_onnx_preferred_over_ort(tmp_path: Path) -> None:
    expected = write_files(tmp_path, NEMO_FILES)
    write_files(tmp_path, {"encoder": "encoder-model.int8.ort", "decoder_joint": "decoder_joint-model.int8.ort"})
    resolver = create_asr_resolver("nemo-conformer-tdt", local_dir=tmp_path)
    assert resolver.resolve_model(quantization="int8").paths == expected


def test_subfolder_ort_fallback(tmp_path: Path) -> None:
    expected = write_files(tmp_path / "export", NEMO_FILES)
    for key in ("encoder", "decoder_joint"):
        path = expected[key]
        path.rename(path.with_suffix(".ort"))
        expected[key] = path.with_suffix(".ort")
    resolver = create_asr_resolver("nemo-conformer-tdt", local_dir=tmp_path / "export")
    assert resolver.resolve_model(quantization="int8").paths == expected


# Downloads without network access.


@pytest.mark.parametrize("has_generation_config", [True, False])
def test_whisper_generation_config_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_generation_config: bool
) -> None:
    repo_files = {
        "encoder": "export/onnx/encoder_model.onnx",
        "decoder": "export/onnx/decoder_model_merged.onnx",
        "vocab": "export/vocab.json",
        "added_tokens": "export/added_tokens.json",
    }
    if has_generation_config:
        repo_files["generation_config"] = "export/generation_config.json"
    mock_snapshot_download(tmp_path, monkeypatch, repo_files)
    resolver = create_asr_resolver("whisper", repo_id="example/model", subfolder="export")
    assert resolver.resolve_model().paths == {key: tmp_path / file for key, file in repo_files.items()}


def test_local_readme_from_root(tmp_path: Path) -> None:
    expected = write_files(tmp_path / "export", NEMO_FILES)
    (tmp_path / "export" / "README.md").touch()
    resolver = create_asr_resolver("nemo-parakeet-tdt-0.6b-v3", local_dir=tmp_path, subfolder="export", offline=True)
    assert resolver.resolve_model(quantization="int8").paths == expected
    expected.update(write_files(tmp_path, {"readme": "README.md"}))
    assert resolver.resolve_model(quantization="int8").paths == expected


@pytest.mark.parametrize(("cached", "offline"), [(False, False), (True, False), (True, True)])
def test_remote_revision_and_subfolder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: bool, offline: bool
) -> None:
    model_subfolder = "onnx/release"
    expected = write_files(tmp_path / model_subfolder, NEMO_FILES)
    expected.update(write_files(tmp_path, {"readme": "README.md"}))
    config_path = tmp_path / model_subfolder / "config.json"
    config_path.write_text('{"model_type": "nemo-conformer-tdt"}')
    calls: list[dict[str, Any]] = []

    def download(repo_id: str, **kwargs: Any) -> str:
        calls.append(kwargs)
        assert repo_id == "example/model"
        assert kwargs["revision"] == "fixed-commit"
        if kwargs["local_files_only"] and not cached:
            msg = "cache miss"
            raise LocalEntryNotFoundError(msg)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    resolver = create_asr_resolver(
        repo_id="example/model", subfolder=model_subfolder, revision="fixed-commit", offline=offline
    )
    resolved = resolver.resolve_model(quantization="int8")
    assert resolved.paths == expected | {"config": config_path}
    assert resolved.config == {"model_type": "nemo-conformer-tdt"}
    flags = [True] if cached else [True, False]
    assert [call["local_files_only"] for call in calls] == flags * 2
    assert calls[0]["allow_patterns"] == [f"{model_subfolder}/config.json"]
    expected_patterns = {
        f"{model_subfolder}/config.json",
        f"{model_subfolder}/config.yaml",
        f"{model_subfolder}/vocab.txt",
        f"{model_subfolder}/encoder-model?int8.onnx",
        f"{model_subfolder}/decoder_joint-model?int8.onnx",
        f"{model_subfolder}/encoder-model?int8.ort",
        f"{model_subfolder}/decoder_joint-model?int8.ort",
        f"{model_subfolder}/encoder-model?int8.onnx?data",
        f"{model_subfolder}/decoder_joint-model?int8.onnx?data",
    }
    if not cached:
        expected_patterns.add("README.md")
    assert set(calls[-1]["allow_patterns"]) == expected_patterns


@pytest.mark.parametrize("directory", ["", "nested/deep"])
@pytest.mark.parametrize("graph_dir", ["", "onnx/deep"])
def test_recursive_download_patterns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory: str, graph_dir: str
) -> None:
    spec = ModelSpec(object, lambda _quantization: {"model": "**/model.onnx"})
    model_dir = Path("exports") / directory / "int8"
    repo_files = {
        "config": (model_dir / "config.json").as_posix(),
        "model": (model_dir / graph_dir / "model.onnx").as_posix(),
    }

    mock_snapshot_download(tmp_path, monkeypatch, repo_files)
    resolver = Resolver(spec, repo_id="example/model", subfolder=model_dir.as_posix())
    assert resolver.resolve_model().paths == {key: tmp_path / file for key, file in repo_files.items()}


def test_download_ort_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_files = {
        "encoder": "export/encoder-model.int8.ort",
        "decoder_joint": "export/decoder_joint-model.int8.ort",
        "vocab": "export/vocab.txt",
    }

    mock_snapshot_download(tmp_path, monkeypatch, repo_files)
    resolver = create_asr_resolver("nemo-parakeet-tdt-0.6b-v3", subfolder="export")
    assert resolver.resolve_model(quantization="int8").paths == {
        key: tmp_path / file for key, file in repo_files.items()
    }


@pytest.mark.parametrize("data_suffix", [".data", "_data"])
def test_download_external_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_suffix: str) -> None:
    repo_files = {key: f"export/{file}" for key, file in NEMO_FILES.items()}
    data_file = repo_files["encoder"] + data_suffix
    repo_files["data"] = data_file

    mock_snapshot_download(tmp_path, monkeypatch, repo_files)
    resolver = create_asr_resolver("nemo-parakeet-tdt-0.6b-v3", subfolder="export")
    assert resolver.resolve_model(quantization="int8").paths == {
        key: tmp_path / file for key, file in repo_files.items() if key != "data"
    }
    assert (tmp_path / data_file).is_file()


def test_download_rejects_multiple_recursive_components(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = ModelSpec(object, lambda _quantization: {"model": "**/onnx/**/model.onnx"})

    def download(*_args: object, **_kwargs: Any) -> str:
        pytest.fail("Invalid patterns must be rejected before downloading")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    resolver = Resolver(spec, repo_id="example/model", offline=True)
    with pytest.raises(ValueError, match="At most one"):
        resolver.resolve_model()


@pytest.mark.parametrize("offline", [False, True])
def test_missing_config_does_not_fall_back_to_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline: bool
) -> None:
    (tmp_path / "config.json").write_text('{"model_type": "nemo-conformer-tdt"}')
    calls: list[dict[str, Any]] = []

    def download(_repo_id: str, **kwargs: Any) -> str:
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    with pytest.raises(ModelFileNotFoundError):
        create_asr_resolver("example/model", subfolder="export", offline=offline)
    assert all(call["allow_patterns"] == ["export/config.json"] for call in calls)
    if offline:
        assert all(call["local_files_only"] for call in calls)


def test_offline_incomplete_snapshot_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_incomplete(*_args: object, **_kwargs: object) -> str:
        message = "incomplete snapshot"
        raise LocalEntryNotFoundError(message)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", raise_incomplete)
    with pytest.raises(ModelFileNotFoundError):
        create_asr_resolver("onnx-community/whisper-tiny", offline=True).resolve_model(quantization="fp16")


# Loading options.


@pytest.mark.parametrize("load_function", [load_model, load_vad, pytest.param(create_se_resolver, id="create_se")])
def test_public_parameters_reach_resolver(
    load_function: Callable[..., object], monkeypatch: pytest.MonkeyPatch
) -> None:
    models: list[object] = []

    def create_resolver(model: str | None, **kwargs: Any) -> None:
        models.append(model)
        assert kwargs["repo_id"] == "example/model"
        assert kwargs["subfolder"] == "export"
        assert kwargs["revision"] == "release"
        msg = "resolver reached"
        raise RuntimeError(msg)

    resolver = Mock(side_effect=lambda _specs, **kwargs: create_resolver(None, **kwargs))
    resolver.from_model.side_effect = lambda model, _specs, **kwargs: create_resolver(model, **kwargs)
    monkeypatch.setattr("onnx_asr.model_specs.Resolver", resolver)
    with pytest.raises(RuntimeError, match="resolver reached"):
        load_function(repo_id="example/model", subfolder="export", revision="release")
    assert models == [None]


# Integration tests using Hugging Face repositories or cache.


@pytest.mark.parametrize(
    ("model", "expected_type"),
    [
        ("alphacep/vosk-model-ru", KaldiTransducer),
        ("alphacep/vosk-model-small-ru", KaldiTransducer),
        ("t-tech/t-one", TOneCtc),
        ("onnx-community/whisper-tiny", WhisperHf),
        ("istupakov/canary-180m-flash-onnx", NemoConformerAED),
    ],
)
def test_model_repos(model: str, expected_type: type[Asr]) -> None:
    resolver = create_asr_resolver(model)
    assert resolver.model_type == expected_type
    assert not resolver.offline
    assert resolver.local_dir is None
    assert resolver.repo_id == model


@pytest.mark.parametrize("model", get_args(VadNames))
def test_vad(model: str) -> None:
    resolver = create_vad_resolver(model)
    assert resolver.model_type in get_args(VadTypes)
    assert not resolver.offline
    assert resolver.local_dir is None
    assert isinstance(resolver.repo_id, str)


def test_offline_model_file_not_found_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}')

    def download(_repo_id: str, **kwargs: Any) -> str:
        assert kwargs["local_files_only"]
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    resolver = create_asr_resolver("example/model", offline=True)

    with pytest.raises(ModelFileNotFoundError, match=r"encoder_model\?fp16\.onnx"):
        resolver.resolve_model(quantization="fp16")


@pytest.mark.parametrize("offline", [False, True])
def test_optional_config_not_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline: bool) -> None:
    mock_snapshot_download(tmp_path, monkeypatch, {})
    resolver = create_asr_resolver("alphacep/vosk-model-small-ru", offline=offline)
    assert resolver.resolve_config() == {}


def test_resolve_model_file_not_found_error() -> None:
    resolver = create_asr_resolver("onnx-community/whisper-tiny")
    with pytest.raises(ModelFileNotFoundError):
        resolver.resolve_model(quantization="xxx")


def test_resolve_vad_file_not_found_error() -> None:
    resolver = create_vad_resolver("silero")
    with pytest.raises(ModelFileNotFoundError):
        resolver.resolve_model(quantization="xxx")


def test_more_than_one_model_file_found_error() -> None:
    resolver = create_asr_resolver("onnx-community/whisper-tiny.en")
    with pytest.raises(MoreThanOneModelFileFoundError):
        resolver.resolve_model(quantization="*int8")


def test_offline_loading_after_download() -> None:
    create_asr_resolver("onnx-community/whisper-tiny").resolve_model(quantization="uint8")

    create_asr_resolver("onnx-community/whisper-tiny", offline=True).resolve_model(quantization="uint8")
