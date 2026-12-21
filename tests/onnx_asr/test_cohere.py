import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest

import onnx_asr
from onnx_asr.adapters import TextResultsAsrAdapter
from onnx_asr.models.cohere import CohereTranscribe
from onnx_asr.models.cohere_alignment import CohereAlignment
from onnx_asr.utils import LanguageNotSupportedError, ModelFileNotFoundError, decode_utf8


def write_alignment(tmp_path: Path) -> Path:
    path = tmp_path / "alignment.json"
    config = {
        "vocab": {"▁": 0, "▁hi": 1, "é": 2, "磁": 3, "石": 4, "h": 5, "i": 6},
        "merges": [["▁", "h"], ["▁h", "i"]],
        "blank_id": 0,
        "word_boundary_window_frames": 4,
        "word_boundary_penalty": 0.1,
        "word_boundary_min_duration_frames": 6,
    }
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


@pytest.fixture
def alignment(tmp_path: Path) -> CohereAlignment:
    return CohereAlignment(write_alignment(tmp_path), subsampling_factor=8)


@pytest.fixture
def encode() -> Mock:
    logits, boundary = Mock(), Mock()
    scores = np.zeros((2, 3, 7), np.float32)
    scores[:, :, 1] = 1
    logits.numpy.return_value = scores
    boundary.numpy.return_value = np.zeros((2, 20, 2), np.float32)
    base = (Mock(), Mock())
    return Mock(side_effect=lambda _features, _lengths, outputs: (*base, logits, boundary) if outputs else base)


@pytest.fixture
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encode: Mock) -> TextResultsAsrAdapter:
    write_alignment(tmp_path)
    config = {
        "model_type": "cohere-transcribe-2",
        "language_slots": {"en": 7},
        "features_size": 128,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    # The configured language slot determines the prompt ID, even without an <|en|> token.
    vocab = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|clean|>"]
    vocab += ["<|unklang|>", "<|english|>", "<|ru|>", "<|endoftext|>", "<|nospeech|>"]
    vocab += ["▁Hi", "<0xC3>", "<0xA9>", "<pad>", "<unk>"]
    (tmp_path / "vocab.txt").write_text("".join(f"{t} {i}\n" for i, t in enumerate(vocab)), encoding="utf-8")
    for name in ("encoder", "decoder"):
        (tmp_path / f"{name}-model.onnx").touch()
    cache = Mock(shape=[8, "batch", "past", 512], type="tensor(float)")
    cache.name = "decoder_mems"
    decoder = Mock()
    decoder.get_inputs.return_value = [cache]
    decoder.get_output_memory_infos.return_value = [Mock(device_id=0)]
    decoder.get_output_memory_infos.return_value[0].name = "Cpu"
    monkeypatch.setattr("onnx_asr.models.nemo.create_onnx_session", Mock(side_effect=[Mock(), decoder]))
    adapter = onnx_asr.load_model(path=tmp_path, preprocessor_config={"use_numpy_preprocessors": True})
    assert isinstance(adapter.asr, CohereTranscribe)
    monkeypatch.setattr(adapter.asr, "_encode", encode)
    return adapter


def test_cohere_batch(model: TextResultsAsrAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    assert model.max_audio_duration_s is None
    assert model.supported_languages == ("en",)
    generate = Mock(
        return_value=[(0, 11, -1.0), (1, 10, -2.0), (0, 12, -3.0), (0, 13, -4.0), (1, 14, -5.0), (1, 15, -6.0)]
    )
    monkeypatch.setattr(model.asr, "_generate", generate)
    speech, silence = model.with_timestamps().recognize([np.zeros(n, np.float32) for n in (3200, 1600)])
    assert generate.call_args.args[2] == [0, 1, 2, 3, 4, 6]
    assert speech.text == "Hié"
    assert speech.tokens == [" Hi", "", "é"]
    assert speech.logprobs == [-1.0, -3.0, -4.0]
    assert speech.language is None
    assert silence.text == ""
    assert silence.tokens == []
    assert silence.logprobs == []


@pytest.mark.parametrize(
    ("language", "verbatim", "prompt"),
    [(None, None, [0, 1, 2, 3, 4, 6]), (None, True, [0, 1, 2, 3, 4, 6]), ("en", False, [0, 1, 2, 3, 5, 7])],
)
def test_cohere_options(
    model: TextResultsAsrAdapter,
    monkeypatch: pytest.MonkeyPatch,
    language: str | None,
    verbatim: bool | None,
    prompt: list[int],
) -> None:
    generate = Mock(return_value=[(0, 11, -1.0)])
    monkeypatch.setattr(model.asr, "_generate", generate)
    result = model.with_timestamps().recognize(np.zeros(1600, np.float32), language=language, verbatim=verbatim)
    assert result.text == "Hi"
    assert result.language == language
    assert generate.call_args.args[2] == prompt


def test_cohere_validation(model: TextResultsAsrAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    preprocess = Mock()
    monkeypatch.setattr(model.asr, "_preprocessor", preprocess)
    audio = np.zeros(1600, np.float32)
    for code in ("ru", "unklang", ""):
        with pytest.raises(LanguageNotSupportedError):
            model.recognize(audio, language=code)
    preprocess.assert_not_called()


def test_cohere_requires_alignment(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"model_type": "cohere-transcribe-2"}', encoding="utf-8")
    for name in ("encoder-model.onnx", "decoder-model.onnx", "vocab.txt"):
        (tmp_path / name).touch()
    with pytest.raises(ModelFileNotFoundError, match=r"alignment\.json"):
        onnx_asr.load_model(path=tmp_path)


def test_cohere_boundaries(alignment: CohereAlignment) -> None:
    logits = np.eye(7, dtype=np.float32)[[1, 2]]
    boundary = np.full((16, 2), -10, np.float32)
    boundary[2, 0] = boundary[14, 1] = 10
    tokens = ["!", " Hi", "", "é", " ."]
    assert alignment.align(tokens, None, logits, boundary) == ([0.02] * 5, [0.14] * 5)


@pytest.mark.parametrize("language", [None, "ja", "zh"])
def test_cohere_cjk(alignment: CohereAlignment, language: str | None) -> None:
    logits = np.eye(7, dtype=np.float32)[[3, 4]]
    boundary = np.zeros((16, 2), np.float32)
    assert alignment.align(["", "", "磁", "石"], language, logits, boundary) == (
        [0.0, 0.0, 0.0, 0.08],
        [0.08, 0.08, 0.08, 0.16],
    )


@pytest.mark.parametrize("suffix", ["磁", "磁石"])
def test_cohere_mixed_script(alignment: CohereAlignment, suffix: str) -> None:
    logits = np.eye(7, dtype=np.float32)[[1, 3, 4]]
    boundary = np.zeros((24, 2), np.float32)
    starts, ends = alignment.align([" H", "i", " " + suffix], None, logits, boundary)
    assert starts == [0.0, 0.0, 0.08]
    assert ends == [0.08, 0.08, 0.24]


def test_cohere_short_alignment(alignment: CohereAlignment) -> None:
    logits = np.eye(7, dtype=np.float32)[[3]]
    boundary = np.zeros((8, 2), np.float32)
    # Two distinct labels fit at double resolution, but two 60 ms words cannot fit.
    assert alignment.align(["磁", "石"], None, logits, boundary) == ([0.0, 0.04], [0.04, 0.08])
    assert alignment.align(["磁", "磁"], None, logits, boundary) == (None, None)
    assert alignment.align(["!"], None, logits, boundary) == (None, None)
    assert alignment.align([], None, logits, boundary) == (None, None)


def test_cohere_timestamp_outputs(model: TextResultsAsrAdapter, monkeypatch: pytest.MonkeyPatch, encode: Mock) -> None:
    monkeypatch.setattr(model.asr, "_generate", Mock(return_value=[(0, 11, -1.0), (1, 11, -2.0)]))
    monkeypatch.setattr(model.asr, "_preprocessor", Mock(return_value=(Mock(), np.array([16, 12]))))
    batch: list[str | Path | npt.NDArray[np.float32]] = [np.zeros(n, np.float32) for n in (2560, 1920)]
    assert model.recognize(batch) == ["Hi", "Hi"]
    assert encode.call_args.args[2] == ()
    assert "_alignment" not in vars(model.asr)
    long, short = model.with_timestamps().recognize(batch)
    assert encode.call_args.args[2] == ("alignment_logits", "word_boundary_logits")
    assert long.end_timestamps == [0.16]
    assert short.end_timestamps == [0.12]


def test_cohere_subsampling(alignment: CohereAlignment) -> None:
    alignment.subsampling_factor = 4
    logits = np.eye(7, dtype=np.float32)[[3, 3, 4, 4]]
    boundary = np.zeros((16, 2), np.float32)
    assert alignment.align(["磁", "石"], "zh", logits, boundary) == ([0.0, 0.08], [0.08, 0.16])


def test_decode_utf8() -> None:
    assert decode_utf8([]) == []
    assert decode_utf8([b"\xe7", b"\xa3", b"\x81", b"\xe7"]) == ["", "", "磁", "\ufffd"]
