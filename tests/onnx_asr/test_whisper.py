import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import onnxruntime
import pytest

from onnx_asr.adapters import TextResultsAsrAdapter
from onnx_asr.models.whisper import WhisperHf, WhisperOrt, _DecodedBatch
from onnx_asr.models.whisper_alignment import align_tokens


def test_whisper_hf_detect_language_excludes_non_language_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    asr = WhisperHf.__new__(WhisperHf)
    asr._language_token_ids = np.array([1, 3], dtype=np.int64)
    features = onnxruntime.OrtValue.ortvalue_from_numpy(np.zeros((2, 1), dtype=np.float32))
    tokens = np.zeros((2, 1), dtype=np.int64)
    logits = np.array([[[0, 2, 8, 1]], [[0, 1, 8, 2]]], dtype=np.float32)
    monkeypatch.setattr(asr, "_create_state", Mock(return_value={}))
    monkeypatch.setattr(asr, "_decode", Mock(return_value=(logits, {})))

    np.testing.assert_array_equal(asr._detect_language(features, tokens), [1, 3])


def make_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_config: str = "{}",
    generation_config: str | None = None,
    tags: tuple[str, ...] = (),
) -> WhisperHf:
    files = {
        "config": tmp_path / "config.json",
        "vocab": tmp_path / "vocab.json",
        "added_tokens": tmp_path / "added_tokens.json",
        "encoder": tmp_path / "encoder_model.onnx",
        "decoder": tmp_path / "decoder_model_merged.onnx",
    }
    files["config"].write_text(model_config, encoding="utf-8")
    if generation_config is not None:
        files["generation_config"] = tmp_path / "generation_config.json"
        files["generation_config"].write_text(generation_config, encoding="utf-8")
    files["vocab"].write_text('{"<|startoftranscript|>": 0, "<|endoftext|>": 2, "[UH]": 6}', encoding="utf-8")
    added_tokens = {"<|en|>": 1, "<|de|>": 3, "<|transcribe|>": 4, "<|notimestamps|>": 5}
    added_tokens.update({tag: i for i, tag in enumerate(tags, start=7)})
    files["added_tokens"].write_text(json.dumps(added_tokens), encoding="utf-8")
    monkeypatch.setattr("onnx_asr.models.whisper.create_onnx_session", Mock())
    monkeypatch.setattr("onnx_asr.models.whisper.get_onnx_device", Mock(return_value=("cpu", 0)))
    asr = WhisperHf(files, Mock(), {})
    monkeypatch.setattr(asr, "_create_state", Mock(return_value={}))
    return asr


@pytest.mark.parametrize(
    ("model_config", "generation_config", "expected"),
    [
        ("{}", None, [1, 1]),
        ('{"suppress_tokens": [1], "begin_suppress_tokens": [3]}', None, [4, 3]),
        ('{"suppress_tokens": null, "begin_suppress_tokens": []}', None, [1, 1]),
        ("{}", '{"suppress_tokens": [1], "begin_suppress_tokens": [3]}', [4, 3]),
        ('{"suppress_tokens": [4], "begin_suppress_tokens": [1]}', '{"suppress_tokens": [1]}', [3, 3]),
        ('{"suppress_tokens": [1], "begin_suppress_tokens": [3]}', "{}", [1, 1]),
        (
            '{"suppress_tokens": [1], "begin_suppress_tokens": [3]}',
            '{"suppress_tokens": null, "begin_suppress_tokens": []}',
            [1, 1],
        ),
    ],
)
def test_whisper_hf_suppress_tokens(
    model_config: str,
    generation_config: str | None,
    expected: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asr = make_model(tmp_path, monkeypatch, model_config, generation_config)
    logits = np.array([[[0, 3, 0, 2, 1, 0, 0]]], dtype=np.float32)
    monkeypatch.setattr(asr, "_decode", Mock(side_effect=lambda *_: (logits.copy(), {})))

    features = onnxruntime.OrtValue.ortvalue_from_numpy(np.zeros((1, 1), dtype=np.float32))
    prefix = np.array([[0, 1, 4, 5]], dtype=np.int64)
    np.testing.assert_array_equal(asr._decoding(features, prefix, 6).tokens[0], expected)


_VERBATIM = tuple(f"[verbatim_{i}]" for i in range(1, 6))
_INTENDED = tuple(f"[intended_{i}]" for i in range(1, 6))


@pytest.mark.parametrize(
    ("verbatim", "prefix"),
    [(None, [7, 8, 9, 10, 11]), (True, [7, 8, 9, 10, 11]), (False, [12, 13, 14, 15, 16])],
)
def test_whisper_hf_crisper_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verbatim: bool | None, prefix: list[int]
) -> None:
    asr = make_model(
        tmp_path, monkeypatch, generation_config='{"begin_suppress_tokens": [2]}', tags=_VERBATIM + _INTENDED
    )
    features = onnxruntime.OrtValue.ortvalue_from_numpy(np.zeros((2, 1), dtype=np.float32))
    monkeypatch.setattr(asr, "_encode", Mock(return_value=features))
    logits = np.eye(17, dtype=np.float32)
    decode = Mock(side_effect=[(logits[ids, None], {}) for ids in ([1, 3], [2, 6], [2, 2])])
    monkeypatch.setattr(asr, "_decode", decode)

    results = asr.recognize_batch(
        np.zeros((2, 1600), dtype=np.float32), np.full(2, 1600, dtype=np.int64), verbatim=verbatim
    )

    assert [(result.text, result.language) for result in results] == [("", "en"), ("[UH]", "de")]
    detection, transcription, _ = [call.args[0] for call in decode.call_args_list]
    np.testing.assert_array_equal(detection, [[0], [0]])
    np.testing.assert_array_equal(transcription, [[*prefix, 0, 1, 4, 5], [*prefix, 0, 3, 4, 5]])


@pytest.mark.parametrize("tags", [_VERBATIM, _INTENDED, _VERBATIM + _INTENDED[:-1]])
def test_whisper_hf_partial_mode_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tags: tuple[str, ...]) -> None:
    asr = make_model(tmp_path, monkeypatch, generation_config='{"begin_suppress_tokens": [2]}', tags=tags)
    assert asr._verbatim_prefix is asr._intended_prefix is None
    np.testing.assert_array_equal(asr._begin_suppress_tokens, [2])


@pytest.mark.parametrize("mask_inputs", ["none", "vocab_mask", "required", "overridable"])
def test_whisper_ort_token_masks(mask_inputs: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {
        "model": tmp_path / "model.onnx",
        "config": tmp_path / "config.json",
        "vocab": tmp_path / "vocab.json",
        "added_tokens": tmp_path / "added_tokens.json",
    }
    files["config"].write_text('{"suppress_tokens": [1], "begin_suppress_tokens": [3]}', encoding="utf-8")
    files["vocab"].write_text('{"<|startoftranscript|>": 0, "<|endoftext|>": 2, "a": 6, "b": 7}', encoding="utf-8")
    files["added_tokens"].write_text(
        '{"<|en|>": 1, "<|ru|>": 3, "<|transcribe|>": 4, "<|notimestamps|>": 5}', encoding="utf-8"
    )
    model = Mock()
    vocab_mask = SimpleNamespace(name="vocab_mask", shape=[8])
    prefix_mask = SimpleNamespace(name="prefix_vocab_mask", shape=["batch_size", 8])
    model.get_inputs.return_value = {
        "none": [],
        "vocab_mask": [vocab_mask],
        "required": [vocab_mask, prefix_mask],
        "overridable": [],
    }[mask_inputs]
    model.get_overridable_initializers.return_value = [vocab_mask, prefix_mask] if mask_inputs == "overridable" else []
    model.run.side_effect = [
        (np.array([[[0, 1, 2]], [[0, 3, 2]]], dtype=np.int32),),
        (np.array([[[0, 1, 4, 5, 6, 2]], [[0, 3, 4, 5, 7, 2]]], dtype=np.int32),),
    ]
    monkeypatch.setattr("onnx_asr.models.whisper.create_onnx_session", Mock(return_value=model))
    features = np.zeros((2, 1), dtype=np.float32)
    preprocessor = Mock(return_value=(features, None))
    asr = WhisperOrt(files, Mock(return_value=preprocessor), {})

    results = list(
        asr.recognize_batch(
            np.zeros((2, 1600), dtype=np.float32), np.full(2, 1600, dtype=np.int64), need_timestamps=True
        )
    )
    assert [result.text for result in results] == ["a", "b"]
    assert [result.language for result in results] == ["en", "ru"]
    assert [result.tokens for result in results] == [["a"], ["b"]]
    assert all(r.timestamps is None and r.logprobs is None for r in results)

    detection, transcription = [call.args[1] for call in model.run.call_args_list]
    np.testing.assert_array_equal(transcription["decoder_input_ids"], [[0, 1, 4, 5], [0, 3, 4, 5]])
    if mask_inputs == "none":
        assert "vocab_mask" not in detection
        assert "vocab_mask" not in transcription
    else:
        np.testing.assert_array_equal(detection["vocab_mask"], [0, 1, 0, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(transcription["vocab_mask"], [1, 0, 1, 1, 1, 1, 1, 1])
    if mask_inputs in ("required", "overridable"):
        np.testing.assert_array_equal(detection["prefix_vocab_mask"], np.ones((2, 8), dtype=np.int32))
        np.testing.assert_array_equal(transcription["prefix_vocab_mask"], [[1, 1, 1, 0, 1, 1, 1, 1]] * 2)
    else:
        assert "prefix_vocab_mask" not in detection
        assert "prefix_vocab_mask" not in transcription


def test_whisper_split_utf8_and_special_tokens() -> None:
    asr = WhisperHf.__new__(WhisperHf)
    asr.config = {}
    asr._eos_token_id = 4
    asr._vocab = {0: b"\xd1", 1: b"\x91", 3: b"!"}
    batch = _DecodedBatch(np.array([[0, 1, 2, 3, 4, 0]]), np.array([[-1, -2, -3, -4, -5, -6]], dtype=np.float32))
    result = next(asr._decode_batch(batch, np.array([16000], dtype=np.int64), [None]))
    assert result.metadata is None
    assert result.text == "ё!"
    assert result.tokens == ["", "ё", "!"]
    assert result.logprobs == [-1, -2, -4]
    assert result.timestamps is None


def test_whisper_alignment_trims_padding() -> None:
    weights = np.array([[1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=np.float32)
    assert align_tokens([weights, 1 - weights], 6 * 320, 3) == [0, 0.06]
    assert align_tokens([weights], 1, 7) == [0]
    assert align_tokens([], 1, 7) == []


def test_whisper_alignment_filters_each_head_before_averaging() -> None:
    weights = np.array(
        [[1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0]],
        dtype=np.float32,
    )
    assert align_tokens([weights, 1 - weights], 8 * 320, 3) == [0, 0.08]


def test_whisper_alignment_prefers_left_on_ties() -> None:
    weights = np.array([[1, 1, 1, 1, 0.5, 0, 0, 0]], dtype=np.float32)
    assert align_tokens([weights, 1 - weights], 8 * 320, 7) == [0, 0.1]


@pytest.mark.parametrize("heads", [[[0, 1]], [[0, 2]], [[0, 1], [1, 0]], []])
def test_whisper_hf_token_details(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, heads: list[list[int]]) -> None:
    files = {
        name: tmp_path / name for name in ("config", "vocab", "added_tokens", "generation_config", "encoder", "decoder")
    }
    files["config"].write_text('{"median_filter_width": 3}', encoding="utf-8")
    files["generation_config"].write_text(
        json.dumps({"alignment_heads": heads, "suppress_tokens": [0], "begin_suppress_tokens": [1]}), encoding="utf-8"
    )
    files["vocab"].write_text('{"<|startoftranscript|>": 0, "<|endoftext|>": 2, "a": 5, "b": 6}', encoding="utf-8")
    files["added_tokens"].write_text('{"<|en|>": 1, "<|transcribe|>": 3, "<|notimestamps|>": 4}', encoding="utf-8")
    decoder = Mock()
    decoder.get_inputs.return_value = []
    decoder.get_outputs.return_value = [
        SimpleNamespace(name="cross_attentions.0", shape=["batch", 2, "tokens", "frames"])
    ]
    monkeypatch.setattr("onnx_asr.models.whisper.create_onnx_session", Mock(return_value=decoder))
    monkeypatch.setattr("onnx_asr.models.whisper.get_onnx_device", Mock(return_value=("cpu", 0)))
    asr = WhisperHf(files, Mock(), {})
    monkeypatch.setattr(asr, "_encode", Mock())
    adapter = TextResultsAsrAdapter(asr, Mock(side_effect=lambda audio, lengths, _rate: (audio, lengths)))
    waves: list[str | Path | npt.NDArray[np.float32]] = [
        np.zeros(1920, dtype=np.float32),
        np.zeros(3200, dtype=np.float32),
    ]
    weights = np.zeros((2, 2, 1, 10), dtype=np.float32)
    weights[:, 1, :, :3] = 1
    bindings = []
    supported = heads == [[0, 1]]
    for details in (False, True):
        for step, ids in enumerate(([5, 2], [6, 2], [2, 2])):
            logits = np.eye(7, dtype=np.float32)[ids, None]
            logits[:, :, 0] = 10
            if step == 0:
                logits[:, :, 1] = 9
            outputs = [onnxruntime.OrtValue.ortvalue_from_numpy(logits)]
            if details and supported and step:
                outputs.append(onnxruntime.OrtValue.ortvalue_from_numpy(weights if step == 1 else 1 - weights))
            binding = Mock()
            binding.get_outputs.return_value = outputs
            bindings.append(binding)
    decoder.io_binding.side_effect = bindings
    assert list(adapter.recognize(waves, language="en", batch_size=2)) == ["ab", ""]
    first, second = adapter.with_timestamps().recognize(waves, language="en", batch_size=2)
    assert first.metadata == second.metadata == {"language": "en"}
    assert first.tokens == ["a", "b"]
    assert second.tokens == []
    assert first.timestamps == ([0.0, 0.06] if supported else None)
    assert second.timestamps == ([] if supported else None)
    assert first.end_timestamps is None
    assert first.logprobs == pytest.approx([-np.log(1 + 4 / np.e), -np.log(1 + 5 / np.e)])
    assert second.logprobs == []
    for i, binding in enumerate(bindings):
        assert binding.bind_output.call_count == 1 + int(supported and i >= 4)


def test_whisper_generation_limit_repeats_last_timestamp() -> None:
    asr = WhisperHf.__new__(WhisperHf)
    asr.config = {"median_filter_width": 1}
    asr._eos_token_id = 0
    asr._vocab = {1: b"a"}
    weights = np.array([[[1, 1, 0, 0]]], dtype=np.float32)
    batch = _DecodedBatch(np.array([[1, 1, 1]]), attention=[weights, 1 - weights])
    assert next(asr._decode_batch(batch, np.array([1280], dtype=np.int64), [None])).timestamps == [0, 0.04, 0.04]


def test_whisper_hf_decoder_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {key: tmp_path / key for key in ("vocab", "added_tokens", "encoder", "decoder")}
    files["vocab"].write_text('{"<|startoftranscript|>": 0, "<|endoftext|>": 1}', encoding="utf-8")
    files["added_tokens"].write_text('{"<|transcribe|>": 2, "<|notimestamps|>": 3}', encoding="utf-8")
    sessions = Mock(side_effect=[Mock(), Mock()])
    device = Mock(return_value=("cpu", 0))
    monkeypatch.setattr("onnx_asr.models.whisper.create_onnx_session", sessions)
    monkeypatch.setattr("onnx_asr.models.whisper.get_onnx_device", device)
    model = WhisperHf(
        files, Mock(), {"providers": ["CUDAExecutionProvider"]}, decoder_config={"providers": ["CPUExecutionProvider"]}
    )
    encoder, decoder = sessions.call_args_list
    assert encoder.args[1]["providers"] == ["CUDAExecutionProvider"]
    assert decoder.args[1]["providers"] == ["CPUExecutionProvider"]
    device.assert_called_once_with(model._decoder)
