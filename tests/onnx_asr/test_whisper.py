import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnxruntime
import pytest

from onnx_asr.models.whisper import WhisperHf, WhisperOrt


def test_whisper_hf_detect_language_excludes_non_language_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    asr = WhisperHf.__new__(WhisperHf)
    asr._language_token_ids = np.array([1, 3], dtype=np.int64)
    features = onnxruntime.OrtValue.ortvalue_from_numpy(np.zeros((2, 1), dtype=np.float32))
    tokens = np.zeros((2, 1), dtype=np.int64)
    logits = np.array([[[0, 2, 8, 1]], [[0, 1, 8, 2]]], dtype=np.float32)
    monkeypatch.setattr(asr, "_create_state", Mock(return_value={}))
    monkeypatch.setattr(asr, "_decode", Mock(return_value=(logits, {})))

    np.testing.assert_array_equal(asr._detect_language(features, tokens), [1, 3])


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
    files["vocab"].write_text('{"<|startoftranscript|>": 0, "<|endoftext|>": 2}', encoding="utf-8")
    files["added_tokens"].write_text('{"<|en|>": 1, "<|transcribe|>": 5, "<|notimestamps|>": 6}', encoding="utf-8")
    monkeypatch.setattr("onnx_asr.models.whisper.create_onnx_session", Mock())
    monkeypatch.setattr("onnx_asr.models.whisper.get_onnx_device", Mock(return_value=("cpu", 0)))
    asr = WhisperHf(files, Mock(), {})
    monkeypatch.setattr(asr, "_create_state", Mock(return_value={}))
    logits = np.array([[[0, 3, 0, 2, 1, 0, 0]]], dtype=np.float32)
    monkeypatch.setattr(asr, "_decode", Mock(side_effect=lambda *_: (logits.copy(), {})))

    features = onnxruntime.OrtValue.ortvalue_from_numpy(np.zeros((1, 1), dtype=np.float32))
    prefix = np.array([[0, 1, 5, 6]], dtype=np.int64)
    np.testing.assert_array_equal(asr._decoding(features, prefix, max_length=6)[0, 4:], expected)


def test_whisper_hf_crisper_verbatim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {
        "config": tmp_path / "config.json",
        "generation_config": tmp_path / "generation_config.json",
        "vocab": tmp_path / "vocab.json",
        "added_tokens": tmp_path / "added_tokens.json",
        "encoder": tmp_path / "encoder_model.onnx",
        "decoder": tmp_path / "decoder_model_merged.onnx",
    }
    files["config"].write_text("{}", encoding="utf-8")
    files["generation_config"].write_text('{"begin_suppress_tokens": [2]}', encoding="utf-8")
    files["vocab"].write_text('{"<|startoftranscript|>": 0, "<|endoftext|>": 2, "[UH]": 6}', encoding="utf-8")
    added_tokens = {"<|en|>": 1, "<|de|>": 3, "<|transcribe|>": 4, "<|notimestamps|>": 5}
    added_tokens.update({f"[verbatim_{i}]": 6 + i for i in range(1, 6)})
    files["added_tokens"].write_text(json.dumps(added_tokens), encoding="utf-8")
    monkeypatch.setattr("onnx_asr.models.whisper.create_onnx_session", Mock())
    monkeypatch.setattr("onnx_asr.models.whisper.get_onnx_device", Mock(return_value=("cpu", 0)))

    asr = WhisperHf(files, Mock(), {})
    features = onnxruntime.OrtValue.ortvalue_from_numpy(np.zeros((2, 1), dtype=np.float32))
    monkeypatch.setattr(asr, "_encode", Mock(return_value=features))
    monkeypatch.setattr(asr, "_create_state", Mock(return_value={}))
    logits = np.eye(12, dtype=np.float32)
    decode = Mock(side_effect=[(logits[ids, None], {}) for ids in ([1, 3], [2, 6], [2, 2])])
    monkeypatch.setattr(asr, "_decode", decode)

    results = asr.recognize_batch(np.zeros((2, 8), dtype=np.float32), np.full(2, 8, dtype=np.int64))

    assert [result.text for result in results] == ["", "[UH]"]
    detection, transcription, _ = [call.args[0] for call in decode.call_args_list]
    np.testing.assert_array_equal(detection, [[0], [0]])
    np.testing.assert_array_equal(transcription, [[7, 8, 9, 10, 11, 0, 1, 4, 5], [7, 8, 9, 10, 11, 0, 3, 4, 5]])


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

    results = asr.recognize_batch(np.zeros((2, 8), dtype=np.float32), np.full(2, 8, dtype=np.int64))
    assert [result.text for result in results] == ["a", "b"]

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
