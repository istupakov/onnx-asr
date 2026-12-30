import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from onnxruntime import OrtValue

from onnx_asr.models.qwen import Qwen3Asr
from onnx_asr.onnx import create_onnx_session
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import AudioTooLongError, LanguageNotSupportedError


@pytest.fixture
def sessions() -> tuple[Mock, Mock]:
    encoder, decoder = Mock(), Mock()
    decoder.get_inputs.return_value = [
        SimpleNamespace(name=name, shape=["batch", 2, "past", 4], type="tensor(float16)")
        for name in ("past_key.0", "past_value.0")
    ]
    return encoder, decoder


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sessions: tuple[Mock, Mock]) -> ModelFiles:
    monkeypatch.setattr("onnx_asr.models.qwen.create_onnx_session", Mock(side_effect=sessions))
    monkeypatch.setattr("onnx_asr.models.qwen.get_onnx_device", Mock(return_value=("cpu", 0)))
    config: dict[str, object] = {
        "features_size": 128,
        "max_audio_samples": 1200 * 16_000,
        "max_sequence_length": 65536,
        "decoder_layers": 1,
        "decoder_hidden_size": 16,
        "decoder_kv_heads": 2,
        "decoder_head_dim": 4,
        "audio_token_id": 10,
        "pad_token_id": 11,
        "eos_token_id": [11, 12],
        "asr_text_token_id": 13,
        "prompt_prefix": [14],
        "prompt_suffix": [15],
        "language_slots": {"yue": [0, 2, 3, 13], "en": [0, 1, 13]},
    }
    files = {name: tmp_path / name for name in ("vocab", "encoder", "decoder")}
    # The last two tokens encode the separate UTF-8 bytes of é.
    vocab = ["language", "ĠEnglish", "ĠCanton", "ese", "Hi", "!", "Ã", "©"]
    files["vocab"].write_text("".join(f"{token} {i}\n" for i, token in enumerate(vocab)), encoding="utf-8")
    return ModelFiles(files, config)


@pytest.fixture
def model(files: ModelFiles) -> Qwen3Asr:
    return Qwen3Asr(files, Mock(return_value=Mock(side_effect=lambda audio, lengths: (audio, lengths))), {})


@pytest.fixture
def aligned_model(tmp_path: Path, files: ModelFiles) -> Qwen3Asr:
    config = tmp_path / "alignment.json"
    settings = {
        "audio_start_token_id": 14,
        "audio_end_token_id": 15,
        "timestamp_token_id": 16,
        "pad_token_id": 11,
        "timestamp_segment_time": 80,
        "max_sequence_length": 8192,
        "max_audio_samples": 6_400_000,
    }
    config.write_text(json.dumps(settings), encoding="utf-8")
    files.paths.update(alignment=tmp_path / "alignment-model.onnx", alignment_config=config)
    return Qwen3Asr(files, Mock(return_value=Mock()), {})


@pytest.mark.parametrize(("ms", "frames"), [(10, 100), (1009, 100), (1010, 200), (30_000, 3000)])
def test_encoder_shapes(model: Qwen3Asr, ms: int, frames: int) -> None:
    assert model._encoder_shapes(3, ms) == f"features:3x128x{frames},features_lens:3"


@pytest.mark.parametrize(
    ("point", "ms", "tokens", "audio", "history"),
    [
        ("min", 10, 1, 1, 0),
        ("opt", 20_000, 1, 1, 262),
        ("max", 1000, 19, 13, 81),  # At least 64 decoding steps, including prefill.
        ("max", 30_000, 396, 390, 784),
    ],
)
def test_decoder_shapes(model: Qwen3Asr, point: str, ms: int, tokens: int, audio: int, history: int) -> None:
    assert model._decoder_shapes(4, ms, point) == (
        f"input_ids:4x{tokens},audio_embeds:4x{audio}x16,audio_indices:4x{tokens},"
        f"attention_mask:4x{history + tokens},position_ids:4x{tokens},"
        f"past_key.0:4x2x{history}x4,past_value.0:4x2x{history}x4"
    )


@pytest.mark.parametrize(
    ("provider", "prefix"), [("TensorrtExecutionProvider", "trt"), ("NvTensorRTRTXExecutionProvider", "nv")]
)
@pytest.mark.parametrize("custom", [False, True])
def test_alignment_profile(
    aligned_model: Qwen3Asr, monkeypatch: pytest.MonkeyPatch, provider: str, prefix: str, custom: bool
) -> None:
    aligned_model.runtime_config = {"providers": [provider]}
    if custom:
        aligned_model.runtime_config["tensorrt_profile"] = {
            "opt": {"batch": 2, "waveform_len_ms": 1010},
            "max": {"batch": 8, "waveform_len_ms": 400_000},
        }
    session = Mock()
    monkeypatch.setattr("onnx_asr.models.qwen.create_onnx_session", create_onnx_session)
    monkeypatch.setattr("onnxruntime.InferenceSession", session)
    alignment = aligned_model._alignment
    assert alignment is not None
    assert aligned_model._alignment is alignment
    session.assert_called_once()
    options = session.call_args.kwargs["provider_options"][0]
    assert options[f"{prefix}_profile_min_shapes"] == "features:1x128x100,features_lens:1,input_ids:1x5"
    assert options[f"{prefix}_profile_opt_shapes"] == (
        "features:2x128x200,features_lens:2,input_ids:2x18"
        if custom
        else "features:1x128x2000,features_lens:1,input_ids:1x162"
    )
    assert options[f"{prefix}_profile_max_shapes"] == (
        "features:8x128x40000,features_lens:8,input_ids:8x8192"
        if custom
        else "features:4x128x3000,features_lens:4,input_ids:4x1172"
    )


def test_short_alignment_profile(aligned_model: Qwen3Asr) -> None:
    assert aligned_model._alignment_shapes(1, 1000, "max") == "features:1x128x100,features_lens:1,input_ids:1x194"


def test_prompt(model: Qwen3Asr) -> None:
    assert model.supported_languages == ("en", "yue")
    lengths = np.array([1, 3], dtype=np.int64)
    forced, _, _ = model._get_prompt(lengths, "yue")
    np.testing.assert_array_equal(forced[:, -4:], [[0, 2, 3, 13]] * 2)
    ids, indices, mask = model._get_prompt(lengths, None)
    np.testing.assert_array_equal(ids, [[11, 11, 14, 10, 15], [14, 10, 10, 10, 15]])
    np.testing.assert_array_equal(indices, [[-1, -1, -1, 0, -1], [-1, 0, 1, 2, -1]])
    np.testing.assert_array_equal(mask, [[False, False, True, True, True], [True] * 5])


def test_audio_duration_limit(model: Qwen3Asr, monkeypatch: pytest.MonkeyPatch) -> None:
    limit = 1200 * 16_000
    assert model.max_audio_duration_s == 1200
    model._check_audio_duration(np.array([limit], dtype=np.int64))

    preprocess = Mock()
    monkeypatch.setattr(model, "_preprocessor", preprocess)
    audio = np.broadcast_to(np.float32(0), (1, limit + 1))
    with pytest.raises(AudioTooLongError, match="with_vad"):
        next(model.recognize_batch(audio, np.array([limit + 1], dtype=np.int64)))
    preprocess.assert_not_called()


def test_alignment_duration_limit(aligned_model: Qwen3Asr, monkeypatch: pytest.MonkeyPatch) -> None:
    limit = 400 * 16_000
    audio = np.broadcast_to(np.float32(0), (2, limit + 1))
    lengths = np.array([1600, limit + 1], dtype=np.int64)
    preprocess = Mock(side_effect=lambda audio, lengths: (audio, lengths // 160))
    monkeypatch.setattr(aligned_model, "_preprocessor", preprocess)
    monkeypatch.setattr(aligned_model, "_encode", Mock(return_value=(Mock(), lengths)))
    monkeypatch.setattr(aligned_model, "_decoding", Mock(return_value=[([4], None), ([4], None)]))
    session = Mock()
    session.run.return_value = (np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64),)
    create = Mock(return_value=session)
    monkeypatch.setattr("onnx_asr.models.qwen.create_onnx_session", create)

    with pytest.raises(AudioTooLongError, match=r"400\.0 s"):
        next(aligned_model.recognize_batch(audio, lengths, need_timestamps=True))
    preprocess.assert_not_called()
    results = list(aligned_model.recognize_batch(audio, lengths))
    assert all(result.timestamps is None for result in results)
    create.assert_not_called()

    lengths[1] = limit
    first, second = aligned_model.recognize_batch(audio, lengths, need_timestamps=True)
    create.assert_called_once()
    assert first.timestamps == [0.08]
    assert second.end_timestamps == [0.32]


def test_unsupported_language(model: Qwen3Asr) -> None:
    with pytest.raises(LanguageNotSupportedError, match="de"):
        next(model.recognize_batch(np.zeros((1, 1600), np.float32), np.array([1600]), language="de"))


def test_cached_batch(model: Qwen3Asr, sessions: tuple[Mock, Mock]) -> None:
    embeds = OrtValue.ortvalue_from_numpy(np.zeros((2, 3, 8), np.float16))
    encoder = sessions[0].io_binding()
    encoder.get_outputs.return_value = [embeds, OrtValue.ortvalue_from_numpy(np.array([1, 3], np.int64))]
    bindings = [Mock() for _ in range(3)]
    sessions[1].io_binding.side_effect = bindings
    for binding, ids in zip(bindings, ([4, 4], [12, 5], [5, 11]), strict=True):
        binding.get_outputs.return_value = [
            OrtValue.ortvalue_from_numpy(np.array(ids, np.int64)[:, None]),
            Mock(),
            Mock(),
        ]

    results = list(model.recognize_batch(np.zeros((2, 1600), np.float32), np.array([1600, 1600]), language="en"))
    assert [r.text for r in results] == ["Hi", "Hi!"]
    assert all(r.language == "en" and r.logprobs is None for r in results)
    first, second, last = bindings
    assert first.bind_output.call_args_list == [
        call("token_ids"),
        call("present_key.0", "cpu", 0),
        call("present_value.0", "cpu", 0),
    ]
    initial = dict(c.args for c in first.bind_ortvalue_input.call_args_list)
    assert initial["audio_embeds"] is embeds
    assert initial["past_key.0"].shape() == [2, 2, 0, 4]
    assert initial["past_key.0"].numpy().dtype == np.float16
    cached = dict(c.args for c in second.bind_ortvalue_input.call_args_list)
    assert cached["past_key.0"] is first.get_outputs.return_value[1]
    assert cached["past_value.0"] is first.get_outputs.return_value[2]
    assert cached["audio_embeds"].shape() == [2, 1, 8]
    step = dict(c.args for c in second.bind_cpu_input.call_args_list)
    np.testing.assert_array_equal(step["position_ids"], [[6], [8]])
    np.testing.assert_array_equal(step["attention_mask"], [[False, False] + [True] * 7, [True] * 9])
    np.testing.assert_array_equal(step["audio_indices"], [[-1], [-1]])
    np.testing.assert_array_equal(dict(c.args for c in last.bind_cpu_input.call_args_list)["input_ids"], [[11], [5]])


@pytest.mark.parametrize(
    ("audio_lens", "context", "expected"),
    [
        ([3, 67], 65536, [64, 67]),
        ([1, 3], 7, [4, 2]),  # Left padding does not consume context.
    ],
)
def test_limits_without_eos(
    model: Qwen3Asr, monkeypatch: pytest.MonkeyPatch, audio_lens: list[int], context: int, expected: list[int]
) -> None:
    model.config["max_sequence_length"] = context
    decode = Mock(return_value=(np.array([4, 5]), np.array([-1, -2], np.float32), []))
    monkeypatch.setattr(model, "_decode", decode)
    embeds = OrtValue.ortvalue_from_numpy(np.zeros((2, max(audio_lens), 8), np.float16))
    rows = list(model._decoding(embeds, np.array(audio_lens), None, need_logprobs=True))
    assert decode.call_count == max(expected)
    assert rows == [([4] * expected[0], [-1.0] * expected[0]), ([5] * expected[1], [-2.0] * expected[1])]


def test_full_context(model: Qwen3Asr) -> None:
    model.config["max_sequence_length"] = 5
    embeds = OrtValue.ortvalue_from_numpy(np.zeros((1, 3, 8), np.float16))
    with pytest.raises(ValueError, match="context window"):
        next(model._decoding(embeds, np.array([3]), None, need_logprobs=False))


@pytest.mark.parametrize(
    ("ids", "language", "tokens", "scores"),
    [
        ([14, 0, 1, 13, 4, 15, 5, 11], "en", ["Hi", "!"], [-4, -6]),
        ([0, 2, 3, 13, 6, 7, 12], "yue", ["", "é"], [-4, -5]),
        ([0, 5, 13, 4, 11], None, ["Hi"], [-3]),
        ([4, 5, 12], None, ["Hi", "!"], [0, -1]),
        ([11], None, [], []),
    ],
)
def test_generated_language_and_scores(
    model: Qwen3Asr,
    sessions: tuple[Mock, Mock],
    ids: list[int],
    language: str | None,
    tokens: list[str],
    scores: list[int],
) -> None:
    encoder = sessions[0].io_binding()
    encoder.get_outputs.return_value = [
        OrtValue.ortvalue_from_numpy(np.zeros((1, 3, 8), np.float16)),
        OrtValue.ortvalue_from_numpy(np.array([3], np.int64)),
    ]
    decoder = sessions[1].io_binding()
    decoder.get_outputs.side_effect = [
        [
            OrtValue.ortvalue_from_numpy(np.array([[token]], np.int64)),
            OrtValue.ortvalue_from_numpy(np.array([[-step]], np.float32)),
            Mock(),
            Mock(),
        ]
        for step, token in enumerate(ids)
    ]
    (result,) = model.recognize_batch(np.zeros((1, 1600), np.float32), np.array([1600]), need_logprobs=True)
    decoder.bind_output.assert_any_call("token_logprobs")
    assert result.language == language
    assert result.text == "".join(tokens)
    assert result.tokens == tokens
    assert result.logprobs == scores
    assert result.timestamps is None
