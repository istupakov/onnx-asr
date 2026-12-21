import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from onnxruntime import OrtValue

from onnx_asr.models.ctc_alignment import align_tokens
from onnx_asr.models.nemo import NemoConformerAED
from onnx_asr.onnx import OnnxSessionOptions
from onnx_asr.utils import LanguageNotSupportedError


@pytest.fixture
def decoder() -> Mock:
    session = Mock()
    mems = Mock(type="tensor(float)", shape=[8, "batch", "history", 64])
    mems.name = "decoder_mems"
    session.get_inputs.return_value = [mems]
    session.get_output_memory_infos.return_value = [Mock(device_id=0)]
    session.get_output_memory_infos.return_value[0].name = "Cuda"
    return session


def make_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decoder: Mock,
    *,
    flash: bool,
    alignment: Mock | None = None,
    options: OnnxSessionOptions | None = None,
    decoder_config: OnnxSessionOptions | None = None,
    layers: int | None = None,
) -> NemoConformerAED:
    tokens = [
        "▁",
        "<|endoftext|>",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|emo:undefined|>",
        "<|en|>",
        "<|de|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|noitn|>",
        "<|notimestamp|>",
        "<|nodiarize|>",
        "hello",
        "world",
    ]
    if flash:
        tokens.extend(["▁", "<|timestamp|>", "<|2|>", "<|5|>", "<|8|>"])
    tokens.append("<|itn|>")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("".join(f"{token} {i}\n" for i, token in enumerate(tokens)), encoding="utf-8")
    files = {"vocab": vocab, "encoder": tmp_path / "encoder.onnx", "decoder": tmp_path / "decoder-model.onnx"}
    if layers is not None:
        files["config"] = tmp_path / "config.json"
        files["config"].write_text(json.dumps({"decoder_layers": layers, "decoder_hidden_size": 64}), encoding="utf-8")
    if options is None:
        sessions = [Mock(), decoder]
        if alignment is not None:
            files["alignment"] = tmp_path / "alignment-model.onnx"
            sessions.append(alignment)
        monkeypatch.setattr("onnx_asr.models.nemo.create_onnx_session", Mock(side_effect=sessions))
    return NemoConformerAED(files, Mock(), options or {}, decoder_config=decoder_config)


def encoder_outputs(batch: int) -> tuple[OrtValue, OrtValue]:
    return OrtValue.ortvalue_from_numpy(np.zeros((batch, 2, 64), np.float32)), OrtValue.ortvalue_from_numpy(
        np.ones((batch, 2), np.int64)
    )


def step(*ids: int) -> tuple[OrtValue, OrtValue]:
    scores = np.full((len(ids), 1, 19), -100, dtype=np.float32)
    scores[np.arange(len(ids)), 0, ids] = -np.asarray(ids)
    return OrtValue.ortvalue_from_numpy(scores), OrtValue.ortvalue_from_numpy(
        np.empty((8, len(ids), 1, 64), dtype=np.float32)
    )


@pytest.mark.parametrize("option", ["language", "target_language"])
@pytest.mark.parametrize("code", ["xx", "pnc", "itn", "startofcontext", ""])
def test_canary_language_not_supported(option: str, code: str) -> None:
    asr = NemoConformerAED.__new__(NemoConformerAED)
    asr._tokens = {"<|en|>": 1, "<|pnc|>": 2, "<|itn|>": 3, "<|startofcontext|>": 4}
    asr._preprocessor = Mock()

    with pytest.raises(LanguageNotSupportedError, match=f"'{code}'"):
        list(asr.recognize_batch(np.zeros((1, 1), dtype=np.float32), np.ones(1, dtype=np.int64), **{option: code}))
    asr._preprocessor.assert_not_called()


@pytest.mark.parametrize("flash", [True, False])
def test_canary_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: Mock, flash: bool) -> None:
    model = make_model(tmp_path, monkeypatch, decoder, flash=flash)
    decoder.io_binding.return_value.get_outputs.return_value = step(1)
    args = encoder_outputs(1)
    assert list(model._decoding(*args)) == [([], None, [], None)]
    prefix = [] if flash else [0]
    assert decoder.io_binding.return_value.bind_cpu_input.call_args.args[1].tolist() == [
        [*prefix, 2, 3, 4, 5, 5, 7, 9, 10, 11]
    ]
    list(model._decoding(*args, language="de", target_language="en", pnc=False, need_timestamps=True))
    assert decoder.io_binding.return_value.bind_cpu_input.call_args.args[1].tolist() == [
        [*prefix, 2, 3, 4, 6, 5, 8, 9, 10, 11]
    ]
    for pnc in (True, False):
        for itn in (True, False):
            list(model._decoding(*args, pnc=pnc, itn=itn))
            prompt = decoder.io_binding.return_value.bind_cpu_input.call_args.args[1][0]
            assert prompt[-4] == model._tokens["<|pnc|>" if pnc else "<|nopnc|>"]
            assert prompt[-3] == model._tokens["<|itn|>" if itn else "<|noitn|>"]
    decoder.get_inputs.assert_called_once()


@pytest.mark.parametrize("cache_type", ["tensor(float)", "tensor(float16)"])
def test_canary_batch_eos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: Mock, cache_type: str) -> None:
    decoder.get_inputs.return_value[0].type = cache_type
    first = step(1, 12)
    model = make_model(tmp_path, monkeypatch, decoder, flash=True)
    # The first sequence ends early. The second emits a control token between words.
    decoder.io_binding.return_value.get_outputs.side_effect = [first, step(13, 7), step(12, 13), step(13, 1)]
    results = list(model._decoding(*encoder_outputs(2)))
    assert results == [([], None, [], None), ([12, 13], None, [-12, -13], None)]
    binding = decoder.io_binding.return_value
    mems = [call.args[1] for call in binding.bind_ortvalue_input.call_args_list if call.args[0] == "decoder_mems"]
    assert mems[0].shape() == [8, 2, 0, 64]
    assert mems[0].data_type() == cache_type
    assert mems[1] is first[1]
    binding.bind_output.assert_any_call("decoder_hidden_states", "cuda", 0)
    assert [call.args[1].tolist() for call in binding.bind_cpu_input.call_args_list[1:]] == [
        [[1], [12]],
        [[1], [7]],
        [[1], [13]],
    ]


@pytest.mark.parametrize(
    ("provider", "prefix"),
    [
        ("TensorrtExecutionProvider", "trt"),
        ("NvTensorRTRTXExecutionProvider", "nv"),
    ],
)
@pytest.mark.parametrize(("flash", "slots"), [(True, 8), (False, 16)])
def test_canary_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decoder: Mock,
    provider: str,
    prefix: str,
    flash: bool,
    slots: int,
) -> None:
    assert provider not in NemoConformerAED._get_excluded_providers()
    assert "CoreMLExecutionProvider" in NemoConformerAED._get_excluded_providers()
    sessions = Mock(side_effect=[Mock(), decoder])
    monkeypatch.setattr("onnx_asr.onnx.rt.InferenceSession", sessions)
    make_model(
        tmp_path,
        monkeypatch,
        decoder,
        flash=flash,
        layers=slots // 2,
        options={
            "providers": [(provider, {f"{prefix}_profile_opt_shapes": "custom"})],
            "tensorrt_profile": {"max": {"waveform_len_ms": 24000, "batch": 3}},
        },
    )
    encoder, decoder_call = sessions.call_args_list
    assert encoder.kwargs["providers"] == decoder_call.kwargs["providers"] == [provider]
    assert encoder.kwargs["provider_options"][0][f"{prefix}_profile_max_shapes"] == "audio_signal:3x80x2401,length:3"
    dec = decoder_call.kwargs
    assert dec["provider_options"] == [
        {
            f"{prefix}_profile_min_shapes": (
                f"input_ids:1x1,encoder_embeddings:1x1x{slots * 64},encoder_mask:1x1,decoder_mems:{slots}x1x0x64"
            ),
            f"{prefix}_profile_opt_shapes": "custom",
            f"{prefix}_profile_max_shapes": (
                f"input_ids:3x10,encoder_embeddings:3x301x{slots * 64},"
                f"encoder_mask:3x301,decoder_mems:{slots}x3x1023x64"
            ),
        }
    ]


@pytest.mark.parametrize("provider", ["CPUExecutionProvider", "CUDAExecutionProvider"])
def test_canary_legacy_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: Mock, provider: str) -> None:
    sessions = Mock(side_effect=[Mock(), decoder])
    monkeypatch.setattr("onnx_asr.onnx.rt.InferenceSession", sessions)
    providers = [provider]
    make_model(tmp_path, monkeypatch, decoder, flash=True, options={"providers": providers})
    encoder, decoder_call = sessions.call_args_list
    assert encoder.kwargs["providers"] == decoder_call.kwargs["providers"] == providers
    assert not decoder_call.kwargs.get("provider_options")


def test_ctc_alignment() -> None:
    scores = np.eye(3, dtype=np.float32)[[0, 1, 1, 0, 1, 2, 0]]
    assert align_tokens(scores, [1, 1, 2], 0) == ([1, 4, 5], [3, 5, 6])
    assert align_tokens(scores[:2], [1, 1], 0) == (None, None)
    assert align_tokens(scores[:0], [], 0) == ([], [])


@pytest.mark.parametrize(("timestamps", "target"), [(True, "en"), (True, "de"), (False, "en")])
def test_canary_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: Mock, timestamps: bool, target: str
) -> None:
    alignment = Mock()
    model = make_model(tmp_path, monkeypatch, decoder, flash=False, alignment=alignment)
    features = np.zeros((2, 128, 24), np.float32)
    lengths = np.array([24, 16], np.int64)
    preprocessor = Mock(return_value=(features, lengths))
    monkeypatch.setattr(model, "_preprocessor", preprocessor)
    encoder = Mock()
    encoder.io_binding.return_value.get_outputs.return_value = (
        OrtValue.ortvalue_from_numpy(np.zeros((2, 3, 64), np.float32)),
        OrtValue.ortvalue_from_numpy(np.array([[1, 1, 1], [1, 1, 0]], np.int64)),
    )
    monkeypatch.setattr(model, "_encoder", encoder)
    decoder.io_binding.return_value.get_outputs.side_effect = [step(12, 12), step(1, 1)]
    scores = np.zeros((2, 3, 15), np.float32)
    scores[:, :, 12] = [0, 1, 10]
    scores[:, 0, 14] = 1
    alignment.run.return_value = [scores]
    results = list(
        model.recognize_batch(
            np.zeros((2, 3840), np.float32), lengths * 160, need_timestamps=timestamps, target_language=target
        )
    )
    preprocessor.assert_called_once()
    encoder_binding = encoder.io_binding.return_value
    for name, value in zip(
        ("encoder_embeddings", "encoder_mask"), encoder_binding.get_outputs.return_value, strict=True
    ):
        encoder_binding.bind_output.assert_any_call(name, "cuda", 0)
        decoder.io_binding.return_value.bind_ortvalue_input.assert_any_call(name, value)
    assert [r.text for r in results] == ["hello", "hello"]
    expected = {"language": "en"} if target == "en" else {"language": "en", "target_language": target}
    assert [r.metadata for r in results] == [expected, expected]
    assert results[0].metadata is not results[1].metadata
    if timestamps and target == "en":
        alignment.run.assert_called_once_with(["logprobs"], {"audio_signal": features, "length": lengths})
        assert [r.timestamps for r in results] == [[0.08], [0.08]]
        assert [r.end_timestamps for r in results] == [[0.24], [0.16]]
    else:
        alignment.run.assert_not_called()
        assert all(r.timestamps is None and r.end_timestamps is None for r in results)


def test_flash_word_timestamps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: Mock) -> None:
    model = make_model(tmp_path, monkeypatch, decoder, flash=True)
    args = encoder_outputs(2)
    decoder.io_binding.return_value.get_outputs.side_effect = [
        step(16, 16),
        step(12, 13),
        step(13, 17),
        step(17, 17),
        step(1, 12),
        step(1, 18),
        step(1, 1),
    ]
    assert list(model._decoding(*args, need_timestamps=True)) == [
        ([12, 13], [2, 2], [-12, -13], [5, 5]),
        ([13, 12], [2, 5], [-13, -12], [5, 8]),
    ]
    assert decoder.io_binding.return_value.bind_cpu_input.call_args_list[0].args[1][0, -2] == 15


def test_flash_incomplete_timestamps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: Mock) -> None:
    model = make_model(tmp_path, monkeypatch, decoder, flash=True)
    decoder.io_binding.return_value.get_outputs.side_effect = [step(16), step(12), step(1)]
    args = encoder_outputs(1)
    assert list(model._decoding(*args, need_timestamps=True)) == [([12], None, [-12], None)]


def test_canary_decoder_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: Mock) -> None:
    sessions = Mock(side_effect=[Mock(), decoder])
    monkeypatch.setattr("onnx_asr.onnx.rt.InferenceSession", sessions)
    make_model(
        tmp_path,
        monkeypatch,
        decoder,
        flash=False,
        layers=4,
        options={"providers": ["CUDAExecutionProvider"]},
        decoder_config={"providers": ["CPUExecutionProvider"]},
    )
    encoder, decoder_call = sessions.call_args_list
    assert encoder.kwargs["providers"] == ["CUDAExecutionProvider"]
    assert decoder_call.kwargs["providers"] == ["CPUExecutionProvider"]


def test_aed_generate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: Mock) -> None:
    model = make_model(tmp_path, monkeypatch, decoder, flash=True)
    model.config["max_sequence_length"] = 5
    # The first row stops immediately. The other reaches the length limit with a control token.
    decoder.io_binding.return_value.get_outputs.side_effect = [step(1, 12), step(13, 7), step(12, 13)]
    outputs = list(model._generate(*encoder_outputs(2), [2, 3]))
    assert outputs == [(1, 12, -12), (1, 7, -7), (1, 13, -13)]
    calls = decoder.io_binding.return_value.bind_cpu_input.call_args_list
    assert [call.args[1].tolist() for call in calls] == [[[2, 3], [2, 3]], [[1], [12]], [[1], [7]]]


def test_aed_compact_kv_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: Mock) -> None:
    decoder.get_inputs.return_value[0].shape[-1] = 32
    model = make_model(tmp_path, monkeypatch, decoder, flash=False, layers=4)
    model.config["decoder_kv_size"] = 32
    assert model._decoder_shapes(2, 24000, "opt") == (
        "input_ids:2x1,encoder_embeddings:2x301x512,encoder_mask:2x301,decoder_mems:8x2x32x32"
    )
    decoder.io_binding.return_value.get_outputs.return_value = step(1, 1)
    assert list(model._generate(*encoder_outputs(2), [2])) == []
    calls = decoder.io_binding.return_value.bind_ortvalue_input.call_args_list
    cache = next(call.args[1] for call in calls if call.args[0] == "decoder_mems")
    assert cache.shape() == [8, 2, 0, 32]


def test_aed_extra_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: Mock) -> None:
    model = make_model(tmp_path, monkeypatch, decoder, flash=False)
    binding = Mock()
    monkeypatch.setattr(model, "_encoder", Mock(io_binding=Mock(return_value=binding)))
    outputs = [*encoder_outputs(1), *encoder_outputs(1)]
    binding.get_outputs.return_value = outputs
    result = model._encode(
        np.zeros((1, 128, 16), np.float32), np.array([16], np.int64), ("alignment_logits", "word_boundary_logits")
    )
    assert result == outputs
    assert [call.args for call in binding.bind_output.call_args_list] == [
        ("encoder_embeddings", "cuda", 0),
        ("encoder_mask", "cuda", 0),
        ("alignment_logits",),
        ("word_boundary_logits",),
    ]
