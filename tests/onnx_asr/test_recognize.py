from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnxruntime
import pytest
import soundfile as sf

import onnx_asr
import onnx_asr.utils
from onnx_asr.adapters import TextResultsAsrAdapter
from onnx_asr.asr import BaseAsr, TimestampedResult
from onnx_asr.models.gigaam import GigaamMultilingualV2Rnnt
from onnx_asr.models.nemo import NemoConformerAED
from onnx_asr.models.whisper import WhisperHf, WhisperOrt
from onnx_asr.preprocessors.numpy_preprocessor import _NumpyPreprocessor
from onnx_asr.preprocessors.preprocessor import ConcurrentPreprocessor, OnnxPreprocessor

models = [
    "gigaam-v2-ctc",
    "gigaam-v2-rnnt",
    "nemo-fastconformer-ru-ctc",
    "nemo-fastconformer-ru-rnnt",
    "OpenVoiceOS/stt_en_quartznet15x5_onnx",
    "alphacep/vosk-model-ru",
    "alphacep/vosk-model-small-ru",
    "t-tech/t-one",
    "whisper-base",
    "onnx-community/whisper-tiny",
    pytest.param(
        "istupakov/canary-180m-flash-onnx",
        marks=pytest.mark.xfail(onnxruntime.__version__ == "1.18.1", reason="Missing Trilu ONNX operator"),
    ),
]


@pytest.fixture(scope="module", params=models)
def model(request: pytest.FixtureRequest) -> TextResultsAsrAdapter:
    match request.param:
        case "t-tech/t-one" | "OpenVoiceOS/stt_en_quartznet15x5_onnx":
            return onnx_asr.load_model(request.param)
        case "onnx-community/whisper-tiny":
            return onnx_asr.load_model(request.param, quantization="uint8")
        case _:
            return onnx_asr.load_model(request.param, quantization="int8")


def test_file_not_found_error(model: TextResultsAsrAdapter) -> None:
    with pytest.raises(FileNotFoundError):
        model.recognize("test.wav")


def test_supported_only_mono_audio_error(model: TextResultsAsrAdapter) -> None:
    rng = np.random.default_rng(0)
    waveform = rng.random((1 * 16_000, 2), dtype=np.float32)

    with pytest.raises(onnx_asr.utils.SupportedOnlyMonoAudioError):
        model.recognize(waveform)


def test_wrong_sample_rate_error(model: TextResultsAsrAdapter) -> None:
    rng = np.random.default_rng(0)
    waveform = rng.random((1 * 16_000), dtype=np.float32)

    with pytest.raises(onnx_asr.utils.WrongSampleRateError):
        model.recognize(waveform, sample_rate=25_000)  # type: ignore[call-overload]


def test_recognize(model: TextResultsAsrAdapter) -> None:
    rng = np.random.default_rng(0)
    waveform = rng.random((1 * 16_000), dtype=np.float32)

    result = model.recognize(waveform)
    assert isinstance(result, str)


def test_empty_recognize(model: TextResultsAsrAdapter) -> None:
    result = model.recognize([])
    assert result == []


def test_recognize_with_timestamps(model: TextResultsAsrAdapter) -> None:
    rng = np.random.default_rng(0)
    waveform = rng.random((1 * 16_000), dtype=np.float32)

    result = model.with_timestamps().recognize(waveform)
    assert isinstance(result, TimestampedResult)


def test_recognize_batch(model: TextResultsAsrAdapter) -> None:
    rng = np.random.default_rng(0)
    waveform1 = rng.random((2 * 16_000), dtype=np.float32)
    waveform2 = rng.random((1 * 16_000), dtype=np.float32)

    result = model.recognize([waveform1, waveform2])
    assert isinstance(result, list)
    assert all(isinstance(item, str) for item in result)


def test_recognize_batch_size() -> None:
    asr = Mock()
    asr.recognize_batch.side_effect = lambda rows, _lengths, **_kwargs: (
        TimestampedResult(str(int(row[0]))) for row in rows
    )
    resampler = Mock(side_effect=lambda audio, lengths, _rate: (audio, lengths))
    adapter = TextResultsAsrAdapter(asr, resampler)

    assert next(adapter.recognize([], batch_size=2), None) is None
    with pytest.raises(ValueError, match="The number of recordings per batch must be positive"):
        adapter.recognize([], batch_size=0)
    resampler.assert_not_called()

    results = adapter.recognize([np.full(8 + i, i, dtype=np.float32) for i in range(5)], batch_size=2, language="en")
    resampler.assert_not_called()
    asr.recognize_batch.assert_not_called()
    assert next(results) == "0"
    resampler.assert_called_once()
    asr.recognize_batch.assert_called_once()
    assert list(results) == ["1", "2", "3", "4"]
    assert [call.args[0].shape for call in resampler.call_args_list] == [(2, 9), (2, 11), (1, 12)]
    assert [call.args[1].tolist() for call in asr.recognize_batch.call_args_list] == [[8, 9], [10, 11], [12]]
    assert all(call.kwargs == {"language": "en"} for call in asr.recognize_batch.call_args_list)


def test_recognize_batch_size_defers_loading_errors(tmp_path: Path) -> None:
    audio = np.zeros(16, dtype=np.float32)
    path = tmp_path / "later.wav"

    asr = Mock()
    asr.recognize_batch.return_value = iter([TimestampedResult("first")])
    resampler = Mock(side_effect=lambda audio, lengths, _rate: (audio, lengths))
    adapter = TextResultsAsrAdapter(asr, resampler)

    results = adapter.recognize([audio, path], batch_size=1)
    assert next(results) == "first"
    with pytest.raises(FileNotFoundError):
        next(results)
    resampler.assert_called_once()
    asr.recognize_batch.assert_called_once()


@pytest.mark.parametrize("batch_size", [None, 2])
def test_recognize_splits_on_sample_rate_change(tmp_path: Path, batch_size: int | None) -> None:
    audio = np.zeros(32, dtype=np.float32)
    path = tmp_path / "8k.wav"
    sf.write(path, np.full(16, 0.5, dtype=np.float32), 8_000)
    asr = Mock()
    asr.recognize_batch.side_effect = lambda rows, _lengths: (TimestampedResult(str(float(row[0]))) for row in rows)
    resampler = Mock(side_effect=lambda audio, lengths, _rate: (audio, lengths))
    adapter = TextResultsAsrAdapter(asr, resampler)

    if batch_size is None:
        results = adapter.recognize([audio, path, audio])
    else:
        results = list(adapter.recognize([audio, path, audio], batch_size=batch_size))
    assert results == ["0.0", "0.5", "0.0"]
    assert [call.args[2] for call in resampler.call_args_list] == [16_000, 8_000, 16_000]


@pytest.mark.parametrize("use_conv_preprocessors", [False, True])
@pytest.mark.parametrize("max_concurrent_workers", [None, 1, 2])
@pytest.mark.parametrize("use_numpy_preprocessors", [None, True, False])
def test_preprocessor_options(
    max_concurrent_workers: int | None, use_numpy_preprocessors: bool | None, use_conv_preprocessors: bool
) -> None:
    model = onnx_asr.load_model(
        "alphacep/vosk-model-small-ru",
        quantization="int8",
        preprocessor_config={
            "max_concurrent_workers": max_concurrent_workers,
            "use_numpy_preprocessors": use_numpy_preprocessors,
            "use_conv_preprocessors": use_conv_preprocessors,
        },
    )
    rng = np.random.default_rng(0)
    waveform = rng.random((1 * 16_000), dtype=np.float32)

    asr = model.asr
    assert isinstance(asr, BaseAsr)
    if max_concurrent_workers != 1:
        assert isinstance(asr._preprocessor, ConcurrentPreprocessor)
    elif use_numpy_preprocessors is True:
        assert isinstance(asr._preprocessor, _NumpyPreprocessor)
    elif use_numpy_preprocessors is False:
        assert isinstance(asr._preprocessor, OnnxPreprocessor)

    result = model.recognize([waveform] * 2)
    assert isinstance(result, list)
    assert all(isinstance(item, str) for item in result)


def test_gigaam_language_codes() -> None:
    asr = GigaamMultilingualV2Rnnt.__new__(GigaamMultilingualV2Rnnt)
    asr._language_vectors = {"ru": np.array([1, 0], dtype=np.float32), "en": np.array([0, 1], dtype=np.float32)}
    asr._default_language = "ru"
    features = np.zeros((2, 1, 1), dtype=np.float32)
    lengths = np.ones(2, dtype=np.int64)

    with pytest.raises(onnx_asr.utils.LanguageNotSupportedError, match=r"'xx', 'yy'.*Supported codes: en, ru"):
        asr._encoder_inputs(features, lengths, language="ru-YY-xx")

    combined = asr._encoder_inputs(features, lengths, language=" RU -en-ru")
    np.testing.assert_array_equal(combined["language_vector"], [[0.5, 0.5], [0.5, 0.5]])
    default = asr._encoder_inputs(features, lengths)
    np.testing.assert_array_equal(default["language_vector"], [[1, 0], [1, 0]])


@pytest.mark.parametrize("model_type", [WhisperOrt, WhisperHf])
@pytest.mark.parametrize("language", ["xx", "transcribe", ""])
def test_whisper_language_not_supported(
    model_type: type[WhisperOrt] | type[WhisperHf], language: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    asr = model_type.__new__(model_type)
    asr._tokens = {"<|en|>": 1, "<|transcribe|>": 2}
    asr._language_tokens = {"en": 1}
    encode = Mock()
    monkeypatch.setattr(asr, "_encode", encode)

    with pytest.raises(onnx_asr.utils.LanguageNotSupportedError, match=f"'{language}'.*Supported codes: en"):
        asr.recognize_batch(np.zeros((1, 1), dtype=np.float32), np.ones(1, dtype=np.int64), language=language)
    encode.assert_not_called()


@pytest.mark.parametrize("option", ["language", "target_language"])
@pytest.mark.parametrize("code", ["xx", "pnc", "itn", "startofcontext", ""])
def test_canary_language_not_supported(option: str, code: str) -> None:
    asr = NemoConformerAED.__new__(NemoConformerAED)
    asr._tokens = {"<|en|>": 1, "<|pnc|>": 2, "<|itn|>": 3, "<|startofcontext|>": 4}
    asr._encoder = Mock()

    with pytest.raises(onnx_asr.utils.LanguageNotSupportedError, match=f"'{code}'"):
        asr._encode(np.zeros((1, 1, 1), dtype=np.float32), np.ones(1, dtype=np.int64), **{option: code})
    asr._encoder.run.assert_not_called()
