"""Built-in model names, repositories, and export file layouts."""

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TypeAlias

from onnx_asr.models.firered import FireRedVad
from onnx_asr.models.gigaam import GigaamMultilingualV2Rnnt, GigaamV2Ctc, GigaamV2Rnnt, GigaamV4Ctc, GigaamV4E2eCtc
from onnx_asr.models.gigaam_vad import GigaamVad
from onnx_asr.models.kaldi import KaldiTransducer
from onnx_asr.models.marblenet import MarbleNetVad
from onnx_asr.models.nemo import NemoConformerAED, NemoConformerCtc, NemoConformerRnnt, NemoConformerTdt
from onnx_asr.models.pyannote import PyAnnoteVad
from onnx_asr.models.silero import SileroVad
from onnx_asr.models.ten import TenVad
from onnx_asr.models.tone import TOneCtc
from onnx_asr.models.wav2vec2 import Wav2Vec2Ctc
from onnx_asr.models.wespeaker import WespeakerEmbeddings
from onnx_asr.models.whisper import WhisperHf, WhisperOrt
from onnx_asr.resolver import ModelSpec

AsrTypes: TypeAlias = (
    GigaamV2Ctc
    | GigaamV2Rnnt
    | KaldiTransducer
    | NemoConformerCtc
    | NemoConformerRnnt
    | NemoConformerAED
    | TOneCtc
    | Wav2Vec2Ctc
    | WhisperHf
    | WhisperOrt
)
VadTypes: TypeAlias = SileroVad | PyAnnoteVad | GigaamVad | MarbleNetVad | FireRedVad | TenVad


def _file_patterns(onnx_stems: Mapping[str, str], **other_files: str) -> Callable[[str | None], Mapping[str, str]]:
    def patterns(quantization: str | None) -> Mapping[str, str]:
        suffix = "?" + quantization if quantization else ""
        return {role: f"{stem}{suffix}.onnx" for role, stem in onnx_stems.items()} | other_files

    return patterns


def _gigaam_specs() -> dict[str, ModelSpec[AsrTypes]]:
    def rnnt_files(
        prefix: str, *, vocab: str, decoder_joint_prefix: str | None = None
    ) -> Callable[[str | None], Mapping[str, str]]:
        decoder_joint_prefix = decoder_joint_prefix or prefix
        return _file_patterns(
            {
                "encoder": f"{prefix}_encoder",
                "decoder": f"{decoder_joint_prefix}_decoder",
                "joint": f"{decoder_joint_prefix}_joint",
            },
            vocab=vocab,
        )

    v2_ctc = ModelSpec(GigaamV2Ctc, _file_patterns({"model": "v?_ctc"}, vocab="v?_vocab.txt"))
    v2_rnnt = ModelSpec(GigaamV2Rnnt, rnnt_files("v?_rnnt", vocab="v?_vocab.txt"))
    multilingual_ctc = ModelSpec(
        GigaamV2Ctc, _file_patterns({"model": "multilingual*_ctc"}, vocab="multilingual_vocab.txt")
    )

    return {
        "gigaam-v2-ctc": replace(v2_ctc, repo_id="istupakov/gigaam-v2-onnx"),
        "gigaam-v2-rnnt": replace(v2_rnnt, repo_id="istupakov/gigaam-v2-onnx"),
        "gigaam-v3-ctc": replace(v2_ctc, repo_id="istupakov/gigaam-v3-onnx"),
        "gigaam-v3-rnnt": replace(v2_rnnt, repo_id="istupakov/gigaam-v3-onnx"),
        "gigaam-v3-e2e-ctc": ModelSpec(
            GigaamV2Ctc,
            _file_patterns({"model": "v3_e2e_ctc"}, vocab="v3_e2e_ctc_vocab.txt"),
            repo_id="istupakov/gigaam-v3-onnx",
        ),
        "gigaam-v3-e2e-rnnt": ModelSpec(
            GigaamV2Rnnt,
            rnnt_files("v3_e2e_rnnt", vocab="v3_e2e_rnnt_vocab.txt"),
            repo_id="istupakov/gigaam-v3-onnx",
        ),
        "gigaam-v4-ctc": ModelSpec(
            GigaamV4Ctc,
            _file_patterns({"model": "v4_ctc"}, vocab="v4_ctc_vocab.txt"),
            repo_id="istupakov/gigaam-v4-onnx",
        ),
        "gigaam-v4-e2e-ctc": ModelSpec(
            GigaamV4E2eCtc,
            _file_patterns({"model": "v4_ctc"}, vocab="v4_ctc_e2e_vocab.txt"),
            repo_id="istupakov/gigaam-v4-onnx",
        ),
        "gigaam-v4-rnnt": ModelSpec(
            GigaamV2Rnnt,
            rnnt_files("v?_rnnt", vocab="v4_rnnt_vocab.txt"),
            repo_id="istupakov/gigaam-v4-onnx",
        ),
        "gigaam-v4-e2e-rnnt": ModelSpec(
            GigaamV2Rnnt,
            rnnt_files("v?_rnnt", decoder_joint_prefix="v4_rnnt_e2e", vocab="v4_rnnt_e2e_vocab.txt"),
            repo_id="istupakov/gigaam-v4-onnx",
        ),
        "gigaam-multilingual-ctc": replace(multilingual_ctc, repo_id="istupakov/gigaam-multilingual-ctc-onnx"),
        "gigaam-multilingual-large-ctc": replace(
            multilingual_ctc, repo_id="istupakov/gigaam-multilingual-large-ctc-onnx"
        ),
        "gigaam-multilingual-v2-rnnt": ModelSpec(
            GigaamMultilingualV2Rnnt,
            rnnt_files("multilingual_v2_rnnt", vocab="multilingual_v2_rnnt_vocab.txt"),
            repo_id="istupakov/gigaam-multilingual-v2-onnx",
        ),
        "gigaam-multilingual-v2-e2e-rnnt": ModelSpec(
            GigaamMultilingualV2Rnnt,
            rnnt_files(
                "multilingual_v2_rnnt",
                decoder_joint_prefix="multilingual_v2_rnnt_e2e",
                vocab="multilingual_v2_rnnt_e2e_vocab.txt",
            ),
            repo_id="istupakov/gigaam-multilingual-v2-onnx",
        ),
    }


_CTC_FILES = _file_patterns({"model": "model"}, vocab="vocab.txt")


def _nemo_specs() -> dict[str, ModelSpec[AsrTypes]]:
    transducer_files = _file_patterns(
        {"encoder": "encoder-model", "decoder_joint": "decoder_joint-model"}, vocab="vocab.txt"
    )
    ctc = ModelSpec(NemoConformerCtc, _CTC_FILES)
    rnnt = ModelSpec(NemoConformerRnnt, transducer_files)
    tdt = ModelSpec(NemoConformerTdt, transducer_files)
    aed = ModelSpec(
        NemoConformerAED, _file_patterns({"encoder": "encoder-model", "decoder": "decoder-model"}, vocab="vocab.txt")
    )

    return {
        "nemo-fastconformer-ru-ctc": replace(ctc, repo_id="istupakov/stt_ru_fastconformer_hybrid_large_pc_onnx"),
        "nemo-fastconformer-ru-rnnt": replace(rnnt, repo_id="istupakov/stt_ru_fastconformer_hybrid_large_pc_onnx"),
        "nemo-parakeet-ctc-0.6b": replace(ctc, repo_id="istupakov/parakeet-ctc-0.6b-onnx"),
        "nemo-parakeet-rnnt-0.6b": replace(rnnt, repo_id="istupakov/parakeet-rnnt-0.6b-onnx"),
        "nemo-parakeet-tdt-0.6b-v2": replace(tdt, repo_id="istupakov/parakeet-tdt-0.6b-v2-onnx"),
        "nemo-parakeet-tdt-0.6b-v3": replace(tdt, repo_id="istupakov/parakeet-tdt-0.6b-v3-onnx"),
        "nemo-canary-1b-v2": replace(aed, repo_id="istupakov/canary-1b-v2-onnx"),
        "nemo-conformer-ctc": ctc,
        "nemo-conformer-rnnt": rnnt,
        "nemo-conformer-tdt": tdt,
        "nemo-conformer-aed": aed,
    }


_KALDI_RNNT = ModelSpec(
    KaldiTransducer,
    _file_patterns({"encoder": "*/encoder", "decoder": "*/decoder", "joiner": "*/joiner"}, vocab="*/tokens.txt"),
)
_T_ONE_CTC = ModelSpec(TOneCtc, _file_patterns({"model": "model"}))
_WHISPER_ORT = ModelSpec(
    WhisperOrt, _file_patterns({"model": "whisper-*_beamsearch"}, vocab="vocab.json", added_tokens="added_tokens.json")
)

ASR_MODELS: Mapping[str, ModelSpec[AsrTypes]] = {
    **_gigaam_specs(),
    **_nemo_specs(),
    "kaldi-rnnt": _KALDI_RNNT,
    "vosk": _KALDI_RNNT,
    "alphacep/vosk-model-ru": _KALDI_RNNT,
    "alphacep/vosk-model-small-ru": _KALDI_RNNT,
    "t-one-ctc": _T_ONE_CTC,
    "t-tech/t-one": _T_ONE_CTC,
    "wav2vec2-ctc": ModelSpec(Wav2Vec2Ctc, _CTC_FILES),
    "whisper-base": replace(_WHISPER_ORT, repo_id="istupakov/whisper-base-onnx"),
    "whisper-ort": _WHISPER_ORT,
    "whisper": ModelSpec(
        WhisperHf,
        _file_patterns(
            {"encoder": "**/encoder_model", "decoder": "**/decoder_model_merged"},
            vocab="vocab.json",
            added_tokens="added_tokens.json",
        ),
    ),
}

_SILERO_VAD = ModelSpec(SileroVad, _file_patterns({"model": "silero_vad"}), repo_id="istupakov/silero-vad-onnx")

VAD_MODELS: Mapping[str, ModelSpec[VadTypes]] = {
    "ten-vad": ModelSpec(TenVad, _file_patterns({"model": "model"}), repo_id="istupakov/ten-vad-onnx"),
    "firered-vad": ModelSpec(FireRedVad, _file_patterns({"model": "model"}), repo_id="istupakov/firered-vad-onnx"),
    "nemo-marblenet-vad": ModelSpec(
        MarbleNetVad, _file_patterns({"model": "model"}), repo_id="istupakov/marblenet-vad-onnx"
    ),
    "gigaam-vad": ModelSpec(GigaamVad, _file_patterns({"model": "vad"}), repo_id="istupakov/gigaam-vad-onnx"),
    "silero": _SILERO_VAD,
    "silero-vad": _SILERO_VAD,
    "pyannote": ModelSpec(PyAnnoteVad, _file_patterns({"model": "**/model"})),
}

WESPEAKER = ModelSpec(WespeakerEmbeddings, _file_patterns({"model": "*"}))
