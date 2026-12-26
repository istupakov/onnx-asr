"""Build ONNX and NumPy preprocessors."""

from pathlib import Path
from typing import Any

import numpy as np
import onnxscript

from preprocessors import gigaam, kaldi, nemo, qwen, resample, ten, whisper


def save_onnx(function: onnxscript.OnnxFunction[..., Any], filename: Path, version: str) -> None:
    """Optimize and save an ONNX graph with package metadata."""
    model = onnxscript.ir.from_proto(function.to_model_proto())  # type: ignore[no-untyped-call]

    # Leave large Fourier and resampling kernels for ONNX Runtime to fold at session creation.
    size_limit = 32 * 1024
    model = onnxscript.optimizer.optimize(model, input_size_limit=size_limit, output_size_limit=size_limit)

    model.producer_name = "OnnxScript"
    model.producer_version = onnxscript.__version__
    model.metadata_props["model_author"] = "Ilya Stupakov"
    model.metadata_props["model_license"] = "MIT License"
    model.metadata_props["model_version"] = f"onnx-asr {version}"

    onnxscript.ir.save(model, filename)


def create_preprocessors(*, conv: bool = False) -> dict[str, onnxscript.OnnxFunction[..., Any]]:
    """Create the supported feature extractors."""
    return {
        "gigaam_v2": gigaam.create_preprocessor("v2", conv=conv),
        "gigaam_v4": gigaam.create_preprocessor("v4", conv=conv),
        "kaldi_vosk": kaldi.create_preprocessor("kaldi_vosk", conv=conv),
        "kaldi_hamming": kaldi.create_preprocessor("kaldi_hamming", conv=conv),
        "kaldi_povey": kaldi.create_preprocessor("kaldi_povey", conv=conv),
        "nemo64": nemo.create_preprocessor(64, conv=conv),
        "nemo80": nemo.create_preprocessor(80, conv=conv),
        "nemo80_vad": nemo.create_preprocessor(80, conv=conv, vad=True),
        "nemo128": nemo.create_preprocessor(128, conv=conv),
        "qwen": qwen.create_preprocessor(conv=conv),
        "ten": ten.create_preprocessor(conv=conv),
        "whisper80": whisper.create_preprocessor(80, conv=conv),
        "whisper128": whisper.create_preprocessor(128, conv=conv),
    }


def save_preprocessor_models(preprocessors_dir: Path, version: str) -> None:
    """Save the supported ONNX feature extractors."""
    for conv in (False, True):
        suffix = "_conv" if conv else ""
        for name, model in create_preprocessors(conv=conv).items():
            save_onnx(model, preprocessors_dir.joinpath(f"{name}{suffix}.onnx"), version)


def save_resampler_models(preprocessors_dir: Path, version: str) -> None:
    """Save ONNX resamplers for the supported sample rates."""
    for orig_freq in [8_000, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000]:
        for new_freq in [8_000, 16_000]:
            if orig_freq != new_freq:
                save_onnx(
                    resample.create_resampler(orig_freq, new_freq),
                    preprocessors_dir.joinpath(f"resample_{orig_freq // 1000}_{new_freq // 1000}.onnx"),
                    version,
                )


def save_fbanks(preprocessors_dir: Path) -> None:
    """Save Mel filterbanks for NumPy preprocessors."""
    fbanks = {
        "gigaam_v2": gigaam.melscale_fbanks_v2,
        "gigaam_v4": gigaam.melscale_fbanks_v4,
        "kaldi_vosk": kaldi.vosk_mel_banks,
        "kaldi_full_band": kaldi.full_band_mel_banks,
        "nemo64": nemo.melscale_fbanks64,
        "nemo80": nemo.melscale_fbanks80,
        "nemo128": nemo.melscale_fbanks128,
        "ten": ten.melscale_fbanks,
        "whisper80": whisper.melscale_fbanks80,
        "whisper128": whisper.melscale_fbanks128,
    }
    np.savez_compressed(Path(preprocessors_dir, "fbanks"), allow_pickle=False, **fbanks)


def build(preprocessors_dir: Path, version: str) -> None:
    """Build feature extractors, resamplers and NumPy filterbanks."""
    save_preprocessor_models(preprocessors_dir, version)
    save_resampler_models(preprocessors_dir, version)
    save_fbanks(preprocessors_dir)
