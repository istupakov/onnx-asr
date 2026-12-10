# Griffe loads this standalone extension by file path.
# ruff: noqa: INP001
"""Preserve all inherited keyword options in the VAD recognition reference."""

from griffe import Function, UnpackTypedDictExtension
from griffe._internal.extensions.unpack_typeddict import _get_or_set_attrs


class UnpackVadRecognizeOptions(UnpackTypedDictExtension):
    """Keep the original requiredness and descriptions of both option groups."""

    def on_function(self, *, func: Function, **kwargs: object) -> None:
        """Supply the combined option fields before Griffe expands the signature."""
        if func.path == "onnx_asr.adapters._VadAsrAdapter.recognize":
            modules = func.modules_collection
            asr_required, asr_optional = _get_or_set_attrs(modules["onnx_asr.adapters.RecognizeOptions"])
            vad_required, vad_optional = _get_or_set_attrs(modules["onnx_asr.vad.SegmentationOptions"])
            options = modules["onnx_asr.adapters.VadRecognizeOptions"]
            # The stock extension moves base attributes into generated constructors.
            # Reuse its cached fields, which retain each base TypedDict's requiredness.
            options.extra["unpack_typeddict"]["_attributes"] = (
                asr_required + vad_required,
                asr_optional + vad_optional,
            )
        super().on_function(func=func, **kwargs)
