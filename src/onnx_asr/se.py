"""Base Speaker Embedding classes."""

from dataclasses import dataclass
from typing import ClassVar, Literal, Protocol

import numpy as np
import numpy.typing as npt

from onnx_asr.resolver import ModelFiles


@dataclass(frozen=True, kw_only=True)
class SeModelInfo:
    """Audio input requirements for speaker embeddings."""

    sample_rate: Literal[8_000, 16_000] = 16_000


class SpeakerEmbedding(Protocol):
    """Speaker Embedding protocol."""

    default_model_info: ClassVar[SeModelInfo] = SeModelInfo()

    @classmethod
    def get_model_info(cls, model_files: ModelFiles) -> SeModelInfo:  # noqa: ARG003
        """Return the input requirements of this model."""
        return cls.default_model_info

    model_info: SeModelInfo
    """Information about the loaded model."""

    def embedding(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.float32]:
        """Compute speaker embedding."""
        ...
