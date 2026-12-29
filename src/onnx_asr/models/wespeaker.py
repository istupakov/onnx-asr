"""Wespeaker SE implementation."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from onnx_asr.onnx import OnnxSessionOptions, Provider, create_onnx_session
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.se import SpeakerEmbedding
from onnx_asr.utils import is_float32_array


class WespeakerEmbeddings(SpeakerEmbedding):
    """Wespeaker embeddings model."""

    def __init__(
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
    ):
        """Create model.

        Args:
            model_files: Resolved files and configuration.
            preprocessor_factory: Factory for preprocessor creation.
            onnx_options: Options for onnxruntime InferenceSession.

        """
        self.model_info = self.get_model_info(model_files)
        self._model = create_onnx_session(model_files.paths["model"], onnx_options)
        self._preprocessor = preprocessor_factory("kaldi_hamming")

    @staticmethod
    def _get_excluded_providers() -> list[Provider]:
        return []

    def embedding(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.float32]:
        """Compute speaker embedding."""
        features, _ = self._preprocessor(waveforms, waveforms_len)
        features -= features.mean(axis=1, keepdims=True)
        (embs,) = self._model.run(["embs"], {"feats": features})
        assert is_float32_array(embs)
        return embs
