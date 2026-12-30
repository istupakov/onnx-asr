"""Wav2Vec2 CTC model implementation."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import AsrConfig, _AsrWithCtcDecoding
from onnx_asr.onnx import OnnxSessionOptions, create_onnx_session
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.resolver import ModelFiles
from onnx_asr.utils import is_float32_array, is_int64_array


class _Wav2Vec2Config(AsrConfig, total=False):
    subsampling_factor: int


class Wav2Vec2Ctc(_AsrWithCtcDecoding):
    """Wav2Vec2 CTC model implementation (HuggingFace wav2vec2 / XLS-R fine-tunes)."""

    config: _Wav2Vec2Config

    def __init__(  # noqa: D107
        self,
        model_files: ModelFiles,
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._model = create_onnx_session(
            model_files.paths["model"], onnx_options, transform_shapes=self._encoder_shapes
        )

    @staticmethod
    def _encoder_shapes(batch: int, waveform_len_ms: int) -> str:
        # The standard Wav2Vec2 convolution stack needs 400 samples for its first frame.
        samples = max(400, waveform_len_ms * 16)
        return f"input_values:{batch}x{samples},input_lengths:{batch}"

    @property
    def _preprocessor_name(self) -> str:
        return "identity"

    @property
    def _subsampling_factor(self) -> int:
        return int(self.config.get("subsampling_factor", 320))

    def _encode(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        (logprobs,) = self._model.run(
            ["logprobs"],
            {"input_values": waveforms, "input_lengths": waveforms_len.astype(np.int64)},
        )
        assert is_float32_array(logprobs)
        out_lens = waveforms_len // self._subsampling_factor + 1
        out_lens = np.minimum(out_lens, logprobs.shape[1]).astype(np.int64)
        assert is_int64_array(out_lens)
        return logprobs, out_lens
