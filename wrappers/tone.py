"""Wrapper for T-One ASR."""

from collections.abc import Iterator
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from tone import DecoderType, StreamingCTCPipeline
from tone.onnx_wrapper import StreamingCTCModel
from tone.pipeline import BeamSearchCTCDecoder, GreedyCTCDecoder, StreamingLogprobSplitter

from onnx_asr.asr import TimestampedResult


class TOneASR:
    """Wrapper model for T-One ASR."""

    def __init__(self, decoding: str = "greedy", threads: int = 0):
        """Create wrapper."""
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = threads
        session = ort.InferenceSession(
            StreamingCTCModel.download_from_hugging_face(), options, providers=["CPUExecutionProvider"]
        )
        decoder = (
            GreedyCTCDecoder()
            if DecoderType(decoding) == DecoderType.GREEDY
            else BeamSearchCTCDecoder.from_hugging_face()
        )
        self.model: Any = StreamingCTCPipeline(StreamingCTCModel(session), StreamingLogprobSplitter(), decoder)

    @staticmethod
    def _get_sample_rate() -> Literal[8_000, 16_000]:
        return 8_000

    def recognize_batch(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> Iterator[TimestampedResult]:
        """Recognize waveforms batch."""
        for waveform, waveform_len in zip(waveforms, waveforms_len, strict=True):
            pcm = np.rint(waveform[:waveform_len] * 32768).clip(-32768, 32767).astype(np.int32)
            result = self.model.forward_offline(pcm)
            yield TimestampedResult(" ".join(r.text for r in result))
