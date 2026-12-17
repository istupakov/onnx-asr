"""Wrapper for FireRed VAD export."""
# mypy: allow-subclassing-any, allow-untyped-decorators

import json
from pathlib import Path

import onnx
import torch
from fireredvad.core.audio_feat import CMVN
from fireredvad.core.detect_model import DetectModel


class FireRedVad(torch.nn.Module):
    """Export offline VAD with CMVN and per-recording padding masks."""

    means: torch.Tensor
    inverse_std: torch.Tensor

    def __init__(self, path: str | Path):
        """Load the original VAD checkpoint and normalization statistics."""
        super().__init__()
        self.model = DetectModel.from_pretrained(str(path))
        cmvn = CMVN(str(Path(path) / "cmvn.ark"))
        self.register_buffer("means", torch.tensor(cmvn.means, dtype=torch.float32))
        self.register_buffer("inverse_std", torch.tensor(cmvn.inverse_std_variances, dtype=torch.float32))

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Compute probabilities with padding masked inside each memory block."""
        x = (features - self.means) * self.inverse_std
        mask = torch.arange(features.shape[1], device=features.device)[None, :] >= lengths[:, None]
        dfsmn = self.model.dfsmn
        x = dfsmn.fc2(dfsmn.fc1(x))
        x, _ = dfsmn.fsmn1(x, mask=mask)
        for block in dfsmn.fsmns:
            x, _ = block(x, mask=mask)
        return torch.sigmoid(self.model.out(dfsmn.dnns(x))).squeeze(-1)

    @torch.no_grad()
    def export(self, path: str | Path) -> None:
        """Export dynamic batch and frame dimensions."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            self.cpu().eval(),
            (torch.randn(2, 1000, 80), torch.tensor([1000, 700])),
            path / "model.onnx",
            input_names=["features", "lengths"],
            output_names=["probabilities"],
            dynamic_axes={
                "features": {0: "batch", 1: "frames"},
                "lengths": {0: "batch"},
                "probabilities": {0: "batch", 1: "frames"},
            },
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(str(path / "model.onnx"), full_check=True)
        (path / "config.json").write_text(json.dumps({"model_type": "firered-vad"}, indent=4), encoding="utf-8")
