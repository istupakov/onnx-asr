"""GigaAM inference using pinned Transformers implementations from the Hub."""
# mypy: allow-untyped-decorators

from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModel


class GigaamHF:
    """Decode one GigaAM head from an in-memory waveform."""

    def __init__(self, repo: str, revision: str, device: str, head: str, *, fp16: bool):
        """Load a single-head or dual-head checkpoint."""
        if Path(repo).exists():
            raise FileExistsError(repo)
        self.device = device
        self.fp16 = fp16
        self.head = head
        config = AutoConfig.from_pretrained(repo, revision=revision, trust_remote_code=True)
        if not head:
            # Hydra must resolve modeling_gigaam in this revision, even after loading another one.
            model = config.cfg["model"]
            for layer in (model, *model["cfg"].values()):
                if isinstance(layer, dict) and "_target_" in layer:
                    layer["_target_"] = layer["_target_"].replace("modeling_gigaam.", f"{type(config).__module__}.")
        options: dict[str, Any] = {"device": device, "fp16_encoder": fp16} if head else {}
        self.model = (
            AutoModel.from_pretrained(repo, config=config, revision=revision, trust_remote_code=True, **options)
            .model.to(device)
            .eval()
        )

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray) -> str:
        """Run feature extraction and decode one head, with optional encoder autocast."""
        model = self.model
        samples = torch.from_numpy(audio[None]).to(self.device)
        lengths = torch.tensor([len(audio)], device=self.device)
        if self.head:
            encoded, lengths = model(samples, lengths, language="ru")
            head, decoding = model.heads[self.head], model.decodings[self.head]
        else:
            # v3 and Multilingual v1 force FP16 on CUDA in forward().
            features, lengths = model.preprocessor(samples, lengths)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
                encoded, lengths = model.encoder(features, lengths)
            head, decoding = model.head, model.decoding
        result = decoding.decode(head, encoded.float(), lengths)[0]
        return result if isinstance(result, str) else result[0]
