"""Text encoder wrapper.

Default: ``sentence-transformers/all-MiniLM-L6-v2`` producing 384-d
sentence embeddings. The model is frozen by default; ``finetune: true``
unfreezes it (not exercised by the default CPU pipeline).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SentenceTransformerEncoder(nn.Module):
    """Thin nn.Module wrapper so the text encoder has a uniform interface."""

    def __init__(self, model_name: str, max_seq_length: int = 64,
                 finetune: bool = False, device: torch.device | None = None):
        super().__init__()
        from sentence_transformers import SentenceTransformer

        self.st = SentenceTransformer(model_name, device=str(device) if device else "cpu")
        self.st.max_seq_length = max_seq_length
        if not finetune:
            for p in self.st.parameters():
                p.requires_grad_(False)
            self.st.eval()
        self.dim = int(self.st.get_sentence_embedding_dimension())

    @torch.no_grad()
    def forward(self, texts: list[str]) -> torch.Tensor:
        emb = self.st.encode(
            texts,
            batch_size=64,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        return emb.float()

    def encode(self, texts: list[str], batch_size: int = 128,
               show_progress_bar: bool = False,
               convert_to_tensor: bool = True) -> torch.Tensor:
        """Convenience passthrough to SentenceTransformer.encode."""
        return self.st.encode(
            texts, batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_tensor=convert_to_tensor,
        )


def build_text_embedder(cfg: dict):
    """Return (encoder, feature_dim) used for offline feature extraction."""
    enc = SentenceTransformerEncoder(
        model_name=cfg.get("name", "sentence-transformers/all-MiniLM-L6-v2"),
        max_seq_length=int(cfg.get("max_seq_length", 64)),
        finetune=bool(cfg.get("finetune", False)),
    )
    return enc, enc.dim
