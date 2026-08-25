"""Load the frozen encoder and turn feature rows into embeddings.

The encoder is loaded in eval mode with ``requires_grad_(False)`` and is never
touched again. Everything downstream - every probe, every explanation, the live
demo - consumes the output of this module.

Embeddings are cached to ``artifacts/embeddings.npz`` keyed by payment id. That
cache is what makes the demo's headline claim physically true on stage: once the
embeddings exist, adding a new risk task is a logistic regression over a matrix
that is already in memory, which takes seconds. Recomputing them per probe would
turn a 5-second demo into a 5-minute one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import CFG
from .encoder import EncoderConfig, TransactionEncoder
from .schema import FeatureSchema


def load_encoder(path: Path | None = None
                 ) -> tuple[TransactionEncoder, FeatureSchema]:
    """Load the pretrained encoder, frozen."""
    path = path or (CFG.artifact_dir / "encoder.pt")
    if not path.exists():
        raise SystemExit(f"no encoder at {path} - run "
                         f"`python -m kavach.model.pretrain` first")

    blob = torch.load(path, map_location="cpu", weights_only=False)
    schema = FeatureSchema(**{k: v for k, v in blob["schema"].items()})
    encoder = TransactionEncoder(schema, EncoderConfig(**blob["config"]))
    encoder.load_state_dict(blob["state_dict"])
    encoder.eval().requires_grad_(False)
    return encoder, schema


@torch.no_grad()
def embed_frame(encoder: TransactionEncoder, schema: FeatureSchema,
                df: pd.DataFrame, *, batch_size: int = 2048) -> np.ndarray:
    """-> [N, encoder.embed_dim] float32, row-aligned with ``df``."""
    cat, num, _ = schema.transform(df)
    cat_t, num_t = torch.from_numpy(cat), torch.from_numpy(num)
    out = np.empty((len(df), encoder.embed_dim), dtype=np.float32)
    for start in range(0, len(df), batch_size):
        stop = min(start + batch_size, len(df))
        out[start:stop] = encoder.embed(
            cat_t[start:stop], num_t[start:stop]).numpy()
    return out


class EmbeddingCache:
    """Payment-id-keyed embedding store, so probes never recompute."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (CFG.artifact_dir / "embeddings.npz")
        self.ids: np.ndarray = np.array([], dtype=object)
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._index: dict[str, int] = {}

    def exists(self) -> bool:
        return self.path.exists()

    def load(self) -> "EmbeddingCache":
        blob = np.load(self.path, allow_pickle=True)
        self.ids, self.matrix = blob["ids"], blob["matrix"]
        self._index = {str(pid): i for i, pid in enumerate(self.ids)}
        return self

    def build(self, encoder: TransactionEncoder, schema: FeatureSchema,
              df: pd.DataFrame) -> "EmbeddingCache":
        self.matrix = embed_frame(encoder, schema, df)
        self.ids = df["payment_id"].to_numpy()
        self._index = {str(pid): i for i, pid in enumerate(self.ids)}
        return self

    def save(self) -> None:
        np.savez_compressed(self.path, ids=self.ids, matrix=self.matrix)

    def lookup(self, payment_ids) -> np.ndarray:
        """Rows for the given ids, in the given order. Raises on a miss."""
        try:
            rows = [self._index[str(p)] for p in payment_ids]
        except KeyError as exc:
            raise KeyError(f"payment {exc.args[0]} is not in the embedding "
                           f"cache; rebuild it") from None
        return self.matrix[rows]

    def __len__(self) -> int:
        return len(self.ids)
