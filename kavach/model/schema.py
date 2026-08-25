"""The feature contract between the parquet and the encoder.

Fixes, once and for all: which columns are categorical, which are numerical, the
vocabulary for every categorical, and the quantile edges for every numerical.
Fitted on the training split only, saved to JSON, and reused verbatim at
inference. Refitting on the full data would leak test-set distribution into the
encoder, which is the quiet version of the leak everyone gets caught on.

Two decisions here are worth defending:

**Numerics are represented by their quantile position, not their raw value.**
``cust_amount_sum_24h`` spans six orders of magnitude and ``global_fail_ratio_5m``
lives in [0, 1]. Z-scoring leaves the first one dominated by outliers; quantile
position puts every numeric on the same [0, 1] footing with no per-column tuning
and no sensitivity to the tail. The mapping is piecewise-linear between fitted
edges, so within-bin resolution survives.

**Masked numerics are predicted as a bin, not as a float.** One shared mechanism
then does both jobs - the same edges that normalise the input define the
classification target - and every field's pretraining loss is a cross-entropy on
a comparable scale. With an MSE head, ``cust_amount_sum_24h`` alone would supply
most of the gradient and the encoder would spend its capacity there.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OOV = "<oov>"          # index 0 in every categorical vocabulary
MASK_BIN = -1          # sentinel used by the masking collator

#: Columns that are categorical regardless of dtype. Binary integer flags are
#: listed here on purpose: as 2-way categoricals they get their own embedding
#: vectors, which a single scalar input cannot express.
CATEGORICAL: tuple[str, ...] = (
    "method", "card_network", "card_type", "card_issuer", "bank", "wallet",
    "category", "city", "error_reason", "error_source", "error_step",
    "error_code", "hour_ist", "dow_ist",
    "international", "attempt_failed", "cust_is_first_txn",
)


@dataclass
class FeatureSchema:
    categorical: list[str] = field(default_factory=list)
    numerical: list[str] = field(default_factory=list)
    vocabs: dict[str, list[str]] = field(default_factory=dict)
    edges: dict[str, list[float]] = field(default_factory=dict)
    #: Training-set frequency of each category, so the audit trail can say
    #: "this issuer appears in 0.3% of traffic" rather than just naming it.
    freqs: dict[str, dict[str, float]] = field(default_factory=dict)
    n_bins: int = 16

    # -- fit ---------------------------------------------------------------
    @classmethod
    def fit(cls, df: pd.DataFrame, columns: list[str], *,
            n_bins: int = 16, max_vocab: int = 48, min_count: int = 5
            ) -> "FeatureSchema":
        cat = [c for c in columns if c in CATEGORICAL]
        num = [c for c in columns if c not in CATEGORICAL]
        schema = cls(categorical=cat, numerical=num, n_bins=n_bins)

        for c in cat:
            counts = df[c].astype(str).value_counts()
            kept = [v for v, n in counts.items()
                    if n >= min_count][: max_vocab - 1]
            # OOV first so an unseen issuer at inference maps to index 0 rather
            # than silently colliding with a real category.
            schema.vocabs[c] = [OOV] + sorted(kept)
            total = float(counts.sum()) or 1.0
            schema.freqs[c] = {str(v): float(n) / total for v, n in counts.items()}

        for c in num:
            values = pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()
            values = values[np.isfinite(values)]
            if values.size == 0:
                schema.edges[c] = [0.0, 1.0]
                continue
            qs = np.linspace(0.0, 1.0, n_bins + 1)
            e = np.unique(np.quantile(values, qs))
            if e.size < 2:  # a constant column; keep it degenerate but valid
                e = np.array([e[0], e[0] + 1.0])
            schema.edges[c] = [float(x) for x in e]

        return schema

    # -- transform ---------------------------------------------------------
    def n_categories(self, col: str) -> int:
        return len(self.vocabs[col])

    def bins_for(self, col: str) -> int:
        """Bin count actually available for a numeric column after dedup."""
        return max(1, len(self.edges[col]) - 1)

    def transform(self, df: pd.DataFrame
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-> (cat_idx [N,C] int64, num_pos [N,M] float32, num_bin [N,M] int64)."""
        n = len(df)

        cat_idx = np.zeros((n, len(self.categorical)), dtype=np.int64)
        for j, c in enumerate(self.categorical):
            lookup = {v: i for i, v in enumerate(self.vocabs[c])}
            cat_idx[:, j] = df[c].astype(str).map(lookup).fillna(0).to_numpy()

        num_pos = np.zeros((n, len(self.numerical)), dtype=np.float32)
        num_bin = np.zeros((n, len(self.numerical)), dtype=np.int64)
        for j, c in enumerate(self.numerical):
            e = np.asarray(self.edges[c], dtype=np.float64)
            v = pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()
            v = np.nan_to_num(v, nan=float(e[0]), posinf=float(e[-1]),
                              neginf=float(e[0]))
            # Input: piecewise-linear quantile position in [0, 1].
            grid = np.linspace(0.0, 1.0, e.size)
            num_pos[:, j] = np.interp(v, e, grid).astype(np.float32)
            # Target: which bin it fell in.
            num_bin[:, j] = np.clip(
                np.searchsorted(e[1:-1], v, side="right"), 0, self.bins_for(c) - 1)

        return cat_idx, num_pos, num_bin

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {"categorical": self.categorical, "numerical": self.numerical,
                "vocabs": self.vocabs, "edges": self.edges,
                "freqs": self.freqs, "n_bins": self.n_bins}

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FeatureSchema":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(categorical=d["categorical"], numerical=d["numerical"],
                   vocabs=d["vocabs"], edges=d["edges"],
                   freqs=d.get("freqs", {}), n_bins=d["n_bins"])

    # -- introspection -----------------------------------------------------
    def frequency(self, col: str, value: str) -> float:
        """Share of training rows with this category value. 0.0 if never seen."""
        return self.freqs.get(col, {}).get(str(value), 0.0)

    @property
    def fields(self) -> list[str]:
        """Field order as the encoder sees it: categoricals then numericals."""
        return list(self.categorical) + list(self.numerical)

    def __repr__(self) -> str:
        return (f"FeatureSchema({len(self.categorical)} categorical, "
                f"{len(self.numerical)} numerical, {self.n_bins} bins)")
