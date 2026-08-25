"""Per-decision audit trail: why this payment was flagged, in transaction terms.

The track requires a traceable reason for every flagged decision. A list of
embedding dimensions is not a reason, so attribution has to be pushed back
through the frozen encoder onto the fields a human recognises.

WHY MASKED-FIELD ATTRIBUTION AND NOT PLAIN KERNEL SHAP
-------------------------------------------------------
Every SHAP variant has to answer one question: what do you replace a feature
with when you want to know what happens without it? KernelSHAP's answer is to
substitute values sampled from a background set, which builds transactions that
could not exist - a UPI payment carrying a card network, a first-ever attempt
with a 40-transaction history. The model's behaviour on impossible inputs is not
evidence about its behaviour on real ones.

This encoder does not need that guess. It was *pretrained* with a [MASK] token
standing in for a missing field, on this exact distribution. So "what does the
model think if it does not know the method?" has a learned, in-distribution
answer, and attribution for field j is:

    contribution_j = logit(score(row)) - logit(score(row with field j masked))

in log-odds rather than probability, because a flagged row often sits at 0.9999
where the sigmoid is flat and every attribution would round to nothing.

Two consequences worth stating plainly:

* It is one batched forward pass per explanation - about 40 rows - so it runs
  in milliseconds and can sit in the live UI. KernelSHAP over the same function
  needs thousands of encoder passes per row.
* These are occlusion attributions, not Shapley values. They do not satisfy
  Shapley's additivity axiom, and correlated fields will share credit rather
  than split it exactly. That is a real limitation, not a detail to skip past.

:func:`shap_crosscheck` runs actual KernelSHAP on a sample and reports rank
agreement, so the shortcut is verified rather than asserted. Run it once, quote
the number, ship the fast path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..model.encoder import TransactionEncoder
from ..model.schema import FeatureSchema
from ..probes.probe import Probe


def _logit(p):
    """log-odds, clipped so a saturated score cannot produce an infinity."""
    p = np.clip(p, 1e-9, 1.0 - 1e-9)
    return np.log(p / (1.0 - p))


@dataclass
class FieldReason:
    field: str
    value: Any
    contribution: float          # signed log-odds: + pushed the score up
    context: str                 # human-readable rarity / percentile

    def line(self) -> str:
        arrow = "+" if self.contribution >= 0 else "-"
        return (f"{arrow}{abs(self.contribution):.4f}  {self.field} = "
                f"{self.value}  ({self.context})")


@dataclass
class Explanation:
    payment_id: str
    probe: str
    score: float
    threshold: float
    flagged: bool
    reasons: list[FieldReason] = field(default_factory=list)

    def top(self, n: int = 6, positive_only: bool = True) -> list[FieldReason]:
        rs = [r for r in self.reasons if r.contribution > 0] if positive_only \
            else self.reasons
        return sorted(rs, key=lambda r: -abs(r.contribution))[:n]

    def as_text(self, n: int = 6) -> str:
        verdict = "FLAGGED" if self.flagged else "cleared"
        head = (f"{self.payment_id}  [{self.probe}]  score {self.score:.4f} "
                f"vs threshold {self.threshold:.4f}  ->  {verdict}")
        return "\n".join([head] + [f"    {r.line()}" for r in self.top(n)])

    def to_dict(self) -> dict[str, Any]:
        return {
            "payment_id": self.payment_id, "probe": self.probe,
            "score": self.score, "threshold": self.threshold,
            "flagged": self.flagged,
            "reasons": [{"field": r.field, "value": r.value,
                         "contribution": r.contribution, "context": r.context}
                        for r in sorted(self.reasons,
                                        key=lambda r: -abs(r.contribution))],
        }


class MaskedFieldExplainer:
    """Attribution by asking the encoder what it thinks without each field."""

    def __init__(self, encoder: TransactionEncoder, schema: FeatureSchema,
                 probe: Probe) -> None:
        self.encoder = encoder
        self.schema = schema
        self.probe = probe
        self.fields = schema.fields
        self.n_cat = len(schema.categorical)

    # -- context strings ---------------------------------------------------
    def _context(self, col: str, raw_value: Any, num_pos: float | None) -> str:
        if col in self.schema.categorical:
            freq = self.schema.frequency(col, str(raw_value))
            if freq == 0.0:
                return "never seen in training"
            return f"{freq:.2%} of training traffic"
        pct = (num_pos or 0.0) * 100
        if pct >= 99:
            return f"{pct:.1f}th percentile - extreme"
        if pct >= 95:
            return f"{pct:.0f}th percentile - high"
        if pct <= 5:
            return f"{pct:.0f}th percentile - low"
        return f"{pct:.0f}th percentile"

    # -- the explanation ---------------------------------------------------
    def explain(self, row: pd.Series | pd.DataFrame) -> Explanation:
        frame = row.to_frame().T if isinstance(row, pd.Series) else row
        if len(frame) != 1:
            raise ValueError("explain() takes exactly one row")

        cat, num, _ = self.schema.transform(frame)
        cat_t = torch.from_numpy(cat)
        num_t = torch.from_numpy(num)
        n_fields = len(self.fields)

        # Row 0 is the unmasked baseline; row j+1 masks field j. One batch.
        cat_b = cat_t.repeat(n_fields + 1, 1)
        num_b = num_t.repeat(n_fields + 1, 1)
        mask = torch.zeros((n_fields + 1, n_fields), dtype=torch.bool)
        mask[torch.arange(1, n_fields + 1), torch.arange(n_fields)] = True

        embeddings = self.encoder.embed(cat_b, num_b, mask_at=mask).numpy()
        scores = self.probe.score(embeddings)
        base, masked = float(scores[0]), scores[1:]

        # Attribute in LOGIT space, not probability space. A flagged row often
        # scores 0.9999, where the sigmoid is flat: removing even a decisive
        # field moves the probability by 0.0008 and every reason in the audit
        # trail reads as negligible. In logit space the probe is linear, so the
        # numbers are both meaningful and comparable across rows.
        base_l = _logit(base)
        masked_l = _logit(masked)

        reasons = []
        for j, col in enumerate(self.fields):
            raw = frame.iloc[0].get(col)
            pos = float(num[0, j - self.n_cat]) if j >= self.n_cat else None
            reasons.append(FieldReason(
                field=col, value=raw,
                contribution=float(base_l - masked_l[j]),
                context=self._context(col, raw, pos),
            ))

        return Explanation(
            payment_id=str(frame.iloc[0].get("payment_id", "?")),
            probe=self.probe.name, score=base,
            threshold=float(self.probe.threshold),
            flagged=bool(base >= self.probe.threshold),
            reasons=reasons,
        )

    def explain_many(self, df: pd.DataFrame, limit: int = 25
                     ) -> list[Explanation]:
        return [self.explain(df.iloc[[i]]) for i in range(min(limit, len(df)))]


# ==========================================================================
# verification against real SHAP
# ==========================================================================
def shap_crosscheck(encoder: TransactionEncoder, schema: FeatureSchema,
                    probe: Probe, background: pd.DataFrame,
                    sample: pd.DataFrame, *, n_background: int = 50,
                    n_samples: int = 200) -> dict[str, Any]:
    """Run KernelSHAP over the same function and report agreement.

    Slow by design - this is a verification step you run once and cite, not
    something in the request path. Returns mean Spearman correlation between the
    per-field masking attributions and the KernelSHAP values on the same rows.
    """
    import shap
    from scipy.stats import spearmanr

    columns = schema.fields
    explainer_fast = MaskedFieldExplainer(encoder, schema, probe)

    def f(matrix: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(matrix, columns=columns)
        cat, num, _ = schema.transform(frame)
        emb = encoder.embed(torch.from_numpy(cat), torch.from_numpy(num)).numpy()
        return probe.score(emb)

    bg = shap.kmeans(background[columns].astype(float).to_numpy(), n_background)
    kernel = shap.KernelExplainer(f, bg)

    correlations = []
    for i in range(len(sample)):
        row = sample.iloc[[i]]
        values = kernel.shap_values(row[columns].astype(float).to_numpy(),
                                    nsamples=n_samples, silent=True)[0]
        fast = np.array([r.contribution for r in
                         sorted(explainer_fast.explain(row).reasons,
                                key=lambda r: columns.index(r.field))])
        rho = spearmanr(values, fast).statistic
        if np.isfinite(rho):
            correlations.append(float(rho))

    return {
        "n_rows": len(correlations),
        "mean_spearman": float(np.mean(correlations)) if correlations else float("nan"),
        "min_spearman": float(np.min(correlations)) if correlations else float("nan"),
        "note": "KernelSHAP vs masked-field attribution, per-row rank agreement",
    }
