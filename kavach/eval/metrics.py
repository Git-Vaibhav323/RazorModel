"""Honest metrics, and the rupee cost of getting it wrong.

The track asks for precision and recall on a held-out set *including
false-positive cost*, so cost is modelled here as a first-class object rather
than mentioned in passing.

THE COST MODEL IS AN ASSUMPTION, NOT A MEASUREMENT
--------------------------------------------------
Nobody can hand you the true cost of a blocked good payment. What can be done
honestly is: state the assumption, put it in one place, make it a parameter, and
show how much the recommended threshold moves when it changes. That is what
:class:`CostModel` and :func:`sensitivity` are for. Every default below is a
stated assumption with its reasoning attached, and every one of them is wrong in
someone's business - which is precisely why they are arguments.

  false positive - a good payment we blocked
      The loss is the *contribution margin* on the sale, not the sale price:
      the goods were not shipped. Default 15%. A second, real cost - the
      customer who never comes back - is deliberately not modelled, which makes
      every FP number here an under-estimate. Said out loud rather than hidden.

  false negative - a loss we let through
      Full transaction amount (the money is gone) plus a fixed dispute-handling
      fee when the loss arrives as a chargeback. The fixed fee default is a
      placeholder: check the current Razorpay dispute fee before quoting it as
      Razorpay's number.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class CostModel:
    """Rupee cost of each error type. All amounts in paise, as Razorpay does it."""

    #: Fraction of a blocked good payment that is actually lost (margin).
    fp_margin_frac: float = 0.15
    #: Fixed operational cost of handling one blocked payment: support contact,
    #: manual review. A flat number because it does not scale with basket size.
    fp_fixed_paise: int = 2_000  # ₹20
    #: Fraction of a missed loss that is unrecoverable.
    fn_loss_frac: float = 1.0
    #: Fixed fee per dispute. PLACEHOLDER - verify against Razorpay's current
    #: published dispute fee before citing this as their number.
    fn_fixed_paise: int = 150_000  # ₹1,500

    def false_positive(self, amounts: np.ndarray) -> np.ndarray:
        return amounts * self.fp_margin_frac + self.fp_fixed_paise

    def false_negative(self, amounts: np.ndarray) -> np.ndarray:
        return amounts * self.fn_loss_frac + self.fn_fixed_paise

    def describe(self) -> str:
        return (f"FP = {self.fp_margin_frac:.0%} of amount + ₹"
                f"{self.fp_fixed_paise / 100:,.0f}   |   "
                f"FN = {self.fn_loss_frac:.0%} of amount + ₹"
                f"{self.fn_fixed_paise / 100:,.0f}")


# ==========================================================================
# point metrics
# ==========================================================================
def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float,
                   amounts: np.ndarray | None = None,
                   cost: CostModel | None = None,
                   with_auc: bool = True) -> dict[str, Any]:
    """Metrics at one threshold.

    ``with_auc=False`` skips PR-AUC and ROC-AUC, which are threshold-independent
    and therefore pure waste inside a sweep. Recomputing them at all 200 points
    is what turns a sub-second threshold search into a ten-second one, and the
    live demo has a budget of about five.
    """
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(scores) >= threshold).astype(int)

    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    out: dict[str, Any] = {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "base_rate": float(y_true.mean()) if len(y_true) else 0.0,
        "alert_rate": float(pred.mean()) if len(pred) else 0.0,
        # What fraction of blocked traffic was good. The number a payments team
        # actually cares about, and the one an F1 score hides.
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }

    # Ranking quality, independent of where the threshold sits. PR-AUC rather
    # than ROC-AUC is the headline here: at a 1% base rate ROC-AUC looks
    # excellent for a model that is not usable.
    if with_auc:
        if 0 < y_true.sum() < len(y_true):
            out["pr_auc"] = float(average_precision_score(y_true, scores))
            out["roc_auc"] = float(roc_auc_score(y_true, scores))
            # PR-AUC has to be read against the base rate, because a random
            # ranker scores exactly the base rate. At a 0.23% base rate, a
            # PR-AUC of 0.15 is 65x better than chance and reads as a failure
            # to anyone who compares it to 1.0. Reporting the lift alongside it
            # is what stops a real result from looking like a bad one - and,
            # equally, stops a lift of 1.2x from hiding behind a big ROC-AUC.
            out["pr_auc_lift"] = (out["pr_auc"] / out["base_rate"]
                                  if out["base_rate"] > 0 else float("nan"))
        else:
            out["pr_auc"] = out["roc_auc"] = out["pr_auc_lift"] = float("nan")

    if amounts is not None and cost is not None:
        amounts = np.asarray(amounts, dtype=float)
        fp_cost = float(cost.false_positive(amounts[(pred == 1) & (y_true == 0)]).sum())
        fn_cost = float(cost.false_negative(amounts[(pred == 0) & (y_true == 1)]).sum())
        # The do-nothing baseline: every loss lands. This is what the system is
        # compared against, and it is the only comparison that means anything.
        do_nothing = float(cost.false_negative(amounts[y_true == 1]).sum())
        out.update(
            fp_cost_paise=fp_cost,
            fn_cost_paise=fn_cost,
            total_cost_paise=fp_cost + fn_cost,
            do_nothing_cost_paise=do_nothing,
            net_saving_paise=do_nothing - (fp_cost + fn_cost),
            saving_frac=(do_nothing - (fp_cost + fn_cost)) / do_nothing
            if do_nothing else 0.0,
        )
    return out


# ==========================================================================
# threshold selection
# ==========================================================================
def threshold_sweep(y_true: np.ndarray, scores: np.ndarray, amounts: np.ndarray,
                    cost: CostModel, *, n_points: int = 200) -> pd.DataFrame:
    """Precision, recall and total cost across the whole operating range."""
    scores = np.asarray(scores, dtype=float)
    grid = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, n_points)))
    rows = [binary_metrics(y_true, scores, t, amounts, cost, with_auc=False)
            for t in grid]
    return pd.DataFrame(rows)


def pick_threshold(y_true: np.ndarray, scores: np.ndarray, amounts: np.ndarray,
                   cost: CostModel, *, min_precision: float | None = None
                   ) -> tuple[float, pd.DataFrame]:
    """Choose the operating point that minimises measured total cost.

    Chosen on *validation*, applied unchanged to test. Picking the threshold on
    the test set would make the reported precision and recall a best case rather
    than an estimate, and it is the single most common way a hackathon metric
    turns out to be fiction.

    ``min_precision`` adds a hard floor for the case where the answer has to be
    defensible to an ops team as well as to a spreadsheet - a cost-optimal
    threshold that alerts on 8% of traffic is correct and unshippable.
    """
    sweep = threshold_sweep(y_true, scores, amounts, cost)
    viable = sweep
    if min_precision is not None:
        floored = sweep[sweep.precision >= min_precision]
        if not floored.empty:
            viable = floored
    best = viable.loc[viable.total_cost_paise.idxmin()]
    return float(best.threshold), sweep


def sensitivity(y_true: np.ndarray, scores: np.ndarray, amounts: np.ndarray,
                *, fp_fracs=(0.05, 0.15, 0.30, 0.50)) -> pd.DataFrame:
    """How much the chosen threshold moves when the FP assumption changes.

    If the recommendation is stable across a 10x swing in the assumption, the
    assumption is not load-bearing and the number can be trusted. If it swings
    wildly, that is worth knowing before it is on a slide.
    """
    rows = []
    for frac in fp_fracs:
        cost = CostModel(fp_margin_frac=frac)
        t, _ = pick_threshold(y_true, scores, amounts, cost)
        m = binary_metrics(y_true, scores, t, amounts, cost)
        rows.append({"fp_margin_frac": frac, "threshold": t,
                     "precision": m["precision"], "recall": m["recall"],
                     "alert_rate": m["alert_rate"],
                     "net_saving_inr": m["net_saving_paise"] / 100})
    return pd.DataFrame(rows)


# ==========================================================================
# reporting
# ==========================================================================
def format_report(name: str, m: dict[str, Any]) -> str:
    lines = [
        f"  {name}",
        f"    n={m['n']:,}  positives={m['positives']:,} "
        f"({m['base_rate']:.2%} base rate)",
        f"    precision {m['precision']:.3f}   recall {m['recall']:.3f}   "
        f"F1 {m['f1']:.3f}",
        f"    PR-AUC    {m['pr_auc']:.3f}   ROC-AUC {m['roc_auc']:.3f}   "
        f"lift over chance {m.get('pr_auc_lift', float('nan')):.1f}x",
        f"    tp={m['tp']:,}  fp={m['fp']:,}  fn={m['fn']:,}  tn={m['tn']:,}",
        f"    alert rate {m['alert_rate']:.2%}  "
        f"false-positive rate {m['false_positive_rate']:.3%}",
    ]
    if "total_cost_paise" in m:
        lines += [
            f"    cost: FP ₹{m['fp_cost_paise'] / 100:>12,.0f}   "
            f"FN ₹{m['fn_cost_paise'] / 100:>12,.0f}   "
            f"total ₹{m['total_cost_paise'] / 100:>12,.0f}",
            f"    vs doing nothing ₹{m['do_nothing_cost_paise'] / 100:,.0f}  "
            f"-> saves ₹{m['net_saving_paise'] / 100:,.0f} "
            f"({m['saving_frac']:.1%})",
        ]
    return "\n".join(lines)
