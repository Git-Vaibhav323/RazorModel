"""Probes: logistic regression on frozen embeddings. Seconds to train.

This is the payoff of the architecture. The encoder cost minutes to pretrain and
is never touched again; a new risk task costs one ``LogisticRegression.fit`` over
a matrix that is already in memory.

Why linear, when a gradient-boosted tree would probably score higher
--------------------------------------------------------------------
Three reasons, in order of how much they matter here:

1. **It is the experiment.** The claim is that the *encoder* learned a
   representation in which risk classes are separable. A linear probe tests that
   claim; a model with capacity of its own would confound it, because a strong
   head can rescue a weak representation and the result would say nothing about
   the encoder.
2. **Speed is the demo.** Fitting on stage has to take seconds, reliably, in
   front of people.
3. **Explanations are exact.** For a linear model on fixed inputs, the
   contribution of each dimension is weight x value - no approximation, no
   sampling, no variance between runs of the same explanation. The audit trail
   is a computation rather than an estimate.

Calibration
-----------
``class_weight="balanced"`` distorts the predicted probabilities, so the raw
score is a ranking, not a probability. That is fine, and deliberate: the
threshold is chosen empirically by sweeping measured cost on validation, which
needs correct ordering and nothing else. Nowhere is the score presented as
"a 3% chance of fraud".
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from ..config import CFG
from ..eval.metrics import CostModel, binary_metrics, pick_threshold
from .tasks import TaskSpec


@dataclass
class Probe:
    """A trained task head plus everything needed to defend its numbers."""

    name: str
    description: str
    loss_type: str
    clf: LogisticRegression
    threshold: float
    metrics: dict[str, Any] = field(default_factory=dict)   # on TEST
    val_metrics: dict[str, Any] = field(default_factory=dict)
    n_train: int = 0
    n_train_positive: int = 0
    train_seconds: float = 0.0
    trained_at: str = ""
    embed_dim: int = 0
    #: False when no threshold could reach the task's ops-facing precision floor.
    #: Recorded rather than hidden: a probe that cannot be operated at an
    #: acceptable precision is a result, and burying it would make the report a
    #: sales document.
    precision_floor: float = 0.0
    precision_floor_met: bool = True

    def score(self, X: np.ndarray) -> np.ndarray:
        """Risk score in [0, 1]. A ranking, not a calibrated probability."""
        return self.clf.predict_proba(X)[:, 1]

    def flag(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) >= self.threshold

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """Per-dimension contribution to the logit for one row: w * x.

        Exact, not approximated - the model is linear in these inputs. This is
        what the SHAP layer builds the human-readable audit trail on top of.
        """
        return self.clf.coef_[0] * np.asarray(x, dtype=float)

    # -- persistence -------------------------------------------------------
    def save(self, directory: Path | None = None) -> Path:
        directory = directory or (CFG.artifact_dir / "probes")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.joblib"
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(name: str, directory: Path | None = None) -> "Probe":
        directory = directory or (CFG.artifact_dir / "probes")
        return joblib.load(directory / f"{name}.joblib")

    def summary(self) -> dict[str, Any]:
        m = self.metrics
        return {
            "name": self.name, "description": self.description,
            "loss_type": self.loss_type, "threshold": self.threshold,
            "train_seconds": round(self.train_seconds, 3),
            "n_train": self.n_train, "n_train_positive": self.n_train_positive,
            "precision_floor": self.precision_floor,
            "precision_floor_met": self.precision_floor_met,
            "test": {k: m.get(k) for k in (
                "precision", "recall", "f1", "pr_auc", "pr_auc_lift",
                "roc_auc", "base_rate",
                "alert_rate", "tp", "fp", "fn", "tn", "n",
                "fp_cost_paise", "fn_cost_paise", "total_cost_paise",
                "do_nothing_cost_paise", "net_saving_paise", "saving_frac")},
            "trained_at": self.trained_at,
        }


def train_probe(
    task: TaskSpec,
    *,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray, amounts_val: np.ndarray,
    X_test: np.ndarray | None = None, y_test: np.ndarray | None = None,
    amounts_test: np.ndarray | None = None,
    cost: CostModel | None = None,
    C: float = 1.0,
    enforce_precision_floor: bool = True,
) -> Probe:
    """Fit, choose a threshold on validation, then score test once.

    The order matters and is the whole reason the test numbers mean anything:
    the test split is touched exactly once, after the threshold is already
    fixed. Nothing about the test set can influence anything about the model.
    """
    cost = cost or CostModel()
    t0 = time.time()

    clf = LogisticRegression(
        C=C, max_iter=2000, class_weight="balanced", solver="lbfgs")
    clf.fit(X_train, y_train)
    train_seconds = time.time() - t0

    val_scores = clf.predict_proba(X_val)[:, 1]
    threshold, _ = pick_threshold(
        y_val, val_scores, amounts_val, cost,
        min_precision=task.min_precision if enforce_precision_floor else None)
    val_metrics = binary_metrics(y_val, val_scores, threshold, amounts_val, cost)

    probe = Probe(
        name=task.name, description=task.description, loss_type=task.loss_type,
        clf=clf, threshold=threshold, val_metrics=val_metrics,
        n_train=int(len(y_train)), n_train_positive=int(np.sum(y_train)),
        train_seconds=train_seconds, embed_dim=int(X_train.shape[1]),
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        precision_floor=task.min_precision,
        precision_floor_met=bool(
            not enforce_precision_floor
            or val_metrics["precision"] >= task.min_precision),
    )

    if X_test is not None and y_test is not None and amounts_test is not None:
        test_scores = clf.predict_proba(X_test)[:, 1]
        probe.metrics = binary_metrics(y_test, test_scores, threshold,
                                       amounts_test, cost)
    return probe


# ==========================================================================
# registry
# ==========================================================================
class ProbeRegistry:
    """Everything trained so far, on disk. The Streamlit app reads this."""

    def __init__(self, directory: Path | None = None) -> None:
        self.dir = directory or (CFG.artifact_dir / "probes")
        self.dir.mkdir(parents=True, exist_ok=True)

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.joblib"))

    def load(self, name: str) -> Probe:
        return Probe.load(name, self.dir)

    def load_all(self) -> dict[str, Probe]:
        return {n: self.load(n) for n in self.names()}

    def save(self, probe: Probe) -> Path:
        return probe.save(self.dir)

    def write_report(self, probes: dict[str, Probe], cost: CostModel) -> Path:
        path = self.dir.parent / "probe_report.json"
        path.write_text(json.dumps({
            "cost_model": {"description": cost.describe(), **cost.__dict__},
            "probes": {n: p.summary() for n, p in probes.items()},
        }, indent=2), encoding="utf-8")
        return path
