"""Does the frozen encoder actually earn its place?

    python -m kavach.eval.ablation

The whole architecture rests on one claim: *the encoder learned a representation
in which risk classes are linearly separable*. The probes' numbers alone cannot
support that claim, because a probe on a good representation and a plain model on
raw features can both post a decent PR-AUC. The only way to know whether the
transformer is doing work is to remove it and re-run the same experiment.

So this module fits three heads on the *same* splits, the *same* labels, the
*same* threshold procedure and the *same* cost model, and changes exactly one
thing - what the head sees:

  encoder_probe   logistic regression on the 128-dim frozen embedding
  raw_linear      logistic regression on the 42 raw fields, one-hot + quantile
                  encoded with the identical schema the encoder consumes
  raw_gbm         histogram gradient boosting on the same raw matrix

``raw_linear`` is the direct ablation: identical model class, identical
preprocessing, transformer deleted. Any gap between it and ``encoder_probe`` is
attributable to the representation and nothing else.

``raw_gbm`` is the harder question, and it is here because a panel will ask it:
*why not just run a gradient-boosted tree on the features and skip all of this?*
That is a fair challenge and it deserves a measured answer rather than an
architectural argument. Note what it costs, though - it is a separate model per
task, retrained from scratch each time, with no shared representation and no
sub-second path to a new risk type. The comparison is on accuracy alone; the
architecture's claim was never that it wins on accuracy.

Whatever the numbers say, they get written down. ``artifacts/ablation.json`` is
generated from this file and read directly by the dashboard, so the result is
visible next to the probes rather than kept in a drawer.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from ..config import CFG, stream_progress
from ..data.featurize import feature_columns
from ..data.splits import Split, time_split
from ..model.embed import EmbeddingCache
from ..model.schema import FeatureSchema
from ..probes.tasks import BUILTIN_TASKS, TaskSpec
from .metrics import CostModel, binary_metrics, pick_threshold


# ==========================================================================
# the raw-feature design matrix
# ==========================================================================
def raw_matrix(schema: FeatureSchema, df: pd.DataFrame) -> np.ndarray:
    """The 42 fields as a plain design matrix: one-hot cats + quantile numerics.

    Deliberately uses the encoder's own :class:`FeatureSchema` - the same train-
    fitted vocabularies and the same quantile edges. The baseline therefore gets
    exactly the information the encoder gets, encoded exactly the same way. The
    only difference between the two arms is the transformer.
    """
    cat, num, _ = schema.transform(df)

    blocks: list[np.ndarray] = []
    for j, col in enumerate(schema.categorical):
        width = schema.n_categories(col)
        onehot = np.zeros((len(df), width), dtype=np.float32)
        onehot[np.arange(len(df)), cat[:, j]] = 1.0
        blocks.append(onehot)
    blocks.append(num.astype(np.float32))     # already in [0, 1]
    return np.hstack(blocks)


# ==========================================================================
# one arm of the comparison
# ==========================================================================
def _fit_arm(kind: str, X_train, y_train, X_val, X_test):
    t0 = time.time()
    if kind == "gbm":
        clf = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1,
            early_stopping=True, validation_fraction=0.12,
            class_weight="balanced", random_state=20260905)
    else:
        clf = LogisticRegression(C=1.0, max_iter=2000,
                                 class_weight="balanced", solver="lbfgs")
    clf.fit(X_train, y_train)
    seconds = time.time() - t0
    return (clf.predict_proba(X_val)[:, 1],
            clf.predict_proba(X_test)[:, 1],
            seconds)


def evaluate_arm(name: str, kind: str, task: TaskSpec, *,
                 X_train, X_val, X_test, y, amounts, cost: CostModel
                 ) -> dict[str, Any]:
    """Fit, pick the threshold on validation, touch test exactly once."""
    val_scores, test_scores, seconds = _fit_arm(
        kind, X_train, y["train"], X_val, X_test)

    threshold, _ = pick_threshold(y["val"], val_scores, amounts["val"], cost,
                                  min_precision=task.min_precision)
    val_metrics = binary_metrics(y["val"], val_scores, threshold,
                                 amounts["val"], cost)
    test_metrics = binary_metrics(y["test"], test_scores, threshold,
                                  amounts["test"], cost)
    return {
        "arm": name,
        "input_dim": int(X_train.shape[1]),
        "fit_seconds": round(seconds, 3),
        "threshold": float(threshold),
        "val_precision": val_metrics["precision"],
        "test": {k: test_metrics.get(k) for k in (
            "precision", "recall", "f1", "pr_auc", "pr_auc_lift", "roc_auc",
            "base_rate", "alert_rate", "tp", "fp", "fn", "tn", "n",
            "total_cost_paise", "net_saving_paise", "saving_frac")},
    }


# ==========================================================================
def run(df: pd.DataFrame, *,
        arms: tuple[str, ...] = ("encoder", "raw_linear", "raw_gbm")
        ) -> dict[str, Any]:
    split: Split = time_split(df)
    schema = FeatureSchema.load(CFG.artifact_dir / "schema.json")

    cache = EmbeddingCache()
    if not cache.exists():
        raise SystemExit("no embedding cache - run "
                         "`python -m kavach.probes.train_all` first")
    cache.load()

    columns = feature_columns(df)
    assert set(schema.fields) <= set(columns), "schema/feature drift"

    print(f"[ablation] building the raw design matrix from "
          f"{len(schema.fields)} fields...")
    t0 = time.time()
    E = {k: cache.lookup(part["payment_id"].to_numpy()) for k, part in
         (("train", split.train), ("val", split.val), ("test", split.test))}
    R = {k: raw_matrix(schema, part) for k, part in
         (("train", split.train), ("val", split.val), ("test", split.test))}
    print(f"[ablation] embeddings {E['train'].shape[1]}d, "
          f"raw {R['train'].shape[1]}d, prepared in {time.time() - t0:.1f}s\n")

    amounts = {k: part["amount"].to_numpy() for k, part in
               (("val", split.val), ("test", split.test))}
    cost = CostModel()

    spec = {"encoder": ("encoder_probe", "linear", E),
            "raw_linear": ("raw_linear", "linear", R),
            "raw_gbm": ("raw_gbm", "gbm", R)}

    results: dict[str, Any] = {}
    for task_name, task in BUILTIN_TASKS.items():
        y = {k: task.labels(part) for k, part in
             (("train", split.train), ("val", split.val), ("test", split.test))}
        if y["train"].sum() < 10 or y["test"].sum() < 5:
            continue

        print(f"  {task_name}")
        results[task_name] = {}
        for key in arms:
            arm_name, kind, X = spec[key]
            out = evaluate_arm(arm_name, kind, task,
                               X_train=X["train"], X_val=X["val"],
                               X_test=X["test"], y=y, amounts=amounts,
                               cost=cost)
            results[task_name][arm_name] = out
            t = out["test"]
            print(f"    {arm_name:<14} P {t['precision']:.3f}  "
                  f"R {t['recall']:.3f}  PR-AUC {t['pr_auc']:.3f}  "
                  f"ROC-AUC {t['roc_auc']:.3f}  fit {out['fit_seconds']:>6.2f}s")
        print()

    return {"cost_model": {"description": cost.describe(), **cost.__dict__},
            "arms": {
                "encoder_probe": "logistic regression on the 128-dim frozen "
                                 "embedding (the shipped architecture)",
                "raw_linear": "logistic regression on the 42 raw fields, "
                              "one-hot + quantile encoded with the identical "
                              "schema - the transformer deleted, nothing else "
                              "changed",
                "raw_gbm": "histogram gradient boosting on the same raw matrix "
                           "- a separate model per task, retrained from "
                           "scratch, no shared representation",
            },
            "tasks": results,
            "verdict": _verdict(results)}


def _verdict(results: dict[str, Any]) -> dict[str, Any]:
    """Summarise the comparison in the terms the claim was actually made in.

    The claim under test is about the *representation*, so the headline is the
    encoder-vs-raw-linear win rate on ranking quality (PR-AUC), which is
    threshold-independent. Precision at an operating point mixes in the
    threshold estimate, which is noisy for rare classes and would make the
    ablation measure the wrong thing.
    """
    def mean_of(arm: str, metric: str) -> float:
        vals = [t[arm]["test"][metric] for t in results.values() if arm in t]
        return float(np.mean(vals)) if vals else float("nan")

    def wins_over(arm: str) -> int:
        return sum(1 for t in results.values()
                   if arm in t and t["encoder_probe"]["test"]["pr_auc"]
                   > t[arm]["test"]["pr_auc"])

    return {
        "n_tasks": len(results),
        "encoder_beats_raw_linear_on_pr_auc": wins_over("raw_linear"),
        "encoder_beats_raw_gbm_on_pr_auc": wins_over("raw_gbm"),
        "mean_pr_auc": {
            "encoder_probe": mean_of("encoder_probe", "pr_auc"),
            "raw_linear": mean_of("raw_linear", "pr_auc"),
            "raw_gbm": mean_of("raw_gbm", "pr_auc"),
        },
        "mean_roc_auc": {
            "encoder_probe": mean_of("encoder_probe", "roc_auc"),
            "raw_linear": mean_of("raw_linear", "roc_auc"),
            "raw_gbm": mean_of("raw_gbm", "roc_auc"),
        },
        "total_fit_seconds": {
            arm: round(sum(t[arm]["fit_seconds"]
                           for t in results.values() if arm in t), 2)
            for arm in ("encoder_probe", "raw_linear", "raw_gbm")
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, default=None)
    ap.add_argument("--no-gbm", action="store_true",
                    help="skip the gradient-boosting arm (much faster)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    stream_progress()
    CFG.ensure_dirs()
    path = args.features or (CFG.processed_dir / "features.parquet")
    if not path.exists():
        raise SystemExit(f"no features at {path} - run "
                         f"`python -m kavach.data.featurize` first")

    df = pd.read_parquet(path)
    arms = (("encoder", "raw_linear") if args.no_gbm
            else ("encoder", "raw_linear", "raw_gbm"))
    print(f"[ablation] {len(df):,} rows, arms: {', '.join(arms)}\n")

    report = run(df, arms=arms)
    out = args.out or (CFG.artifact_dir / "ablation.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    v = report["verdict"]
    print(f"[ablation] mean PR-AUC across {v['n_tasks']} tasks:")
    for arm, value in v["mean_pr_auc"].items():
        if value == value:                       # not NaN
            print(f"    {arm:<14} {value:.3f}")
    print(f"[ablation] encoder beats raw-linear on PR-AUC in "
          f"{v['encoder_beats_raw_linear_on_pr_auc']}/{v['n_tasks']} tasks")
    if not args.no_gbm:
        print(f"[ablation] encoder beats raw-GBM on PR-AUC in "
              f"{v['encoder_beats_raw_gbm_on_pr_auc']}/{v['n_tasks']} tasks")
    print(f"[ablation] report -> {out}")


if __name__ == "__main__":
    main()
