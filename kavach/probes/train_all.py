"""Train every built-in probe on the frozen encoder and report held-out metrics.

    python -m kavach.probes.train_all

Prints, per task, precision / recall / PR-AUC on the held-out test window plus
the rupee cost of the errors at the chosen operating point - and the total wall
time spent fitting, which is the number that makes the architecture's point.

``refund_abuse`` is skipped on purpose. It lives in :mod:`kavach.probes.tasks`
under ``HELD_OUT_TASKS`` and gets a probe trained on stage.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CFG, stream_progress
from ..data.featurize import feature_columns
from ..data.splits import Split, time_split
from ..eval.metrics import CostModel, format_report, sensitivity
from ..model.embed import EmbeddingCache, load_encoder
from .probe import Probe, ProbeRegistry, train_probe
from .tasks import BUILTIN_TASKS, HELD_OUT_TASKS


def build_embeddings(df: pd.DataFrame, *, rebuild: bool = False) -> EmbeddingCache:
    cache = EmbeddingCache()
    if cache.exists() and not rebuild:
        cache.load()
        if len(cache) == len(df):
            print(f"[probes] embedding cache hit ({len(cache):,} rows, "
                  f"dim {cache.matrix.shape[1]})")
            return cache
        print("[probes] cache is stale, rebuilding")

    encoder, schema = load_encoder()
    t0 = time.time()
    cache.build(encoder, schema, df)
    cache.save()
    print(f"[probes] embedded {len(cache):,} rows to dim "
          f"{cache.matrix.shape[1]} in {time.time() - t0:,.1f}s")
    return cache


def _slice(cache: EmbeddingCache, part: pd.DataFrame) -> np.ndarray:
    return cache.lookup(part["payment_id"].to_numpy())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, default=None)
    ap.add_argument("--rebuild-embeddings", action="store_true")
    ap.add_argument("--C", type=float, default=1.0,
                    help="inverse L2 strength for the logistic probes")
    ap.add_argument("--no-precision-floor", action="store_true",
                    help="pick thresholds on cost alone, ignoring each task's "
                         "ops-facing precision floor")
    args = ap.parse_args()

    stream_progress()
    CFG.ensure_dirs()
    features_path = args.features or (CFG.processed_dir / "features.parquet")
    if not features_path.exists():
        raise SystemExit(f"no features at {features_path} - run "
                         f"`python -m kavach.data.featurize` first")

    df = pd.read_parquet(features_path)
    split: Split = time_split(df)
    print(f"[probes] {len(df):,} rows\n{split.describe()}")

    # Sanity: the featuriser's gate is the only thing between targets and the
    # encoder, so assert on it here too rather than trusting it silently.
    leaked = [c for c in feature_columns(df) if c.startswith("y_")]
    assert not leaked, f"target column in feature set: {leaked}"

    cache = build_embeddings(df, rebuild=args.rebuild_embeddings)
    X = {name: _slice(cache, part) for name, part in
         (("train", split.train), ("val", split.val), ("test", split.test))}
    amounts = {name: part["amount"].to_numpy() for name, part in
               (("val", split.val), ("test", split.test))}

    cost = CostModel()
    print(f"\n[probes] cost model: {cost.describe()}")
    print("[probes] (assumptions, not measurements - see kavach/eval/metrics.py)\n")

    registry = ProbeRegistry()
    probes: dict[str, Probe] = {}
    fit_seconds = 0.0

    for name, task in BUILTIN_TASKS.items():
        y = {k: task.labels(part) for k, part in
             (("train", split.train), ("val", split.val), ("test", split.test))}
        if y["train"].sum() < 10 or y["test"].sum() < 5:
            print(f"  {name}: only {y['train'].sum()} train / {y['test'].sum()} "
                  f"test positives - too few to report honestly, skipping\n")
            continue

        probe = train_probe(
            task,
            X_train=X["train"], y_train=y["train"],
            X_val=X["val"], y_val=y["val"], amounts_val=amounts["val"],
            X_test=X["test"], y_test=y["test"], amounts_test=amounts["test"],
            cost=cost, C=args.C,
            enforce_precision_floor=not args.no_precision_floor,
        )
        registry.save(probe)
        probes[name] = probe
        fit_seconds += probe.train_seconds

        print(format_report(f"{name}  -  {task.description}", probe.metrics))
        print(f"    fit in {probe.train_seconds:.2f}s on "
              f"{probe.n_train:,} frozen embeddings "
              f"({probe.n_train_positive:,} positive)")
        val_pos = probe.val_metrics.get("positives", 0)
        print(f"    threshold {probe.threshold:.4f} chosen on {val_pos:,} "
              f"validation positives"
              f"{'' if args.no_precision_floor else f', precision floor {task.min_precision:.0%}'}")
        if val_pos < 50:
            # Worth saying out loud: a threshold fitted to a handful of
            # positives is a noisy estimate, and the test precision that
            # follows from it inherits that noise.
            print(f"    note: {val_pos} validation positives is thin - this "
                  f"threshold is a noisy estimate")
        if not probe.precision_floor_met:
            print(f"    !! no threshold reaches {task.min_precision:.0%} precision "
                  f"on validation - this probe is NOT shippable as-is")
        print()

    if not probes:
        raise SystemExit("no probe had enough positives to train - generate "
                         "more data with a larger --customers or --episode-scale")

    report = registry.write_report(probes, cost)
    print(f"[probes] {len(probes)} probes fitted in {fit_seconds:.2f}s total "
          f"(encoder was not touched)")
    print(f"[probes] report -> {report}")
    print(f"[probes] held out for the live demo: "
          f"{', '.join(HELD_OUT_TASKS)} (no probe on disk)")

    # How much the recommendation depends on the assumption we cannot measure.
    if "fraud_any" in probes:
        p = probes["fraud_any"]
        scores = p.score(X["test"])
        print("\n[probes] threshold sensitivity to the false-positive "
              "assumption (fraud_any, test):")
        s = sensitivity(BUILTIN_TASKS["fraud_any"].labels(split.test), scores,
                        amounts["test"])
        print(s.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))


if __name__ == "__main__":
    main()
