"""Verify the fast explainer against real KernelSHAP.

    python scripts/shap_crosscheck.py --probe fraud_any --rows 20

The demo uses masked-field attribution because it runs in milliseconds and its
baseline is learned rather than assumed. This script runs actual KernelSHAP over
the identical function and reports per-row rank agreement, so that shortcut is
evidence rather than a claim. Slow on purpose - run it once, cite the number.

Writes ``artifacts/shap_crosscheck.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kavach.config import CFG                       # noqa: E402
from kavach.data.splits import time_split           # noqa: E402
from kavach.explain.audit import shap_crosscheck    # noqa: E402
from kavach.model.embed import load_encoder         # noqa: E402
from kavach.probes.probe import ProbeRegistry       # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", default="fraud_any")
    ap.add_argument("--rows", type=int, default=20,
                    help="rows to explain both ways (KernelSHAP is the slow part)")
    ap.add_argument("--background", type=int, default=50)
    ap.add_argument("--nsamples", type=int, default=200)
    args = ap.parse_args()

    features = CFG.processed_dir / "features.parquet"
    if not features.exists():
        raise SystemExit("no features - run the pipeline first")

    df = pd.read_parquet(features)
    split = time_split(df)
    encoder, schema = load_encoder()
    probe = ProbeRegistry().load(args.probe)

    # Explain the rows the probe actually flags - agreement on rows nobody
    # looks at would not tell us anything useful.
    test = split.test.copy()
    from kavach.model.embed import embed_frame
    test["score"] = probe.score(embed_frame(encoder, schema, test))
    sample = test.sort_values("score", ascending=False).head(args.rows)

    print(f"[crosscheck] KernelSHAP vs masked-field attribution on "
          f"{len(sample)} flagged rows ({args.probe})")
    print("[crosscheck] this is the slow path by design...")
    t0 = time.time()
    result = shap_crosscheck(encoder, schema, probe, split.train, sample,
                             n_background=args.background,
                             n_samples=args.nsamples)
    result.update(probe=args.probe, seconds=round(time.time() - t0, 1))

    out = CFG.artifact_dir / "shap_crosscheck.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"[crosscheck] mean Spearman {result['mean_spearman']:.3f}  "
          f"(min {result['min_spearman']:.3f}) over {result['n_rows']} rows "
          f"in {result['seconds']:,.0f}s")
    print(f"[crosscheck] -> {out}")
    if result["mean_spearman"] < 0.5:
        print("[crosscheck] LOW AGREEMENT. The two methods disagree about which "
              "fields drive the score; do not present the fast one as a "
              "SHAP-equivalent until this is understood.")


if __name__ == "__main__":
    main()
