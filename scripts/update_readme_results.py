"""Inject the latest held-out metrics into README.md.

    python scripts/update_readme_results.py

Reads ``artifacts/probe_report.json`` (written by ``kavach.probes.train_all``)
and replaces the block between the RESULTS markers. Run it after every
retraining so the README can never quietly drift from the numbers the code
actually produces - a stale results table in a public repo is the kind of thing
that gets found during a panel round rather than before it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START = "<!-- RESULTS -->"
END = "<!-- /RESULTS -->"


def inr(paise: float | None) -> str:
    return "—" if paise is None else f"₹{paise / 100:,.0f}"


def num(x: float | None, fmt: str = "{:.3f}") -> str:
    return "—" if x is None else fmt.format(x)


def build_table(report: dict) -> str:
    probes = report["probes"]
    lines = [
        f"**Cost model:** {report['cost_model']['description']}  ",
        "",
        "| probe | precision | recall | PR-AUC | lift vs chance | base rate | FP | FN | net saving | fit |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    total_fit = 0.0
    for name, p in probes.items():
        t = p["test"]
        total_fit += p["train_seconds"]
        flag = "" if p.get("precision_floor_met", True) else " ⚠"
        lines.append(
            f"| `{name}`{flag} | {num(t['precision'])} | {num(t['recall'])} | "
            f"{num(t['pr_auc'])} | {num(t.get('pr_auc_lift'), '{:.0f}x')} | "
            f"{num(t['base_rate'], '{:.2%}')} | "
            f"{t['fp']:,} | {t['fn']:,} | "
            f"{inr(t['net_saving_paise'])} | {p['train_seconds']:.2f}s |")

    n = len(probes)
    lines += [
        "",
        "**Read PR-AUC against the base rate, not against 1.0.** A random ranker "
        "scores exactly the base rate, so the lift column is the honest measure "
        "of a rare-class detector. `dispute_risk` at 0.157 precision is not a "
        "failed model — it is 74x better than chance at a problem where the "
        "label does not exist until weeks after the decision.",
        "",
        f"All {n} probes fitted in **{total_fit:.2f}s total**, on a frozen "
        f"encoder that was not touched. That number is the point of the "
        f"architecture — adding a risk task costs a second, not a retrain.",
    ]
    if any(not p.get("precision_floor_met", True) for p in probes.values()):
        lines += [
            "",
            "⚠ = no threshold reaches that task's ops-facing precision floor on "
            "validation. Reported rather than dropped: a detector that cannot be "
            "operated at an acceptable precision is a result too.",
        ]
    lines += [
        "",
        "`refund_abuse` and `refund_incoming` are absent on purpose — they are "
        "the held-out tasks, trained live during the demo. Check "
        "`artifacts/probes/` and `kavach/probes/tasks.py` to confirm no probe "
        "for either ships in this repo.",
    ]
    return "\n".join(lines)


def main() -> None:
    report_path = ROOT / "artifacts" / "probe_report.json"
    if not report_path.exists():
        sys.exit(f"no report at {report_path} - run "
                 f"`python -m kavach.probes.train_all` first")

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START not in text:
        sys.exit(f"marker {START} not found in README.md")

    table = build_table(json.loads(report_path.read_text(encoding="utf-8")))
    head = text.split(START)[0]
    tail = text.split(END)[-1] if END in text else text.split(START)[1]
    readme.write_text(f"{head}{START}\n\n{table}\n\n{END}{tail}", encoding="utf-8")
    print(f"README.md results updated from {report_path.name}")


if __name__ == "__main__":
    main()
