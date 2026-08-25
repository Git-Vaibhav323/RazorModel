"""Drive scripted test traffic through the gateway and record ground truth.

    python -m kavach.ingest.drive_traffic --customers 800 --days 45

Requires the receiver on :8000 and the gateway on :8001 (see ``scripts/``).

Two files come out, and keeping them apart is the point:

  data/raw/events.jsonl   the webhook stream - all a real merchant would ever see
  data/raw/labels.jsonl   ground truth, keyed by payment id

The featuriser reads only the first. The second is joined in at training time
and at evaluation time, never before. No feature can be computed from a label
because the label is not in the file the features are built from.

Operations are executed in timestamp order across payments, refunds and
disputes together, so the event stream lands chronologically ordered - which is
what makes the held-out split a genuine cut in time.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import httpx

from ..config import CFG, stream_progress
from .population import Population
from .scenarios import Attempt, build_timeline


def _preflight(client: httpx.Client) -> None:
    """Fail loudly and usefully rather than 4000 times quietly."""
    try:
        client.get(f"{CFG.api_base}/health", timeout=3.0).raise_for_status()
    except httpx.HTTPError as exc:
        sys.exit(
            f"Gateway not reachable at {CFG.api_base} ({exc}).\n"
            f"  Start it with:  scripts/run_gateway.sh   (or the .ps1)"
        )
    try:
        r = httpx.get(CFG.webhook_url.replace("/webhook", "/health"), timeout=3.0)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        sys.exit(
            f"Receiver not reachable at {CFG.webhook_url} ({exc}).\n"
            f"  Start it with:  scripts/run_receiver.sh  (or the .ps1)"
        )


def _post(client: httpx.Client, path: str, body: dict[str, Any]) -> dict[str, Any] | None:
    try:
        r = client.post(f"{CFG.api_base}{path}", json=body, timeout=30.0)
        if r.status_code >= 400:
            return None
        return r.json()
    except httpx.HTTPError:
        return None


def run(
    customers: int, days: int, orders_per_customer: float, episode_scale: float,
    seed: int, end_ts: int | None = None,
) -> dict[str, int]:
    stream_progress()
    CFG.ensure_dirs()
    end = end_ts or int(time.time())
    start_ts = end - days * 86_400

    pop = Population(customers, seed=seed)
    timeline = build_timeline(pop, start_ts, days, orders_per_customer, episode_scale)

    # Merge payments, refunds and disputes into one time-ordered queue. Refunds
    # and disputes always sort after the payment they reference, so the payment
    # id is guaranteed to be filled in by the time they run.
    ops: list[tuple[int, int, str, Attempt]] = []
    for i, a in enumerate(timeline):
        ops.append((a.ts, i, "payment", a))
        if a.refund_after_s is not None:
            ops.append((a.ts + a.refund_after_s, i, "refund", a))
        if a.dispute_after_s is not None:
            ops.append((a.ts + a.dispute_after_s, i, "dispute", a))
    ops.sort(key=lambda t: (t[0], t[1]))

    counts = {"payments": 0, "captured": 0, "failed": 0, "refunds": 0,
              "disputes": 0, "errors": 0}
    labels_path = CFG.raw_dir / "labels.jsonl"

    with httpx.Client() as client, labels_path.open("w", encoding="utf-8") as lf:
        _preflight(client)
        print(f"[drive] {len(timeline):,} attempts / {len(ops):,} ops "
              f"over {days}d, {customers:,} customers")
        t0 = time.time()

        for n, (ts, _, kind, a) in enumerate(ops, 1):
            if kind == "payment":
                order = _post(client, "/v1/orders", {
                    "amount": a.amount, "currency": "INR",
                    "receipt": f"rcpt_{a.category}_{n}",
                    "notes": {"category": a.category, "city": a.customer.city},
                    "created_at": ts,
                })
                if order is None:
                    counts["errors"] += 1
                    continue

                payment = _post(client, "/v1/simulate/payment", {
                    "order_id": order["id"], "scenario": a.scenario,
                    "method": a.method, "email": a.customer.email,
                    "contact": a.customer.contact, "created_at": ts,
                    "international": a.international,
                    "notes": {"category": a.category, "city": a.customer.city},
                    "auto_capture": a.auto_capture, **a.instrument,
                })
                if payment is None:
                    counts["errors"] += 1
                    continue

                a.order_id, a.payment_id = order["id"], payment["id"]
                counts["payments"] += 1
                counts["captured" if payment["status"] == "captured" else "failed"] += 1

                # Ground truth, written the moment the id exists.
                lf.write(json.dumps({
                    "payment_id": a.payment_id, "order_id": a.order_id,
                    "label": a.label, "episode_id": a.episode_id,
                    "ts": ts, "scenario": a.scenario,
                }, separators=(",", ":")) + "\n")

            elif kind == "refund" and a.payment_id:
                res = _post(client, f"/v1/payments/{a.payment_id}/refund", {
                    "amount": int(a.amount * a.refund_fraction),
                    "speed": "normal", "created_at": ts,
                    "notes": {"category": a.category},
                })
                counts["refunds" if res else "errors"] += 1

            elif kind == "dispute" and a.payment_id:
                res = _post(client, f"/v1/payments/{a.payment_id}/simulate_dispute", {
                    "reason_code": a.dispute_reason or "fraudulent",
                    "created_at": ts,
                })
                counts["disputes" if res else "errors"] += 1

            if n % 2000 == 0:
                rate = n / max(1e-9, time.time() - t0)
                print(f"[drive] {n:,}/{len(ops):,} ops  ({rate:,.0f}/s)")

    print(f"[drive] done in {time.time() - t0:,.1f}s  {counts}")
    print(f"[drive] events -> {CFG.events_path}")
    print(f"[drive] labels -> {labels_path}")
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--customers", type=int, default=4000)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--orders-per-customer", type=float, default=8.0)
    p.add_argument("--episode-scale", type=float, default=1.0,
                   help="multiplier on attack episode counts; 1.0 keeps the "
                        "default base rate")
    p.add_argument("--seed", type=int, default=20260905)
    p.add_argument("--end-ts", type=int, default=None,
                   help="unix ts the window ends at (default: now)")
    args = p.parse_args()
    run(args.customers, args.days, args.orders_per_customer,
        args.episode_scale, args.seed, args.end_ts)


if __name__ == "__main__":
    main()
