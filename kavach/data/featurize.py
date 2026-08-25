"""Turn the webhook stream into point-in-time-correct feature rows.

    python -m kavach.data.featurize

Reads ``data/raw/events.jsonl`` (+ ``labels.jsonl`` for targets only) and writes
``data/processed/features.parquet`` - one row per payment attempt.

THE DECISION POINT
------------------
Every row is scored at **the instant the attempt resolves** - the moment the
``payment.authorized`` or ``payment.failed`` webhook fires. That is a real
operating point, not a convenient one: you cannot un-send an attempt, but at
that instant you can still refuse the *next* one, freeze the identity, hold the
payout, or start assembling chargeback evidence. Those are the actions this
system exists to take.

WHAT THAT BUYS AND WHAT IT COSTS
--------------------------------
Because the decision point is after the attempt resolves, this row's own
``error_reason`` / ``error_source`` / ``error_step`` are legitimately available
and are used. Everything that happens *after* that instant is not:

  * this payment's own capture (seconds later)  -> excluded from its own row
  * refunds on this payment (days later)        -> target, never a feature
  * disputes on this payment (weeks later)      -> target, never a feature

The rule is enforced structurally rather than by care: state is updated *after*
a row is emitted, in a single forward pass over events sorted by logical
``created_at``. A feature physically cannot see an event that sorts after it.

The bright line is "strictly prior events, plus this event's own payload".
Nothing in between, so there is no judgement call to defend row by row.

TARGETS
-------
Every target column is prefixed ``y_`` and comes from ``labels.jsonl`` or from
future events. :func:`feature_columns` filters them out, and the model code
asserts on the prefix, so a target cannot reach the encoder by accident.

PII
---
Email and contact are hashed to 8-byte digests before they touch the parquet.
Identity is only ever needed as a join key, never as a readable value.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from ..config import CFG, stream_progress

HOUR = 3_600
DAY = 86_400
IST_OFFSET_S = 19_800

# Rolling windows, in seconds. Kept short enough to stay cheap and long enough
# that a serial returner's ratio has time to become visible.
W_5M, W_1H, W_24H, W_7D, W_30D = 300, HOUR, DAY, 7 * DAY, 30 * DAY


def _hash_id(value: str | None) -> str:
    if not value:
        return "unknown"
    return hashlib.blake2s(value.encode("utf-8"), digest_size=8).hexdigest()


# ==========================================================================
# rolling state
# ==========================================================================
def _prune(dq: deque, now: int, window: int) -> None:
    """Drop entries older than the window. Entries are (ts, ...) tuples."""
    cutoff = now - window
    while dq and dq[0][0] < cutoff:
        dq.popleft()


@dataclass
class CustomerState:
    attempts: deque = field(default_factory=deque)   # (ts, failed, amount, card, method)
    refunds: deque = field(default_factory=deque)    # (ts, amount)
    disputes: deque = field(default_factory=deque)   # (ts,)
    n_total: int = 0
    n_fail: int = 0
    n_captured: int = 0
    n_refund: int = 0
    n_dispute: int = 0
    sum_amt: float = 0.0
    sumsq_amt: float = 0.0
    first_ts: int | None = None
    last_ts: int | None = None
    last_amount: int | None = None
    same_amount_streak: int = 0


@dataclass
class CardState:
    uses: deque = field(default_factory=deque)  # (ts, customer_key)


class RunningState:
    """Everything known from strictly-prior events, maintained in one pass."""

    def __init__(self) -> None:
        self.cust: dict[str, CustomerState] = defaultdict(CustomerState)
        self.card: dict[str, CardState] = defaultdict(CardState)
        self.order_attempts: dict[str, int] = defaultdict(int)
        self.global_attempts: deque = deque()  # (ts, failed)

    # -- read (before the row is emitted) ---------------------------------
    def features(self, *, ck: str, card_key: str | None, order_id: str,
                 ts: int, amount: int) -> dict[str, Any]:
        c = self.cust[ck]
        _prune(c.attempts, ts, W_30D)
        _prune(c.refunds, ts, W_30D)
        _prune(c.disputes, ts, W_30D)
        _prune(self.global_attempts, ts, W_5M)

        def _in(window: int) -> list:
            cutoff = ts - window
            return [a for a in c.attempts if a[0] >= cutoff]

        a1h, a24h, a7d = _in(W_1H), _in(W_24H), _in(W_7D)
        fails24 = sum(1 for a in a24h if a[1])

        # Amount z-score against the identity's own history, not a global mean:
        # ₹40,000 is unremarkable for an electronics buyer and a klaxon for
        # someone who has only ever spent ₹300.
        n = c.n_total
        if n >= 3:
            mean = c.sum_amt / n
            var = max(0.0, c.sumsq_amt / n - mean * mean)
            std = math.sqrt(var)
            z = (amount - mean) / std if std > 1e-6 else 0.0
        else:
            z = 0.0

        g = list(self.global_attempts)
        card_state = self.card.get(card_key) if card_key else None
        if card_state:
            _prune(card_state.uses, ts, W_7D)

        return {
            # --- identity velocity ---------------------------------------
            "cust_txn_1h": len(a1h),
            "cust_txn_24h": len(a24h),
            "cust_txn_7d": len(a7d),
            "cust_fail_24h": fails24,
            "cust_fail_ratio_24h": fails24 / len(a24h) if a24h else 0.0,
            "cust_distinct_cards_24h": len({a[3] for a in a24h if a[3]}),
            "cust_distinct_cards_7d": len({a[3] for a in a7d if a[3]}),
            "cust_distinct_methods_24h": len({a[4] for a in a24h}),
            "cust_amount_sum_24h": float(sum(a[2] for a in a24h)),
            "cust_amount_z": float(z),
            "cust_secs_since_prev": float(ts - c.last_ts) if c.last_ts else -1.0,
            "cust_age_secs": float(ts - c.first_ts) if c.first_ts else 0.0,
            "cust_is_first_txn": int(c.n_total == 0),
            "cust_same_amount_streak": c.same_amount_streak,
            "cust_lifetime_txn": c.n_total,
            "cust_lifetime_fail_ratio": c.n_fail / c.n_total if c.n_total else 0.0,
            # Refund/dispute history is *prior* history for this identity. The
            # refund on THIS payment has not happened yet and is not in here.
            "cust_refund_30d": len(c.refunds),
            "cust_refund_ratio_30d": (
                c.n_refund / c.n_captured if c.n_captured else 0.0),
            "cust_refund_amt_30d": float(sum(r[1] for r in c.refunds)),
            "cust_dispute_prior": c.n_dispute,

            # --- instrument ----------------------------------------------
            "card_txn_7d": len(card_state.uses) if card_state else 0,
            "card_distinct_cust_7d": (
                len({u[1] for u in card_state.uses}) if card_state else 0),

            # --- order ----------------------------------------------------
            "order_attempt_idx": self.order_attempts[order_id],

            # --- platform context ------------------------------------------
            # A spike in the merchant-wide failure rate usually means an issuer
            # or a rail is down. Without it the probe learns to flag every
            # customer caught in an outage, and the false-positive bill in
            # production lands exactly during incidents.
            "global_txn_5m": len(g),
            "global_fail_ratio_5m": (
                sum(1 for x in g if x[1]) / len(g) if g else 0.0),
        }

    # -- write (after the row is emitted) ---------------------------------
    def observe_attempt(self, *, ck: str, card_key: str | None, order_id: str,
                        ts: int, amount: int, failed: bool, method: str) -> None:
        c = self.cust[ck]
        c.attempts.append((ts, failed, amount, card_key, method))
        c.n_total += 1
        c.n_fail += int(failed)
        c.sum_amt += amount
        c.sumsq_amt += float(amount) * amount
        if c.first_ts is None:
            c.first_ts = ts
        c.same_amount_streak = (
            c.same_amount_streak + 1 if c.last_amount == amount else 0)
        c.last_ts, c.last_amount = ts, amount
        self.order_attempts[order_id] += 1
        self.global_attempts.append((ts, failed))
        if card_key:
            self.card[card_key].uses.append((ts, ck))

    def observe_capture(self, ck: str) -> None:
        self.cust[ck].n_captured += 1

    def observe_refund(self, ck: str, ts: int, amount: int) -> None:
        c = self.cust[ck]
        c.refunds.append((ts, amount))
        c.n_refund += 1

    def observe_dispute(self, ck: str, ts: int) -> None:
        c = self.cust[ck]
        c.disputes.append((ts,))
        c.n_dispute += 1


# ==========================================================================
# event reading
# ==========================================================================
def load_events(path: Path) -> list[dict[str, Any]]:
    """Read the stream, drop unverified rows, sort by logical time.

    Sorting by ``created_at`` (the gateway's clock) rather than ``received_at``
    is what makes the forward pass honest - delivery order is not causal order,
    and a retried webhook can arrive long after the event it describes.
    """
    rows: list[dict[str, Any]] = []
    dropped = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not rec.get("signature_valid", False):
                dropped += 1
                continue
            rows.append(rec["event"])
    if dropped:
        print(f"[featurize] dropped {dropped:,} events with invalid signatures")
    rows.sort(key=lambda e: (e.get("created_at", 0),
                             0 if e.get("event", "").startswith("payment.") else 1))
    return rows


def _entity(event: dict[str, Any], name: str) -> dict[str, Any]:
    return ((event.get("payload") or {}).get(name) or {}).get("entity") or {}


def _card_key(payment: dict[str, Any]) -> str | None:
    card = payment.get("card")
    if not card:
        return None
    return card.get("id") or "|".join(str(card.get(k)) for k in
                                      ("last4", "network", "issuer"))


def _bucket_hour(ts: int) -> tuple[int, int]:
    """(hour, weekday) in IST - the timezone the customers actually live in."""
    local = ts + IST_OFFSET_S
    return (local % DAY) // HOUR, (local // DAY + 4) % 7  # 1970-01-01 was a Thu


# ==========================================================================
# main pass
# ==========================================================================
def featurize(events: list[dict[str, Any]],
              labels: dict[str, dict[str, Any]]) -> pd.DataFrame:
    state = RunningState()
    rows: list[dict[str, Any]] = []
    row_index: dict[str, int] = {}         # payment_id -> position in rows
    cust_of_payment: dict[str, str] = {}   # payment_id -> customer key

    for event in events:
        name = event.get("event", "")

        if name in ("payment.authorized", "payment.failed"):
            p = _entity(event, "payment")
            ts = int(p.get("created_at") or event.get("created_at") or 0)
            ck = _hash_id(p.get("email") or p.get("contact"))
            card_key = _card_key(p)
            order_id = p.get("order_id") or ""
            amount = int(p.get("amount") or 0)
            failed = p.get("status") == "failed"
            notes = p.get("notes") or {}
            card = p.get("card") or {}
            hour, dow = _bucket_hour(ts)

            row: dict[str, Any] = {
                "payment_id": p.get("id"),
                "order_id": order_id,
                "customer_key": ck,
                "card_key": card_key or "none",
                "ts": ts,

                # --- intrinsic, straight off the payment entity ------------
                "amount": float(amount),
                "log_amount": math.log1p(amount / 100.0),  # log rupees
                "method": p.get("method") or "unknown",
                "card_network": card.get("network") or "na",
                "card_type": card.get("type") or "na",
                "card_issuer": card.get("issuer") or "na",
                "bank": p.get("bank") or "na",
                "wallet": p.get("wallet") or "na",
                "international": int(bool(p.get("international"))),
                "category": notes.get("category") or "unknown",
                "city": notes.get("city") or "unknown",
                "hour_ist": hour,
                "dow_ist": dow,

                # --- this attempt's own resolution -------------------------
                # Known at the decision point by construction: the decision
                # point IS this event.
                "attempt_failed": int(failed),
                "error_reason": p.get("error_reason") or "none",
                "error_source": p.get("error_source") or "none",
                "error_step": p.get("error_step") or "none",
                "error_code": p.get("error_code") or "none",
            }
            row.update(state.features(ck=ck, card_key=card_key, order_id=order_id,
                                      ts=ts, amount=amount))

            # --- targets ---------------------------------------------------
            gt = labels.get(row["payment_id"] or "", {})
            row["y_label"] = gt.get("label", "unlabelled")
            row["y_episode"] = gt.get("episode_id") or ""
            row["y_failed"] = int(failed)
            row["y_captured"] = 0
            row["y_refunded"] = 0
            row["y_refund_amount"] = 0.0
            row["y_disputed"] = 0
            row["y_dispute_reason"] = "none"
            row["y_secs_to_dispute"] = -1.0

            row_index[row["payment_id"]] = len(rows)
            cust_of_payment[row["payment_id"]] = ck
            rows.append(row)

            # State update happens strictly AFTER the row is built.
            state.observe_attempt(ck=ck, card_key=card_key, order_id=order_id,
                                  ts=ts, amount=amount, failed=failed,
                                  method=row["method"])

        elif name == "payment.captured":
            p = _entity(event, "payment")
            pid = p.get("id")
            if pid in row_index:
                rows[row_index[pid]]["y_captured"] = 1
                state.observe_capture(cust_of_payment[pid])

        elif name == "refund.created":
            r = _entity(event, "refund")
            pid = r.get("payment_id")
            ts = int(r.get("created_at") or 0)
            if pid in row_index:
                row = rows[row_index[pid]]
                row["y_refunded"] = 1
                row["y_refund_amount"] += float(r.get("amount") or 0)
                state.observe_refund(cust_of_payment[pid], ts,
                                     int(r.get("amount") or 0))

        elif name == "dispute.created":
            d = _entity(event, "dispute")
            pid = d.get("payment_id")
            ts = int(d.get("created_at") or 0)
            if pid in row_index:
                row = rows[row_index[pid]]
                row["y_disputed"] = 1
                row["y_dispute_reason"] = d.get("reason_code") or "unknown"
                row["y_secs_to_dispute"] = float(ts - row["ts"])
                state.observe_dispute(cust_of_payment[pid], ts)

    df = pd.DataFrame(rows)
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        print(f"[featurize] no labels at {path}; targets will be 'unlabelled'")
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[rec["payment_id"]] = rec
    return out


#: Columns that identify a row rather than describe it. Never fed to the model.
ID_COLUMNS = ("payment_id", "order_id", "customer_key", "card_key", "ts")

#: Kept in the parquet because the false-positive cost model needs rupees, but
#: excluded from features - ``log_amount`` carries the same signal without the
#: heavy tail that wrecks normalisation.
ECONOMIC_COLUMNS = ("amount",)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model inputs only: no ids, no economics, no ``y_`` targets. The single gate."""
    return [c for c in df.columns
            if not c.startswith("y_")
            and c not in ID_COLUMNS
            and c not in ECONOMIC_COLUMNS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--events", type=Path, default=None)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    stream_progress()
    CFG.ensure_dirs()
    events_path = args.events or CFG.events_path
    labels_path = args.labels or (CFG.raw_dir / "labels.jsonl")
    out_path = args.out or (CFG.processed_dir / "features.parquet")

    if not events_path.exists():
        raise SystemExit(f"no events at {events_path} - run "
                         f"`python -m kavach.ingest.capture` first")

    events = load_events(events_path)
    labels = load_labels(labels_path)
    print(f"[featurize] {len(events):,} events, {len(labels):,} labelled payments")

    df = featurize(events, labels)
    df.to_parquet(out_path, index=False)

    feats = feature_columns(df)
    print(f"[featurize] {len(df):,} rows x {len(feats)} features -> {out_path}")
    print(f"[featurize] window: "
          f"{pd.to_datetime(df.ts.min(), unit='s')} .. "
          f"{pd.to_datetime(df.ts.max(), unit='s')}")
    print("[featurize] label mix:")
    for label, n in df.y_label.value_counts().items():
        print(f"    {label:<20} {n:>8,}  ({n / len(df):6.2%})")
    print(f"[featurize] disputed={df.y_disputed.sum():,}  "
          f"refunded={df.y_refunded.sum():,}  failed={df.y_failed.sum():,}")


if __name__ == "__main__":
    main()
