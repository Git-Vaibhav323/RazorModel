"""Tests that the metrics cannot be quietly inflated.

These are the tests worth having. A model that scores well is easy; a model that
scores well because a label leaked into a feature is the default outcome unless
something actively prevents it. Each test here corresponds to a specific way
this pipeline could produce a number that is fiction.
"""
from __future__ import annotations

import pandas as pd
import pytest

from kavach.data.featurize import ID_COLUMNS, feature_columns, featurize
from kavach.data.splits import time_split
from kavach.ingest import entities as E
from kavach.ingest.test_instruments import OUTCOME_BY_SCENARIO

T0 = 1_750_000_000


def _payment_events(email: str, ts: int, *, scenario: str = "success",
                    amount: int = 100_000, method: str = "card",
                    card: dict | None = None):
    """One attempt as the webhook stream would carry it."""
    order = E.make_order(amount, created_at=ts)
    payment = E.make_payment(
        order=order, outcome=OUTCOME_BY_SCENARIO[scenario], method=method,
        amount=amount, email=email, contact="+919000000000", created_at=ts,
        card=card,
    )
    name = "payment.failed" if payment["status"] == "failed" else "payment.authorized"
    events = [E.make_event(name, {"payment": payment}, created_at=ts)]
    if payment["status"] == "authorized":
        captured = E.capture_payment(payment, captured_at=ts + 2)
        events.append(E.make_event("payment.captured", {"payment": captured},
                                   created_at=ts + 2))
    return payment, events


def _frame(events, labels=None) -> pd.DataFrame:
    return featurize(events, labels or {})


# ==========================================================================
def test_targets_never_reach_the_feature_set():
    """The single gate between labels and the model."""
    _, events = _payment_events("a@example.com", T0)
    df = _frame(events)
    cols = feature_columns(df)

    assert cols, "feature set is empty"
    assert not [c for c in cols if c.startswith("y_")]
    assert not [c for c in cols if c in ID_COLUMNS]
    # `amount` is kept in the parquet for the cost model but must not be a
    # feature - log_amount carries it without the heavy tail.
    assert "amount" not in cols
    assert "log_amount" in cols


def test_a_refund_does_not_leak_into_the_payment_it_refunds():
    """The load-bearing one.

    A refund arrives days after the payment. If it appeared in that payment's
    own ``cust_refund_30d``, the refund-abuse probe would be reading the answer
    off the row it is being asked about.
    """
    email = "serial@example.com"
    payment, events = _payment_events(email, T0)
    captured = E.capture_payment(payment, captured_at=T0 + 2)
    refund = E.make_refund(captured, created_at=T0 + 5 * 86_400)
    events.append(E.make_event("refund.created",
                               {"refund": refund, "payment": captured},
                               created_at=T0 + 5 * 86_400))

    df = _frame(events)
    row = df.iloc[0]

    assert row["y_refunded"] == 1, "the refund should be recorded as a target"
    assert row["cust_refund_30d"] == 0, "...but never as a feature on its own row"
    assert row["cust_refund_ratio_30d"] == 0.0


def test_a_dispute_does_not_leak_into_the_payment_it_disputes():
    """Same shape, weeks apart. This is what dispute_risk would cheat on."""
    email = "cb@example.com"
    payment, events = _payment_events(email, T0)
    captured = E.capture_payment(payment, captured_at=T0 + 2)
    dispute = E.make_dispute(captured, reason_code="fraudulent",
                             created_at=T0 + 20 * 86_400)
    events.append(E.make_event("dispute.created",
                               {"dispute": dispute, "payment": captured},
                               created_at=T0 + 20 * 86_400))

    df = _frame(events)
    row = df.iloc[0]

    assert row["y_disputed"] == 1
    assert row["y_secs_to_dispute"] == pytest.approx(20 * 86_400)
    assert row["cust_dispute_prior"] == 0, "the dispute is in this row's future"


def test_prior_history_does_reach_later_rows():
    """The mirror image: if nothing leaks forward, nothing is being computed."""
    email = "repeat@example.com"
    events = []
    for i in range(4):
        _, evs = _payment_events(email, T0 + i * 3600)
        events.extend(evs)

    df = _frame(events).sort_values("ts").reset_index(drop=True)

    assert list(df["cust_txn_1h"]) == [0, 1, 1, 1], \
        "each attempt should see exactly the one an hour before it"
    assert list(df["cust_txn_24h"]) == [0, 1, 2, 3]
    assert df.iloc[0]["cust_is_first_txn"] == 1
    assert df.iloc[3]["cust_is_first_txn"] == 0
    assert df.iloc[0]["cust_secs_since_prev"] == -1.0
    assert df.iloc[1]["cust_secs_since_prev"] == pytest.approx(3600)


def test_prior_refunds_do_reach_a_later_payment():
    """A refund before this payment is legitimate history and must be visible."""
    email = "history@example.com"
    first, events = _payment_events(email, T0)
    captured = E.capture_payment(first, captured_at=T0 + 2)
    refund = E.make_refund(captured, created_at=T0 + 86_400)
    events.append(E.make_event("refund.created",
                               {"refund": refund, "payment": captured},
                               created_at=T0 + 86_400))

    _, later = _payment_events(email, T0 + 3 * 86_400)
    events.extend(later)

    df = _frame(events).sort_values("ts").reset_index(drop=True)
    assert df.iloc[0]["cust_refund_30d"] == 0, "its own refund is in the future"
    assert df.iloc[1]["cust_refund_30d"] == 1, "the earlier refund is history"


def test_distinct_cards_counts_only_prior_cards():
    """The card-testing signal. Must count what came before, not including self."""
    email = "tester@example.com"
    events = []
    for i in range(5):
        card = E.make_card(network="Visa", card_type="credit", issuer="HDFC")
        _, evs = _payment_events(email, T0 + i * 30, scenario="invalid_cvv",
                                 card=card)
        events.extend(evs)

    df = _frame(events).sort_values("ts").reset_index(drop=True)
    assert list(df["cust_distinct_cards_24h"]) == [0, 1, 2, 3, 4]


def test_unsigned_events_are_excluded_from_training_data():
    """Stored for debugging, never trained on."""
    from kavach.data.featurize import load_events

    import json
    import tempfile
    from pathlib import Path

    _, events = _payment_events("x@example.com", T0)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "events.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for i, ev in enumerate(events):
                fh.write(json.dumps({"received_at": 0.0, "source": "mock",
                                     "signature_valid": i == 0,
                                     "event": ev}) + "\n")
        loaded = load_events(path)

    assert len(loaded) == 1, "only the verified event should survive"


# ==========================================================================
def test_an_attack_episode_is_never_split_across_train_and_test():
    """Half an episode in train and half in test would memorise, not generalise."""
    rows = []
    for i in range(400):
        rows.append({
            "ts": T0 + i * 3600,
            "payment_id": f"pay_{i}",
            # One long episode placed exactly on the train/val boundary.
            "y_episode": "burst-1" if 230 <= i <= 250 else "",
            "y_label": "card_testing" if 230 <= i <= 250 else "benign",
        })
    df = pd.DataFrame(rows)
    split = time_split(df, train_frac=0.60, val_frac=0.15)

    where = {name: set(part["y_episode"]) - {""}
             for name, part in (("train", split.train), ("val", split.val),
                                ("test", split.test))}
    appearances = [n for n, eps in where.items() if "burst-1" in eps]
    assert len(appearances) == 1, (
        f"episode straddled the boundary and landed in {appearances}")


def test_split_is_chronological():
    df = pd.DataFrame({
        "ts": range(T0, T0 + 1000),
        "payment_id": [f"pay_{i}" for i in range(1000)],
        "y_episode": [""] * 1000,
        "y_label": ["benign"] * 1000,
    })
    split = time_split(df)
    assert split.train.ts.max() < split.val.ts.min()
    assert split.val.ts.max() < split.test.ts.min()


# ==========================================================================
def test_live_task_definition_rejects_features_as_labels():
    """The demo lets a panel define a task. It must not let them define a
    tautology by accident."""
    from kavach.probes.tasks import from_query

    _, events = _payment_events("q@example.com", T0)
    df = _frame(events)

    with pytest.raises(ValueError, match="are features"):
        from_query("bad", "", "cust_txn_24h > 3").labels(df)

    # A legal one still works, and `amount` appearing inside `y_refund_amount`
    # must not trip the identifier scan.
    ok = from_query("ok", "", "y_refund_amount > 0").labels(df)
    assert ok.shape == (len(df),)


def test_live_task_definition_rejects_targets_a_feature_already_answers():
    """`y_failed` is mirrored exactly by the `attempt_failed` feature."""
    from kavach.probes.tasks import from_query

    _, events = _payment_events("q2@example.com", T0)
    df = _frame(events)

    with pytest.raises(ValueError, match="mirrors the feature"):
        from_query("trivial", "", "y_failed == 1").labels(df)
