"""Builders for Razorpay API entities and the webhook event envelope.

Every dict produced here matches the field names and value vocabularies of the
real Razorpay entity, so a row captured offline and a row captured from live
Test Mode are indistinguishable to the featuriser downstream. Where Razorpay has
no field for something we need (merchant category / MCC), we put it in ``notes``
- which is exactly what the field is for and what a real merchant integration
would do, rather than inventing a top-level key that would not survive contact
with the live API.

Amounts are in **paise** throughout, as Razorpay does it.
"""
from __future__ import annotations

import random
import string
import time
from typing import Any

from .test_instruments import Outcome

_B62 = string.ascii_letters + string.digits

# A stable fake account id, shaped like a real one. Only ever appears in the
# webhook envelope.
ACCOUNT_ID = "acc_KavachTestAcct"


def rzp_id(prefix: str, rng: random.Random | None = None) -> str:
    """Razorpay ids are ``<prefix>_`` + 14 base62 chars, e.g. pay_29QQoUBi66xm2f."""
    r = rng or random
    return f"{prefix}_{''.join(r.choices(_B62, k=14))}"


# --------------------------------------------------------------------------
# order
# --------------------------------------------------------------------------
def make_order(
    amount: int,
    *,
    receipt: str | None = None,
    notes: dict[str, str] | None = None,
    created_at: int | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    return {
        "id": rzp_id("order", rng),
        "entity": "order",
        "amount": amount,
        "amount_paid": 0,
        "amount_due": amount,
        "currency": "INR",
        "receipt": receipt,
        "offer_id": None,
        "status": "created",
        "attempts": 0,
        "notes": notes or {},
        "created_at": created_at or int(time.time()),
    }


# --------------------------------------------------------------------------
# payment
# --------------------------------------------------------------------------
def make_payment(
    *,
    order: dict[str, Any],
    outcome: Outcome,
    method: str,
    amount: int,
    email: str,
    contact: str,
    created_at: int,
    card: dict[str, Any] | None = None,
    vpa: str | None = None,
    bank: str | None = None,
    wallet: str | None = None,
    international: bool = False,
    notes: dict[str, str] | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """A Razorpay payment entity in ``authorized`` or ``failed`` state.

    ``captured`` is a separate step (see :func:`capture_payment`) because that is
    how the real API works - authorize and capture are distinct events, and the
    gap between them is itself a risk signal we want in the stream.
    """
    failed = outcome.status == "failed"
    return {
        "id": rzp_id("pay", rng),
        "entity": "payment",
        "amount": amount,
        "currency": "INR",
        "status": outcome.status,
        "order_id": order["id"],
        "invoice_id": None,
        "international": international,
        "method": method,
        "amount_refunded": 0,
        "refund_status": None,
        "captured": False,
        "description": order.get("receipt"),
        "card_id": card["id"] if card else None,
        "card": card,
        "bank": bank,
        "wallet": wallet,
        "vpa": vpa,
        "email": email,
        "contact": contact,
        "notes": notes or dict(order.get("notes") or {}),
        "fee": None,
        "tax": None,
        "error_code": outcome.error_code,
        "error_description": outcome.error_description,
        "error_source": outcome.error_source,
        "error_step": outcome.error_step,
        "error_reason": outcome.error_reason,
        "acquirer_data": (
            {"rrn": None, "auth_code": None}
            if failed
            else {"rrn": "".join((rng or random).choices(string.digits, k=12)),
                  "auth_code": "".join((rng or random).choices(string.digits, k=6))}
        ),
        "created_at": created_at,
    }


def make_card(
    *,
    network: str,
    card_type: str,
    issuer: str,
    international: bool = False,
    last4: str | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    r = rng or random
    return {
        "id": rzp_id("card", rng),
        "entity": "card",
        "name": None,
        "last4": last4 or "".join(r.choices(string.digits, k=4)),
        "network": network,
        "type": card_type,
        "issuer": issuer,
        "international": international,
        "emi": False,
        "sub_type": "consumer",
    }


def capture_payment(payment: dict[str, Any], *, captured_at: int) -> dict[str, Any]:
    """Mutate a payment into ``captured`` and attach the fee Razorpay charges.

    Test-mode fee is 2% + 18% GST on that fee, which is the standard published
    domestic rate; we model it so the false-positive cost figures downstream are
    grounded in a real number rather than a made-up one.
    """
    fee = int(round(payment["amount"] * 0.02))
    tax = int(round(fee * 0.18))
    payment = dict(payment)
    payment.update(
        status="captured",
        captured=True,
        fee=fee + tax,
        tax=tax,
        captured_at=captured_at,
    )
    return payment


# --------------------------------------------------------------------------
# refund / dispute
# --------------------------------------------------------------------------
def make_refund(
    payment: dict[str, Any],
    *,
    amount: int | None = None,
    speed: str = "normal",
    created_at: int,
    notes: dict[str, str] | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    amt = amount if amount is not None else payment["amount"]
    return {
        "id": rzp_id("rfnd", rng),
        "entity": "refund",
        "amount": amt,
        "currency": "INR",
        "payment_id": payment["id"],
        "notes": notes or {},
        "receipt": None,
        "acquirer_data": {"arn": "".join((rng or random).choices(string.digits, k=12))},
        "created_at": created_at,
        "batch_id": None,
        "status": "processed",
        "speed_processed": speed,
        "speed_requested": speed,
    }


# Razorpay dispute reason codes (the chargeback taxonomy the network sends).
DISPUTE_REASON_CODES = (
    "fraudulent",
    "product_not_received",
    "product_unacceptable",
    "duplicate",
    "credit_not_processed",
    "subscription_canceled",
    "unrecognized",
)


def make_dispute(
    payment: dict[str, Any],
    *,
    reason_code: str,
    created_at: int,
    phase: str = "chargeback",
    respond_by_days: int = 7,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    return {
        "id": rzp_id("disp", rng),
        "entity": "dispute",
        "payment_id": payment["id"],
        "amount": payment["amount"],
        "currency": "INR",
        "amount_deducted": 0,
        "reason_code": reason_code,
        "respond_by": created_at + respond_by_days * 86_400,
        "status": "open",
        "phase": phase,
        "created_at": created_at,
        "evidence": {
            "amount": payment["amount"],
            "summary": None,
            "shipping_proof": None,
            "billing_proof": None,
            "cancellation_proof": None,
            "customer_communication": None,
            "proof_of_service": None,
            "explanation_letter": None,
            "refund_confirmation": None,
            "access_activity_log": None,
            "refund_cancellation_policy": None,
            "term_and_conditions": None,
            "others": [],
            "submitted_at": None,
        },
    }


# --------------------------------------------------------------------------
# webhook envelope
# --------------------------------------------------------------------------
_ENTITY_KEY = {
    "payment": "payment",
    "order": "order",
    "refund": "refund",
    "dispute": "dispute",
}


def make_event(
    event: str,
    entities: dict[str, dict[str, Any]],
    *,
    created_at: int | None = None,
) -> dict[str, Any]:
    """Wrap entities in the Razorpay webhook envelope.

    ``entities`` maps entity name -> entity dict, e.g.
    ``{"payment": payment_entity, "order": order_entity}`` for ``order.paid``.
    """
    return {
        "entity": "event",
        "account_id": ACCOUNT_ID,
        "event": event,
        "contains": list(entities.keys()),
        "payload": {_ENTITY_KEY[k]: {"entity": v} for k, v in entities.items()},
        "created_at": created_at or int(time.time()),
    }
