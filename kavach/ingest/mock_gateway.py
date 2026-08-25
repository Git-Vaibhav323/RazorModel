"""A local, Razorpay-shaped payment gateway.

Why this exists: Razorpay Test Mode keys are free, but (a) they still require a
signup we may not have yet, and (b) even with keys there is no public REST call
that says "charge this card" - the real flow puts Checkout in a browser between
the order and the payment. So driving thousands of scripted test transactions
headlessly needs a stand-in either way.

    uvicorn kavach.ingest.mock_gateway:app --port 8001

What is faithful and what is not - stated plainly, because this is the first
thing a Razorpay engineer will ask:

  REAL SHAPE (same path, method and response body as the live API)
    POST /v1/orders
    GET  /v1/payments/{id}
    POST /v1/payments/{id}/capture
    POST /v1/payments/{id}/refund

  MOCK-ONLY (no live equivalent; stands in for the Checkout / dispute steps)
    POST /v1/simulate/payment
    POST /v1/payments/{id}/simulate_dispute

Nothing downstream of the webhook receiver can tell the two apart, because what
it consumes is a Razorpay payment entity either way. That is the whole point of
splitting the gateway from the receiver: swapping this for live Test Mode
changes one base URL and deletes the two mock-only calls.

Webhook delivery is awaited rather than backgrounded. Real Razorpay fires and
forgets, but awaiting makes dataset builds deterministic - the generator cannot
report "done" before every event is durably on disk.
"""
from __future__ import annotations

import json
import random
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..config import CFG
from . import entities as E
from .signing import SIGNATURE_HEADER, sign
from .test_instruments import OUTCOME_BY_SCENARIO

# In-memory stores. Deliberately not a database: the durable record is the
# webhook stream on the receiver's side, exactly as it would be in production.
ORDERS: dict[str, dict[str, Any]] = {}
PAYMENTS: dict[str, dict[str, Any]] = {}
_rng = random.Random(20260905)  # buildathon deadline, as a seed. Reproducible runs.

#: One client for the process lifetime. A fresh AsyncClient per delivery means a
#: fresh TCP connection per delivery, and on Windows every one of those sits in
#: TIME_WAIT for two minutes afterwards - so throughput starts acceptable and
#: then collapses as the ephemeral port range fills. Measured at roughly 1
#: payment/sec before, ~80/sec after.
_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _client
    _client = httpx.AsyncClient(
        timeout=10.0,
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=32),
    )
    try:
        yield
    finally:
        await _client.aclose()


app = FastAPI(title="Kavach local gateway (Razorpay-shaped)", version="1.0",
              lifespan=lifespan)


async def _deliver(event: dict[str, Any]) -> None:
    """POST a signed event to the configured webhook sink."""
    body = json.dumps(event, separators=(",", ":")).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        SIGNATURE_HEADER: sign(body, CFG.webhook_secret),
        "X-Razorpay-Event-Id": E.rzp_id("evt", _rng),
    }
    assert _client is not None, "gateway startup did not run"
    try:
        await _client.post(CFG.webhook_url, content=body, headers=headers)
    except httpx.HTTPError as exc:
        # Log and continue: a receiver that is down must not abort the run.
        print(f"[gateway] webhook delivery failed: {exc}")


# --------------------------------------------------------------------------
# REAL SHAPE: orders
# --------------------------------------------------------------------------
class OrderRequest(BaseModel):
    amount: int = Field(..., description="in paise")
    currency: str = "INR"
    receipt: str | None = None
    notes: dict[str, str] = Field(default_factory=dict)
    created_at: int | None = None  # test-only: lets us backdate for time series


@app.post("/v1/orders")
async def create_order(req: OrderRequest) -> dict[str, Any]:
    order = E.make_order(
        req.amount, receipt=req.receipt, notes=req.notes,
        created_at=req.created_at, rng=_rng,
    )
    ORDERS[order["id"]] = order
    return order


# --------------------------------------------------------------------------
# MOCK-ONLY: the Checkout step
# --------------------------------------------------------------------------
class PaymentSimRequest(BaseModel):
    order_id: str
    scenario: str = "success"
    method: str = "card"
    email: str
    contact: str
    created_at: int | None = None
    # instrument details, all optional
    card: dict[str, Any] | None = None
    vpa: str | None = None
    bank: str | None = None
    wallet: str | None = None
    international: bool = False
    notes: dict[str, str] = Field(default_factory=dict)
    auto_capture: bool = True


@app.post("/v1/simulate/payment")
async def simulate_payment(req: PaymentSimRequest) -> dict[str, Any]:
    order = ORDERS.get(req.order_id)
    if order is None:
        raise HTTPException(status_code=400, detail={
            "error": {"code": "BAD_REQUEST_ERROR",
                      "description": "order_id provided does not exist"}})

    outcome = OUTCOME_BY_SCENARIO.get(req.scenario)
    if outcome is None:
        raise HTTPException(status_code=400, detail={
            "error": {"code": "BAD_REQUEST_ERROR",
                      "description": f"unknown scenario {req.scenario!r}"}})

    ts = req.created_at or int(time.time())
    order["attempts"] += 1

    payment = E.make_payment(
        order=order, outcome=outcome, method=req.method, amount=order["amount"],
        email=req.email, contact=req.contact, created_at=ts, card=req.card,
        vpa=req.vpa, bank=req.bank, wallet=req.wallet,
        international=req.international, notes=req.notes or order["notes"], rng=_rng,
    )
    PAYMENTS[payment["id"]] = payment

    if outcome.status == "failed":
        await _deliver(E.make_event("payment.failed", {"payment": payment},
                                    created_at=ts))
        return payment

    await _deliver(E.make_event("payment.authorized", {"payment": payment},
                                created_at=ts))
    if req.auto_capture:
        payment = await _capture(payment, captured_at=ts + _rng.randint(1, 4))
    return payment


# --------------------------------------------------------------------------
# REAL SHAPE: capture / refund / fetch
# --------------------------------------------------------------------------
async def _capture(payment: dict[str, Any], *, captured_at: int) -> dict[str, Any]:
    captured = E.capture_payment(payment, captured_at=captured_at)
    PAYMENTS[captured["id"]] = captured

    order = ORDERS[captured["order_id"]]
    order["amount_paid"] = captured["amount"]
    order["amount_due"] = max(0, order["amount"] - captured["amount"])
    if order["amount_due"] == 0:
        order["status"] = "paid"

    await _deliver(E.make_event("payment.captured", {"payment": captured},
                                created_at=captured_at))
    if order["status"] == "paid":
        await _deliver(E.make_event(
            "order.paid", {"payment": captured, "order": order},
            created_at=captured_at))
    return captured


class CaptureRequest(BaseModel):
    amount: int
    currency: str = "INR"


@app.post("/v1/payments/{payment_id}/capture")
async def capture(payment_id: str, req: CaptureRequest) -> dict[str, Any]:
    payment = PAYMENTS.get(payment_id)
    if payment is None:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "BAD_REQUEST_ERROR", "description": "payment not found"}})
    if payment["status"] != "authorized":
        raise HTTPException(status_code=400, detail={"error": {
            "code": "BAD_REQUEST_ERROR",
            "description": f"payment is in {payment['status']} state"}})
    return await _capture(payment, captured_at=int(time.time()))


class RefundRequest(BaseModel):
    amount: int | None = None
    speed: str = "normal"
    notes: dict[str, str] = Field(default_factory=dict)
    created_at: int | None = None


@app.post("/v1/payments/{payment_id}/refund")
async def refund(payment_id: str, req: RefundRequest) -> dict[str, Any]:
    payment = PAYMENTS.get(payment_id)
    if payment is None or payment["status"] != "captured":
        raise HTTPException(status_code=400, detail={"error": {
            "code": "BAD_REQUEST_ERROR",
            "description": "payment is not in a refundable state"}})

    ts = req.created_at or int(time.time())
    rfnd = E.make_refund(payment, amount=req.amount, speed=req.speed,
                         created_at=ts, notes=req.notes, rng=_rng)
    payment["amount_refunded"] += rfnd["amount"]
    payment["refund_status"] = (
        "full" if payment["amount_refunded"] >= payment["amount"] else "partial")
    await _deliver(E.make_event("refund.created",
                                {"refund": rfnd, "payment": payment},
                                created_at=ts))
    return rfnd


# --------------------------------------------------------------------------
# MOCK-ONLY: dispute
# --------------------------------------------------------------------------
class DisputeRequest(BaseModel):
    reason_code: str = "fraudulent"
    created_at: int | None = None


@app.post("/v1/payments/{payment_id}/simulate_dispute")
async def simulate_dispute(payment_id: str, req: DisputeRequest) -> dict[str, Any]:
    payment = PAYMENTS.get(payment_id)
    if payment is None or payment["status"] != "captured":
        raise HTTPException(status_code=400, detail={"error": {
            "code": "BAD_REQUEST_ERROR",
            "description": "only captured payments can be disputed"}})

    ts = req.created_at or int(time.time())
    disp = E.make_dispute(payment, reason_code=req.reason_code, created_at=ts, rng=_rng)
    await _deliver(E.make_event("dispute.created",
                                {"dispute": disp, "payment": payment},
                                created_at=ts))
    return disp


@app.get("/v1/payments/{payment_id}")
async def fetch_payment(payment_id: str) -> dict[str, Any]:
    payment = PAYMENTS.get(payment_id)
    if payment is None:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "BAD_REQUEST_ERROR", "description": "payment not found"}})
    return payment


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "orders": len(ORDERS), "payments": len(PAYMENTS),
            "webhook_url": CFG.webhook_url}
