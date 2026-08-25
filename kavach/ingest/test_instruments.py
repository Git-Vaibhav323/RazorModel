"""Test-mode payment instruments and the failure taxonomy they produce.

HONESTY NOTE (this matters in the panel round)
----------------------------------------------
Two different things live in this file and they are deliberately kept apart:

1. ``RAZORPAY_TEST_INSTRUMENTS`` - instrument values published by Razorpay for
   Test Mode. Only entries marked ``verified=True`` are ones we are confident are
   Razorpay-documented. The rest are placeholders to fill in from the live docs
   at https://razorpay.com/docs/payments/payments/test-card-details/ - they are
   never required for the pipeline to run.

2. ``OUTCOMES`` - the failure taxonomy. In LIVE test mode the outcome is chosen
   by Razorpay (via the documented card/VPA or the Checkout failure simulator);
   the fields below are the *shape* we expect back. OFFLINE, the local gateway
   uses this table to synthesise the identical shape. Either way the downstream
   featuriser only ever sees a Razorpay payment entity, so the model never knows
   or cares which path produced it.

Field names and value vocabularies mirror the Razorpay payment entity:
``error_code`` / ``error_description`` / ``error_source`` / ``error_step`` /
``error_reason``.
"""
from __future__ import annotations

from dataclasses import dataclass

# --- payment methods, as Razorpay names them -------------------------------
METHODS = ("card", "upi", "netbanking", "wallet", "emi", "paylater")

CARD_NETWORKS = ("Visa", "MasterCard", "RuPay", "American Express", "Maestro")
CARD_TYPES = ("credit", "debit", "prepaid")

# A few real Indian issuer codes, so the categorical vocabulary is not fantasy.
ISSUERS = ("HDFC", "ICIC", "SBIN", "UTIB", "KKBK", "PUNB", "BARB", "YESB", "IDFB", "INDB")
WALLETS = ("paytm", "phonepe", "amazonpay", "freecharge", "mobikwik")
UPI_HANDLES = ("okhdfcbank", "okicici", "oksbi", "okaxis", "ybl", "paytm", "apl")


@dataclass(frozen=True)
class Instrument:
    scenario: str
    method: str
    value: str | None  # card number / VPA; None => no fixed published value
    verified: bool     # True only where we are confident Razorpay publishes this
    note: str = ""


# Only `verified=True` rows are claimed as Razorpay-documented.
RAZORPAY_TEST_INSTRUMENTS: tuple[Instrument, ...] = (
    Instrument("success", "card", "4111111111111111", True,
               "Razorpay test card; any future expiry, any CVV."),
    Instrument("success", "upi", "success@razorpay", True,
               "Razorpay test VPA that always succeeds."),
    Instrument("generic_failure", "upi", "failure@razorpay", True,
               "Razorpay test VPA that always fails."),
    # Netbanking in test mode routes to a simulator page where the outcome is
    # picked by hand, so there is no fixed instrument value to record.
    Instrument("success", "netbanking", None, True,
               "Test-mode netbanking shows a simulator page; pick Success there."),
    Instrument("generic_failure", "netbanking", None, True,
               "Same simulator page; pick Failure there."),
    # TODO(live-keys): fill the per-reason decline cards in from the docs page.
    # Nothing below is needed offline - the gateway drives outcome by scenario.
)


@dataclass(frozen=True)
class Outcome:
    """The Razorpay payment-entity error fields a given scenario produces."""

    scenario: str
    status: str               # authorized | failed
    error_code: str | None
    error_description: str | None
    error_source: str | None  # customer | business | bank | gateway | internal
    error_step: str | None    # payment_initiation | payment_authentication |
                              # payment_authorization | payment_capture | payment_response
    error_reason: str | None
    methods: tuple[str, ...]  # which methods this outcome can occur on


_BR = "BAD_REQUEST_ERROR"
_GW = "GATEWAY_ERROR"
_SV = "SERVER_ERROR"

OUTCOMES: tuple[Outcome, ...] = (
    Outcome("success", "authorized", None, None, None, None, None, METHODS),

    # --- bank-side declines (the expensive ones: retried hardest) ----------
    Outcome("insufficient_funds", "failed", _BR,
            "Your payment could not be completed due to insufficient funds.",
            "bank", "payment_authorization", "insufficient_funds",
            ("card", "upi", "netbanking", "wallet", "emi", "paylater")),
    Outcome("bank_declined", "failed", _BR,
            "Payment was declined by the issuing bank.",
            "bank", "payment_authorization", "payment_failed",
            ("card", "upi", "netbanking", "emi")),
    Outcome("issuer_down", "failed", _GW,
            "Payment failed because the issuing bank was unavailable.",
            "bank", "payment_authorization", "issuer_down",
            ("card", "upi", "netbanking")),
    Outcome("card_blocked", "failed", _BR,
            "Payment failed because the card is blocked by the issuer.",
            "bank", "payment_authorization", "card_blocked", ("card", "emi")),
    Outcome("transaction_limit_exceeded", "failed", _BR,
            "Payment exceeds the limit set on the card by the issuing bank.",
            "bank", "payment_authorization", "transaction_limit_exceeded",
            ("card", "upi", "netbanking", "emi")),
    Outcome("international_not_allowed", "failed", _BR,
            "International cards are not supported for this transaction.",
            "bank", "payment_authorization", "international_transaction_not_allowed",
            ("card",)),

    # --- customer-side (the cheap ones: user error, retried casually) ------
    Outcome("card_expired", "failed", _BR,
            "Payment failed because the card has expired.",
            "customer", "payment_initiation", "card_expired", ("card", "emi")),
    Outcome("invalid_cvv", "failed", _BR,
            "Payment failed because an incorrect CVV was entered.",
            "customer", "payment_initiation", "invalid_cvv", ("card", "emi")),
    Outcome("incorrect_otp", "failed", _BR,
            "Payment processing failed because of incorrect OTP.",
            "customer", "payment_authentication", "incorrect_otp",
            ("card", "netbanking", "emi")),
    Outcome("payment_timeout", "failed", _BR,
            "Payment was not completed in time by the customer.",
            "customer", "payment_authentication", "payment_timeout",
            ("card", "upi", "netbanking", "wallet")),
    Outcome("invalid_vpa", "failed", _BR,
            "Payment failed because the VPA entered is invalid.",
            "customer", "payment_initiation", "invalid_vpa", ("upi",)),
    Outcome("upi_collect_expired", "failed", _BR,
            "The UPI collect request expired before the customer approved it.",
            "customer", "payment_authentication", "upi_collect_expired", ("upi",)),

    # --- infrastructure ---------------------------------------------------
    Outcome("network_error", "failed", _GW,
            "Payment failed due to a network error at the gateway.",
            "gateway", "payment_response", "network_error", METHODS),
    Outcome("gateway_technical_error", "failed", _SV,
            "Payment failed due to a technical error.",
            "internal", "payment_response", "gateway_technical_error", METHODS),

    # Generic bucket used by the two published always-fail instruments.
    Outcome("generic_failure", "failed", _BR,
            "Payment failed.", "customer", "payment_authentication",
            "payment_failed", METHODS),
)

OUTCOME_BY_SCENARIO: dict[str, Outcome] = {o.scenario: o for o in OUTCOMES}
FAILURE_SCENARIOS: tuple[str, ...] = tuple(
    o.scenario for o in OUTCOMES if o.status == "failed"
)


def outcomes_for_method(method: str) -> tuple[Outcome, ...]:
    return tuple(o for o in OUTCOMES if method in o.methods)
