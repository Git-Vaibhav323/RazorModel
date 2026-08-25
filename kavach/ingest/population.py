"""The synthetic merchant population that drives test traffic.

This is not "fake data to pad a dataset". It exists to give the encoder a
realistic *joint distribution* to learn: which methods fail how often, what a
grocery basket costs versus a flight, when Indian customers actually transact.
An encoder pretrained on a flat uniform distribution learns nothing worth
probing, so the shape of this file is doing real work.

Numbers here are modelling choices, not measurements. They are set to plausible
Indian-market values and are all in one place so they can be defended, tuned, or
replaced wholesale with live Test Mode traffic later.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from faker import Faker

from . import entities as E
from .test_instruments import (
    CARD_NETWORKS,
    CARD_TYPES,
    ISSUERS,
    UPI_HANDLES,
    WALLETS,
)

# --------------------------------------------------------------------------
# market shape
# --------------------------------------------------------------------------
CITIES = ("Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai",
          "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow")

# Razorpay has no MCC field on the payment entity, so category rides in `notes`
# - which is what notes is for. Amounts are (median_rupees, sigma) of a
# log-normal; sigma is spread, not a standard deviation of the rupee value.
CATEGORIES: dict[str, tuple[float, float]] = {
    "ecommerce_fashion":     (1_200, 0.85),
    "ecommerce_electronics": (8_500, 1.00),
    "food_delivery":           (420, 0.55),
    "grocery":                 (780, 0.65),
    "travel":               (11_000, 0.95),
    "utilities":             (1_450, 0.70),
    "education":             (6_000, 0.90),
    "gaming":                  (250, 0.80),
    "digital_subscription":    (350, 0.45),
    "healthcare":            (2_200, 0.85),
}

# India's method mix is UPI-dominant; getting this wrong would make every
# method-conditioned feature the model learns unrepresentative.
METHOD_MIX: dict[str, float] = {
    "upi": 0.55, "card": 0.20, "netbanking": 0.09,
    "wallet": 0.10, "emi": 0.03, "paylater": 0.03,
}

# Baseline decline rate per method for ordinary traffic.
BASE_FAILURE_RATE: dict[str, float] = {
    "upi": 0.12, "card": 0.15, "netbanking": 0.20,
    "wallet": 0.08, "emi": 0.18, "paylater": 0.10,
}

# How ordinary (non-attack) failures distribute across the taxonomy.
BENIGN_FAILURE_MIX: dict[str, float] = {
    "insufficient_funds": 0.22, "bank_declined": 0.16, "payment_timeout": 0.15,
    "incorrect_otp": 0.12, "issuer_down": 0.09, "upi_collect_expired": 0.09,
    "invalid_cvv": 0.05, "network_error": 0.05, "card_expired": 0.03,
    "transaction_limit_exceeded": 0.02, "gateway_technical_error": 0.02,
}

# Relative transaction volume by hour, IST. Two humps (lunch, late evening),
# a deep trough overnight. Night activity being rare is what makes "3am" a
# usable signal rather than noise.
HOUR_WEIGHTS: tuple[float, ...] = (
    0.28, 0.16, 0.10, 0.08, 0.09, 0.16,   # 00-05
    0.34, 0.62, 0.95, 1.25, 1.55, 1.70,   # 06-11
    1.62, 1.40, 1.22, 1.18, 1.30, 1.48,   # 12-17
    1.72, 1.95, 2.00, 1.78, 1.20, 0.62,   # 18-23
)

IST_OFFSET_S = 19_800  # +05:30


@dataclass
class Customer:
    """A stable identity across the window. Velocity features key off this."""

    email: str
    contact: str
    name: str
    city: str
    cards: list[dict[str, Any]] = field(default_factory=list)
    vpa: str | None = None
    preferred_method: str = "upi"
    typical_amount: int = 100_000        # paise, their personal centre of mass
    # Behavioural knobs, drawn once per customer.
    retry_appetite: int = 1              # how many times they retry a decline
    refund_propensity: float = 0.03


class Population:
    def __init__(self, n_customers: int, seed: int = 20260905) -> None:
        self.rng = random.Random(seed)
        self.faker = Faker("en_IN")
        self.faker.seed_instance(seed)
        self.customers: list[Customer] = [
            self._make_customer() for _ in range(n_customers)
        ]

    # -- construction ------------------------------------------------------
    def _make_card(self, *, international: bool = False) -> dict[str, Any]:
        # RuPay and Visa dominate Indian issuance; Amex is thin.
        network = self.rng.choices(
            CARD_NETWORKS, weights=(0.38, 0.26, 0.30, 0.03, 0.03))[0]
        card_type = self.rng.choices(CARD_TYPES, weights=(0.34, 0.60, 0.06))[0]
        return E.make_card(
            network=network, card_type=card_type,
            issuer=self.rng.choice(ISSUERS), international=international,
            rng=self.rng,
        )

    def _make_customer(self) -> Customer:
        name = self.faker.name()
        handle = (name.split()[0].lower() + str(self.rng.randint(1, 9999)))
        method = self.rng.choices(
            list(METHOD_MIX), weights=list(METHOD_MIX.values()))[0]
        return Customer(
            email=f"{handle}@example.com",
            contact=f"+91{self.rng.randint(6_000_000_000, 9_999_999_999)}",
            name=name,
            city=self.rng.choice(CITIES),
            # A longer tail than "everyone has one card". Real wallets hold
            # several, and a detector keyed on card diversity has to survive
            # that.
            cards=[self._make_card() for _ in range(self.rng.choices(
                (1, 2, 3, 4), weights=(0.45, 0.32, 0.16, 0.07))[0])],
            vpa=f"{handle}@{self.rng.choice(UPI_HANDLES)}",
            preferred_method=method,
            typical_amount=int(self.faker.random.lognormvariate(8.6, 0.9) * 100),
            retry_appetite=self.rng.choices((0, 1, 2, 3), weights=(0.30, 0.42, 0.20, 0.08))[0],
            refund_propensity=min(0.25, abs(self.rng.gauss(0.03, 0.03))),
        )

    # -- sampling helpers --------------------------------------------------
    def category(self) -> str:
        return self.rng.choice(list(CATEGORIES))

    def amount_for(self, category: str, customer: Customer) -> int:
        """Paise. Blends the category's typical basket with the customer's own."""
        median, sigma = CATEGORIES[category]
        draw = self.rng.lognormvariate(0.0, sigma) * median * 100
        blended = 0.75 * draw + 0.25 * customer.typical_amount
        return max(100, int(round(blended / 100) * 100))  # whole rupees

    def method_for(self, customer: Customer) -> str:
        """Customers mostly use their preferred rail, sometimes wander."""
        if self.rng.random() < 0.72:
            return customer.preferred_method
        return self.rng.choices(list(METHOD_MIX), weights=list(METHOD_MIX.values()))[0]

    def hour_offset(self) -> int:
        """Seconds into an IST day, sampled from the diurnal curve."""
        hour = self.rng.choices(range(24), weights=HOUR_WEIGHTS)[0]
        return hour * 3600 + self.rng.randint(0, 3599) - IST_OFFSET_S

    def benign_failure_scenario(self, method: str) -> str:
        """Pick a decline reason that can actually happen on this rail."""
        from .test_instruments import OUTCOME_BY_SCENARIO

        options = [(s, w) for s, w in BENIGN_FAILURE_MIX.items()
                   if method in OUTCOME_BY_SCENARIO[s].methods]
        if not options:
            return "bank_declined"
        return self.rng.choices([s for s, _ in options],
                                weights=[w for _, w in options])[0]

    def instrument_for(self, customer: Customer, method: str,
                       card: dict[str, Any] | None = None) -> dict[str, Any]:
        """The instrument fields the gateway needs for a given rail."""
        if method in ("card", "emi"):
            return {"card": card or self.rng.choice(customer.cards)}
        if method == "upi":
            return {"vpa": customer.vpa}
        if method == "netbanking":
            return {"bank": self.rng.choice(ISSUERS)}
        if method == "wallet":
            return {"wallet": self.rng.choice(WALLETS)}
        return {}
