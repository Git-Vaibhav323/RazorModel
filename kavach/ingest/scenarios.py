"""Traffic scenarios: ordinary behaviour plus the loss patterns we want caught.

DEFENSE-ONLY BOUNDARY - read this before anything else in the file
-------------------------------------------------------------------
The attack generators below produce *labelled training examples of what an
attack looks like from the merchant's side*, so a detector can learn to catch
them. They are not attack tooling and cannot be repurposed as any:

  * No real card numbers are produced anywhere. Cards here are metadata only -
    network, type, issuer, a random last4 - which is exactly what Razorpay's
    payment entity exposes to a merchant. There is no PAN, no BIN table, no
    generator of valid card numbers, and nothing that would pass a Luhn check.
  * Every request goes to the local gateway on 127.0.0.1. There is no code path
    that points an attack scenario at a real acquirer.
  * The output is rows in a training file. The product built on top of it is a
    detector that blocks these patterns.

This is the same thing every fraud team does to get labelled positives, and it
is what the track's "strictly defense-only" rule permits. If any of the above
stops being true, the change is out of scope for this project.

Ground truth
------------
Labels are attached to :class:`Attempt` objects and written to a *separate*
labels file. They never enter the webhook stream, so there is no path by which a
label can leak into a feature. That separation is deliberate and is the first
thing to point at when asked how we know the metrics are honest.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterator

from .entities import DISPUTE_REASON_CODES
from .population import CATEGORIES, Customer, Population

LABELS: tuple[str, ...] = (
    "benign",
    "card_testing",
    "upi_retry_storm",
    "refund_abuse",
    "chargeback_fraud",
    "velocity_fraud",
)

ATTACK_LABELS: tuple[str, ...] = tuple(l for l in LABELS if l != "benign")


@dataclass
class Attempt:
    """One payment attempt plus any follow-up refund or dispute it triggers."""

    ts: int
    customer: Customer
    amount: int              # paise
    method: str
    scenario: str            # outcome scenario from test_instruments
    category: str
    instrument: dict[str, Any] = field(default_factory=dict)
    international: bool = False
    auto_capture: bool = True

    # follow-ups, in seconds after the payment
    refund_after_s: int | None = None
    refund_fraction: float = 1.0
    dispute_after_s: int | None = None
    dispute_reason: str | None = None

    # --- ground truth: written to labels.jsonl, never to the event stream ---
    label: str = "benign"
    episode_id: str | None = None

    # filled in by the driver once the gateway has answered
    payment_id: str | None = None
    order_id: str | None = None


def _episode_id(kind: str, rng: random.Random) -> str:
    return f"{kind}-{rng.randrange(16**8):08x}"


# ==========================================================================
# ordinary traffic
# ==========================================================================
def benign_traffic(
    pop: Population, start_ts: int, days: int, orders_per_customer: float = 4.0
) -> Iterator[Attempt]:
    """Everyday purchases, including the declines and retries that come with them.

    Ordinary retries matter as much as the attacks: without them, "customer
    retried after a decline" would be a perfect attack tell, and the detector
    would look brilliant on paper and flag every frustrated real customer in
    production. These are the hard negatives.
    """
    rng = pop.rng
    for customer in pop.customers:
        n_orders = max(0, int(rng.gauss(orders_per_customer, orders_per_customer * 0.6)))
        for _ in range(n_orders):
            day = rng.randrange(days)
            ts = start_ts + day * 86_400 + pop.hour_offset()
            category = pop.category()
            amount = pop.amount_for(category, customer)
            method = pop.method_for(customer)
            card = rng.choice(customer.cards) if method in ("card", "emi") else None

            attempts_left = customer.retry_appetite
            attempt_ts = ts
            while True:
                from .population import BASE_FAILURE_RATE

                failed = rng.random() < BASE_FAILURE_RATE[method]
                scenario = (pop.benign_failure_scenario(method) if failed else "success")
                a = Attempt(
                    ts=attempt_ts, customer=customer, amount=amount, method=method,
                    scenario=scenario, category=category,
                    instrument=pop.instrument_for(customer, method, card),
                    label="benign",
                )
                # (card switching on retry happens below, after the yield)
                if not failed and rng.random() < customer.refund_propensity:
                    # A genuine return: days later, usually the full amount.
                    a.refund_after_s = rng.randint(2, 9) * 86_400
                    a.refund_fraction = rng.choices((1.0, 0.5), weights=(0.8, 0.2))[0]
                if not failed and rng.random() < 0.0015:
                    # Genuine disputes exist. Without them, "has a dispute" would
                    # be a free label and chargeback precision would be a lie.
                    a.dispute_after_s = rng.randint(6, 40) * 86_400
                    a.dispute_reason = rng.choice(
                        ("product_not_received", "product_unacceptable",
                         "credit_not_processed", "duplicate"))
                yield a

                if not failed or attempts_left <= 0:
                    break
                attempts_left -= 1
                attempt_ts += rng.randint(20, 900)  # human retry latency

                # A real customer whose card is declined reaches for another
                # card. Without this, `cust_distinct_cards_24h` > 3 would be a
                # perfect card-testing tell - benign traffic would never produce
                # it - and the detector would post precision 1.000 against a
                # problem that had been made trivial. These are the hard
                # negatives that make the number mean something.
                if method in ("card", "emi"):
                    roll = rng.random()
                    if roll < 0.42 and len(customer.cards) > 1:
                        card = rng.choice([c for c in customer.cards
                                           if c["id"] != card["id"]])
                    elif roll < 0.58:
                        # Adds a card at checkout - and keeps it.
                        card = pop._make_card(international=rng.random() < 0.06)
                        customer.cards.append(card)


# ==========================================================================
# loss patterns
# ==========================================================================
def card_testing(pop: Population, start_ts: int, days: int, n_episodes: int
                 ) -> Iterator[Attempt]:
    """Many distinct cards, one actor, tiny amounts, minutes apart.

    Signature the detector should latch onto: distinct-cards-per-identity is far
    outside anything a real shopper produces, amounts sit at the floor, and the
    decline mix is dominated by instrument-invalid reasons rather than
    insufficient funds.
    """
    rng = pop.rng
    for _ in range(n_episodes):
        actor = pop._make_customer()
        actor.email = f"t{rng.randrange(10**8):08d}@mailinator.com"
        episode = _episode_id("cardtest", rng)
        ts = start_ts + rng.randrange(days) * 86_400 + rng.randrange(86_400)
        category = rng.choice(("gaming", "digital_subscription"))

        for _ in range(rng.randint(18, 55)):
            card = pop._make_card(international=rng.random() < 0.35)
            failed = rng.random() < 0.88  # most stolen numbers are already dead
            scenario = (rng.choices(
                ("invalid_cvv", "card_expired", "bank_declined", "card_blocked",
                 "international_not_allowed"),
                weights=(0.30, 0.18, 0.28, 0.16, 0.08))[0] if failed else "success")
            yield Attempt(
                ts=ts, customer=actor,
                amount=rng.choice((100, 200, 500, 1_000, 2_000, 5_000)),  # ₹1-₹50
                method="card", scenario=scenario, category=category,
                instrument={"card": card},
                international=bool(card["international"]),
                label="card_testing", episode_id=episode,
            )
            ts += rng.randint(3, 40)  # machine-speed, not human-speed


def upi_retry_storm(pop: Population, start_ts: int, days: int, n_episodes: int
                    ) -> Iterator[Attempt]:
    """Dozens of UPI collect attempts from one identity in a short window.

    Deliberately the hardest class in the set. A genuinely frustrated customer
    retrying a flaky collect request looks almost identical for the first few
    attempts, and the benign generator above produces exactly that. The separation
    only appears in the tail - attempt count, inter-attempt regularity, and the
    fact that the amount never changes.
    """
    rng = pop.rng
    for _ in range(n_episodes):
        actor = rng.choice(pop.customers)
        episode = _episode_id("upistorm", rng)
        ts = start_ts + rng.randrange(days) * 86_400 + rng.randrange(86_400)
        category = pop.category()
        amount = pop.amount_for(category, actor)

        for i in range(rng.randint(14, 60)):
            # Late in the storm a payment occasionally lands.
            succeeded = i > 8 and rng.random() < 0.06
            scenario = "success" if succeeded else rng.choices(
                ("upi_collect_expired", "payment_timeout", "insufficient_funds",
                 "issuer_down", "bank_declined"),
                weights=(0.34, 0.26, 0.18, 0.12, 0.10))[0]
            yield Attempt(
                ts=ts, customer=actor, amount=amount, method="upi",
                scenario=scenario, category=category,
                instrument={"vpa": actor.vpa},
                label="upi_retry_storm", episode_id=episode,
            )
            if succeeded:
                break
            ts += rng.randint(8, 55)


def refund_abuse(pop: Population, start_ts: int, days: int, n_episodes: int
                 ) -> Iterator[Attempt]:
    """Serial returner: buys high-value goods repeatedly, refunds nearly all of it.

    The loss here is not the payment, it is the fulfilment cost on goods that
    come back (or never went out). Detectable on the identity's refund ratio and
    basket value long before the refunds are all in.
    """
    rng = pop.rng
    for _ in range(n_episodes):
        actor = rng.choice(pop.customers)
        episode = _episode_id("refund", rng)
        category = rng.choice(("ecommerce_fashion", "ecommerce_electronics"))
        base_day = rng.randrange(max(1, days - 12))

        for k in range(rng.randint(4, 11)):
            ts = start_ts + (base_day + k) * 86_400 + pop.hour_offset()
            amount = int(pop.amount_for(category, actor) * rng.uniform(1.8, 4.0))
            method = pop.method_for(actor)
            a = Attempt(
                ts=ts, customer=actor, amount=amount, method=method,
                scenario="success", category=category,
                instrument=pop.instrument_for(actor, method),
                label="refund_abuse", episode_id=episode,
            )
            if rng.random() < 0.82:
                a.refund_after_s = rng.randint(1, 6) * 86_400
                a.refund_fraction = 1.0
            yield a


def chargeback_fraud(pop: Population, start_ts: int, days: int, n_episodes: int
                     ) -> Iterator[Attempt]:
    """Payment clears, then a ``fraudulent`` dispute lands days or weeks later.

    The whole difficulty of this class: at authorisation time the transaction
    looks fine, and the label does not exist until the network sends the dispute.
    Any feature that only becomes available after the dispute would be leakage,
    so the featuriser is built to score this at authorisation time only.
    """
    rng = pop.rng
    for _ in range(n_episodes):
        actor = pop._make_customer()
        episode = _episode_id("cbk", rng)
        category = rng.choice(("ecommerce_electronics", "travel", "gaming",
                               "digital_subscription"))
        # One base day per episode, not one per payment. A fraudster hits a
        # merchant over a few days; scattering an episode's payments
        # independently across the whole window would make a single "episode"
        # two months wide, and the split's episode-integrity rule would then
        # drag a day-3 payment into the test set alongside a day-50 one.
        base_day = rng.randrange(max(1, days - 10))
        for _ in range(rng.randint(1, 3)):
            # Skewed to odd hours and high value - true of the class, but only
            # weakly, so the probe cannot just learn "night = fraud".
            hour = rng.choices(range(24), weights=[
                2.2 if h < 6 else 1.0 for h in range(24)])[0]
            ts = (start_ts + (base_day + rng.randint(0, 3)) * 86_400
                  + hour * 3600 + rng.randrange(3600))
            card = pop._make_card(international=rng.random() < 0.45)
            amount = int(pop.amount_for(category, actor) * rng.uniform(1.5, 5.0))
            yield Attempt(
                ts=ts, customer=actor, amount=amount, method="card",
                scenario="success", category=category, instrument={"card": card},
                international=bool(card["international"]),
                dispute_after_s=rng.randint(5, 28) * 86_400,
                dispute_reason=rng.choices(
                    DISPUTE_REASON_CODES,
                    weights=(0.55, 0.12, 0.06, 0.05, 0.05, 0.05, 0.12))[0],
                label="chargeback_fraud", episode_id=episode,
            )


def velocity_fraud(pop: Population, start_ts: int, days: int, n_episodes: int
                   ) -> Iterator[Attempt]:
    """A quiet identity suddenly spends hard on a new instrument, at an odd hour.

    Stands in for account takeover. Separable from card testing by amount (high,
    not floor-level) and from ordinary bursts by the instrument being new to the
    identity.
    """
    rng = pop.rng
    for _ in range(n_episodes):
        actor = rng.choice(pop.customers)
        episode = _episode_id("velocity", rng)
        new_card = pop._make_card(international=rng.random() < 0.4)
        ts = (start_ts + rng.randrange(days) * 86_400
              + rng.choices(range(24), weights=[
                  3.0 if h < 6 else 1.0 for h in range(24)])[0] * 3600)

        for i in range(rng.randint(5, 14)):
            category = rng.choice(("ecommerce_electronics", "travel", "gaming"))
            amount = int(pop.amount_for(category, actor) * rng.uniform(2.5, 8.0))
            # Issuers start declining partway through a burst.
            failed = i > 2 and rng.random() < 0.45
            scenario = (rng.choice(("transaction_limit_exceeded", "bank_declined",
                                    "card_blocked")) if failed else "success")
            yield Attempt(
                ts=ts, customer=actor, amount=amount, method="card",
                scenario=scenario, category=category, instrument={"card": new_card},
                international=bool(new_card["international"]),
                label="velocity_fraud", episode_id=episode,
            )
            ts += rng.randint(45, 600)


# ==========================================================================
# assembly
# ==========================================================================
#: Attack episode counts per 1000 customers, so the mix holds as the population
#: scales.
#:
#: These are tuned to land the overall attack row rate near **3%**, and the
#: dispute rate near **0.5%**, which is the order of magnitude a real merchant
#: sees. That calibration is not cosmetic - it is what makes the reported
#: precision mean anything. At the 30% base rate an untuned generator produces,
#: a mediocre model posts 0.95 precision and the number is worthless. Rare
#: positives are the entire difficulty of fraud detection, and a dataset that
#: removes them is measuring a different, easier problem.
#:
#: Episodes are bursty, so rows-per-episode varies a lot: roughly 36 for card
#: testing, 30 for a UPI storm, 7 for refund abuse, 9 for a velocity burst, and
#: 2 for a chargeback.
EPISODES_PER_1K: dict[str, float] = {
    "card_testing": 2.5,
    "upi_retry_storm": 3.0,
    "refund_abuse": 6.0,
    "chargeback_fraud": 20.0,
    "velocity_fraud": 5.5,
}

_GENERATORS = {
    "card_testing": card_testing,
    "upi_retry_storm": upi_retry_storm,
    "refund_abuse": refund_abuse,
    "chargeback_fraud": chargeback_fraud,
    "velocity_fraud": velocity_fraud,
}


def build_timeline(
    pop: Population,
    start_ts: int,
    days: int,
    orders_per_customer: float = 8.0,
    episode_scale: float = 1.0,
) -> list[Attempt]:
    """All attempts across the window, sorted by time.

    Chronological order is not cosmetic: every velocity feature downstream is
    computed by a single forward pass over this stream, and the held-out split is
    a cut in time. Emitting out of order would silently leak the future.
    """
    attempts: list[Attempt] = list(
        benign_traffic(pop, start_ts, days, orders_per_customer))

    k = len(pop.customers) / 1000.0
    for label, per_1k in EPISODES_PER_1K.items():
        n = max(1, int(round(per_1k * k * episode_scale)))
        attempts.extend(_GENERATORS[label](pop, start_ts, days, n))

    attempts.sort(key=lambda a: a.ts)
    return attempts
