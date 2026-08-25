"""Task definitions: what counts as a positive for each probe.

A task is a *predicate over rows*, not a trained object. That framing is what
makes the live demo possible: when the panel names a risk type, defining it is
writing one predicate, and everything after that is identical to how the
built-in probes were made. There is no special path for the demo.

WHICH TASKS EXIST, AND ONE THAT DELIBERATELY DOES NOT
------------------------------------------------------
``refund_incoming`` and ``refund_abuse`` are both present in the data, both
seen by the encoder during pretraining (unlabelled, like everything else), and
both have **no probe built for them**. They are held back for the panel round:
the encoder has never been told that returns are a category, and a probe gets
trained on stage in seconds. Keeping them out of :data:`BUILTIN_TASKS` is what
makes that honest - the claim is checkable by grepping this file rather than
taken on trust.

Two of them, at deliberately different difficulties. Demoing only the one that
works would be a magic trick; demoing both shows the method's range and its
limit in the same minute.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    #: Row -> positive. Must read only ``y_`` columns; features are the input,
    #: not the label.
    target: Callable[[pd.DataFrame], np.ndarray]
    #: What this class costs the merchant, in one line, for the report.
    loss_type: str
    #: Precision floor an ops team would insist on before shipping it.
    min_precision: float = 0.0

    def labels(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.target(df)).astype(int)


def _is(label: str) -> Callable[[pd.DataFrame], np.ndarray]:
    return lambda df: (df["y_label"] == label).to_numpy()


BUILTIN_TASKS: dict[str, TaskSpec] = {
    "card_testing": TaskSpec(
        name="card_testing",
        description="Automated testing of stolen card numbers against the merchant",
        target=_is("card_testing"),
        loss_type="Gateway fees on every declined attempt, plus scheme fines "
                  "once the decline ratio breaches network thresholds.",
        # High floor on purpose: the action here is blocking an identity, and
        # blocking a real shopper mid-checkout is expensive in a way the cost
        # model does not capture.
        min_precision=0.90,
    ),
    "upi_retry_storm": TaskSpec(
        name="upi_retry_storm",
        description="Abnormal UPI collect retry volume from a single identity",
        target=_is("upi_retry_storm"),
        loss_type="Rail congestion and success-rate degradation; sustained "
                  "storms put the merchant's UPI success rate under review.",
        min_precision=0.75,
    ),
    "velocity_fraud": TaskSpec(
        name="velocity_fraud",
        description="Dormant identity spending hard on a new instrument "
                    "(account-takeover shape)",
        target=_is("velocity_fraud"),
        loss_type="Full transaction value, usually landing later as a dispute.",
        min_precision=0.70,
    ),
    "dispute_risk": TaskSpec(
        name="dispute_risk",
        description="Payment that will be disputed - scored at authorisation, "
                    "weeks before the dispute exists",
        # Deliberately every dispute, not just the fraudulent ones. The business
        # event is "a dispute arrived", whatever caused it, and pretending we
        # can only predict the fraudulent subset would be scoring ourselves on a
        # kinder problem than the real one.
        target=lambda df: (df["y_disputed"] == 1).to_numpy(),
        loss_type="Transaction amount plus the fixed dispute-handling fee, and "
                  "dispute ratio feeds the merchant's risk rating.",
        min_precision=0.40,
    ),
    "fraud_any": TaskSpec(
        name="fraud_any",
        description="Any known loss pattern - the single headline detector",
        target=lambda df: (~df["y_label"].isin(["benign", "unlabelled"])).to_numpy(),
        loss_type="Aggregate of all classes below.",
        min_precision=0.70,
    ),
}

#: Generated, pretrained on, and deliberately left without a probe. See module
#: docstring - these are the live demo. Two of them, at different difficulties,
#: so the demo is not one cherry-picked task that happens to work.
HELD_OUT_TASKS: dict[str, TaskSpec] = {
    "refund_abuse": TaskSpec(
        name="refund_abuse",
        description="Serial returner: repeated high-value purchases, nearly all "
                    "refunded",
        target=_is("refund_abuse"),
        # Honestly the hardest task in the set, and worth showing as such: the
        # label covers every payment in the episode, including the first - at
        # which point the identity has no refund history at all and is
        # genuinely indistinguishable from a normal shopper. The probe can only
        # catch the later ones. A live demo that also shows a hard result is
        # more convincing than one that only shows an easy one.
        loss_type="Fulfilment and reverse-logistics cost on goods that come "
                  "back, or never went out.",
        min_precision=0.30,
    ),
    "refund_incoming": TaskSpec(
        name="refund_incoming",
        description="This payment will be refunded - return prediction at "
                    "authorisation time",
        # The track names fraud, returns and chargebacks as the three loss
        # classes. Fraud and chargebacks have built-in probes; returns
        # deliberately does not, so the live demo covers a real class rather
        # than a contrived one.
        target=lambda df: (df["y_refunded"] == 1).to_numpy(),
        loss_type="Reverse logistics, restocking, and the working capital tied "
                  "up between capture and refund.",
        min_precision=0.30,
    ),
}

ALL_TASKS: dict[str, TaskSpec] = {**BUILTIN_TASKS, **HELD_OUT_TASKS}

#: Targets that a feature already answers, because the outcome of *this* attempt
#: is known at the decision point. Legal as columns, useless as tasks.
MIRRORED_TARGETS: dict[str, str] = {
    "y_failed": "attempt_failed",
    "y_captured": "attempt_failed",
}


def from_query(name: str, description: str, query: str,
               loss_type: str = "defined live", min_precision: float = 0.0
               ) -> TaskSpec:
    """Build a task from a pandas query string, for the live demo.

    The query runs against ``y_`` columns only. Anything else is rejected -
    otherwise a task could be defined in terms of a feature, the probe would
    learn to reproduce that feature, and the resulting metrics would be a
    tautology rather than a result.
    """
    def target(df: pd.DataFrame) -> np.ndarray:
        # Tokenise rather than substring-match. `c in query` would flag `amount`
        # as used by "y_refund_amount == 0", rejecting a perfectly legal task.
        identifiers = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query))
        allowed = {c for c in df.columns if c.startswith("y_")}
        used = identifiers & set(df.columns)

        illegal = used - allowed
        if illegal:
            raise ValueError(
                f"a task may only be defined over target columns; "
                f"{sorted(illegal)} are features. Defining the label in terms "
                f"of a feature would make the probe's score circular.")

        # The `y_` prefix is necessary but not sufficient. These two targets are
        # mirrored by a feature that is legitimately available at the decision
        # point, so a probe on them scores ~1.00 for a trivial reason. Catching
        # it here beats putting a meaningless perfect score on a screen in front
        # of a panel.
        mirrored = used & MIRRORED_TARGETS.keys()
        if mirrored:
            pairs = ", ".join(f"{t} mirrors the feature {MIRRORED_TARGETS[t]}"
                              for t in sorted(mirrored))
            raise ValueError(
                f"{pairs}. A probe on this would score near 1.00 by reading the "
                f"answer off an input, which measures nothing. Pick a target "
                f"that is not known at the moment the attempt resolves.")

        return df.eval(query).to_numpy()

    return TaskSpec(name=name, description=description, target=target,
                    loss_type=loss_type, min_precision=min_precision)
