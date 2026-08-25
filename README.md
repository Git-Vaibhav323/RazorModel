# 🛡 Kavach — one frozen transaction encoder, many risk probes

**Razorpay AI Buildathon · AI Risk Manager track**

Pretrain a small transformer on payment traffic with **no labels at all**. Freeze
it. Then solve every risk task — card testing, UPI retry storms, dispute
prediction, account takeover — with a logistic regression on top of the frozen
embeddings that trains in **under a second**.

The demo moment: name a risk type this repo has never built a detector for, and
watch a probe get trained for it live, on stage, in seconds — without retraining
anything.

---

## Why this architecture

Razorpay's own team shipped **Vulcan**, a transformer trained on ~4B payments
that replaced a fleet of per-problem ML models with one shared model that does
not need retraining from scratch every time a new problem appears. That is the
one and only reason Vulcan is mentioned here: it is the justification for the
architecture, not a benchmark. This project is scored against the track's bar,
not against a production model trained on four billion transactions.

The thing worth proving is the *structural* claim, and it is provable at
hackathon scale:

> If the representation is good, the task head can be trivial — and a trivial
> head can be fitted while a panel watches.

That is a claim you can falsify in ten seconds, which is exactly why it is worth
making.

```
webhook stream (events.jsonl)
        │
        ▼
   featurise  ← point-in-time correct, one forward pass
        │
        ▼
┌──────────────────────┐
│ masked-feature       │   no labels used anywhere in this box
│ pretraining          │
└──────────┬───────────┘
           │
    FREEZE ▼ encoder — never touched again
           │
  ┌────────┼────────┬─────────┬──────────┐
  ▼        ▼        ▼         ▼          ▼
 card    UPI     dispute  velocity   NEW TASK
testing  storm    risk     fraud     (trained live)
       ── linear probes, < 1s each ──
```

---

## Quickstart

```bash
make setup      # venv + deps (CPU-only torch)
make all        # capture → featurise → pretrain → probes
make demo       # Streamlit UI
```

Or step by step:

```bash
python -m kavach.ingest.capture --fresh      # gateway + receiver + traffic
python -m kavach.data.featurize              # → data/processed/features.parquet
python -m kavach.model.pretrain              # → artifacts/encoder.pt (frozen)
python -m kavach.probes.train_all            # → held-out metrics
streamlit run kavach/app/streamlit_app.py
```

On Windows: `scripts/run_pipeline.ps1` does all four.

---

## Where the data comes from

The training signal is a **webhook stream**, because that is the only thing a
real merchant actually has: `payment.authorized`, `payment.failed`,
`payment.captured`, `order.paid`, `refund.created`, `dispute.created`.

`kavach/ingest/webhook_receiver.py` verifies Razorpay's `X-Razorpay-Signature`
(HMAC-SHA256 over the **raw** body), deduplicates on `(event, entity_id)`, and
appends to `data/raw/events.jsonl`. That file is the dataset.

Two ways to fill it, and **the receiver is identical for both**:

| | source | how |
|---|---|---|
| **Offline** (default) | `kavach/ingest/mock_gateway.py` | A local Razorpay-shaped gateway emitting byte-identical entities and correctly-signed webhooks. |
| **Live Test Mode** | `api.razorpay.com` | Set `RAZORPAY_KEY_ID` / `RAZORPAY_API_BASE` in `.env`, expose the receiver via ngrok, register the webhook. |

Razorpay Test Mode keys are **free** — sign up, stay in Test Mode, generate a
test key. No card, no KYC, dummy balance. Nothing in this project touches real
money or a paid API.

The gateway is explicit about what is faithful and what is not:

- **Real shape** (same path, method, response body as the live API):
  `POST /v1/orders`, `GET /v1/payments/{id}`, `POST /v1/payments/{id}/capture`,
  `POST /v1/payments/{id}/refund`
- **Mock-only** (no public live equivalent — stands in for the Checkout step and
  for dispute arrival): `POST /v1/simulate/payment`,
  `POST /v1/payments/{id}/simulate_dispute`

Even with live keys, something has to stand in for Checkout: there is no public
REST call that says "charge this card". The split above is what makes swapping
in live Test Mode a one-line change rather than a rewrite.

---

## Honesty: what is real, what is synthetic, what is assumed

This section exists because the track asks for honest metrics, and because every
one of these is a question the panel should ask.

**The traffic is synthetic.** Offline, every payment comes from the local
gateway. The entity shapes, field vocabularies, error taxonomy
(`error_reason` / `error_source` / `error_step`) and webhook envelope are
modelled on Razorpay's documented ones. The *distributions* — a UPI-dominant
method mix, per-rail decline rates, an Indian diurnal curve, log-normal basket
sizes per category — are modelling choices, all in `kavach/ingest/population.py`
so they can be argued with in one place.

**Attack positives are ground truth by construction.** We know which rows are
card testing because we generated them. `data/raw/labels.jsonl` is written by
the traffic driver and is kept **physically separate** from the webhook stream —
the featuriser reads only the stream, so no label can become a feature. That
separation is enforced by tests, not by care.

**Base rates are calibrated to ~3% attack rows and ~0.5% disputes.** An untuned
generator produces a ~30% attack rate, at which a mediocre model posts 0.95
precision and the number means nothing. Rare positives are the entire difficulty
of fraud detection.

**Only `verified=True` instruments are claimed as Razorpay-documented.** See
`kavach/ingest/test_instruments.py`. The published test cards and VPAs we are
confident about are marked as such; the rest are placeholders, and nothing in
the pipeline depends on them.

**The cost model is an assumption.** Nobody can hand you the true cost of a
blocked good payment. Ours is stated, parameterised, and stress-tested — see
below.

**What this is not.** It is not evidence the model works on Razorpay's real
traffic. It is evidence that the *architecture* — pretrain unlabelled, freeze,
probe — separates these classes in a representation learned without labels, and
that a new task costs a second rather than a retrain.

---

## Not leaking is the hard part

Three separate mechanisms, because this is where hackathon metrics usually turn
out to be fiction:

**1. A hard decision point.** Every row is scored at the instant the attempt
resolves — the moment the `payment.authorized` / `payment.failed` webhook fires.
That is a real operating point: you cannot un-send an attempt, but you can still
refuse the next one, freeze the identity, hold the payout, or start assembling
chargeback evidence.

The rule is *strictly prior events, plus this event's own payload*. So this
row's own `error_reason` is a feature (it is known at the decision point), and
its capture, refunds and disputes are not (they are in its future). Enforced
structurally: state is updated only **after** a row is emitted, in one forward
pass over events sorted by logical `created_at`. A feature cannot see an event
that sorts after it.

**2. The split is a cut in time, not a shuffle.** Velocity features look
backwards, so a random split scores the model on rows whose features summarise
its own training data. Attacks are also bursts — split a 36-row card-testing
episode at random and the model memorises half and is tested on the other half.
Additionally, any episode straddling a boundary is moved **entirely** into the
later split, so training never contains a row from an episode the test set is
scored on.

**3. The test split is touched once.** The schema (vocabularies, quantile edges)
is fitted on train only. Pretraining runs on train only. Thresholds are chosen
on validation. Test is scored exactly once, after everything is frozen.

`tests/test_leakage.py` asserts all of this, including the two that matter most:
a refund does not appear in the features of the payment it refunds, and a
dispute does not appear in the features of the payment it disputes — while both
*do* appear in a later payment by the same identity, because there they are
legitimate history.

```bash
make test
```

---

## Results

Held-out test window. Thresholds chosen on validation and applied unchanged.

<!-- RESULTS -->

**Cost model:** FP = 15% of amount + ₹20   |   FN = 100% of amount + ₹1,500  

| probe | precision | recall | PR-AUC | lift vs chance | base rate | FP | FN | net saving | fit |
|---|---|---|---|---|---|---|---|---|---|
| `card_testing` | 0.913 | 0.955 | 0.992 | 392x | 0.25% | 2 | 1 | ₹31,280 | 0.14s |
| `upi_retry_storm` | 0.771 | 0.860 | 0.815 | 165x | 0.49% | 11 | 6 | ₹603,225 | 0.25s |
| `velocity_fraud` | 0.583 | 0.875 | 0.837 | 911x | 0.09% | 5 | 1 | ₹372,105 | 0.39s |
| `dispute_risk` | 0.157 | 0.486 | 0.298 | 74x | 0.40% | 91 | 18 | ₹287,933 | 1.43s |
| `fraud_any` | 0.309 | 0.684 | 0.601 | 45x | 1.34% | 179 | 37 | ₹1,210,154 | 0.74s |

**Read PR-AUC against the base rate, not against 1.0.** A random ranker scores exactly the base rate, so the lift column is the honest measure of a rare-class detector. `dispute_risk` at 0.157 precision is not a failed model — it is 74x better than chance at a problem where the label does not exist until weeks after the decision.

All 5 probes fitted in **2.95s total**, on a frozen encoder that was not touched. That number is the point of the architecture — adding a risk task costs a second, not a retrain.

`refund_abuse` and `refund_incoming` are absent on purpose — they are the held-out tasks, trained live during the demo. Check `artifacts/probes/` and `kavach/probes/tasks.py` to confirm no probe for either ships in this repo.

<!-- /RESULTS -->

---

## What the results actually showed

Two findings worth stating before anyone asks:

**Thresholds chosen on validation do not always hold on test.** `dispute_risk`
clears its 40% precision floor on validation and then delivers 15.7% on test.
That is not a bug — it is what happens when an operating point is fitted to 51
validation positives. With rare classes, the threshold is a noisier estimate
than the ranking is, which is why the training output prints the validation
positive count next to every threshold it picks. The fix is more data, not a
better-sounding number.

**Ranking is consistently stronger than the operating point.** `refund_abuse`
scores ROC-AUC 0.962 — the frozen encoder separates serial returners cleanly —
while sitting at 0.29 precision once a threshold is applied. The representation
is doing its job; converting that into a shippable decision is a separate
problem, and conflating the two is how detectors get oversold.

**`card_testing` is the easiest class here, and partly by construction.** Real
card testing from a single identity produces 20-50 distinct cards in minutes,
which nothing benign does — so the class is genuinely easy, and the generator
makes it slightly easier still. Benign customers in this dataset do switch and
add cards mid-checkout after a decline (that hard negative is deliberate), but a
distributed attacker rotating burner identities would defeat the per-identity
card-velocity signal entirely. The 0.913 precision is real; it is not evidence
the system would catch a competent attacker.

---

## Why was this flagged?

The track requires a traceable reason per decision. Embedding dimensions are not
reasons, so attribution is pushed back onto the transaction fields.

Every SHAP variant must answer: *what do you replace a feature with to see what
happens without it?* KernelSHAP substitutes values from a background set, which
builds transactions that cannot exist — a UPI payment carrying a card network, a
first-ever attempt with a 40-transaction history. Model behaviour on impossible
inputs is not evidence about real ones.

This encoder does not need the guess. It was **pretrained with a `[MASK]` token
standing in for a missing field**, on this exact distribution. So "what does the
model think if it does not know the method?" has a learned, in-distribution
answer:

```
contribution_j = score(row) − score(row with field j masked)
```

One batched forward pass per explanation (~43 rows), milliseconds, live in the
UI. `shap_crosscheck()` in `kavach/explain/audit.py` runs real KernelSHAP over
the same function and reports rank agreement, so the shortcut is verified rather
than asserted.

**Stated limitation:** these are occlusion attributions, not Shapley values.
They do not satisfy Shapley additivity, and correlated fields share credit
rather than splitting it exactly.

---

## The false-positive cost model

The track asks for false-positive cost explicitly, so it is a first-class object
(`kavach/eval/metrics.py`) rather than a footnote.

| | assumption | reasoning |
|---|---|---|
| **False positive** | 15% of amount + ₹20 | You blocked a good payment. The loss is the *contribution margin*, not the sale price — the goods were not shipped. Plus a flat operational cost that does not scale with basket size. |
| **False negative** | 100% of amount + ₹1,500 | The money is gone, plus a fixed dispute-handling fee. |

Two things said out loud rather than hidden:

- The FP figure **excludes** the customer who never comes back, which makes every
  false-positive number here an **under-estimate**.
- The ₹1,500 dispute fee is a **placeholder**. Verify Razorpay's current published
  dispute fee before quoting it as their number.

Thresholds are chosen by minimising *measured* cost on validation, subject to a
per-task precision floor — because a cost-optimal threshold that alerts on 8% of
traffic is arithmetically correct and operationally unshippable. `sensitivity()`
reports how far the recommendation moves across a 10× swing in the FP
assumption; if it barely moves, the assumption is not load-bearing.

---

## Defense-only

The track disqualifies offense-capable work. The boundary here is explicit and
checkable, and is documented at the top of `kavach/ingest/scenarios.py`:

- **No real card numbers anywhere.** Cards are metadata only — network, type,
  issuer, a random `last4` — which is exactly what Razorpay's payment entity
  exposes to a merchant. No PAN, no BIN table, no card-number generator, nothing
  that would pass a Luhn check.
- **Every request goes to `127.0.0.1`.** No code path points an attack scenario
  at a real acquirer.
- **The output is training rows.** The product built on them is a detector.

Generating labelled attack examples in a sandbox is what every fraud team does
to get positives. If any of the three statements above stops being true, the
change is out of scope for this project.

---

## Repo map

```
kavach/
  config.py                  paths, endpoints, secrets — one switch for live vs offline
  ingest/
    signing.py               HMAC-SHA256 over the raw body (Razorpay's scheme)
    entities.py              Razorpay entity + webhook-envelope builders
    test_instruments.py      instruments and the failure taxonomy (verified vs placeholder)
    webhook_receiver.py      FastAPI receiver — this is where the dataset comes from
    mock_gateway.py          local Razorpay-shaped gateway (offline path)
    population.py            the synthetic merchant population and its distributions
    scenarios.py             benign traffic + the five loss patterns  ← defense-only boundary
    drive_traffic.py         executes a timeline against the gateway, writes ground truth
    capture.py               one command: gateway + receiver + driver
  data/
    featurize.py             webhook stream → point-in-time feature rows
    splits.py                time-based split with whole-episode integrity
  model/
    schema.py                categorical vocabs + numeric quantile edges (fitted on train)
    encoder.py               field-token transformer, masked-feature objective
    pretrain.py              pretrain, early-stop on val reconstruction, freeze
    embed.py                 frozen encoder → embeddings, cached by payment id
  probes/
    tasks.py                 task definitions (and the one held out for the demo)
    probe.py                 logistic probe + registry
    train_all.py             train every built-in probe, report held-out metrics
  eval/metrics.py            precision/recall/PR-AUC + the rupee cost model
  explain/audit.py           masked-field attribution + KernelSHAP cross-check
  app/streamlit_app.py       the demo
tests/
  test_leakage.py            the tests that make the metrics believable
  test_pipeline.py           signing, schema, encoder, masking
```

---

## Stack

PyTorch (CPU) · scikit-learn · FastAPI · Faker · SHAP · Streamlit · pandas /
pyarrow. Everything free and open source; no paid API, model, or infrastructure
anywhere in the stack.
