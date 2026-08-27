# 🛡 Kavach — one frozen transaction encoder, many risk probes

**Razorpay AI Buildathon · AI Risk Manager track**

Pretrain a small transformer on payment traffic with **no labels at all**. Freeze
it. Then solve every risk task — card testing, UPI retry storms, dispute
prediction, account takeover — with a logistic regression on top of the frozen
embeddings that trains in **under a second**.

It ships as a **working risk console**, not a slide deck: an alert queue you can
work, a case view with a real audit trail behind every flag, a threshold you can
move and watch the cost curve answer, and a panel that trains a brand-new
detector while you watch.

The demo moment: name a risk type this repo has never built a detector for, and
watch a probe get trained for it live, on stage, in about a second — without
retraining anything.

```
34,743 payment attempts  ·  42 point-in-time features  ·  149,376-parameter encoder
5 probes fitted in 2.95s total  ·  audit trail in 57ms  ·  new task live in 1.0s
```

And the result that does not flatter the architecture, measured and shipped in
the same console: **a gradient-boosted tree on the raw features beats the frozen
encoder on accuracy, on every task.** What the encoder buys is not accuracy — it
is one shared representation and a new detector for the price of a dot product.
[The measured version of that trade-off is below.](#does-the-encoder-earn-its-place)

---

## Contents

1. [The idea in one paragraph](#the-idea-in-one-paragraph)
2. [Why this architecture](#why-this-architecture)
3. [Quickstart](#quickstart)
4. [How it works, stage by stage](#how-it-works-stage-by-stage)
5. [Follow one transaction end to end](#follow-one-transaction-end-to-end)
6. [Where the data comes from](#where-the-data-comes-from)
7. [The feature set](#the-feature-set)
8. [Not leaking is the hard part](#not-leaking-is-the-hard-part)
9. [Results](#results)
10. [What the results actually showed](#what-the-results-actually-showed)
11. [Does the encoder earn its place?](#does-the-encoder-earn-its-place)
12. [The false-positive cost model](#the-false-positive-cost-model)
13. [Why was this flagged — the audit trail](#why-was-this-flagged--the-audit-trail)
14. [Honesty: real, synthetic, assumed](#honesty-real-synthetic-assumed)
15. [Defense-only](#defense-only)
16. [Design decisions and why](#design-decisions-and-why)
17. [Questions a panel will ask](#questions-a-panel-will-ask)
18. [Engineering notes](#engineering-notes)
19. [The console](#the-console)
20. [Verification](#verification)
21. [Limitations and what I would do next](#limitations-and-what-i-would-do-next)
22. [Repo map](#repo-map)
23. [Command reference](#command-reference)

---

## The idea in one paragraph

A merchant does not have a labelled fraud table. What they have is a stream of
webhooks. So: learn what normal payment traffic *looks like* from that stream
with no labels — by masking a random field of each transaction and making a
transformer reconstruct it from the rest — then freeze that model. Every actual
risk question afterwards is a tiny linear classifier over the frozen
representation. The expensive part (understanding transactions) happens once.
The cheap part (deciding what counts as a loss) happens per task, in under a
second, which is what makes it possible to add a detector in front of an
audience.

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
make console    # → http://127.0.0.1:8500
```

That works from a fresh clone: the frozen encoder, the probes and the metrics
report are committed. Rebuild the whole thing from raw signal with:

```bash
make all        # capture → featurise → pretrain → probes → ablation
```

Or step by step:

```bash
python -m kavach.ingest.capture --fresh      # gateway + receiver + traffic
python -m kavach.data.featurize              # → data/processed/features.parquet
python -m kavach.model.pretrain              # → artifacts/encoder.pt (frozen)
python -m kavach.probes.train_all            # → held-out metrics
python -m kavach.eval.ablation               # → does the encoder earn its place?
python -m kavach.serve                       # → the risk console
```

On Windows: `scripts/run_pipeline.ps1` runs the pipeline, `scripts/run_console.ps1`
starts the console.

**Runtime on a 4-core laptop, CPU only:** capture ~10 min · featurise 7s ·
pretrain ~12 min · probes ~15s · ablation ~30s. A fresh clone can skip straight
to `make console` — the only missing artifact is the embedding cache, which the
console rebuilds itself in ~15s behind a visible progress bar.

**No JS toolchain.** The console's frontend is plain HTML, CSS and JavaScript in
`kavach/serve/static` — no build step, no bundler, no CDN. It opens with the
network unplugged.

---

## How it works, stage by stage

### Stage 1 — The webhook stream *is* the dataset

`kavach/ingest/webhook_receiver.py`

A FastAPI receiver subscribes to `payment.authorized`, `payment.failed`,
`payment.captured`, `order.paid`, `refund.created`, `dispute.created`. Every
event lands as one JSON line in `data/raw/events.jsonl`. That file is the
dataset — 95,509 events describing 34,743 payment attempts.

Four decisions in this file are worth defending:

- **The signature is checked over the raw bytes.** `await request.body()` gives
  the exact bytes Razorpay signed. Parsing and re-serialising reorders keys and
  breaks the HMAC — the single most common webhook integration bug.
- **Events that fail verification are stored anyway, tagged.** A dropped event is
  a hole in the training data you can never recover. Unverified rows are written
  with `signature_valid: false` and excluded by the featuriser, so an integration
  bug shows up as a visible column rather than as silently missing rows.
- **Idempotent on `(event, entity_id)`.** Razorpay retries delivery on non-2xx.
  Duplicates would inflate every velocity feature, so they are dropped at the
  door and counted.
- **Append-only JSONL.** Crash-safe without a database, and directly greppable
  when you have to explain a flagged decision.

### Stage 2 — Featurisation

`kavach/data/featurize.py` → 42 features per attempt

Each payment becomes one row. The intrinsic fields come straight off the
Razorpay payment entity; the behavioural ones are computed in a single forward
pass over the event stream.

The rule that governs everything: **strictly prior events, plus this event's own
payload.**

```
events sorted by created_at →  ┌─ read running state  → emit row
                               └─ update running state   (AFTER the row exists)
```

Because state is updated *after* a row is emitted, a feature physically cannot
see an event that sorts after it. There is no judgement call to defend row by
row — the ordering enforces it.

**The decision point** is the instant the attempt resolves — when the
`payment.authorized` / `payment.failed` webhook fires. That is a real operating
point, not a convenient one: you cannot un-send an attempt, but at that instant
you can still refuse the next one, freeze the identity, hold the payout, or start
assembling chargeback evidence.

So this row's own `error_reason` is a feature (known at the decision point);
its capture, refunds and disputes are not (they are in its future).

### Stage 3 — Masked-feature pretraining

`kavach/model/encoder.py`, `kavach/model/pretrain.py`

Each of the 42 fields becomes **its own token**, the way words are tokens in a
sentence:

- **Categorical** fields (17) get an embedding vector.
- **Numerical** fields (25) get a learned per-field affine on their quantile
  position: `token_j = quantile_pos * w_j + b_j`. That is the FT-Transformer
  construction, and it matters because it puts a numeric field in the same
  d-dimensional space as a categorical one, so attention can relate
  `cust_distinct_cards_24h` directly to `method`.

Then the objective:

> Hide a random field. Reconstruct it from the other 41.

Hide `method` and the model must infer "UPI" from the amount, the hour, the
error reason and the customer's history. To do that it has to learn how payment
fields relate to each other. **No fraud label is involved at any point.**

| | |
|---|---|
| Architecture | 4 layers, d_model 64, 4 heads, d_ff 128, pre-norm |
| Parameters | 149,376 |
| Masking | 15% of fields, BERT-style 80/10/10 |
| Objective | cross-entropy per field (numerics predicted as quantile bins) |
| Training | 12 epochs, AdamW, cosine schedule, 750s on CPU |
| Val loss | 0.875 → **0.614** |
| Output | `[CLS]` (64) ++ mean-pooled fields (64) = **128-dim embedding** |

Three details worth being able to explain:

- **80/10/10 corruption.** If masked positions were always `[MASK]`, the encoder
  would only learn useful representations at masked positions — and at inference
  nothing is masked, so the embeddings would be off-distribution. 10% get a
  random in-domain value and 10% are left untouched but still scored.
- **Numerics are predicted as bins, not floats.** With an MSE head,
  `cust_amount_sum_24h` (six orders of magnitude) would supply most of the
  gradient. Binned cross-entropy puts every field's loss on a comparable scale.
- **Early stopping uses validation reconstruction loss** — still no labels. The
  encoder is selected without any label entering the process.

### Stage 4 — Freeze, then probe

`kavach/model/embed.py`, `kavach/probes/probe.py`

The encoder is loaded with `requires_grad_(False)` and never touched again.
Every row becomes 128 numbers, cached by payment id.

Each risk task is then `LogisticRegression.fit` over that matrix. **All five
probes fitted in 2.95 seconds combined.**

Linear on purpose, and this is the part people push back on:

1. **It is the experiment.** The claim is that the *encoder* learned a
   representation in which risk classes are separable. A linear probe tests that
   claim. A gradient-boosted tree would score higher and prove nothing, because a
   strong head can rescue a weak representation.
2. **Speed is the demo.** Fitting on stage has to take seconds, reliably.
3. **Explanations are exact.** For a linear model the contribution of each
   dimension is weight × value — no sampling, no variance between runs.

### Stage 5 — Threshold and cost

`kavach/eval/metrics.py`

A score is not a decision. The operating threshold is chosen by sweeping
**measured rupee cost on validation**, subject to a per-task precision floor,
then applied to test unchanged. The test split is scored exactly once, after
everything is frozen.

### Stage 6 — The audit trail

`kavach/explain/audit.py` — 57ms per decision

See [the audit trail section](#why-was-this-flagged--the-audit-trail).

---

## Follow one transaction end to end

A card-testing attempt: ₹2, 3am, a card never seen before.

| step | what happens |
|---|---|
| **1. Gateway** | Emits `payment.failed` with `error_reason: invalid_cvv`, `error_source: customer`, signed with HMAC-SHA256 |
| **2. Receiver** | Verifies signature over raw bytes, dedupes on `(event, pay_id)`, appends to `events.jsonl` |
| **3. Featuriser** | Reads running state *before* updating it: `cust_distinct_cards_24h: 16`, `cust_secs_since_prev: 8.0`, `log_amount: 0.69` (0th pct) |
| **4. Encoder** | 42 field tokens → 4 transformer layers → 128-dim embedding |
| **5. Probe** | `card_testing` scores **0.9999** vs threshold 0.9217 → **FLAGGED** |
| **6. Explainer** | Masks each field, re-scores: `+2.15 log_amount (0th pct)`, `+1.88 cust_amount_sum_24h (4th pct)`, `+1.10 error_code` |
| **7. Action** | Block the next attempt from this identity, hold the payout, log the reason |

Total added latency at decision time: one encoder forward pass plus a dot
product. The explanation costs 43 forward passes in a single batch — 57ms — and
only runs when a human asks.

---

## Where the data comes from

Two ways to fill `events.jsonl`, and **the receiver is identical for both**:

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

### The traffic being simulated

`kavach/ingest/population.py` defines a population of 4,000 customers over a
60-day window — UPI-dominant method mix (55%), per-rail decline rates, an Indian
diurnal curve with a lunch and a late-evening hump, log-normal basket sizes per
merchant category, and per-customer behavioural knobs (retry appetite, refund
propensity, card pool).

`kavach/ingest/scenarios.py` then injects five loss patterns as *episodes*:

| pattern | shape | rows/episode |
|---|---|---|
| `card_testing` | one actor, 18–55 cards, ₹1–₹50, seconds apart | ~36 |
| `upi_retry_storm` | 14–60 collect attempts, same amount, one identity | ~30 |
| `refund_abuse` | 4–11 high-value orders, 82% refunded within days | ~7 |
| `chargeback_fraud` | clean capture, then a `fraudulent` dispute 5–28 days later | ~2 |
| `velocity_fraud` | dormant identity, new card, odd hour, escalating amounts | ~9 |

Calibrated to **~3.2% attack rows and ~0.6% disputes** — the order of magnitude a
real merchant sees. This matters: an untuned generator produces a 30% attack
rate, at which a mediocre model posts 0.95 precision and the number is
worthless.

---

## The feature set

42 features. Nothing here requires anything the webhook stream does not carry.

**Intrinsic (from the payment entity)** — `log_amount`, `method`,
`card_network`, `card_type`, `card_issuer`, `bank`, `wallet`, `international`,
`category`, `city`, `hour_ist`, `dow_ist`

**This attempt's own resolution** — `attempt_failed`, `error_reason`,
`error_source`, `error_step`, `error_code`

**Identity velocity (point-in-time)** — `cust_txn_1h/24h/7d`, `cust_fail_24h`,
`cust_fail_ratio_24h`, `cust_distinct_cards_24h/7d`,
`cust_distinct_methods_24h`, `cust_amount_sum_24h`, `cust_amount_z`,
`cust_secs_since_prev`, `cust_age_secs`, `cust_is_first_txn`,
`cust_same_amount_streak`, `cust_lifetime_txn`, `cust_lifetime_fail_ratio`

**Prior refund/dispute history** — `cust_refund_30d`, `cust_refund_ratio_30d`,
`cust_refund_amt_30d`, `cust_dispute_prior`

**Instrument** — `card_txn_7d`, `card_distinct_cust_7d`

**Order** — `order_attempt_idx`

**Platform context** — `global_txn_5m`, `global_fail_ratio_5m`

That last pair earns its place: a spike in the merchant-wide failure rate usually
means an issuer or a rail is down. Without it, the probe learns to flag every
customer caught in an outage, and the false-positive bill in production lands
exactly during incidents.

**PII:** email and contact are hashed to 8-byte digests before they touch the
parquet. Identity is only ever needed as a join key.

---

## Not leaking is the hard part

Three independent mechanisms, because this is where hackathon metrics usually
turn out to be fiction:

**1. A hard decision point.** Strictly prior events, plus this event's own
payload — enforced structurally by the single forward pass, not by care.

**2. The split is a cut in time, not a shuffle.** Velocity features look
backwards, so a random split scores the model on rows whose features summarise
its own training data. Attacks are also bursts — split a 36-row card-testing
episode at random and the model memorises half and is tested on the other half.
Additionally, any episode straddling a boundary is moved **entirely** into the
later split.

```
train   20,837 rows  2026-06-25 .. 2026-07-31   attack rows 738 (3.54%)
val      5,206 rows  2026-07-28 .. 2026-08-09   attack rows 259 (4.98%)
test     8,700 rows  2026-08-05 .. 2026-08-24   attack rows 117 (1.34%)
cuts at 2026-07-31 12:14 and 2026-08-09 09:09
22 rows promoted to a later split to keep attack episodes whole
```

Zero episodes are shared between any two splits. The 22 promoted rows are why
`val` reaches back before its cut — the conservative direction, since those rows
were *removed* from training.

**3. The test split is touched once.** The schema (vocabularies, quantile edges)
is fitted on train only — refitting on everything would put the test window's
value distribution into the quantile edges, which is the quiet version of the
leak everyone gets caught on. Pretraining runs on train only. Thresholds are
chosen on validation.

`tests/test_leakage.py` asserts all of it, including the two that matter most:

```python
def test_a_refund_does_not_leak_into_the_payment_it_refunds():
    assert row["y_refunded"] == 1          # recorded as a target
    assert row["cust_refund_30d"] == 0     # never as a feature on its own row

def test_prior_refunds_do_reach_a_later_payment():
    assert df.iloc[1]["cust_refund_30d"] == 1   # ...but it IS history later
```

```bash
make test    # 29 tests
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

Three findings worth stating before anyone asks:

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
card testing from a single identity produces 20–50 distinct cards in minutes,
which nothing benign does — so the class is genuinely easy, and the generator
makes it slightly easier still. Benign customers in this dataset *do* switch and
add cards mid-checkout after a decline (that hard negative is deliberate: 42%
switch card, 16% add a new one), but a distributed attacker rotating burner
identities would defeat the per-identity card-velocity signal entirely. The
0.913 precision is real; it is not evidence the system would catch a competent
attacker.

---

## Does the encoder earn its place?

This is the experiment an earlier version of this README named as its **largest
gap**, and the first thing a panel would ask for. It is now run, committed to
`artifacts/ablation.json`, and rendered on the console's **Model & data** page —
whether or not the answer flatters the architecture.

Three heads. The same splits, the same labels, the same threshold procedure, the
same cost model. **One thing changes: what the head sees.**

| arm | input |
|---|---|
| `encoder_probe` | logistic regression on the 128-dim frozen embedding — what ships |
| `raw_linear` | the *same* logistic regression on the 42 raw fields, one-hot + quantile encoded with the *identical* schema — the transformer deleted, nothing else changed |
| `raw_gbm` | histogram gradient boosting on that same raw matrix — a separate model per task, retrained from scratch |

### PR-AUC and precision on the held-out window

Bold marks the winning arm in each row.

| task | encoder | raw linear | raw GBM | P (enc) | P (raw) | P (GBM) |
|---|---|---|---|---|---|---|
| `card_testing` | 0.992 | 0.998 | **1.000** | 0.913 | 1.000 | 1.000 |
| `upi_retry_storm` | 0.815 | 0.659 | **0.936** | 0.771 | 0.543 | 0.867 |
| `velocity_fraud` | 0.837 | 0.850 | **0.966** | 0.583 | 0.500 | 0.700 |
| `dispute_risk` | 0.298 | 0.160 | **0.605** | 0.157 | 0.123 | 0.344 |
| `fraud_any` | 0.601 | 0.542 | **0.910** | 0.309 | 0.375 | 0.756 |
| **mean** | 0.709 | 0.642 | **0.883** | | | |

### What this actually says

**The transformer is doing something.** Delete it and run the identical model on
the identical features, and PR-AUC drops from
0.709 to 0.642 —
the encoder wins on 3 of 5
tasks, and on `upi_retry_storm` and `dispute_risk` the gap is large. The frozen
representation is not decoration.

**And a gradient-boosted tree beats both, on every task.** Mean PR-AUC
0.883 against 0.709.
On accuracy alone, for *this dataset at this scale*, a GBM on the raw features is
the better answer. That is stated here in the README, printed by the tool, and
shown on the console page rather than left for someone to find.

**So what is the architecture buying?** Not accuracy — marginal cost. Read the
same table as an operations question:

| | frozen encoder + probes | gradient boosting |
|---|---|---|
| models to maintain | 1 encoder + 5 linear heads | 5 independent models |
| total fitting time | **2.83s** | 16.14s |
| a brand-new risk type costs | **one `fit` over embeddings already in memory (~1s)** | a full retrain |
| explanation | exact — the head is linear in fixed inputs | approximate, per model |
| shared signal across tasks | yes, by construction | none |

That is the trade this project makes, and it is the honest form of the Vulcan
argument: *one shared representation, cheap heads, no retraining from scratch* —
not *this beats gradient boosting*. At 4 billion payments the accuracy column
probably reads differently; at 34,743 it reads like this, and saying so is worth
more than a table that only shows the arm that wins.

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

Thresholds minimise *measured* cost on validation, subject to a per-task
precision floor — because a cost-optimal threshold that alerts on 8% of traffic
is arithmetically correct and operationally unshippable. `sensitivity()` reports
how far the recommendation moves across a 10× swing in the FP assumption; if it
barely moves, the assumption is not load-bearing.

The demo plots cost against **share of traffic flagged**, not raw threshold. Good
probes have bimodal scores, so on a threshold axis every interesting point is
crushed into the first pixel. Alert rate is also the axis an ops team actually
reasons about: *if I flag 1% of traffic, what does it cost me?*

---

## Why was this flagged — the audit trail

The track requires a traceable reason for every flagged decision. Embedding
dimensions are not reasons, so attribution is pushed back onto transaction
fields.

Every SHAP variant must answer one question: *what do you replace a feature with
to see what happens without it?* KernelSHAP substitutes values from a background
set, which builds transactions that could not exist — a UPI payment carrying a
card network, a first-ever attempt with a 40-transaction history. Model
behaviour on impossible inputs is not evidence about real ones.

This encoder does not need the guess. It was **pretrained with a `[MASK]` token
standing in for a missing field**, on this exact distribution. So "what does the
model think if it does not know the method?" has a learned, in-distribution
answer:

```
contribution_j = logit(score(row)) − logit(score(row with field j masked))
```

In **log-odds**, not probability: a flagged row often sits at 0.9999 where the
sigmoid is flat, and every attribution would otherwise round to nothing.

One batched forward pass per explanation (43 rows), **57ms**, live in the UI.

```
pay_xQolz49ERbdIWv  [card_testing]  score 0.9999 vs threshold 0.9217  ->  FLAGGED
    +2.1490  log_amount = 0.69                (0th percentile - low)
    +1.8753  cust_amount_sum_24h = 24000.0    (4th percentile - low)
    +1.0961  error_code = BAD_REQUEST_ERROR   (11.86% of training traffic)
```

`shap_crosscheck()` runs real KernelSHAP over the same function and reports rank
agreement, so the shortcut is verified rather than asserted:

```bash
python scripts/shap_crosscheck.py --probe fraud_any --rows 20
```

**Stated limitation:** these are occlusion attributions, not Shapley values. They
do not satisfy Shapley additivity, and correlated fields share credit rather
than splitting it exactly.

---

## Honesty: real, synthetic, assumed

This section exists because the track asks for honest metrics, and because every
one of these is a question the panel should ask.

**The traffic is synthetic.** Offline, every payment comes from the local
gateway. Entity shapes, field vocabularies, the error taxonomy
(`error_reason` / `error_source` / `error_step`) and the webhook envelope are
modelled on Razorpay's documented ones. The *distributions* are modelling
choices, all in `kavach/ingest/population.py` so they can be argued with in one
place.

**Attack positives are ground truth by construction.** We know which rows are
card testing because we generated them. `data/raw/labels.jsonl` is written by
the traffic driver and kept **physically separate** from the webhook stream —
the featuriser reads only the stream, so no label can become a feature. Enforced
by tests, not by care.

**Only `verified=True` instruments are claimed as Razorpay-documented.** See
`kavach/ingest/test_instruments.py`. The published test cards and VPAs we are
confident about are marked as such; the rest are placeholders, and nothing in
the pipeline depends on them.

**The cost model is an assumption**, stated and parameterised.

**What this is not.** It is not evidence the model works on Razorpay's real
traffic. It is evidence that the *architecture* — pretrain unlabelled, freeze,
probe — separates these classes in a representation learned without labels, and
that a new task costs a second rather than a retrain.

---

## Defense-only

The track disqualifies offense-capable work. The boundary is explicit and
checkable, documented at the top of `kavach/ingest/scenarios.py`:

- **No real card numbers anywhere.** Cards are metadata only — network, type,
  issuer, a random `last4` — exactly what Razorpay's payment entity exposes to a
  merchant. No PAN, no BIN table, no card-number generator, nothing that would
  pass a Luhn check.
- **Every request goes to `127.0.0.1`.** No code path points an attack scenario
  at a real acquirer.
- **The output is training rows.** The product built on them is a detector.

Generating labelled attack examples in a sandbox is what every fraud team does to
get positives. If any of the three statements above stops being true, the change
is out of scope for this project.

---

## Design decisions and why

| decision | alternative | why this one |
|---|---|---|
| One token per field | one vector per transaction | Masked-field reconstruction needs each field to have a position attention can read and write |
| Linear probes | GBM / MLP head | Tests the *encoder*; a strong head would confound the experiment |
| Quantile-position inputs | z-scoring | Robust to six-order-of-magnitude tails with zero per-column tuning |
| Binned CE for numerics | MSE regression | Comparable loss scale across heterogeneous fields |
| Pre-norm blocks | post-norm | Stable at 4 layers without a warmup schedule |
| `[CLS]` ++ mean-pool | `[CLS]` alone | Mean-pool keeps field detail a *linear* probe can still use |
| Pretrain on train split only | pretrain on all unlabelled rows | Defensible in the literature, but "held out" then needs an explanation |
| Time split | random split | Velocity features look backwards; attacks are bursts |
| Episode promotion | split episodes | Training must never contain a row from a test episode |
| Threshold on validation | threshold on test | Otherwise reported precision is a best case, not an estimate |
| Masked-field attribution | KernelSHAP | The `[MASK]` baseline is *learned*, not assumed — and 100× faster |
| Log-odds attribution | probability delta | Flagged rows saturate the sigmoid |
| Cost vs alert rate | cost vs threshold | Bimodal scores make the threshold axis unreadable |

---

## Questions a panel will ask

**"How do you know it isn't leaking?"**
Three mechanisms — point-in-time rule enforced by pass ordering, time split with
episode integrity, test touched once. Plus `tests/test_leakage.py`, which asserts
a refund does not appear in the features of the payment it refunds while it *does*
appear for that identity's next payment.

**"Why is `card_testing` 0.913? That looks too good."**
Because the class is genuinely easy — 20–50 distinct cards in minutes is
something no benign customer produces. I added benign card-switching after
declines as hard negatives. A distributed attacker rotating burner identities
would defeat the signal, and this dataset does not contain one.

**"`dispute_risk` precision is 0.157 — isn't that broken?"**
It is **74× better than chance** at a 0.40% base rate. Read PR-AUC against the
base rate, not against 1.0. Predicting a dispute at authorisation time means
predicting an event that does not exist for another 5–28 days.

**"Why linear probes? You'd score higher with XGBoost."**
You would, and I measured exactly how much: mean PR-AUC 0.883 against 0.709
across the five tasks. But a model with capacity of its own would confound the
experiment — a strong head can rescue a weak representation, and the result would
say nothing about the encoder. Linear is what makes the probe a *measurement* of
the representation rather than a competitor to it. It also makes the audit trail
exact rather than approximate, and fits in under a second on stage.

**"Why not just train one model per task?"**
That is the thing being replaced. Watch: `refund_abuse` has no probe on disk, and
one trains in about a second, in the browser, on embeddings already in memory. Do
that five more times and the encoder still has not been touched.

**"Is the encoder actually doing anything, or is it the features?"**
The right question, and it is now [measured rather than
asserted](#does-the-encoder-earn-its-place). Delete the transformer and run the
identical logistic regression on the identical features: mean PR-AUC falls from
0.709 to 0.642, and the encoder wins on 3 of 5 tasks. So yes, it is doing
something — and the same experiment says a gradient-boosted tree beats both on
every task, which is on the results page of the console rather than buried here.

**"Then why ship the encoder instead of the GBM?"**
Because accuracy is not the only column. The GBM row is five independent models,
each retrained from scratch, 16.1s of fitting, no shared signal and no path to a
new risk type faster than a full retrain. The encoder row is one model fitted
once, 2.8s for all five heads, and a new detector for the price of a dot product.
At this scale the GBM wins on accuracy; the architecture is a bet that the
marginal-cost column matters more as the number of risk questions grows — which
is the same bet Vulcan is making at 4 billion payments. If the panel's answer is
"for one merchant and five tasks, use the tree", that is a defensible answer and
I would not argue with it.

**"Your analyst moved a threshold. Did that change your reported numbers?"**
No, and that is enforced rather than promised. A threshold override lives in the
console's own store and changes what the queue shows; `probe_report.json` is
never written by the UI, and anything the console recomputes is labelled as
recomputed on screen. There is a test asserting every displayed metric still
equals the committed file.

---

## Engineering notes

Things that broke and how they were fixed — included because a panel asking
about production-readiness will ask about exactly this class of problem.

**Throughput collapse from connection churn.** The gateway created a fresh
`httpx.AsyncClient` per webhook delivery. On Windows every closed socket sits in
`TIME_WAIT` for two minutes, so throughput started acceptable and then collapsed
as the ephemeral port range filled. One shared client for the process lifetime:
**~1 payment/sec → ~57/sec**.

**File reopen per event.** The receiver reopened `events.jsonl` on every webhook.
Held open for the process lifetime instead.

**Block-buffered stdout.** Python buffers a piped stdout, so a 12-minute
pretraining run printed nothing and then everything at once — indistinguishable
from a hang. `stream_progress()` line-buffers every CLI entry point.

**cp1252 crash on the rupee sign.** A piped stdout on Windows defaults to the
ANSI codepage, which cannot encode `₹`. Every cost line carries one, so the run
died on a `print` *after* doing all the work. Same fix forces UTF-8.

**PR-AUC recomputed 200× inside the threshold sweep.** Threshold-independent, so
pure waste — and it blew the live demo's latency budget. `with_auc=False` inside
sweeps.

**Episodes spanning the whole window.** `chargeback_fraud` picked a random day
*per payment* rather than per episode, so one "episode" spanned two months and
episode-promotion dragged day-3 payments into the test split. Not a leak — those
rows left training — but it broke the clean "train is strictly before test"
story. Episodes are now temporally coherent.

**A framework that sanitises your output is a framework you cannot verify.** The
first version of this UI was Streamlit. Its architecture diagram never rendered:
both `st.html` and `st.markdown(unsafe_allow_html=True)` sanitise their input and
silently drop `<defs>` and `<marker>`, so the arrowheads vanished and, in this
figure's case, the whole SVG did. It failed *quietly* — the page rendered, just
with a blank space where the diagram should be.

The part worth dwelling on is what happened next. The verification pass *reported
the figure as missing*, but only because the assertion happened to look for a
`role="img"` attribute the sanitiser had also stripped. A check that looked for
the SVG a different way would have passed while the figure was still invisible.
Assertions that can pass for the wrong reason are worse than no assertions — and
the console's verification driver is written against that lesson: it scans
rendered text for `[object Object]`, `undefined`, `NaN` and stray `null` on every
page, which is a check that cannot pass by accident. It caught two real render
bugs the same day it was written.

**`Element.append` stringifies `null`.** Both of those bugs were the same
mistake. `h('div', {}, cond ? x : null)` is fine — the builder filters. But
`someNode.append(cond ? x : null)` renders the literal text `null` onto the page,
and `someNode.append(rows.map(...))` renders `[object HTMLDivElement],...`,
because the native DOM API stringifies anything that is not a `Node`. Both were
invisible in code review and obvious the moment something scanned the rendered
text. `add()` in `core.js` is the guarded version, and the debris scan is what
keeps it honest.

---

## The console

```bash
make console        # → http://127.0.0.1:8500
```

Not a slide deck with tabs — a tool. The question it is built around is the one a
risk analyst actually has: *there are 363 alerts in my queue this morning; which
ones are real, why, and what do I do about them?* Everything else on the pitch —
the frozen encoder, the cost curve, the live-training moment — is reachable from
that question rather than presented instead of it.

Everything runs off local artifacts. **No network calls anywhere**, so nothing in
the demo can fail because a venue's wifi did.

### Review queue

The work surface. Every payment the detectors scored, filterable by detector, risk
band, case status, method, amount and window, and searchable by payment, order or
identity id.

Ranked by **score ÷ that detector's own threshold**, not raw score. Thresholds
span 0.72 to 0.98 across the five detectors, so a raw-score ranking would hand the
top of the queue to whichever detector happens to sit lowest, regardless of
whether its alerts mattered.

Each row carries the two or three signals that make it scannable — `16 cards/24h`,
`21s apart`, `82% refunded` — so most triage decisions never need the case view at
all. Select rows and block, allow or escalate them in one action.

The KPI strip is deliberately worded as exposure, not savings: **value sitting in
undecided alerts**. Until a case is worked, nothing has been prevented, and a
dashboard that says otherwise is lying to its operator.

### One case

Click any row. The case view answers four questions in the order they get asked:

**What is this?** Amount, method, outcome, identity, and the ground-truth label
kept visually separate from everything the model saw — because a live deployment
would not have that column.

**Why did it fire?** The masked-field audit trail, computed on request against the
real encoder, with the cost shown on screen: *43 encoder passes in one batch ·
94 ms*. Ranked log-odds contributions, each with its rarity context
(`0th percentile — low`, `11.86% of training traffic`). Switch detectors and it
recomputes — the same payment explained under `card_testing` and under
`dispute_risk` are different explanations, and being able to show that is the
point.

**What else has this identity done?** The surrounding attempts in time order with
the decision-time row marked. `cust_distinct_cards_24h: 16` is a number; sixteen
₹5 attempts thirty seconds apart is an argument.

**What do I do?** Block, allow or escalate, with a note. Written to SQLite,
append-only — a reopen adds an entry rather than deleting the first one, because
"who cleared this and why" is what an audit asks six weeks later. Decisions
survive a restart.

Behind tabs: the 42 point-in-time features, the **actual signed webhook envelopes**
the receiver stored (HMAC state included, when `events.jsonl` is present), and the
six-step pipeline walkthrough — gateway → receiver → featuriser → encoder → probe
→ audit trail — for the panelist who tunes out at "masked-feature pretraining".

### Detectors

Held-out metrics per detector, read from `artifacts/probe_report.json` — the same
file this README's results table is generated from, never recomputed. The sidebar
carries a live consistency check that says so, and warns if the two ever diverge.

Cost-vs-alert-rate is the centrepiece, not the table. Scores are bimodal, so a
threshold axis crushes every interesting point into the first pixel; alert rate is
also the axis an ops team reasons in. A dashed line marks where the detector
actually operates.

Two controls that make this a tool rather than a report:

- **The cost model is a slider.** The false-positive assumption — 15% of amount —
  is an assumption, so it is a parameter. Drag it and the curve is recomputed on
  the held-out window. The honest answer to *"what if a blocked customer costs you
  more than that"* is a redrawn curve, not a shrug.
- **The operating point is draggable, and applying it is real.** Move the
  threshold, watch precision, recall, alert rate and rupee cost recompute, then
  apply it — and the review queue starts using your number. What it deliberately
  does **not** touch is `probe_report.json`. The published result keeps meaning
  what it meant; the UI shows both numbers side by side whenever they differ, and
  anything recomputed is labelled as recomputed.

When a detector's test precision falls meaningfully below what it reached on
validation, the page **says so in a warning box** rather than leaving it in a
table for someone to notice. `dispute_risk` triggers it — 41.8% on validation,
15.7% on test — and so does `fraud_any`.

### Train a detector

The demo moment. Three ways to define a task:

- **Held-out risk type** — `refund_abuse` / `refund_incoming`, which ship with no
  probe on disk (check `artifacts/probes/`)
- **Paste labelled rows** — paste payment ids you consider risky and get a
  few-shot detector, with a **one-click pre-baked example** as the fallback if a
  paste goes wrong mid-demo
- **Custom definition** — a pandas query over `y_` columns only. A definition
  written in terms of a *feature* is rejected with a readable reason rather than
  silently accepted, because that would make the resulting score circular

Press the button and a real `LogisticRegression` is fitted on the frozen
embeddings and scored — **~1.0s**, measured server-side and shown on screen, not
narrated from memory. Then the result, in full: ROC-AUC and PR-AUC lift beside
precision and recall (at a 0.2% base rate, precision alone makes a working
detector look broken), the positive counts in each split, and the top rows it
surfaced with ground truth attached so the result can be checked rather than
taken on trust.

Then **Deploy to the queue**, and the detector the panel just named starts
producing alerts alongside the shipped five. Its metrics are deliberately *not*
written into `probe_report.json` — that file is the committed record behind this
README's table, and a probe fitted thirty seconds ago has no business in it. The
five committed probes are guarded against deletion for the same reason.

Results are keyed by task name, so navigating away and back never loses one that
was already on screen.

### Model & data

The evidence page: the architecture as a rendered figure, the masked-feature
pretraining curve, per-field reconstruction loss (a readout of the *pretraining*
objective — no label involved), the time split with its promoted-episode count,
and [the ablation](#does-the-encoder-earn-its-place), including the arm that beats
this architecture.

### Built for a live room

- **Warm before the first click.** The encoder, the embedding cache and every
  probe load once at process start, behind a visible progress bar that names what
  it is doing. A fresh clone rebuilds the 17MB embedding cache in ~12s — explained
  on screen, not a frozen page.
- **Nothing fails with a stack trace.** Every panel that can fail is wrapped and
  fails to a readable message with a way forward.
- **Keyboard.** `/` focuses search, `g q` / `g d` / `g t` / `g m` / `g l` jump
  between pages, `Esc` returns to the queue from a case.
- **Light and dark**, switched in the header and remembered.
- **No network, no build step, no CDN.** Plain HTML, CSS and JS. It opens with the
  network unplugged, which is a test in the suite rather than a claim.

---

## Verification

The console was verified by driving the real thing in headless Chrome over the
DevTools protocol — every route, every case tab, the decision flow, the threshold
slider, deploy and undeploy — not by assertion. The driver is a dev-only script
and is deliberately *not* in `requirements.txt`.

- **40/40 interaction checks pass · 0 console errors, 0 exceptions**
- Every route renders; the queue, detector, model and log pages are each scanned
  for `[object Object]`, `undefined`, `NaN` and stray `null` leaking into
  rendered text — a check that caught two real render bugs
- Audit trail computed in-browser in **87–97 ms** (43 encoder passes, one batch)
- Threshold slider recomputes precision, recall and cost on the held-out window;
  applying it changes the queue and leaves `probe_report.json` untouched
- "Train the probe" clicked in-browser → **1.04s** on screen for the held-out
  task, then deployed to the queue and removed again
- A decision recorded in the browser appears in the case log and survives a
  process restart
- `dispute_risk` and `fraud_any` both raise the val→test precision warning
- Fresh-clone path tested against a missing embedding cache: **15.5s** to rebuild
  all 34,743 embeddings from the committed encoder (13.9s to embed, 1.6s to write
  the 16.9MB cache), behind the warm-up progress bar
- **57/57 tests pass** (`pytest`), including 21 that boot the real API against the
  real artifacts

The test suite asserts the two properties the demo depends on and a reader cannot
check by eye:

- **Every API response is strictly valid JSON.** `json.dumps` emits bare `NaN` for
  a float nan, which `JSON.parse` rejects — and rare-class metrics produce nan
  routinely. This is the single most likely way for a page to go blank in front of
  an audience.
- **Every reported metric equals `probe_report.json`.** If a number on a screen
  ever drifts from a number in this document, the suite fails.

---

## Limitations and what I would do next

Honest gaps, in the order I would close them:

1. **A gradient-boosted tree is more accurate than this, on every task.**
   [Measured, not conceded](#does-the-encoder-earn-its-place) — mean PR-AUC 0.883
   against 0.709. The architecture's case is marginal cost and a shared
   representation, not accuracy at this scale. The experiment I would run next is
   whether the gap closes with more pretraining: validation loss was still falling
   at the last epoch, so the encoder is under-trained, and that is the cheapest
   available improvement to every probe at once.
2. **The traffic is synthetic.** Free Test Mode keys would let the benign
   background come from real Razorpay test traffic, with synthetic positives
   injected on top.
3. **No distributed card-testing variant.** An attacker rotating burner
   identities defeats per-identity card velocity. The fix is a scenario where one
   episode spans many identities; the detection signal then has to come from
   card-level and merchant-level context.
4. **Thin validation positives for rare classes.** 26–51 positives makes a noisy
   threshold, and it shows: two detectors lose more than 10 points of precision
   between validation and test. More data, or cross-validated threshold selection.
5. **No drift monitoring.** The encoder is frozen, which is the point — but frozen
   also means it degrades silently as traffic shifts. The console has the pieces
   for it (every payment is scored and stored) and none of the wiring.
6. **The queue replays a captured window; it does not score a live stream.**
   Scoring a webhook as it arrives needs the featuriser's rolling state to run
   incrementally rather than as a batch pass. That is a real piece of work and it
   is not done.
7. **Single merchant.** Every feature is merchant-scoped; cross-merchant signal is
   where a platform like Razorpay would have a real advantage.
8. **Redundant features.** Six fields have near-zero reconstruction loss, meaning
   the encoder learned to read them off the others. A leaner feature set is an
   obvious cheap experiment.

---

## Repo map

```
kavach/
  config.py                  paths, endpoints, secrets — one switch for live vs offline
  ingest/
    signing.py               HMAC-SHA256 over the raw body (Razorpay's scheme)
    entities.py              Razorpay entity + webhook-envelope builders
    test_instruments.py      instruments and failure taxonomy (verified vs placeholder)
    webhook_receiver.py      FastAPI receiver — this is where the dataset comes from
    mock_gateway.py          local Razorpay-shaped gateway (offline path)
    population.py            the synthetic merchant population and its distributions
    scenarios.py             benign traffic + five loss patterns ← defense-only boundary
    drive_traffic.py         executes a timeline, writes ground truth separately
    capture.py               one command: gateway + receiver + driver
  data/
    featurize.py             webhook stream → point-in-time feature rows
    splits.py                time-based split with whole-episode integrity
  model/
    schema.py                categorical vocabs + numeric quantile edges (train only)
    encoder.py               field-token transformer, masked-feature objective
    pretrain.py              pretrain, early-stop on val reconstruction, freeze
    embed.py                 frozen encoder → embeddings, cached by payment id
  probes/
    tasks.py                 task definitions (and the two held out for the demo)
    probe.py                 logistic probe + registry
    train_all.py             train every built-in probe, report held-out metrics
  eval/
    metrics.py               precision/recall/PR-AUC/lift + the rupee cost model
    ablation.py              frozen encoder vs raw features vs gradient boosting
  explain/audit.py           masked-field attribution + KernelSHAP cross-check
  serve/                     the risk console
    __main__.py              python -m kavach.serve
    state.py                 warm-up: encoder, embeddings, probes, scores, indexes
    store.py                 SQLite — analyst decisions and threshold overrides
    api.py                   JSON API + serves the single-page app
    static/                  no build step, no CDN, no framework
      index.html             the shell
      app.css                design tokens, light and dark
      core.js                DOM helpers, formatting, SVG chart primitives
      queue.js               the review queue
      case.js                one case: verdicts, audit trail, history, decision
      detectors.js           metrics, cost curves, threshold and cost-model controls
      train.js               train a new detector, live
      evidence.js            encoder, ablation, case log
      app.js                 shell, hash router, warm-up screen, shortcuts
tests/
  test_leakage.py            the tests that make the metrics believable
  test_pipeline.py           signing, schema, encoder, masking
  test_explain.py            audit-trail integration tests
  test_ablation.py           the ablation is a like-for-like comparison
  test_serve.py              the console API contract, end to end
scripts/
  run_pipeline.{sh,ps1}      one-shot: capture → featurise → pretrain → probes → ablation
  run_console.{sh,ps1}       start the risk console
  update_readme_results.py   regenerate the results table from probe_report.json
  shap_crosscheck.py         verify the fast explainer against real KernelSHAP
```

---

## Command reference

```bash
# pipeline
python -m kavach.ingest.capture --fresh --customers 4000 --days 60
python -m kavach.data.featurize
python -m kavach.model.pretrain --epochs 12 --d-model 64 --layers 4
python -m kavach.probes.train_all --rebuild-embeddings
python -m kavach.eval.ablation                  # --no-gbm to skip the slow arm

# the console
python -m kavach.serve                          # :8500, loopback only
python -m kavach.serve --port 9000 --reload
scripts/run_console.ps1

# servers, if you want them separately (live Test Mode uses the receiver alone)
scripts/run_receiver.ps1        # :8000, expose this via ngrok
scripts/run_gateway.ps1         # :8001, not used in live mode

# tests and reporting
python -m pytest
python scripts/update_readme_results.py
python scripts/shap_crosscheck.py --probe fraud_any --rows 20
```

Useful flags: `--episode-scale` multiplies attack frequency ·
`--no-precision-floor` picks thresholds on cost alone · `--seed` for
reproducibility (default `20260905`, the application deadline).

The console writes analyst decisions and threshold overrides to
`data/decisions.db`. It is gitignored — local operator state, not a committed
result. Delete it, or use **Clear the log** on the case-log page, for a clean run.

---

## Stack

PyTorch (CPU) · scikit-learn · FastAPI · Faker · SHAP · pandas / pyarrow ·
SQLite · vanilla HTML/CSS/JS. Everything free and open source; no paid API,
model, or infrastructure anywhere in the stack, and no runtime dependency the
console has to fetch from a network.
