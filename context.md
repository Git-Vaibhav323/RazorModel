# Project context

## What this is

A submission for the Razorpay AI Buildathon (student build-first hiring funnel for a
paid AI Builder Intern role, ₹75,000/month, 6 or 12 months, in-person Bangalore).
Application deadline: September 5, 2026. Selection is: build a working project on a
chosen track → public GitHub repo → 5-minute pitch → architecture walkthrough with a
panel of Razorpay engineers. No resume screen. The panel round tests whether I can
defend every technical decision, not whether the demo looks polished.

Track chosen: **AI Risk Manager** — "build a working detector, verifier, or
auto-responder for one class of loss, with measured precision and recall on a
held-out test set." Bar to hit: honest metrics including false-positive cost,
strictly defense-only, nothing offense-capable.

## The core idea, in one paragraph

Right before this buildathon, Razorpay launched Vulcan — a transformer trained on
~4B payments that replaced separate per-problem ML models (fraud, routing, risk)
with one shared model that keeps learning from every signal without retraining from
scratch for each new problem. This project applies that same principle at hackathon
scale: pretrain a small encoder on transaction data with no labels (masked-feature
modeling), freeze it, then solve every actual risk task — fraud spikes, return-risk
scoring, chargeback response — with a tiny probe trained on top of the frozen
embeddings. The live demo proves the "no retraining from scratch" claim: the panel
names a new risk type, a probe gets trained on the spot on frozen embeddings.

Vulcan is cited once, early, as justification for the architecture choice. It is
never used as a scale comparison — this project is scored against the track's own
bar, not against Razorpay's production model.

## Where the data comes from — this is the differentiator

Not a public dataset. The training signal is pulled from Razorpay's own free Test
Mode surface, because the judging panel is Razorpay engineers:

- Orders + Payments API (test mode) — scripted test transactions using Razorpay's
  documented test cards/VPAs (each simulates a specific outcome: insufficient
  funds, bank declined, expired card, network error, success)
- Webhooks — `payment.authorized`, `payment.failed`, `payment.captured`,
  `order.paid`, `refund.created` — this webhook stream IS the dataset
- Subscriptions test mode's "Charge this now" dashboard action, for generating
  recurring-failure variety
- Disputes webhooks, for the real chargeback event shape

Everything above is free — test mode uses a dummy balance, no real money involved
anywhere in this project.

## Hard constraints — do not violate these

- No paid APIs, no paid infra, no paid model access, anywhere in the stack.
- Nothing offense-capable — this is defense-only per the track's own disqualification
  rule. Don't build anything that could be read as attack tooling even as an example
  or a test.
- Every metric shown in the demo or pitch has to be a real number off a held-out
  test batch — no cherry-picked single example presented as a result.
- Every flagged decision needs a traceable reason (the SHAP-based audit trail) — this
  is a named requirement of the track, not a nice-to-have.

## Stack

- PyTorch — small encoder, masked-feature pretraining, CPU is fine at this scale
- scikit-learn — the task probes (logistic regression / single linear layer),
  deliberately simple and fast to train
- Faker — synthetic data to fill gaps real test-mode traffic won't produce on its
  own (COD refund abuse patterns, UPI retry storms)
- SHAP — per-decision explanation, feeds the audit trail requirement
- Streamlit — the demo UI, including the live "train a new probe on the spot" panel
- FastAPI + ngrok — webhook receiver during development
- Hugging Face Spaces (free tier) — optional deployment target

## Current status

Concept and architecture are settled (see build-prompt.md in the same root for the
full brief). Not yet started: webhook receiver, test-transaction generator, encoder
pretraining, probes, Streamlit demo — in that order.

## How to work with me on this

- Default to the simplest version that still proves the "no retraining from
  scratch" point live — this is a hackathon on a deadline, not a production system.
- Ask before making an architecture call that isn't already settled above; don't
  ask about things already decided here.
- I want complete, drop-in files, not partial diffs, when editing code.
- Keep edits concise and iterative rather than rewriting things wholesale each pass.
- I need to be able to explain every decision to a technical panel — so when you
  make a call for me, tell me the one-line reason, because that's what gets asked
  back to me in the room.
