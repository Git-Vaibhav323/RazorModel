# What I'm building and why

I'm entering the Razorpay AI Buildathon. It's not a normal weekend hackathon — it's a
build-first hiring funnel for a paid AI Builder Intern role. There's no resume screen.
You pick a track, build something real, push it to a public GitHub repo, pitch it in
5 minutes, then walk a panel of Razorpay engineers through your architecture decisions.
Deadline for applications is September 5, 2026. The whole thing gets judged on the build
and how well I can defend it, not on a slide deck.

I'm going with the **AI Risk Manager** track: build a working detector, verifier, or
auto-responder for one class of loss — fraud, returns, or chargebacks — with measured
precision and recall on a held-out test set. The bar they set is explicit: honest
metrics including false-positive cost, strictly defense-only, no offense-capable logic.

Right before this track went live, Razorpay's own team launched something called
Vulcan — a transformer model trained on ~4 billion payments that replaced their old
approach of running one separate ML model per problem (one for fraud, one for
routing, one for risk) with a single shared model that learns from every signal at
once, and — this is the important part — doesn't need to be retrained from scratch
every time a new problem shows up. I want to build the same idea at a scale that
actually fits a hackathon, and prove the "no retraining from scratch" claim live in
front of the panel instead of just saying it.

## The actual idea

A tiny transaction foundation model, built and demoed live:

1. Pretrain a small encoder on raw transaction data using masked-feature modeling —
   mask out a random field of each transaction (amount, method, MCC, hour, retry
   count) and train the model to reconstruct it from the rest. No fraud/chargeback
   labels needed for this step at all.
2. Freeze that encoder once it's trained. It never gets touched again.
3. Every actual task — fraud spike detection, return-risk scoring, chargeback
   evidence response — is solved by a tiny probe (a logistic regression or one-layer
   classifier) trained on top of the frozen embeddings. Seconds to train, not hours.
4. The demo moment that actually sells this: I ask the panel to name a risk type
   that isn't one of my pre-built probes, and I train a new probe live on frozen
   embeddings in front of them — maybe 5-10 seconds — and it works. That's the
   "instead of retraining from scratch" claim, proven on stage.

## Where the training signal comes from

Not a Kaggle CSV. I want this built on Razorpay's own free Test Mode APIs, because
the panel is made up of Razorpay engineers and "we used your own live signal
surface" is a completely different conversation than "we downloaded a public
dataset."

- Orders + Payments API (test mode) — script real test transactions using Razorpay's
  published test cards/VPAs, which deliberately simulate specific outcomes:
  insufficient funds, bank declined, card expired, network error, success.
- Webhooks — subscribe to `payment.authorized`, `payment.failed`, `payment.captured`,
  `order.paid`, `refund.created`. This webhook stream is the actual dataset.
- Subscriptions test mode — the dashboard has a "Charge this now" button to simulate
  recurring charge failures on demand, useful for building out failure-pattern
  variety.
- Disputes webhooks — real chargeback event shape, not a guess at one.

All of this is free. Test mode uses a dummy balance. Zero real money touches
anything.

## Stack constraints — everything has to be free, no paid services

- PyTorch for the encoder and the masked-feature pretraining (small model, runs
  fine on CPU)
- scikit-learn for the probes — deliberately simple, that's the point
- A small Faker-based synthetic generator to fill in India-specific transaction
  patterns the real test-mode traffic won't produce on its own (COD refund abuse,
  UPI retry storms)
- SHAP for a quick "why was this flagged" explanation per decision, to satisfy the
  "honest exception list" / audit trail requirement
- Streamlit for the live UI — including the "type a new label, paste a few rows,
  train a probe live" panel that's the actual demo centerpiece
- ngrok + a small FastAPI receiver to capture the webhook stream during
  development
- Hugging Face Spaces free tier if I want it deployed and not just running locally

## What "good" looks like here

The panel isn't scoring me against Vulcan. Vulcan is the one-sentence justification
for the architecture, not the yardstick. What actually gets scored is the track's
own bar: honest precision/recall/false-positive cost on a held-out batch, a working
demo, and me being able to explain every architectural choice — why this encoder,
why probes instead of full fine-tuning, why Razorpay's own test-mode signals instead
of a public dataset — clearly and specifically, because that's what the panel round
is actually testing.

Help me build this end to end: the webhook receiver and test-transaction generator
first, then the masked-feature pretraining, then the probes, then the Streamlit demo
with the live "new task" moment. Ask me before making an architecture call I haven't
already settled here, and default to the simplest version that still proves the
point on stage.
