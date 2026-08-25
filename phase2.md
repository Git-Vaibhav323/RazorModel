# Phase 2 — turning the Streamlit app into the actual pitch

Phase 1 built the pipeline: webhook capture, featurisation, the frozen masked-feature
encoder, the five committed probes, the cost model, the masked-field audit trail. The
Streamlit app already exists at `kavach/app/streamlit_app.py` and was Playwright-verified
— four tabs render, a probe trains live in-browser, the audit trail renders at 57ms. That
part works. Phase 2 isn't "build a frontend," it's "make the thing that already works
into something a panel actually watches and believes, live, in five minutes."

Stay on Streamlit — no framework switch, no React rewrite. The constraint that matters
here isn't the tech, it's that this has to run reliably on my laptop, on stage, without
network dependency, and recover instantly if I fumble a click.

## The four tabs, and what each one has to do for me in the room

**1. The story tab (opens here, first thing the panel sees)**
Not a wall of text. One paragraph — the "frozen encoder, cheap probes" idea — plus the
architecture diagram as an actual rendered figure, not ASCII art pasted into markdown.
The numbers that matter go here too, big: 149,376-parameter encoder, 5 probes fitted
in 2.95s, audit trail in 57ms. These are the numbers I want the panel's eyes to land on
in the first ten seconds.

**2. Follow one transaction (the walkthrough)**
This is the strongest explainer in the README and it needs to be interactive, not
static prose. Let me pick a transaction (or default to the card-testing example already
in the doc) and step through it: gateway emits → receiver verifies and dedupes →
featuriser reads prior state → encoder embeds → probe scores → explainer attributes.
Each step should visibly light up or expand as I click through it — this is the tab
that makes a non-ML panelist actually get the architecture, so it needs to read cleanly
even to someone who tunes out at "masked-feature pretraining."

**3. Results, honestly**
The precision/recall/PR-AUC/lift table from the README, but the cost-vs-alert-rate
chart is the centerpiece, not the table — that's the one the README specifically says
to use over a raw threshold axis, because scores are bimodal and a threshold axis
crushes the interesting part into one pixel. Let me toggle between probes and watch
the curve change. If a probe's test precision is meaningfully below what it hit on
validation (dispute_risk is the example — 40% on val, 15.7% on test), don't hide that,
show it as the honest story it already is in the README.

**4. Train a new task, live — this is the actual demo moment**
The whole pitch hinges on this tab working flawlessly under pressure. Panel names a
risk type (or I use `refund_abuse` / `refund_incoming`, which the README says are
deliberately held back with no shipped probe). I paste in a handful of labelled rows,
hit train, and within a second a real logistic regression is fitted on the frozen
embeddings and scored. Show the elapsed time on screen — the 0.82s number is the whole
point of the architecture and it needs to be visible, not something I have to narrate
from memory. Show the resulting precision/recall immediately after, even on a tiny
sample, so it's obviously a real model and not a canned animation.

## Things that will actually break a live demo if I don't handle them now

- **Cold start.** The frozen encoder and embedding cache need to already be loaded
  before I walk on stage — cache them with `st.cache_resource` so the first click of
  the session isn't a 12-second rebuild in front of the panel. Add a visible "warming
  up" state on app launch, not a frozen screen.
- **The live-probe panel needs session state**, not a page reload — if I train a new
  task and then click back to the results tab, the newly trained probe should still be
  there when I return, not reset.
- **No network calls during the live segment.** Everything in tabs 2–4 has to run on
  cached local artifacts. If tab 1 pulls anything live from a real Test Mode account,
  that's fine, but it's not allowed to be a dependency for tabs 2–4 to render.
- **A fallback path.** If the live-probe training panel fails for any reason mid-demo
  (bad paste, empty label set, whatever), it needs to fail visibly and gracefully —
  a clear error, not a stack trace on screen — and I need a pre-baked example I can
  fall back to in one click without breaking stride.
- **Numbers on screen should always match the README's committed artifacts** — if the
  UI recomputes something live and gets a slightly different number than what's
  written in the doc, that's a credibility problem in the room. Where possible, read
  from the same committed `probe_report.json` the README table was generated from
  instead of recomputing metrics fresh inside the app.

## What "done" looks like

I should be able to open this app cold, walk a panel through all four tabs without
touching the terminal, train a genuinely new probe live with the elapsed time visible,
and have every number on screen trace back to something real in the repo — not a
mockup, not a hardcoded string standing in for a chart.

Work off the existing `streamlit_app.py` rather than starting over — tell me what's
already there, what's missing against this brief, and build the gap. Ask before
changing anything in the pipeline itself (encoder, probes, featurisation) — phase 2
is frontend only.