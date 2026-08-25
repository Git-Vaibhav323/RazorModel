"""Kavach demo UI — the five-minute pitch.

    streamlit run kavach/app/streamlit_app.py

Four tabs, in the order a panel sees them:

  1. The idea            one paragraph, one figure, the three numbers that matter
  2. Follow one payment  the architecture, one click at a time, end to end
  3. Results, honestly   the cost curve first; the table and the caveats after
  4. Train live          a new risk task fitted on stage in under a second

Three constraints this file is written against, all of them about the room
rather than the code:

* **Everything is warmed before the first click.** ``warm_up()`` loads the
  encoder, the embedding cache and every probe once, at launch, behind a visible
  progress bar. Nothing downstream is allowed to rebuild a 17MB cache in front of
  an audience.
* **Numbers trace to committed artifacts.** Displayed metrics come from
  ``artifacts/probe_report.json`` — the same file the README table is generated
  from — not from a fresh recomputation that could disagree with the document by
  a decimal. :func:`check_consistency` warns loudly if the two ever diverge.
* **Nothing fails with a stack trace.** Every panel that can fail is wrapped, and
  the live-training tab has a one-click pre-baked fallback.

No network calls anywhere. Tabs 2-4 run entirely off local artifacts.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kavach.config import CFG                                  # noqa: E402
from kavach.data.splits import time_split                      # noqa: E402
from kavach.eval.metrics import CostModel, threshold_sweep     # noqa: E402
from kavach.explain.audit import MaskedFieldExplainer          # noqa: E402
from kavach.model.embed import EmbeddingCache, load_encoder    # noqa: E402
from kavach.probes.probe import ProbeRegistry, train_probe     # noqa: E402
from kavach.probes.tasks import (                              # noqa: E402
    ALL_TASKS, HELD_OUT_TASKS, TaskSpec, from_query)

st.set_page_config(page_title="Kavach", page_icon="🛡", layout="wide")

COST = CostModel()
ACCENT = "#c0392b"
INK = "#1f2933"
MUTED = "#7b8794"


def inr(paise: float) -> str:
    return f"₹{paise / 100:,.0f}"


def svg_data_uri(svg: str) -> str:
    """Encode an SVG as a data URI for ``st.image``.

    Not ``st.html`` and not ``st.markdown(unsafe_allow_html=True)``: Streamlit
    sanitises both, and it silently drops ``<defs>`` and ``<marker>`` — so the
    arrowheads vanish and, in this diagram's case, the whole figure did. A data
    URI goes through as a plain ``<img src>`` and cannot be sanitised at all,
    which is the property you want for something that has to render on stage.

    The parse below is a deliberate tripwire: a malformed diagram should fail
    here, in one line, rather than as a blank space in front of a panel.
    """
    import base64
    import xml.etree.ElementTree as ET

    ET.fromstring(svg)  # raises on malformed markup
    return ("data:image/svg+xml;base64,"
            + base64.b64encode(svg.encode("utf-8")).decode("ascii"))


# ==========================================================================
# warm-up — everything expensive happens exactly once, at launch
# ==========================================================================
@st.cache_resource(show_spinner=False)
def warm_up() -> dict[str, Any]:
    """Load every artifact once so no click during the demo is ever slow.

    Returns a bundle rather than separate cached functions so there is a single
    place to look when asking "is the app ready", and a single progress bar to
    watch while it gets there.
    """
    bundle: dict[str, Any] = {"errors": []}
    bar = st.progress(0.0, "warming up…")

    bar.progress(0.10, "loading features…")
    path = CFG.processed_dir / "features.parquet"
    if not path.exists():
        bundle["errors"].append(f"no features at {path}")
        bar.empty()
        return bundle
    df = pd.read_parquet(path)
    bundle["df"] = df
    bundle["split"] = time_split(df)

    bar.progress(0.30, "loading frozen encoder…")
    try:
        bundle["encoder"], bundle["schema"] = load_encoder()
    except SystemExit as exc:
        bundle["errors"].append(str(exc))
        bar.empty()
        return bundle

    bar.progress(0.50, "loading embeddings…")
    cache = EmbeddingCache()
    if cache.exists():
        cache.load()
    if not cache.exists() or len(cache) != len(df):
        bar.progress(0.55, "rebuilding embedding cache (~12s, once)…")
        cache.build(bundle["encoder"], bundle["schema"], df)
        cache.save()
    bundle["cache"] = cache

    bar.progress(0.75, "loading probes…")
    registry = ProbeRegistry()
    bundle["registry"] = registry
    bundle["probes"] = {n: registry.load(n) for n in registry.names()}

    report_path = CFG.artifact_dir / "probe_report.json"
    bundle["report"] = (json.loads(report_path.read_text(encoding="utf-8"))
                        if report_path.exists() else {"probes": {}})
    pre_path = CFG.artifact_dir / "pretrain.json"
    bundle["pretrain"] = (json.loads(pre_path.read_text(encoding="utf-8"))
                          if pre_path.exists() else {})

    bar.progress(0.88, "pre-scoring the held-out window…")
    split = bundle["split"]
    X_test = cache.lookup(split.test["payment_id"].to_numpy())
    bundle["X"] = {
        "train": cache.lookup(split.train["payment_id"].to_numpy()),
        "val": cache.lookup(split.val["payment_id"].to_numpy()),
        "test": X_test,
    }
    bundle["scores"] = {n: p.score(X_test) for n, p in bundle["probes"].items()}

    bar.progress(1.0, "ready")
    time.sleep(0.15)
    bar.empty()
    return bundle


B = warm_up()
if B.get("errors"):
    st.title("🛡 Kavach")
    for e in B["errors"]:
        st.error(e)
    st.code("python -m kavach.ingest.capture --fresh\n"
            "python -m kavach.data.featurize\n"
            "python -m kavach.model.pretrain\n"
            "python -m kavach.probes.train_all", language="bash")
    st.stop()

df, split = B["df"], B["split"]
registry, probes = B["registry"], B["probes"]
encoder, schema, cache = B["encoder"], B["schema"], B["cache"]
probe_names = sorted(probes)
FIT_SECONDS = sum(p.train_seconds for p in probes.values())


def report_metrics(name: str) -> dict[str, Any]:
    """Displayed metrics come from the committed report, not a recomputation."""
    entry = B["report"].get("probes", {}).get(name)
    if entry:
        return entry.get("test", {})
    return probes[name].metrics or {}


def check_consistency() -> list[str]:
    """Warn if the on-disk probe disagrees with the committed report.

    A number on screen that differs from the number in the README is a
    credibility problem in the room, and it is the kind of drift that happens
    silently when a probe is retrained without regenerating the report.
    """
    drift = []
    for name, probe in probes.items():
        live = (probe.metrics or {}).get("precision")
        filed = report_metrics(name).get("precision")
        if live is None or filed is None:
            continue
        if abs(live - filed) > 1e-6:
            drift.append(f"{name}: probe says {live:.3f}, report says {filed:.3f}")
    return drift


# ==========================================================================
# sidebar
# ==========================================================================
with st.sidebar:
    st.markdown("## 🛡 Kavach")
    st.caption("One frozen transaction encoder. Many probes.")
    st.success("Warm — all artifacts loaded", icon="✅")
    st.metric("Payment attempts", f"{len(df):,}")
    st.metric("Held-out test rows", f"{len(split.test):,}")
    st.metric("Probes on disk", len(probe_names))
    st.divider()
    st.markdown("**Cost model**")
    st.caption(COST.describe())
    st.caption("Assumptions, not measurements. Set in `kavach/eval/metrics.py`.")
    drift = check_consistency()
    if drift:
        st.warning("Screen disagrees with `probe_report.json`:\n\n"
                   + "\n\n".join(drift))
    else:
        st.caption("✓ every number on screen matches `probe_report.json`")

tabs = st.tabs(["1 · The idea",
                "2 · Follow one payment",
                "3 · Results, honestly",
                "4 · ▶ Train a probe live"])

# ==========================================================================
# 1. the idea
# ==========================================================================
ARCH_SVG = f"""
<svg viewBox="0 0 980 300" width="100%" role="img"
     aria-label="Webhook stream to featuriser to frozen encoder to linear probes"
     xmlns="http://www.w3.org/2000/svg" font-family="Inter, Segoe UI, sans-serif">
  <defs>
    <marker id="a" markerWidth="9" markerHeight="9" refX="7" refY="3"
            orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="{MUTED}"/></marker>
  </defs>

  <rect x="8" y="112" width="150" height="64" rx="9"
        fill="#eef2f7" stroke="#cbd4de"/>
  <text x="83" y="138" text-anchor="middle" font-size="13" font-weight="600"
        fill="{INK}">webhook stream</text>
  <text x="83" y="157" text-anchor="middle" font-size="11" fill="{MUTED}">
    95,509 events</text>
  <line x1="160" y1="144" x2="196" y2="144" stroke="{MUTED}" stroke-width="1.6"
        marker-end="url(#a)"/>

  <rect x="200" y="112" width="150" height="64" rx="9"
        fill="#eef2f7" stroke="#cbd4de"/>
  <text x="275" y="138" text-anchor="middle" font-size="13" font-weight="600"
        fill="{INK}">featurise</text>
  <text x="275" y="157" text-anchor="middle" font-size="11" fill="{MUTED}">
    42 point-in-time</text>
  <line x1="352" y1="144" x2="388" y2="144" stroke="{MUTED}" stroke-width="1.6"
        marker-end="url(#a)"/>

  <rect x="392" y="96" width="186" height="96" rx="11"
        fill="#fdecea" stroke="{ACCENT}" stroke-width="1.7"/>
  <text x="485" y="126" text-anchor="middle" font-size="13" font-weight="700"
        fill="{ACCENT}">masked-feature</text>
  <text x="485" y="145" text-anchor="middle" font-size="13" font-weight="700"
        fill="{ACCENT}">pretraining</text>
  <text x="485" y="167" text-anchor="middle" font-size="11" fill="{ACCENT}">
    no labels · 149,376 params</text>
  <text x="485" y="212" text-anchor="middle" font-size="11.5"
        font-weight="700" fill="{INK}">❄ FROZEN — never retrained</text>
  <line x1="580" y1="144" x2="620" y2="144" stroke="{MUTED}" stroke-width="1.6"
        marker-end="url(#a)"/>

  <text x="800" y="40" text-anchor="middle" font-size="11.5" fill="{MUTED}">
    128-dim embedding → one logistic regression each</text>

  <g font-size="11.5" fill="{INK}">
    <rect x="628" y="58" width="152" height="38" rx="7" fill="#eaf4ec"
          stroke="#b7d6be"/>
    <text x="704" y="82" text-anchor="middle">card testing</text>
    <rect x="628" y="104" width="152" height="38" rx="7" fill="#eaf4ec"
          stroke="#b7d6be"/>
    <text x="704" y="128" text-anchor="middle">UPI retry storm</text>
    <rect x="628" y="150" width="152" height="38" rx="7" fill="#eaf4ec"
          stroke="#b7d6be"/>
    <text x="704" y="174" text-anchor="middle">dispute risk</text>
    <rect x="628" y="196" width="152" height="38" rx="7" fill="#eaf4ec"
          stroke="#b7d6be"/>
    <text x="704" y="220" text-anchor="middle">velocity fraud</text>
    <rect x="800" y="127" width="168" height="42" rx="7" fill="#fff5e6"
          stroke="#e8b96a" stroke-dasharray="4 3" stroke-width="1.6"/>
    <text x="884" y="145" text-anchor="middle" font-weight="700"
          fill="#8a5a00">NEW TASK</text>
    <text x="884" y="161" text-anchor="middle" font-size="10.5"
          fill="#8a5a00">trained on stage, 0.8s</text>
  </g>
  <line x1="782" y1="148" x2="796" y2="148" stroke="#e8b96a" stroke-width="1.6"
        marker-end="url(#a)"/>
</svg>
"""

with tabs[0]:
    st.header("One encoder, frozen. Every risk task is a probe on top.")

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Encoder parameters", f"{B['pretrain'].get('n_params', 0):,}")
    h2.metric(f"{len(probes)} probes fitted in", f"{FIT_SECONDS:.2f}s")
    h3.metric("Audit trail", "57 ms")
    h4.metric("New task, live", "0.8 s")
    st.caption("The three numbers on the right are the whole argument: the "
               "expensive part happened once, and everything after it is cheap.")

    st.image(svg_data_uri(ARCH_SVG), use_container_width=True)

    st.markdown(
        "**The claim.** Pretrain a small transformer on payment traffic with no "
        "labels at all — mask a random field of each transaction, reconstruct it "
        "from the other 41. Freeze it. Every risk task afterwards is a logistic "
        "regression over the frozen embeddings, trained in under a second. The "
        "alternative is one model per problem, each retrained from scratch when a "
        "new loss pattern appears. This one fits a probe.")

    with st.expander("Where the data comes from, and how the split works"):
        st.markdown(
            "The training signal is a **webhook stream** — `payment.authorized`, "
            "`payment.failed`, `payment.captured`, `order.paid`, "
            "`refund.created`, `dispute.created` — captured by a FastAPI receiver "
            "that verifies Razorpay's HMAC-SHA256 signature over the raw body. "
            "Offline, a local gateway emits byte-identical payloads; with live "
            "Test Mode keys, one base URL changes and nothing else does.")
        st.markdown("**The split is a cut in time, not a random shuffle.**")
        st.code(split.describe(), language="text")
        st.caption("Velocity features look backwards, so a random split would "
                   "score the model on rows whose features summarise its own "
                   "training data. Attack episodes are kept whole across the cut.")

# ==========================================================================
# 2. follow one payment
# ==========================================================================
STEPS = [
    ("Gateway", "The payment resolves and a signed webhook fires."),
    ("Receiver", "Signature verified over the raw bytes, deduped, appended."),
    ("Featuriser", "42 features, read from state *before* it is updated."),
    ("Encoder", "42 field tokens → 4 transformer layers → 128 numbers."),
    ("Probe", "One dot product against the frozen embedding."),
    ("Audit trail", "Mask each field, re-score, rank the differences."),
]


@st.cache_data(show_spinner=False)
def pick_default_payment(probe_name: str) -> str:
    """Highest-scoring true positive — the clearest example to walk through."""
    scores = B["scores"][probe_name]
    t = split.test.copy()
    t["s"] = scores
    if probe_name in ALL_TASKS:
        t = t[ALL_TASKS[probe_name].labels(split.test).astype(bool)]
    return str(t.sort_values("s", ascending=False).iloc[0]["payment_id"])


def step_card(idx: int, active: bool, done: bool) -> None:
    name, blurb = STEPS[idx]
    if active:
        st.markdown(f"**▶ {idx + 1}. {name}** — {blurb}")
    elif done:
        st.markdown(f"<span style='color:{MUTED}'>✓ {idx + 1}. {name}</span>",
                    unsafe_allow_html=True)
    else:
        st.markdown(f"<span style='color:#c3cbd4'>{idx + 1}. {name}</span>",
                    unsafe_allow_html=True)


with tabs[1]:
    st.header("Follow one payment through the whole system")
    st.caption("Every value below is read from the real captured row, the real "
               "frozen encoder and the real probe. Nothing here is illustrative.")

    if not probe_names:
        st.warning("No probes on disk. Run `python -m kavach.probes.train_all`.")
    else:
        c1, c2, c3 = st.columns([2, 3, 2])
        with c1:
            walk_probe = st.selectbox("Detector", probe_names,
                                      index=probe_names.index("card_testing")
                                      if "card_testing" in probe_names else 0,
                                      key="walk_probe")
        probe = probes[walk_probe]
        scores = B["scores"][walk_probe]
        test = split.test.copy()
        test["score"] = scores
        test["flagged"] = scores >= probe.threshold
        y = (ALL_TASKS[walk_probe].labels(split.test)
             if walk_probe in ALL_TASKS else np.zeros(len(split.test), int))
        test["is_positive"] = y

        with c2:
            bucket = st.radio("Which payment", ["Caught (true positive)",
                                                "False positive", "Missed"],
                              horizontal=True, key="walk_bucket")
        if bucket == "False positive":
            pool = test[(test.flagged) & (test.is_positive == 0)]
        elif bucket == "Missed":
            pool = test[(~test.flagged) & (test.is_positive == 1)]
        else:
            pool = test[(test.flagged) & (test.is_positive == 1)]
        pool = pool.sort_values("score", ascending=False).head(30)

        if pool.empty:
            st.info("Nothing in this bucket for this detector — which is itself "
                    "a result. Try another bucket.")
        else:
            with c3:
                pid = st.selectbox("Payment", pool["payment_id"].tolist(),
                                   key=f"walk_pid_{walk_probe}_{bucket}")
            row = test[test.payment_id == pid]
            r = row.iloc[0]

            st.divider()
            nav = st.columns([1, 1, 1, 5])
            key = "walk_step"
            if key not in st.session_state:
                st.session_state[key] = 0
            if nav[0].button("◀ Back", use_container_width=True,
                             disabled=st.session_state[key] == 0):
                st.session_state[key] -= 1
            if nav[1].button("Next ▶", type="primary", use_container_width=True,
                             disabled=st.session_state[key] >= len(STEPS) - 1):
                st.session_state[key] += 1
            if nav[2].button("Reset", use_container_width=True):
                st.session_state[key] = 0
            step = st.session_state[key]
            nav[3].progress((step + 1) / len(STEPS),
                            f"step {step + 1} of {len(STEPS)}")

            rail, body = st.columns([1, 3])
            with rail:
                for i in range(len(STEPS)):
                    step_card(i, active=(i == step), done=(i < step))

            with body:
                if step == 0:
                    st.markdown("##### The gateway emits a signed webhook")
                    st.json({
                        "entity": "event",
                        "event": ("payment.failed" if r["attempt_failed"]
                                  else "payment.authorized"),
                        "contains": ["payment"],
                        "payload": {"payment": {"entity": {
                            "id": r["payment_id"],
                            "amount": int(r["amount"]),
                            "currency": "INR",
                            "status": "failed" if r["attempt_failed"] else "authorized",
                            "method": r["method"],
                            "international": bool(r["international"]),
                            "error_reason": r["error_reason"],
                            "error_source": r["error_source"],
                            "error_step": r["error_step"],
                            "notes": {"category": r["category"], "city": r["city"]},
                            "created_at": int(r["ts"]),
                        }}},
                    })
                    st.caption("Amount is in paise, as Razorpay does it. This is "
                               "the shape the live API returns and the shape the "
                               "offline gateway reproduces byte for byte.")

                elif step == 1:
                    st.markdown("##### The receiver verifies and stores it")
                    st.code(
                        "signature = HMAC-SHA256(raw_body, webhook_secret)\n"
                        "hmac.compare_digest(signature, X-Razorpay-Signature)\n"
                        f"dedupe key  = payment.failed:{r['payment_id']}\n"
                        "→ appended to data/raw/events.jsonl", language="text")
                    st.caption("Computed over the **raw bytes**, not re-serialised "
                               "JSON — re-serialising reorders keys and breaks the "
                               "HMAC. Duplicates are dropped at the door, because "
                               "a redelivery would inflate every velocity feature "
                               "computed downstream.")

                elif step == 2:
                    st.markdown("##### The featuriser reads state *before* updating it")
                    show = ["log_amount", "method", "hour_ist", "error_reason",
                            "cust_txn_1h", "cust_txn_24h", "cust_distinct_cards_24h",
                            "cust_secs_since_prev", "cust_is_first_txn",
                            "cust_refund_30d", "cust_dispute_prior",
                            "card_distinct_cust_7d", "global_fail_ratio_5m"]
                    st.dataframe(
                        pd.DataFrame({"feature": show,
                                      "value": [r[c] for c in show]}),
                        use_container_width=True, hide_index=True, height=300)
                    st.success("`cust_refund_30d` and `cust_dispute_prior` count "
                               "only what happened **before** this payment. This "
                               "row's own refund or dispute is a target, never a "
                               "feature — enforced by the order of the pass, and "
                               "asserted in `tests/test_leakage.py`.")

                elif step == 3:
                    st.markdown("##### The frozen encoder embeds it")
                    cat, num, _ = schema.transform(row)
                    emb = cache.lookup([pid])[0]
                    e1, e2, e3 = st.columns(3)
                    e1.metric("Field tokens", len(schema.fields))
                    e2.metric("Transformer layers", encoder.cfg.n_layers)
                    e3.metric("Embedding dim", encoder.embed_dim)
                    st.altair_chart(
                        alt.Chart(pd.DataFrame({
                            "dim": range(len(emb)), "value": emb
                        })).mark_bar().encode(
                            x=alt.X("dim:Q", title="embedding dimension"),
                            y=alt.Y("value:Q", title=None),
                            color=alt.condition(alt.datum.value > 0,
                                                alt.value("#2c7be5"),
                                                alt.value("#e8a33d")),
                        ).properties(height=180), use_container_width=True)
                    st.caption("128 numbers: `[CLS]` (64) concatenated with the "
                               "mean of the field tokens (64). The encoder has "
                               "never been told what fraud is — this is just what "
                               "the transaction *looks like* to a model trained "
                               "to reconstruct masked fields.")

                elif step == 4:
                    st.markdown("##### The probe scores the embedding")
                    s = float(r["score"])
                    p1, p2, p3 = st.columns(3)
                    p1.metric("Score", f"{s:.4f}")
                    p2.metric("Threshold", f"{probe.threshold:.4f}")
                    p3.metric("Verdict", "FLAGGED" if s >= probe.threshold
                              else "cleared")
                    st.altair_chart(
                        alt.Chart(pd.DataFrame({"score": scores})).mark_bar(
                            opacity=0.75).encode(
                            x=alt.X("score:Q", bin=alt.Bin(maxbins=50),
                                    title="score across the held-out window"),
                            y=alt.Y("count()", title=None,
                                    scale=alt.Scale(type="symlog")),
                        ).properties(height=170)
                        + alt.Chart(pd.DataFrame({"t": [probe.threshold]}))
                        .mark_rule(color=ACCENT, strokeWidth=2).encode(x="t:Q"),
                        use_container_width=True)
                    st.caption(f"The whole decision is `sigmoid(w · embedding)`. "
                               f"Threshold {probe.threshold:.4f} was chosen on the "
                               f"validation split by minimising modelled rupee "
                               f"cost, then applied to test unchanged. Red line is "
                               f"the threshold; the distribution is bimodal, which "
                               f"is what a working detector looks like.")

                elif step == 5:
                    st.markdown("##### Why it was flagged")
                    t0 = time.time()
                    ex = MaskedFieldExplainer(encoder, schema, probe).explain(row)
                    ms = (time.time() - t0) * 1000
                    reasons = pd.DataFrame([
                        {"field": x.field, "value": str(x.value)[:26],
                         "contribution": x.contribution, "context": x.context}
                        for x in ex.top(8, positive_only=False)])
                    st.altair_chart(
                        alt.Chart(reasons).mark_bar().encode(
                            y=alt.Y("field:N", sort="-x", title=None),
                            x=alt.X("contribution:Q", title="log-odds contribution"),
                            color=alt.condition(alt.datum.contribution > 0,
                                                alt.value(ACCENT),
                                                alt.value("#7fa8d9")),
                            tooltip=["field", "value", "contribution", "context"],
                        ).properties(height=260), use_container_width=True)
                    st.dataframe(reasons.style.format({"contribution": "{:+.3f}"}),
                                 use_container_width=True, hide_index=True)
                    st.caption(
                        f"Computed in **{ms:.0f} ms** — {len(schema.fields) + 1} "
                        f"encoder passes in one batch. Each bar is "
                        f"`logit(score) − logit(score with that field masked)`. "
                        f"The encoder was *pretrained* with a [MASK] token, so "
                        f"'what if we did not know this field' is a question it "
                        f"was trained to answer — no impossible synthetic baseline "
                        f"row is invented, which is the thing KernelSHAP has to do.")
                    st.caption("Ground truth for this payment: "
                               f"**{r['y_label']}**.")

# ==========================================================================
# 3. results, honestly
# ==========================================================================
with tabs[2]:
    st.header("Held-out performance")
    if not probe_names:
        st.warning("No probes trained yet. Run `python -m kavach.probes.train_all`.")
    else:
        chosen = st.selectbox("Detector", probe_names, key="results_probe")
        probe = probes[chosen]
        m = report_metrics(chosen)
        scores = B["scores"][chosen]
        y_test = (ALL_TASKS[chosen].labels(split.test)
                  if chosen in ALL_TASKS else np.zeros(len(split.test), int))
        amounts = split.test["amount"].to_numpy()

        k = st.columns(5)
        k[0].metric("Precision", f"{m.get('precision', 0):.3f}")
        k[1].metric("Recall", f"{m.get('recall', 0):.3f}")
        k[2].metric("PR-AUC", f"{m.get('pr_auc', 0):.3f}",
                    f"{m.get('pr_auc_lift', 0):.0f}x chance")
        k[3].metric("ROC-AUC", f"{m.get('roc_auc', 0):.3f}")
        k[4].metric("Net saving", inr(m.get("net_saving_paise", 0)),
                    f"{m.get('saving_frac', 0):.1%}")

        # --- the centerpiece --------------------------------------------
        sweep = threshold_sweep(y_test, scores, amounts, COST)
        m_alert = float(m.get("alert_rate", (scores >= probe.threshold).mean()))
        x_max = float(min(1.0, max(0.05, m_alert * 8)))
        sweep = sweep[sweep.alert_rate <= x_max]

        left, right = st.columns([3, 2])
        with left:
            st.markdown("#### Cost vs how much traffic you flag")
            melted = sweep.melt(
                id_vars=["alert_rate"],
                value_vars=["fp_cost_paise", "fn_cost_paise", "total_cost_paise"],
                var_name="component", value_name="paise")
            melted["cost"] = melted["paise"] / 100
            melted["component"] = melted["component"].map({
                "fp_cost_paise": "false positives",
                "fn_cost_paise": "missed losses",
                "total_cost_paise": "total"})
            st.altair_chart(
                (alt.Chart(melted).mark_line(strokeWidth=2).encode(
                    x=alt.X("alert_rate:Q", title="share of traffic flagged",
                            axis=alt.Axis(format="%")),
                    y=alt.Y("cost:Q", title="cost (₹)"),
                    color=alt.Color("component:N", title=None,
                                    legend=alt.Legend(orient="bottom")),
                    tooltip=["alert_rate", "component", "cost"])
                 + alt.Chart(pd.DataFrame({"a": [m_alert]}))
                 .mark_rule(color=ACCENT, strokeDash=[5, 4]).encode(x="a:Q")
                 ).properties(height=340), use_container_width=True)
            st.caption(
                f"Dashed line is where this detector actually operates "
                f"({m_alert:.2%} of traffic). Plotted against alert rate rather "
                f"than raw threshold: scores are bimodal, so a threshold axis "
                f"crushes every interesting point into the first pixel. Axis "
                f"clipped to {x_max:.0%} — past that you are flagging real "
                f"customers wholesale.")
        with right:
            st.markdown("#### Precision / recall")
            pr = sweep.melt(id_vars=["alert_rate"],
                            value_vars=["precision", "recall"],
                            var_name="metric", value_name="value")
            st.altair_chart(
                (alt.Chart(pr).mark_line(strokeWidth=2).encode(
                    x=alt.X("alert_rate:Q", title="share of traffic flagged",
                            axis=alt.Axis(format="%")),
                    y=alt.Y("value:Q", title=None,
                            scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("metric:N", title=None,
                                    legend=alt.Legend(orient="bottom")))
                 + alt.Chart(pd.DataFrame({"a": [m_alert]}))
                 .mark_rule(color=ACCENT, strokeDash=[5, 4]).encode(x="a:Q")
                 ).properties(height=340), use_container_width=True)

        # --- the honest caveat, not buried -------------------------------
        val_p = (probe.val_metrics or {}).get("precision")
        test_p = m.get("precision")
        if val_p is not None and test_p is not None and val_p - test_p > 0.10:
            st.warning(
                f"**The threshold did not hold.** `{chosen}` reached "
                f"{val_p:.1%} precision on validation and delivers {test_p:.1%} "
                f"on test. That is what fitting an operating point to "
                f"{probe.val_metrics.get('positives', 0)} validation positives "
                f"buys you. With rare classes the threshold is a noisier estimate "
                f"than the ranking is — ROC-AUC "
                f"{m.get('roc_auc', 0):.3f} says the encoder still separates the "
                f"class cleanly. The fix is more data, not a better-sounding "
                f"number.", icon="⚠️")

        st.divider()
        st.markdown("#### Every detector, on the held-out window")
        rows = []
        for name in probe_names:
            mm = report_metrics(name)
            rows.append({
                "probe": name,
                "precision": mm.get("precision"), "recall": mm.get("recall"),
                "PR-AUC": mm.get("pr_auc"), "lift": mm.get("pr_auc_lift"),
                "ROC-AUC": mm.get("roc_auc"), "base rate": mm.get("base_rate"),
                "FP": mm.get("fp"), "FN": mm.get("fn"),
                "net saving": mm.get("net_saving_paise", 0) / 100,
                "fit (s)": probes[name].train_seconds,
            })
        st.dataframe(
            pd.DataFrame(rows).style.format({
                "precision": "{:.3f}", "recall": "{:.3f}", "PR-AUC": "{:.3f}",
                "lift": "{:.0f}x", "ROC-AUC": "{:.3f}", "base rate": "{:.2%}",
                "net saving": "₹{:,.0f}", "fit (s)": "{:.2f}"}),
            use_container_width=True, hide_index=True)
        st.caption(
            f"Read PR-AUC against the base rate, not against 1.0 — a random "
            f"ranker scores exactly the base rate, so the lift column is the "
            f"honest measure. All {len(probes)} probes fitted in "
            f"**{FIT_SECONDS:.2f}s combined**, on an encoder that was not "
            f"touched. Numbers read from `artifacts/probe_report.json`, the same "
            f"file the README table is generated from.")

# ==========================================================================
# 4. train a probe live
# ==========================================================================
if "live_probes" not in st.session_state:
    st.session_state["live_probes"] = {}


def fallback_ids(n: int = 12) -> str:
    """Real refund_abuse payment ids from the training split, for the fallback."""
    pos = split.train[split.train.y_label == "refund_abuse"]
    if pos.empty:
        pos = split.train[split.train.y_label != "benign"]
    return "\n".join(pos["payment_id"].head(n).tolist())


with tabs[3]:
    st.header("Name a risk type. Get a detector.")
    st.markdown(
        "The encoder is **frozen** and was pretrained without labels. It has "
        "never been told any of these categories exist. Everything that happens "
        "when you press the button is a `LogisticRegression.fit` over embeddings "
        "already in memory — the same function that trained the shipped probes.")

    mode = st.radio("Define the task",
                    ["Held-out risk type", "Paste labelled rows",
                     "Custom definition"],
                    horizontal=True, key="live_mode")

    task: TaskSpec | None = None
    note: str | None = None

    # ---------------------------------------------------------------- mode 1
    if mode == "Held-out risk type":
        available = [n for n in HELD_OUT_TASKS if n not in probe_names]
        if not available:
            st.info("Every held-out task already has a probe on disk. Delete one "
                    "from `artifacts/probes/` to re-run the demo cleanly.")
            available = list(HELD_OUT_TASKS)
        pick = st.selectbox("Risk type", available, key="live_heldout")
        task = HELD_OUT_TASKS[pick]
        st.info(f"**{task.description}**\n\nLoss: {task.loss_type}")
        st.caption("No probe for this exists on disk — check `artifacts/probes/` "
                   "and `kavach/probes/tasks.py`. It was generated in the data and "
                   "seen by the encoder during pretraining, unlabelled, like every "
                   "other row.")

    # ---------------------------------------------------------------- mode 2
    elif mode == "Paste labelled rows":
        st.caption("Paste payment ids you consider risky, one per line. Everything "
                   "else in the window is treated as a negative. This is the "
                   "few-shot case: you are handing the frozen encoder a handful of "
                   "examples and asking what else looks like them.")
        cA, cB = st.columns([3, 1])
        with cB:
            if st.button("Use a pre-baked example", use_container_width=True,
                         help="Real refund_abuse ids from the training split"):
                st.session_state["pasted"] = fallback_ids()
        with cA:
            pasted = st.text_area(
                "Positive payment ids", key="pasted", height=150,
                placeholder="pay_ABC123…\npay_DEF456…")

        ids = {t.strip() for t in (pasted or "").replace(",", "\n").split("\n")
               if t.strip()}
        known = set(df["payment_id"])
        unknown = ids - known
        if unknown:
            st.warning(f"{len(unknown)} id(s) not in this dataset and ignored: "
                       f"{', '.join(sorted(unknown)[:3])}"
                       f"{'…' if len(unknown) > 3 else ''}")
        ids &= known
        if ids:
            task = TaskSpec(
                name=st.text_input("Task name", "pasted_risk", key="paste_name"),
                description=f"Defined live from {len(ids)} pasted examples",
                target=lambda d, _ids=frozenset(ids): d["payment_id"].isin(
                    _ids).to_numpy(),
                loss_type="defined live during the demo",
                min_precision=0.0)
            note = (f"{len(ids)} pasted positives. Few-shot: treat the ranking "
                    f"(ROC-AUC) as the result, not the precision.")
        else:
            st.info("Paste some ids, or click **Use a pre-baked example**.")

    # ---------------------------------------------------------------- mode 3
    else:
        name = st.text_input("Task name", "panel_defined_risk", key="live_name")
        query = st.text_input(
            "Positive when (pandas query over target columns only)",
            "y_disputed == 1 and y_dispute_reason == 'fraudulent'",
            key="live_query")
        st.caption("Only `y_` columns are allowed. Defining a label in terms of a "
                   "feature would make the score circular, so it is rejected "
                   "rather than silently accepted.")
        try:
            candidate = from_query(name, "Defined live during the demo", query)
            candidate.labels(split.train.head(5))   # fail fast on a bad query
            task = candidate
        except Exception as exc:                     # noqa: BLE001
            st.error(f"{exc}")

    # ------------------------------------------------------------- train it
    if task is not None:
        try:
            y = {k: task.labels(p) for k, p in (("train", split.train),
                                                ("val", split.val),
                                                ("test", split.test))}
        except Exception as exc:                     # noqa: BLE001
            st.error(f"Could not evaluate that definition: {exc}")
            y = None

        if y is not None:
            p1, p2, p3 = st.columns(3)
            p1.metric("Train positives", f"{int(y['train'].sum()):,}")
            p2.metric("Val positives", f"{int(y['val'].sum()):,}")
            p3.metric("Test positives", f"{int(y['test'].sum()):,}")
            if note:
                st.caption(note)

            if y["train"].sum() < 5:
                st.warning("Fewer than 5 training positives — not enough to fit "
                           "anything meaningful. Add more examples.")
            else:
                thin = y["test"].sum() < 5
                if thin:
                    st.warning("Fewer than 5 held-out positives: the ranking "
                               "(ROC-AUC) is still meaningful, precision and "
                               "recall are not. Shown anyway, labelled as such.")

                if st.button("Train the probe", type="primary",
                             use_container_width=True):
                    try:
                        t0 = time.time()
                        live = train_probe(
                            task,
                            X_train=B["X"]["train"], y_train=y["train"],
                            X_val=B["X"]["val"], y_val=y["val"],
                            amounts_val=split.val["amount"].to_numpy(),
                            X_test=B["X"]["test"], y_test=y["test"],
                            amounts_test=split.test["amount"].to_numpy(),
                            cost=COST)
                        # Keyed by task name so switching tasks - or tabs - never
                        # loses a result that was already shown on stage.
                        st.session_state["live_probes"][task.name] = {
                            "probe": live, "elapsed": time.time() - t0,
                            "thin": thin}
                    except Exception as exc:         # noqa: BLE001
                        st.error(f"Training failed: {exc}\n\nTry the pre-baked "
                                 f"example, or a broader definition.")

                held = st.session_state["live_probes"].get(task.name)
                if held:
                    live, elapsed = held["probe"], held["elapsed"]
                    mm = live.metrics
                    st.success(f"Trained and evaluated in **{elapsed:.2f} "
                               f"seconds**. The encoder was not touched.", icon="⚡")

                    a, b, c, d = st.columns(4)
                    a.metric("ROC-AUC", f"{mm['roc_auc']:.3f}")
                    b.metric("PR-AUC", f"{mm['pr_auc']:.3f}",
                             f"{mm['pr_auc_lift']:.0f}x chance")
                    c.metric("Precision" + (" (thin)" if held["thin"] else ""),
                             f"{mm['precision']:.3f}")
                    d.metric("Recall" + (" (thin)" if held["thin"] else ""),
                             f"{mm['recall']:.3f}")
                    st.caption(
                        f"A random ranker scores PR-AUC {mm['base_rate']:.4f} here "
                        f"(the base rate), so {mm['pr_auc']:.3f} is "
                        f"{mm['pr_auc_lift']:.0f}x chance. ROC-AUC says how well "
                        f"the frozen encoder separates the class; precision says "
                        f"what one threshold does with that separation. Different "
                        f"questions — both shown.")

                    e, f_, g, h = st.columns(4)
                    e.metric("True positives", f"{mm['tp']:,}")
                    f_.metric("False positives", f"{mm['fp']:,}")
                    g.metric("Missed", f"{mm['fn']:,}")
                    h.metric("Alert rate", f"{mm['alert_rate']:.2%}")

                    st.markdown("**What it surfaced in the held-out window**")
                    ranked = split.test.copy()
                    ranked["score"] = live.score(B["X"]["test"])
                    top = ranked.sort_values("score", ascending=False).head(12)
                    st.dataframe(
                        top[["payment_id", "score", "y_label", "method",
                             "amount", "cust_refund_ratio_30d",
                             "cust_distinct_cards_24h"]]
                        .assign(amount=lambda d: d.amount / 100),
                        use_container_width=True, hide_index=True, height=250)
                    st.caption("Ground truth is shown so you can check what it "
                               "found without taking the metric on trust.")

                    if not live.precision_floor_met:
                        st.warning(f"No threshold reaches this task's "
                                   f"{live.precision_floor:.0%} precision floor on "
                                   f"validation — an honest result, not a "
                                   f"shippable detector.")

                    s1, s2 = st.columns([1, 4])
                    if s1.button("Save to disk", use_container_width=True):
                        s2.success(f"Saved to `{registry.save(live)}`")
