"""Kavach demo UI.

    streamlit run kavach/app/streamlit_app.py

Four panels, in the order they get shown to a panel of engineers:

  Architecture   what was built and what it cost to build
  Detectors      held-out precision / recall / rupee cost per probe
  Investigate    the audit trail for one flagged payment
  Train live     the point of the whole thing - a new risk task, fitted on stage

The live panel deliberately shares one code path with the offline training
script: :func:`kavach.probes.probe.train_probe`. There is no demo-only shortcut,
and the timer on screen is a real ``LogisticRegression.fit``.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kavach.config import CFG                                  # noqa: E402
from kavach.data.featurize import feature_columns              # noqa: E402
from kavach.data.splits import time_split                      # noqa: E402
from kavach.eval.metrics import CostModel, binary_metrics, threshold_sweep  # noqa: E402
from kavach.explain.audit import MaskedFieldExplainer          # noqa: E402
from kavach.model.embed import EmbeddingCache, load_encoder     # noqa: E402
from kavach.probes.probe import ProbeRegistry, train_probe      # noqa: E402
from kavach.probes.tasks import ALL_TASKS, HELD_OUT_TASKS, from_query  # noqa: E402

st.set_page_config(page_title="Kavach", page_icon="🛡", layout="wide")

RUPEE = "₹"


def inr(paise: float) -> str:
    return f"{RUPEE}{paise / 100:,.0f}"


# ==========================================================================
# loading
# ==========================================================================
@st.cache_data(show_spinner="loading features...")
def load_features() -> pd.DataFrame:
    path = CFG.processed_dir / "features.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_resource(show_spinner="loading frozen encoder...")
def load_model():
    return load_encoder()


@st.cache_resource(show_spinner="loading embeddings...")
def load_embeddings(n_rows: int):
    """Load the embedding cache, rebuilding it if absent or stale.

    The cache is the one artifact not committed - 17MB, and it regenerates from
    the frozen encoder in about twelve seconds. Rebuilding here rather than
    erroring means `make demo` works from a fresh clone, which is the difference
    between the demo running and not running on someone else's laptop.
    """
    cache = EmbeddingCache()
    if cache.exists():
        cache.load()
        if len(cache) == n_rows:
            return cache

    if not (CFG.artifact_dir / "encoder.pt").exists():
        return None
    with st.spinner("building embedding cache from the frozen encoder..."):
        encoder, schema = load_model()
        cache.build(encoder, schema, load_features())
        cache.save()
    return cache


df = load_features()
if df.empty:
    st.title("🛡 Kavach")
    st.error("No features found. Build the dataset first:")
    st.code("python -m kavach.ingest.capture --customers 800 --days 45\n"
            "python -m kavach.data.featurize\n"
            "python -m kavach.model.pretrain\n"
            "python -m kavach.probes.train_all", language="bash")
    st.stop()

split = time_split(df)
registry = ProbeRegistry()
probe_names = registry.names()
cost = CostModel()

# ==========================================================================
# sidebar
# ==========================================================================
with st.sidebar:
    st.markdown("## 🛡 Kavach")
    st.caption("One frozen transaction encoder. Many probes.")
    st.metric("Payment attempts", f"{len(df):,}")
    st.metric("Held-out test rows", f"{len(split.test):,}")
    st.metric("Probes on disk", len(probe_names))
    st.divider()
    st.markdown("**Cost model**")
    st.caption(cost.describe())
    st.caption("Assumptions, not measurements. Set in `kavach/eval/metrics.py`.")

tabs = st.tabs(["Architecture", "Detectors", "Investigate", "▶ Train a probe live"])

# ==========================================================================
# 1. architecture
# ==========================================================================
with tabs[0]:
    st.header("One encoder, frozen. Every task is a probe on top.")
    c1, c2 = st.columns([3, 2])

    with c1:
        st.markdown("""
**The claim.** Pretrain a small transformer on transaction data with no labels
at all — mask a random field, reconstruct it from the rest. Freeze it. Then
every risk task is a logistic regression over the frozen embeddings, trained in
seconds instead of hours.

**Why it matters.** The alternative is one model per problem: a fraud model, a
chargeback model, a returns model, each retrained from scratch, each with its
own pipeline. When a new loss pattern shows up, that approach starts over. This
one fits a probe.

**Where the data comes from.** The webhook stream — `payment.authorized`,
`payment.failed`, `payment.captured`, `order.paid`, `refund.created`,
`dispute.created` — captured by a FastAPI receiver that verifies Razorpay's
HMAC-SHA256 signature. Offline, a local gateway emits byte-identical payloads;
with live Test Mode keys, one base URL changes and nothing else does.
        """)

    with c2:
        st.code("""webhook stream (events.jsonl)
        |
        v
   featurise  (point-in-time)
        |
        v
  ┌─────────────────────┐
  │  masked-feature     │  no labels
  │  pretraining        │
  └─────────┬───────────┘
            │
      FREEZE ▼  encoder
            │
   ┌────────┼────────┬────────┐
   ▼        ▼        ▼        ▼
 card    UPI     dispute   NEW TASK
 testing storm   risk      (live)
   linear probes, seconds each""", language="text")

    st.divider()
    pretrain_path = CFG.artifact_dir / "pretrain.json"
    if pretrain_path.exists():
        import json
        meta = json.loads(pretrain_path.read_text(encoding="utf-8"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Encoder parameters", f"{meta['n_params']:,}")
        m2.metric("Embedding dim", meta["embed_dim"])
        m3.metric("Pretraining time", f"{meta['seconds']:.0f}s")
        m4.metric("Best val loss", f"{meta['best_val_loss']:.4f}")
        st.caption(f"Pretrained on {meta['train_rows']:,} unlabelled rows "
                   f"(training window only — the test window is untouched by "
                   f"every component).")

    st.markdown("**Split is a cut in time, not a random shuffle.**")
    st.code(split.describe(), language="text")

# ==========================================================================
# 2. detectors
# ==========================================================================
with tabs[1]:
    st.header("Held-out performance")
    if not probe_names:
        st.warning("No probes trained yet. Run `python -m kavach.probes.train_all`.")
    else:
        rows = []
        for name in probe_names:
            p = registry.load(name)
            m = p.metrics or {}
            rows.append({
                "probe": name,
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "PR-AUC": m.get("pr_auc"),
                "lift": m.get("pr_auc_lift"),
                "ROC-AUC": m.get("roc_auc"),
                "base rate": m.get("base_rate"),
                "alert rate": m.get("alert_rate"),
                "FP": m.get("fp"), "FN": m.get("fn"),
                "FP cost": m.get("fp_cost_paise", 0) / 100,
                "FN cost": m.get("fn_cost_paise", 0) / 100,
                "net saving": m.get("net_saving_paise", 0) / 100,
                "fit (s)": p.train_seconds,
            })
        table = pd.DataFrame(rows)
        st.dataframe(
            table.style.format({
                "precision": "{:.3f}", "recall": "{:.3f}", "PR-AUC": "{:.3f}",
                "lift": "{:.0f}x", "ROC-AUC": "{:.3f}",
                "base rate": "{:.2%}", "alert rate": "{:.2%}",
                "FP cost": "₹{:,.0f}", "FN cost": "₹{:,.0f}",
                "net saving": "₹{:,.0f}", "fit (s)": "{:.2f}",
            }),
            use_container_width=True, hide_index=True)
        st.caption("Every number is on the held-out test window. Thresholds were "
                   "chosen on validation and applied unchanged — the test split "
                   "was scored exactly once.")

        st.divider()
        chosen = st.selectbox("Cost curve for", probe_names)
        probe = registry.load(chosen)
        cache = load_embeddings(len(df))
        if cache is None:
            st.info("Embedding cache is missing or stale. Run "
                    "`python -m kavach.probes.train_all` to rebuild it.")
        else:
            X_test = cache.lookup(split.test["payment_id"].to_numpy())
            y_test = ALL_TASKS[chosen].labels(split.test) if chosen in ALL_TASKS \
                else np.zeros(len(split.test), int)
            scores = probe.score(X_test)
            sweep = threshold_sweep(y_test, scores,
                                    split.test["amount"].to_numpy(), cost)
            m_alert = float((scores >= probe.threshold).mean())
            # Clip the x-axis to a plausible operating range. Both charts are
            # otherwise dominated by the "flag everything" end, where FP cost is
            # 250x the entire FN budget - so the axis blows out and the actual
            # cost minimum, which lives under 1% alert rate, is one pixel off
            # the origin. No ops team flags 60% of traffic; showing that region
            # at full scale hides the only part of the curve anyone decides on.
            x_max = float(min(1.0, max(0.05, m_alert * 8)))
            sweep = sweep[sweep.alert_rate <= x_max]

            left, right = st.columns(2)
            with left:
                st.markdown("**Cost vs how much traffic you flag**")
                # Plotted against alert rate, not raw threshold. A good probe's
                # scores are bimodal - card_testing sits at PR-AUC 0.99 - so on a
                # threshold axis every interesting point is crushed into the
                # first pixel and the chart reads as three flat lines. Alert rate
                # is near-uniform by construction (the grid is score quantiles)
                # and is the axis an ops team actually reasons about: "if I flag
                # 1% of traffic, what does it cost me?"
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
                    alt.Chart(melted).mark_line().encode(
                        x=alt.X("alert_rate:Q", title="share of traffic flagged",
                                axis=alt.Axis(format="%")),
                        y=alt.Y("cost:Q", title="cost (₹)"),
                        color=alt.Color("component:N", title=None,
                                        legend=alt.Legend(orient="bottom")),
                        tooltip=["alert_rate", "component", "cost"],
                    ).properties(height=300),
                    use_container_width=True)
                st.caption(f"Operating threshold {probe.threshold:.4f} "
                           f"({m_alert:.2%} of traffic). Axis clipped to "
                           f"{x_max:.0%} — beyond that you are flagging real "
                           f"customers wholesale. The minimum is a trade, not a "
                           f"free lunch: pushing recall up moves cost off the "
                           f"missed-losses line and onto the false-positives one.")
            with right:
                st.markdown("**Precision / recall vs how much traffic you flag**")
                pr = sweep.melt(id_vars=["alert_rate"],
                                value_vars=["precision", "recall"],
                                var_name="metric", value_name="value")
                st.altair_chart(
                    alt.Chart(pr).mark_line().encode(
                        x=alt.X("alert_rate:Q", title="share of traffic flagged",
                                axis=alt.Axis(format="%")),
                        y=alt.Y("value:Q", title=None,
                                scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color("metric:N", title=None,
                                        legend=alt.Legend(orient="bottom")),
                        tooltip=["alert_rate", "metric", "value"],
                    ).properties(height=300),
                    use_container_width=True)

            m = binary_metrics(y_test, scores, probe.threshold,
                               split.test["amount"].to_numpy(), cost)
            a, b, c, d = st.columns(4)
            a.metric("Precision", f"{m['precision']:.3f}")
            b.metric("Recall", f"{m['recall']:.3f}")
            c.metric("Cost of false positives", inr(m["fp_cost_paise"]))
            d.metric("Net saving vs doing nothing", inr(m["net_saving_paise"]),
                     f"{m['saving_frac']:.1%}")

# ==========================================================================
# 3. investigate
# ==========================================================================
with tabs[2]:
    st.header("Why was this flagged?")
    st.caption("Attribution by masking each field and re-scoring. The encoder was "
               "pretrained with a [MASK] token, so 'what if we didn't know this "
               "field' is a question it was trained to answer — no synthetic "
               "baseline row is invented.")

    cache = load_embeddings(len(df))
    if not probe_names or cache is None:
        st.warning("Train the probes first.")
    else:
        chosen = st.selectbox("Probe", probe_names, key="investigate_probe")
        probe = registry.load(chosen)
        encoder, schema = load_model()

        X_test = cache.lookup(split.test["payment_id"].to_numpy())
        scores = probe.score(X_test)
        test = split.test.copy()
        test["score"] = scores
        test["flagged"] = scores >= probe.threshold

        view = st.radio("Show", ["Flagged (highest score)", "False positives",
                                 "Missed (false negatives)"], horizontal=True)
        y = ALL_TASKS[chosen].labels(split.test) if chosen in ALL_TASKS \
            else np.zeros(len(split.test), int)
        test["is_positive"] = y

        if view == "False positives":
            subset = test[(test.flagged) & (test.is_positive == 0)]
        elif view == "Missed (false negatives)":
            subset = test[(~test.flagged) & (test.is_positive == 1)]
        else:
            subset = test[test.flagged]
        subset = subset.sort_values("score", ascending=False).head(40)

        if subset.empty:
            st.info("Nothing in this bucket — which is itself a result.")
        else:
            st.dataframe(
                subset[["payment_id", "score", "y_label", "method", "amount",
                        "cust_txn_1h", "cust_distinct_cards_24h", "error_reason"]]
                .assign(amount=lambda d: d.amount / 100),
                use_container_width=True, hide_index=True, height=220)

            pid = st.selectbox("Explain", subset["payment_id"].tolist())
            row = test[test.payment_id == pid]
            explainer = MaskedFieldExplainer(encoder, schema, probe)
            t0 = time.time()
            explanation = explainer.explain(row)
            elapsed = time.time() - t0

            head = st.columns(4)
            head[0].metric("Score", f"{explanation.score:.4f}")
            head[1].metric("Threshold", f"{explanation.threshold:.4f}")
            head[2].metric("Verdict", "FLAGGED" if explanation.flagged else "cleared")
            head[3].metric("Ground truth", str(row.iloc[0]["y_label"]))

            reasons = pd.DataFrame([
                {"field": r.field, "value": str(r.value),
                 "contribution": r.contribution, "context": r.context}
                for r in explanation.top(10, positive_only=False)])
            st.dataframe(reasons.style.format({"contribution": "{:+.4f}"}),
                         use_container_width=True, hide_index=True)
            st.caption(f"Explanation computed in {elapsed * 1000:.0f} ms "
                       f"({len(schema.fields) + 1} encoder passes, one batch).")

# ==========================================================================
# 4. train live
# ==========================================================================
with tabs[3]:
    st.header("Name a risk type. Get a detector.")
    st.markdown("""
The encoder below is **frozen** and was pretrained without labels. It has never
been told that any of these categories exist. Everything that happens when you
press the button is a `LogisticRegression.fit` over embeddings that are already
in memory — the same function the pre-built probes were trained with.
    """)

    cache = load_embeddings(len(df))
    if cache is None:
        st.warning("Embedding cache missing. Run `python -m kavach.probes.train_all`.")
        st.stop()

    mode = st.radio("Define the task", ["Held-out risk type", "Custom definition"],
                    horizontal=True)

    task = None
    if mode == "Held-out risk type":
        available = [n for n in HELD_OUT_TASKS if n not in probe_names]
        if not available:
            st.info("Every held-out task already has a probe on disk. Delete one "
                    "from `artifacts/probes/` to re-run the demo cleanly.")
            available = list(HELD_OUT_TASKS)
        pick = st.selectbox("Risk type", available)
        task = HELD_OUT_TASKS[pick]
        st.info(f"**{task.description}**\n\nLoss: {task.loss_type}")
        st.caption("No probe for this exists on disk — check `artifacts/probes/`. "
                   "It was generated in the data and seen by the encoder during "
                   "pretraining, unlabelled, like every other row.")
    else:
        name = st.text_input("Task name", "panel_defined_risk")
        query = st.text_input(
            "Positive when (pandas query over target columns only)",
            "y_disputed == 1 and y_dispute_reason == 'fraudulent'")
        st.caption("Only `y_` columns are allowed. Defining a label in terms of a "
                   "feature would make the resulting score circular, so it is "
                   "rejected rather than silently accepted.")
        try:
            task = from_query(name, "Defined live during the demo", query)
            task.labels(split.train.head(5))  # fail fast on a bad query
        except Exception as exc:  # noqa: BLE001 - surfaced to the user verbatim
            st.error(f"{exc}")
            task = None

    if task is not None:
        y_train = task.labels(split.train)
        y_val = task.labels(split.val)
        y_test = task.labels(split.test)
        p1, p2, p3 = st.columns(3)
        p1.metric("Train positives", f"{int(y_train.sum()):,}")
        p2.metric("Val positives", f"{int(y_val.sum()):,}")
        p3.metric("Test positives", f"{int(y_test.sum()):,}")

        if y_train.sum() < 10 or y_test.sum() < 5:
            st.warning("Too few positives to report an honest number. More data, "
                       "or a broader definition.")
        else:
            if st.button("Train the probe", type="primary",
                         use_container_width=True):
                X_train = cache.lookup(split.train["payment_id"].to_numpy())
                X_val = cache.lookup(split.val["payment_id"].to_numpy())
                X_test = cache.lookup(split.test["payment_id"].to_numpy())

                t0 = time.time()
                probe = train_probe(
                    task,
                    X_train=X_train, y_train=y_train,
                    X_val=X_val, y_val=y_val,
                    amounts_val=split.val["amount"].to_numpy(),
                    X_test=X_test, y_test=y_test,
                    amounts_test=split.test["amount"].to_numpy(),
                    cost=cost)
                # Held in session state, not rendered inline: any widget below
                # (the save button) triggers a rerun, and a result that only
                # exists inside `if st.button(...)` vanishes on that rerun.
                st.session_state["live_probe"] = probe
                st.session_state["live_elapsed"] = time.time() - t0

            probe = st.session_state.get("live_probe")
            if probe is not None and probe.name == task.name:
                elapsed = st.session_state.get("live_elapsed", 0.0)
                st.success(f"Trained and evaluated in **{elapsed:.2f} seconds**. "
                           f"The encoder was not touched.")
                m = probe.metrics
                a, b, c, d = st.columns(4)
                a.metric("Precision (held out)", f"{m['precision']:.3f}")
                b.metric("Recall (held out)", f"{m['recall']:.3f}")
                # PR-AUC alone is misleading at a 0.2% base rate, where a random
                # ranker scores 0.002. Showing the lift and ROC-AUC beside it is
                # what separates "the encoder cannot separate this class" from
                # "the encoder separates it well and the threshold is cautious".
                c.metric("PR-AUC", f"{m['pr_auc']:.3f}",
                         f"{m['pr_auc_lift']:.0f}x chance")
                d.metric("ROC-AUC", f"{m['roc_auc']:.3f}")

                st.caption(
                    f"A random ranker scores PR-AUC {m['base_rate']:.4f} here "
                    f"(the base rate), so {m['pr_auc']:.3f} is "
                    f"{m['pr_auc_lift']:.0f}x chance. ROC-AUC "
                    f"{m['roc_auc']:.3f} says how well the frozen encoder "
                    f"separates the class; precision says what one particular "
                    f"threshold does with that separation. They are different "
                    f"questions and this panel shows both.")

                e, f_, g, h = st.columns(4)
                e.metric("True positives", f"{m['tp']:,}")
                f_.metric("False positives", f"{m['fp']:,}")
                g.metric("Missed", f"{m['fn']:,}")
                h.metric("Net saving", inr(m["net_saving_paise"]),
                         f"{m['saving_frac']:.1%}")

                st.caption(f"Base rate in the test window {m['base_rate']:.2%}. "
                           f"Threshold {probe.threshold:.4f}, chosen on "
                           f"validation by minimising modelled cost, then "
                           f"applied to test once.")
                if not probe.precision_floor_met:
                    st.warning(f"No threshold reaches this task's "
                               f"{probe.precision_floor:.0%} precision floor on "
                               f"validation — honest result, not a shippable "
                               f"detector.")

                if st.button("Save this probe to disk"):
                    st.success(f"Saved to `{registry.save(probe)}`")
