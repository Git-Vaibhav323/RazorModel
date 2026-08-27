"""The Kavach risk console - HTTP API and the single-page app it serves.

    python -m kavach.serve            ->  http://127.0.0.1:8500

This is the working surface, not a pitch deck. The four things a risk analyst
actually does are the four things the API is built around:

  1. **Work a queue.**       ``GET  /api/queue``            filter, sort, page
  2. **Understand a case.**  ``GET  /api/payments/{id}``    + ``/explain``
  3. **Decide.**             ``POST /api/payments/{id}/decision``
  4. **Tune a detector.**    ``POST /api/probes/{n}/threshold``

Everything else - the live-training panel, the encoder evidence page, the
ablation - hangs off the same loaded state.

TWO RULES THE HANDLERS ARE WRITTEN AGAINST
------------------------------------------
**Reported metrics are read, never recomputed.** Anything labelled as this
project's held-out result comes from ``artifacts/probe_report.json``, the file
the README table is generated from. When the UI *does* recompute - because an
analyst moved a threshold - the response marks it ``recomputed: true`` and the
UI labels it on screen. A number that quietly disagrees with the committed
document is worse than no number.

**No request does slow work.** The encoder, embeddings and probes are resident
before the first request (:mod:`kavach.serve.state`). The one deliberately
non-trivial call is ``/explain`` at ~57ms, which is a real forward pass and is
timed in the response so the cost is visible rather than claimed.

No network egress anywhere: every route reads local artifacts only.
"""
from __future__ import annotations

import math
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import CFG
from ..eval.metrics import CostModel, binary_metrics, threshold_sweep
from ..explain.audit import MaskedFieldExplainer
from ..probes.probe import train_probe
from ..probes.tasks import (ALL_TASKS, BUILTIN_TASKS, HELD_OUT_TASKS, TaskSpec,
                            from_query)
from .state import STATE, NotReady
from .store import STORE

STATIC = Path(__file__).resolve().parent / "static"

#: Probes trained through the UI, held in memory until deployed. Keyed by task
#: name so switching pages - or retraining - never loses a result already on
#: screen, which is the failure mode that matters when this is driven live.
LIVE: dict[str, dict[str, Any]] = {}

#: Signals surfaced on every queue row. Chosen because they are the ones an
#: analyst scans for before opening a case, not because they are the model's
#: strongest features.
QUEUE_SIGNALS = ("cust_distinct_cards_24h", "cust_txn_1h",
                 "cust_refund_ratio_30d", "cust_secs_since_prev",
                 "cust_is_first_txn", "attempt_failed")


# ==========================================================================
# JSON hygiene
# ==========================================================================
def clean(obj: Any) -> Any:
    """numpy/pandas -> plain JSON, with NaN and inf becoming null.

    ``json.dumps`` emits bare ``NaN`` for a float nan, which is invalid JSON and
    which ``JSON.parse`` rejects in the browser. Rare-class metrics produce nan
    routinely (PR-AUC of a split with no positives), so this is a correctness
    requirement, not tidiness.
    """
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return None if not math.isfinite(value) else value
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [clean(v) for v in obj.tolist()]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if obj is pd.NaT or obj is None:
        return None
    return obj


def ok(payload: Any) -> JSONResponse:
    return JSONResponse(clean(payload))


# ==========================================================================
# app
# ==========================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE.load()
    yield


app = FastAPI(title="Kavach risk console", version="1.0", lifespan=lifespan,
              docs_url="/api/docs", openapi_url="/api/openapi.json")


@app.exception_handler(NotReady)
async def _not_ready(request, exc: NotReady):        # noqa: ANN001
    return JSONResponse({"detail": str(exc), "warming": True}, status_code=503)


def S():
    """The loaded state, or a 503 that the UI renders as a warm-up screen."""
    if STATE.error:
        raise HTTPException(500, STATE.error)
    if not STATE.ready:
        raise NotReady(f"warming up: {STATE.progress[1]}")
    return STATE


# ==========================================================================
# helpers shared by the handlers
# ==========================================================================
def effective_threshold(name: str) -> tuple[float, float, bool]:
    """-> (threshold in force, committed threshold, is it overridden).

    The committed threshold is the one every reported metric was measured at.
    An analyst override changes what the queue shows and nothing else, so both
    numbers travel together and the UI can always say which is which.
    """
    committed = float(STATE.probes[name].threshold)
    override = STORE.operating_points().get(name)
    if override is None:
        return committed, committed, False
    return float(override["threshold"]), committed, True


#: Scope masks are pure functions of the split, which never changes at runtime,
#: so they are built once on first use rather than per request.
_SCOPE_MASKS: dict[str, np.ndarray] = {}


def scope_mask(scope: str) -> np.ndarray:
    df = STATE.df
    if scope == "all":
        return np.ones(len(df), dtype=bool)
    if scope not in _SCOPE_MASKS:
        ids = df["payment_id"].to_numpy()
        wanted = STATE.test_ids if scope == "held-out" else STATE.val_ids
        _SCOPE_MASKS[scope] = np.fromiter(
            (str(i) in wanted for i in ids), dtype=bool, count=len(ids))
    return _SCOPE_MASKS[scope]


def ranked_frame(probe: str, scope: str) -> pd.DataFrame:
    """The scored, in-scope slice with the detector's ranking attached.

    ``probe="any"`` ranks by how far past its own threshold each row got,
    relative to the threshold, so detectors with wildly different operating
    points can share one queue without the loosest one swamping it.
    """
    st = S()
    mask = scope_mask(scope)
    df = st.df.loc[mask].copy()

    if probe == "any":
        best_name, best_ratio = None, None
        for name in st.probe_names():
            thr, _, _ = effective_threshold(name)
            ratio = st.scores[name][mask] / max(thr, 1e-9)
            if best_ratio is None:
                best_name = np.full(len(df), name, dtype=object)
                best_ratio = ratio
                best_score = st.scores[name][mask]
                best_thr = np.full(len(df), thr)
            else:
                take = ratio > best_ratio
                best_name[take] = name
                best_score = np.where(take, st.scores[name][mask], best_score)
                best_thr = np.where(take, thr, best_thr)
                best_ratio = np.maximum(best_ratio, ratio)
        if best_ratio is None:
            raise HTTPException(404, "no probes on disk")
        df["detector"] = best_name
        df["score"] = best_score
        df["threshold"] = best_thr
        df["ratio"] = best_ratio
    else:
        if probe not in st.probes:
            raise HTTPException(404, f"no probe named {probe!r}")
        thr, _, _ = effective_threshold(probe)
        df["detector"] = probe
        df["score"] = st.scores[probe][mask]
        df["threshold"] = thr
        df["ratio"] = df["score"] / max(thr, 1e-9)

    df["band"] = np.select(
        [df.ratio >= 1.0, df.ratio >= 0.85, df.ratio >= 0.60],
        ["flagged", "elevated", "watch"], default="cleared")
    return df


def row_payload(r: pd.Series, statuses: dict[str, str]) -> dict[str, Any]:
    pid = str(r["payment_id"])
    return {
        "payment_id": pid,
        "ts": int(r["ts"]),
        "amount_paise": float(r["amount"]),
        "method": r["method"],
        "category": r["category"],
        "city": r["city"],
        "detector": r["detector"],
        "score": float(r["score"]),
        "threshold": float(r["threshold"]),
        "ratio": float(r["ratio"]),
        "band": r["band"],
        "status": statuses.get(pid, "open"),
        "window": STATE.window_of(pid),
        "truth": r["y_label"],
        "signals": {c: clean(r[c]) for c in QUEUE_SIGNALS},
    }


# ==========================================================================
# bootstrap
# ==========================================================================
@app.get("/api/health")
def health() -> JSONResponse:
    frac, label = STATE.progress
    return ok({"ready": STATE.ready, "error": STATE.error,
               "progress": frac, "stage": label,
               "load_seconds": round(STATE.load_seconds, 2),
               "raw_stream_indexed": STATE.events_indexed})


@app.get("/api/bootstrap")
def bootstrap() -> JSONResponse:
    st = S()
    overrides = STORE.operating_points()
    probes = []
    for name in st.probe_names():
        p = st.probes[name]
        m = st.committed_metrics(name)
        thr, committed, is_override = effective_threshold(name)
        probes.append({
            "name": name,
            "description": p.description,
            "loss_type": p.loss_type,
            "threshold": thr,
            "committed_threshold": committed,
            "overridden": is_override,
            "override_note": (overrides.get(name) or {}).get("note", ""),
            "precision_floor": p.precision_floor,
            "precision_floor_met": p.precision_floor_met,
            "train_seconds": p.train_seconds,
            "n_train": p.n_train,
            "n_train_positive": p.n_train_positive,
            "val_precision": (p.val_metrics or {}).get("precision"),
            "val_positives": (p.val_metrics or {}).get("positives"),
            "metrics": m,
        })

    pre = st.pretrain
    return ok({
        "probes": probes,
        "held_out_tasks": [{"name": n, "description": t.description,
                            "loss_type": t.loss_type,
                            "min_precision": t.min_precision,
                            "has_probe": n in st.probes}
                           for n, t in HELD_OUT_TASKS.items()],
        "cost_model": {"description": st.cost.describe(),
                       "fp_margin_frac": st.cost.fp_margin_frac,
                       "fp_fixed_paise": st.cost.fp_fixed_paise,
                       "fn_loss_frac": st.cost.fn_loss_frac,
                       "fn_fixed_paise": st.cost.fn_fixed_paise},
        "dataset": {
            "rows": len(st.df),
            "train": len(st.split.train),
            "val": len(st.split.val),
            "test": len(st.split.test),
            "promoted": st.split.promoted,
            "split_description": st.split.describe(),
            "features": len(st.schema.fields),
            "first_ts": int(st.df.ts.min()),
            "last_ts": int(st.df.ts.max()),
            "customers": int(st.df.customer_key.nunique()),
        },
        "encoder": {
            "params": pre.get("n_params"),
            "embed_dim": pre.get("embed_dim", st.cache.matrix.shape[1]),
            "layers": getattr(st.encoder.cfg, "n_layers", None),
            "d_model": getattr(st.encoder.cfg, "d_model", None),
            "pretrain_seconds": pre.get("seconds"),
            "best_val_loss": pre.get("best_val_loss"),
        },
        "fit_seconds_total": round(
            sum(p.train_seconds for p in st.probes.values()), 2),
        "consistency": st.consistency(),
        "decision_counts": STORE.counts(),
        "raw_stream_indexed": st.events_indexed,
        "live_mode": CFG.live_mode,
    })


# ==========================================================================
# 1. the queue
# ==========================================================================
@app.get("/api/queue")
def queue(
    probe: str = "any",
    scope: Literal["held-out", "validation", "all"] = "held-out",
    band: str = "flagged",
    status: str = "all",
    method: str = "all",
    truth: str = "all",
    q: str = "",
    min_amount: float = 0.0,
    sort: Literal["ratio", "score", "amount", "recent"] = "ratio",
    page: int = 1,
    page_size: int = Query(40, le=200),
) -> JSONResponse:
    st = S()
    df = ranked_frame(probe, scope)
    statuses = STORE.statuses()

    if band != "all":
        wanted = {"flagged": ["flagged"],
                  "elevated+": ["flagged", "elevated"],
                  "watch+": ["flagged", "elevated", "watch"]}.get(band, [band])
        df = df[df.band.isin(wanted)]
    if method != "all":
        df = df[df.method == method]
    if truth == "attack":
        df = df[df.y_label != "benign"]
    elif truth == "benign":
        df = df[df.y_label == "benign"]
    elif truth != "all":
        df = df[df.y_label == truth]
    if min_amount > 0:
        df = df[df.amount >= min_amount * 100]
    if q.strip():
        needle = q.strip().lower()
        df = df[df.payment_id.str.lower().str.contains(needle, regex=False)
                | df.customer_key.str.lower().str.contains(needle, regex=False)
                | df.order_id.str.lower().str.contains(needle, regex=False)]
    if status != "all":
        current = df.payment_id.map(lambda p: statuses.get(str(p), "open"))
        df = df[current == status]

    total = len(df)
    order = {"ratio": ("ratio", False), "score": ("score", False),
             "amount": ("amount", False), "recent": ("ts", False)}[sort]
    df = df.sort_values(order[0], ascending=order[1], kind="stable")

    page = max(1, page)
    start = (page - 1) * page_size
    window = df.iloc[start:start + page_size]

    return ok({
        "total": total,
        "page": page,
        "page_size": page_size,
        "pages": max(1, math.ceil(total / page_size)),
        "rows": [row_payload(r, statuses) for _, r in window.iterrows()],
        "methods": sorted(st.df.method.unique().tolist()),
        "labels": sorted(st.df.y_label.unique().tolist()),
    })


@app.get("/api/queue/stats")
def queue_stats(probe: str = "any",
                scope: Literal["held-out", "validation", "all"] = "held-out"
                ) -> JSONResponse:
    st = S()
    df = ranked_frame(probe, scope)
    statuses = STORE.statuses()
    current = df.payment_id.map(lambda p: statuses.get(str(p), "open"))

    flagged = df[df.band == "flagged"]
    open_flagged = flagged[current.loc[flagged.index] == "open"]

    by_band = df.band.value_counts().to_dict()
    by_status = current.value_counts().to_dict()

    # "Exposure" is the amount sitting in undecided alerts. Deliberately not
    # called "loss prevented": until a case is worked, nothing is prevented.
    exposure = float(open_flagged.amount.sum())

    caught = int((flagged.y_label != "benign").sum())
    return ok({
        "in_scope": len(df),
        "flagged": len(flagged),
        "open": int(len(open_flagged)),
        "alert_rate": len(flagged) / len(df) if len(df) else 0.0,
        "exposure_paise": exposure,
        "by_band": {b: int(by_band.get(b, 0))
                    for b in ("flagged", "elevated", "watch", "cleared")},
        "by_status": {k: int(v) for k, v in by_status.items()},
        "flagged_true_positives": caught,
        "flagged_precision": caught / len(flagged) if len(flagged) else None,
        "decided_total": sum(STORE.counts().values()),
    })


# ==========================================================================
# 2. one case
# ==========================================================================
@app.get("/api/payments/{payment_id}")
def payment(payment_id: str) -> JSONResponse:
    st = S()
    idx = st.row_of.get(payment_id)
    if idx is None:
        raise HTTPException(404, f"no payment {payment_id!r} in the feature store")
    r = st.df.iloc[idx]

    detectors = []
    for name in st.probe_names():
        thr, committed, overridden = effective_threshold(name)
        score = float(st.scores[name][idx])
        detectors.append({
            "name": name,
            "description": st.probes[name].description,
            "score": score,
            "threshold": thr,
            "committed_threshold": committed,
            "overridden": overridden,
            "flagged": score >= thr,
            "band": st.band(score, thr),
        })
    detectors.sort(key=lambda d: -(d["score"] / max(d["threshold"], 1e-9)))

    # Identity history: what else this customer did, in time order, with the
    # decision-time row marked. This is the context that makes a velocity
    # feature legible - "16 cards in 24h" means nothing until you see them.
    rows = st.rows_of_customer.get(str(r["customer_key"]), np.array([], dtype=int))
    hist_idx = rows[max(0, int(np.searchsorted(rows, idx)) - 12):
                    int(np.searchsorted(rows, idx)) + 6]
    top_detector = detectors[0]["name"] if detectors else None
    history = [{
        "payment_id": str(st.df.payment_id.iloc[i]),
        "ts": int(st.df.ts.iloc[i]),
        "amount_paise": float(st.df.amount.iloc[i]),
        "method": st.df.method.iloc[i],
        "failed": int(st.df.attempt_failed.iloc[i]),
        "error_reason": st.df.error_reason.iloc[i],
        "truth": st.df.y_label.iloc[i],
        "score": (float(st.scores[top_detector][i]) if top_detector else None),
        "is_this": bool(i == idx),
    } for i in hist_idx]

    features = {c: clean(r[c]) for c in st.schema.fields}
    raw = st.raw_events(payment_id)

    return ok({
        "payment_id": payment_id,
        "order_id": r["order_id"],
        "customer_key": r["customer_key"],
        "card_key": r["card_key"],
        "ts": int(r["ts"]),
        "amount_paise": float(r["amount"]),
        "method": r["method"],
        "category": r["category"],
        "city": r["city"],
        "failed": int(r["attempt_failed"]),
        "error": {k: r[k] for k in ("error_reason", "error_source",
                                    "error_step", "error_code")},
        "window": st.window_of(payment_id),
        "truth": {"label": r["y_label"], "episode": r["y_episode"],
                  "refunded": int(r["y_refunded"]),
                  "disputed": int(r["y_disputed"]),
                  "dispute_reason": r["y_dispute_reason"],
                  "captured": int(r["y_captured"])},
        "detectors": detectors,
        "features": features,
        "feature_order": st.schema.fields,
        "categorical": st.schema.categorical,
        "history": history,
        "decisions": STORE.history(payment_id),
        "raw_events": raw,
        "raw_source": ("captured webhook stream" if raw
                       else "reconstructed from the feature row"),
        "embedding": clean(st.cache.lookup([payment_id])[0]),
    })


@app.post("/api/payments/{payment_id}/explain")
def explain(payment_id: str,
            probe: str = Body(..., embed=True)) -> JSONResponse:
    """Masked-field attribution for one payment under one detector.

    The only handler that runs the encoder. 43 forward passes in one batch; the
    elapsed time is returned so the UI can show what the audit trail actually
    costs instead of quoting a number from a README.
    """
    st = S()
    idx = st.row_of.get(payment_id)
    if idx is None:
        raise HTTPException(404, f"no payment {payment_id!r}")
    if probe not in st.probes:
        raise HTTPException(404, f"no probe named {probe!r}")

    row = st.df.iloc[[idx]]
    t0 = time.perf_counter()
    explanation = MaskedFieldExplainer(
        st.encoder, st.schema, st.probes[probe]).explain(row)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    payload = explanation.to_dict()
    payload["elapsed_ms"] = round(elapsed_ms, 1)
    payload["encoder_passes"] = len(st.schema.fields) + 1
    thr, committed, overridden = effective_threshold(probe)
    payload["threshold"] = thr
    payload["committed_threshold"] = committed
    payload["overridden"] = overridden
    payload["flagged"] = payload["score"] >= thr
    return ok(payload)


class DecisionIn(BaseModel):
    action: Literal["block", "allow", "escalate", "reopen"]
    note: str = ""
    analyst: str = "analyst"
    probe: str | None = None


@app.post("/api/payments/{payment_id}/decision")
def decide(payment_id: str, body: DecisionIn) -> JSONResponse:
    st = S()
    idx = st.row_of.get(payment_id)
    if idx is None:
        raise HTTPException(404, f"no payment {payment_id!r}")

    probe = body.probe if body.probe in st.probes else None
    score = float(st.scores[probe][idx]) if probe else None
    thr = effective_threshold(probe)[0] if probe else None

    record = STORE.record(payment_id=payment_id, action=body.action,
                          note=body.note, analyst=body.analyst, probe=probe,
                          score=score, threshold=thr,
                          amount=float(st.df.amount.iloc[idx]))
    return ok({"decision": record,
               "history": STORE.history(payment_id),
               "counts": STORE.counts()})


@app.post("/api/decisions/bulk")
def decide_bulk(payment_ids: list[str] = Body(...),
                action: Literal["block", "allow", "escalate", "reopen"] = Body(...),
                note: str = Body(""),
                analyst: str = Body("analyst"),
                probe: str | None = Body(None)) -> JSONResponse:
    """Clear a batch of cases in one action - the thing a queue exists for."""
    st = S()
    done = 0
    for pid in payment_ids[:500]:
        idx = st.row_of.get(pid)
        if idx is None:
            continue
        p = probe if probe in st.probes else None
        STORE.record(payment_id=pid, action=action, note=note, analyst=analyst,
                     probe=p,
                     score=float(st.scores[p][idx]) if p else None,
                     threshold=effective_threshold(p)[0] if p else None,
                     amount=float(st.df.amount.iloc[idx]))
        done += 1
    return ok({"decided": done, "counts": STORE.counts()})


@app.get("/api/decisions")
def decisions(limit: int = Query(150, le=1000)) -> JSONResponse:
    return ok({"rows": STORE.recent(limit), "counts": STORE.counts()})


@app.post("/api/decisions/reset")
def decisions_reset() -> JSONResponse:
    """Wipe the case log and every threshold override. For a clean demo."""
    STORE.reset()
    return ok({"reset": True, "counts": STORE.counts()})


# ==========================================================================
# 3. detectors
# ==========================================================================
def _cost_model(overrides: dict[str, Any] | None) -> CostModel:
    """The default cost model, with any explicitly supplied field replaced.

    ``None`` means "not supplied" rather than "set to nothing" - the query
    parameters arrive as ``None`` when omitted, and letting one through would
    replace a stated assumption with a null and crash the sweep.
    """
    supplied = {k: v for k, v in (overrides or {}).items() if v is not None}
    if not supplied:
        return STATE.cost
    base = STATE.cost
    return CostModel(
        fp_margin_frac=float(supplied.get("fp_margin_frac",
                                          base.fp_margin_frac)),
        fp_fixed_paise=int(supplied.get("fp_fixed_paise",
                                        base.fp_fixed_paise)),
        fn_loss_frac=float(supplied.get("fn_loss_frac", base.fn_loss_frac)),
        fn_fixed_paise=int(supplied.get("fn_fixed_paise",
                                        base.fn_fixed_paise)),
    )


@app.get("/api/probes/{name}")
def probe_detail(name: str, cost_fp_margin: float | None = None,
                 cost_fn_fixed_paise: int | None = None) -> JSONResponse:
    """Everything the detector page needs: committed metrics, curves, caveats.

    ``cost_*`` query parameters re-run the sweep under a different assumption.
    That is the point of the cost model being a parameter: the honest answer to
    "what if a blocked customer costs you more than 15% of the basket" is a
    recomputed curve, not a shrug.
    """
    st = S()
    if name not in st.probes:
        raise HTTPException(404, f"no probe named {name!r}")

    probe = st.probes[name]
    committed = st.committed_metrics(name)
    thr, committed_thr, overridden = effective_threshold(name)

    test = st.split.test
    scores = probe.score(st.X["test"])
    y = st.labels_for(name, test)
    amounts = test["amount"].to_numpy()
    cost = _cost_model({"fp_margin_frac": cost_fp_margin,
                        "fn_fixed_paise": cost_fn_fixed_paise})

    sweep = threshold_sweep(y, scores, amounts, cost)
    # Clip the axis to a sane operating band. Past ~8x the shipped alert rate
    # you are blocking real customers wholesale and the curve is noise.
    committed_alert = float(committed.get("alert_rate")
                            or (scores >= committed_thr).mean())
    x_max = float(min(1.0, max(0.05, committed_alert * 8)))
    sweep = sweep[sweep.alert_rate <= x_max]

    curve = [{"alert_rate": float(r.alert_rate),
              "threshold": float(r.threshold),
              "precision": float(r.precision),
              "recall": float(r.recall),
              "fp_cost": float(r.fp_cost_paise) / 100,
              "fn_cost": float(r.fn_cost_paise) / 100,
              "total_cost": float(r.total_cost_paise) / 100}
             for _, r in sweep.iterrows()]

    # Score histogram, log-spaced counts. The bimodality is the visual argument
    # for why the cost curve is drawn against alert rate and not threshold.
    counts, edges = np.histogram(scores, bins=48, range=(0.0, 1.0))
    histogram = [{"x0": float(edges[i]), "x1": float(edges[i + 1]),
                  "n": int(counts[i])} for i in range(len(counts))]

    val = probe.val_metrics or {}
    caveat = None
    val_p, test_p = val.get("precision"), committed.get("precision")
    if val_p is not None and test_p is not None and val_p - test_p > 0.10:
        caveat = {
            "kind": "threshold_did_not_hold",
            "val_precision": val_p,
            "test_precision": test_p,
            "val_positives": val.get("positives"),
            "roc_auc": committed.get("roc_auc"),
            "text": (f"This operating point was fitted to "
                     f"{val.get('positives', 0)} validation positives, reached "
                     f"{val_p:.1%} precision there, and delivers {test_p:.1%} on "
                     f"the held-out window. With rare classes the threshold is a "
                     f"noisier estimate than the ranking is - ROC-AUC "
                     f"{committed.get('roc_auc', 0):.3f} says the encoder still "
                     f"separates the class. The fix is more data, not a "
                     f"better-sounding number."),
        }

    return ok({
        "name": name,
        "description": probe.description,
        "loss_type": probe.loss_type,
        "threshold": thr,
        "committed_threshold": committed_thr,
        "overridden": overridden,
        "precision_floor": probe.precision_floor,
        "precision_floor_met": probe.precision_floor_met,
        "train_seconds": probe.train_seconds,
        "n_train": probe.n_train,
        "n_train_positive": probe.n_train_positive,
        "embed_dim": probe.embed_dim,
        "trained_at": probe.trained_at,
        "metrics": committed,
        "val_metrics": val,
        "curve": curve,
        "histogram": histogram,
        "committed_alert_rate": committed_alert,
        "caveat": caveat,
        "cost_model": {"description": cost.describe(),
                       "fp_margin_frac": cost.fp_margin_frac,
                       "fp_fixed_paise": cost.fp_fixed_paise,
                       "fn_loss_frac": cost.fn_loss_frac,
                       "fn_fixed_paise": cost.fn_fixed_paise},
        "recomputed_curve": cost_fp_margin is not None
        or cost_fn_fixed_paise is not None,
    })


class ThresholdIn(BaseModel):
    threshold: float = Field(..., ge=0.0, le=1.0)
    apply: bool = False
    note: str = ""
    analyst: str = "analyst"


@app.post("/api/probes/{name}/threshold")
def set_threshold(name: str, body: ThresholdIn) -> JSONResponse:
    """Preview, or commit, a new operating point.

    Committing writes an override to the decision store - it does not touch the
    joblib on disk and it does not touch ``probe_report.json``. The published
    result keeps meaning what it meant; the queue starts using the analyst's
    number. Both are shown side by side wherever they differ.
    """
    st = S()
    if name not in st.probes:
        raise HTTPException(404, f"no probe named {name!r}")

    test = st.split.test
    scores = st.probes[name].score(st.X["test"])
    y = st.labels_for(name, test)
    amounts = test["amount"].to_numpy()
    at = binary_metrics(y, scores, body.threshold, amounts, st.cost)

    if body.apply:
        STORE.set_operating_point(name, body.threshold, note=body.note,
                                  analyst=body.analyst)

    return ok({"name": name, "threshold": body.threshold,
               "applied": body.apply, "recomputed": True, "metrics": at,
               "committed_threshold": float(st.probes[name].threshold),
               "committed_metrics": st.committed_metrics(name)})


@app.delete("/api/probes/{name}/threshold")
def clear_threshold(name: str) -> JSONResponse:
    STORE.clear_operating_point(name)
    return ok({"name": name, "reverted_to": float(S().probes[name].threshold)})


# ==========================================================================
# 4. train a new detector, live
# ==========================================================================
class TrainIn(BaseModel):
    mode: Literal["held_out", "paste", "query"]
    name: str = "new_task"
    #: held_out
    task: str | None = None
    #: paste
    payment_ids: list[str] = Field(default_factory=list)
    #: query
    query: str | None = None
    min_precision: float = 0.0


def _resolve_task(body: TrainIn) -> tuple[TaskSpec, str | None]:
    st = S()
    if body.mode == "held_out":
        if body.task not in HELD_OUT_TASKS:
            raise HTTPException(400, f"{body.task!r} is not a held-out task; "
                                     f"expected one of "
                                     f"{', '.join(HELD_OUT_TASKS)}")
        task = HELD_OUT_TASKS[body.task]
        return task, ("No probe for this exists on disk - check "
                      "artifacts/probes/ and kavach/probes/tasks.py. It was "
                      "generated in the data and seen by the encoder during "
                      "pretraining, unlabelled, like every other row.")

    if body.mode == "paste":
        known = set(st.df["payment_id"])
        ids = {i.strip() for i in body.payment_ids if i.strip()}
        unknown = ids - known
        ids &= known
        if len(ids) < 5:
            raise HTTPException(
                400, f"only {len(ids)} of the pasted ids are in this dataset - "
                     f"need at least 5 to fit anything meaningful."
                     + (f" Unrecognised: {', '.join(sorted(unknown)[:3])}"
                        if unknown else ""))
        task = TaskSpec(
            name=body.name or "pasted_risk",
            description=f"Defined live from {len(ids)} pasted examples",
            target=lambda d, _ids=frozenset(ids): d["payment_id"].isin(
                _ids).to_numpy(),
            loss_type="defined live in the console",
            min_precision=body.min_precision)
        return task, (f"{len(ids)} pasted positives"
                      + (f", {len(unknown)} unrecognised id(s) ignored"
                         if unknown else "")
                      + ". Few-shot: read the ranking (ROC-AUC) as the result, "
                        "not the precision.")

    if not (body.query or "").strip():
        raise HTTPException(400, "a query is required in query mode")
    try:
        task = from_query(body.name or "custom_task",
                          "Defined live in the console", body.query,
                          min_precision=body.min_precision)
        task.labels(st.split.train.head(5))     # fail fast on a bad query
    except Exception as exc:                     # noqa: BLE001
        raise HTTPException(400, str(exc)) from None
    return task, None


@app.post("/api/tasks/train")
def train_task(body: TrainIn) -> JSONResponse:
    """Fit a probe on the frozen embeddings and score it. The demo moment.

    Identical code path to the shipped probes - :func:`train_probe`, same
    splits, threshold picked on validation, test touched once. There is no
    special case for the live path, which is the only reason the elapsed time
    on screen means anything.
    """
    st = S()
    task, note = _resolve_task(body)

    try:
        y = {k: task.labels(part) for k, part in
             (("train", st.split.train), ("val", st.split.val),
              ("test", st.split.test))}
    except Exception as exc:                     # noqa: BLE001
        raise HTTPException(400, f"could not evaluate that definition: {exc}") \
            from None

    if int(y["train"].sum()) < 5:
        raise HTTPException(
            400, f"only {int(y['train'].sum())} training positives - not enough "
                 f"to fit anything meaningful. Broaden the definition or add "
                 f"more examples.")

    thin = int(y["test"].sum()) < 5
    t0 = time.perf_counter()
    probe = train_probe(
        task,
        X_train=st.X["train"], y_train=y["train"],
        X_val=st.X["val"], y_val=y["val"],
        amounts_val=st.split.val["amount"].to_numpy(),
        X_test=st.X["test"], y_test=y["test"],
        amounts_test=st.split.test["amount"].to_numpy(),
        cost=st.cost)
    elapsed = time.perf_counter() - t0

    scores = probe.score(st.X["test"])
    ranked = st.split.test.assign(score=scores).sort_values(
        "score", ascending=False).head(15)
    surfaced = [{
        "payment_id": str(r.payment_id),
        "score": float(r.score),
        "truth": r.y_label,
        "method": r.method,
        "amount_paise": float(r.amount),
        "refund_ratio_30d": float(r.cust_refund_ratio_30d),
        "distinct_cards_24h": int(r.cust_distinct_cards_24h),
        # split.test carries a reset RangeIndex, so the label array and the
        # frame share positions and the row's index IS its position in y.
        "hit": bool(y["test"][int(r.name)]),
    } for _, r in ranked.iterrows()]

    LIVE[task.name] = {"probe": probe, "elapsed": elapsed, "thin": thin}

    return ok({
        "name": task.name,
        "description": task.description,
        "elapsed_seconds": round(elapsed, 3),
        "fit_seconds": round(probe.train_seconds, 3),
        "encoder_touched": False,
        "thin_test": thin,
        "note": note,
        "positives": {k: int(v.sum()) for k, v in y.items()},
        "threshold": probe.threshold,
        "precision_floor": probe.precision_floor,
        "precision_floor_met": probe.precision_floor_met,
        "metrics": probe.metrics,
        "val_metrics": probe.val_metrics,
        "surfaced": surfaced,
        "deployed": task.name in st.probes,
    })


@app.get("/api/tasks/live")
def live_tasks() -> JSONResponse:
    """Probes trained in this session but not yet written to disk."""
    st = S()
    return ok({"rows": [{
        "name": name, "elapsed_seconds": round(v["elapsed"], 3),
        "thin_test": v["thin"], "metrics": v["probe"].metrics,
        "deployed": name in st.probes,
    } for name, v in LIVE.items()]})


@app.post("/api/tasks/deploy")
def deploy_task(name: str = Body(..., embed=True)) -> JSONResponse:
    """Write a live-trained probe to ``artifacts/probes/`` and put it in the queue.

    This is what turns the demo moment into a usable one: the detector the panel
    just named starts producing alerts alongside the shipped five. Its metrics
    are *not* written into ``probe_report.json`` - that file is the committed
    record behind the README table and a probe fitted thirty seconds ago has no
    business in it.
    """
    st = S()
    held = LIVE.get(name)
    if held is None:
        raise HTTPException(404, f"no live probe named {name!r} in this session")
    path = st.registry.save(held["probe"])
    st.reload_probes()
    return ok({"name": name, "path": str(path), "deployed": True,
               "probes": st.probe_names()})


@app.delete("/api/tasks/{name}")
def undeploy_task(name: str) -> JSONResponse:
    """Remove a probe from disk. Only ever a live-trained one.

    The five committed probes are guarded: deleting one would silently
    invalidate every number in ``probe_report.json`` and the README table.
    """
    st = S()
    if name in BUILTIN_TASKS:
        raise HTTPException(
            400, f"{name!r} is a committed probe - deleting it would invalidate "
                 f"the published results. Retrain the pipeline instead.")
    path = st.registry.dir / f"{name}.joblib"
    if not path.exists():
        raise HTTPException(404, f"no probe on disk named {name!r}")
    path.unlink()
    STORE.clear_operating_point(name)
    st.reload_probes()
    return ok({"name": name, "removed": True, "probes": st.probe_names()})


# ==========================================================================
# 5. the evidence pages
# ==========================================================================
@app.get("/api/encoder")
def encoder_detail() -> JSONResponse:
    st = S()
    pre = st.pretrain
    per_field = pre.get("val_loss_per_field", {})
    return ok({
        "params": pre.get("n_params"),
        "embed_dim": pre.get("embed_dim"),
        "d_model": getattr(st.encoder.cfg, "d_model", None),
        "layers": getattr(st.encoder.cfg, "n_layers", None),
        "heads": getattr(st.encoder.cfg, "n_heads", None),
        "seconds": pre.get("seconds"),
        "best_epoch": pre.get("best_epoch"),
        "best_val_loss": pre.get("best_val_loss"),
        "train_rows": pre.get("train_rows"),
        "val_rows": pre.get("val_rows"),
        "history": pre.get("history", []),
        "per_field_loss": [{"field": k, "loss": v}
                           for k, v in sorted(per_field.items(),
                                              key=lambda kv: -kv[1])],
        "fields": st.schema.fields,
        "categorical": st.schema.categorical,
        "numerical": st.schema.numerical,
    })


@app.get("/api/ablation")
def ablation() -> JSONResponse:
    st = S()
    if not st.ablation:
        return ok({"available": False,
                   "how": "python -m kavach.eval.ablation"})
    return ok({"available": True, **st.ablation})


@app.get("/api/architecture")
def architecture() -> JSONResponse:
    """The numbers the pitch rests on, each traced to the file it comes from."""
    st = S()
    return ok({
        "claims": [
            {"label": "Encoder parameters",
             "value": f"{st.pretrain.get('n_params', 0):,}",
             "source": "artifacts/pretrain.json"},
            {"label": f"{len(st.probes)} probes fitted in",
             "value": f"{sum(p.train_seconds for p in st.probes.values()):.2f}s",
             "source": "artifacts/probe_report.json"},
            {"label": "Payment attempts",
             "value": f"{len(st.df):,}",
             "source": "data/processed/features.parquet"},
            {"label": "Held-out rows",
             "value": f"{len(st.split.test):,}",
             "source": "kavach/data/splits.py"},
        ],
        "split_description": st.split.describe(),
        "cost_model": st.cost.describe(),
        "held_out_tasks": list(HELD_OUT_TASKS),
        "builtin_tasks": list(BUILTIN_TASKS),
        "consistency": st.consistency(),
    })


# ==========================================================================
# static app
# ==========================================================================
@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/", StaticFiles(directory=STATIC), name="static")
