"""Risk console tests: the API contract the dashboard is built against.

Integration tests - they boot the real app against the real artifacts, because
the failure modes worth catching here are integration failures. A handler that
returns NaN, a queue that silently drops the scope filter, a threshold override
that leaks into the committed metrics: none of those show up in a unit test with
a mocked state.

The decision store is redirected to a temp file so a test run never touches the
analyst's real case log.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from kavach.config import CFG

pytestmark = pytest.mark.skipif(
    not (CFG.artifact_dir / "encoder.pt").exists()
    or not (CFG.processed_dir / "features.parquet").exists()
    or not any((CFG.artifact_dir / "probes").glob("*.joblib")),
    reason="no trained artifacts; run `make all` first",
)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from kavach.serve import api as api_module
    from kavach.serve.store import DecisionStore

    # Never write to the real case log from a test run.
    api_module.STORE = DecisionStore(
        tmp_path_factory.mktemp("store") / "decisions.db")
    from kavach.serve.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def probe_name(client):
    return client.get("/api/bootstrap").json()["probes"][0]["name"]


# ==========================================================================
# JSON hygiene
# ==========================================================================
def _walk(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)
    else:
        yield obj


def test_every_response_is_strictly_valid_json(client, probe_name):
    """No bare NaN or Infinity anywhere.

    ``json.dumps`` emits ``NaN`` for a float nan, which ``JSON.parse`` rejects.
    Rare-class metrics produce nan routinely, so this is the single most likely
    way for a page to go blank in front of an audience.
    """
    paths = ["/api/health", "/api/bootstrap", "/api/queue", "/api/queue/stats",
             f"/api/probes/{probe_name}", "/api/encoder", "/api/ablation",
             "/api/architecture", "/api/decisions"]
    for path in paths:
        res = client.get(path)
        assert res.status_code == 200, path
        raw = res.content.decode("utf-8")
        assert "NaN" not in raw and "Infinity" not in raw, f"{path} emitted NaN"
        for value in _walk(json.loads(raw)):
            assert not (isinstance(value, float) and not math.isfinite(value))


# ==========================================================================
# the numbers on screen are the committed numbers
# ==========================================================================
def test_reported_metrics_come_from_the_committed_report(client):
    """The console must not quietly disagree with probe_report.json.

    Everything the UI labels as this project's held-out result is read from the
    same file the README table is generated from. If this test fails, a number
    on a screen has drifted from a number in the document, which is the exact
    failure the consistency check in the sidebar exists to catch.
    """
    report = json.loads((CFG.artifact_dir / "probe_report.json")
                        .read_text(encoding="utf-8"))["probes"]
    for entry in client.get("/api/bootstrap").json()["probes"]:
        filed = report.get(entry["name"])
        if not filed:
            continue                      # a probe deployed live, not committed
        for key in ("precision", "recall", "pr_auc", "roc_auc", "fp", "fn"):
            assert entry["metrics"][key] == pytest.approx(filed["test"][key]), \
                f"{entry['name']}.{key} disagrees with probe_report.json"


def test_bootstrap_reports_no_consistency_drift(client):
    assert client.get("/api/bootstrap").json()["consistency"] == []


# ==========================================================================
# queue
# ==========================================================================
def test_queue_scope_is_actually_a_held_out_filter(client):
    rows = client.get("/api/queue?scope=held-out&band=all&status=all"
                      "&page_size=60").json()["rows"]
    assert rows
    assert {r["window"] for r in rows} == {"held-out"}


def test_queue_flagged_band_only_returns_rows_past_threshold(client, probe_name):
    data = client.get(f"/api/queue?probe={probe_name}&band=flagged"
                      f"&status=all&page_size=50").json()
    for r in data["rows"]:
        assert r["score"] >= r["threshold"], r["payment_id"]
        assert r["band"] == "flagged"


def test_queue_any_detector_picks_the_most_over_threshold(client):
    """``probe=any`` must rank by score/threshold, not raw score.

    Thresholds span 0.72 to 0.98 across the shipped detectors, so a raw-score
    ranking would hand the top of the queue to whichever detector happens to sit
    lowest regardless of whether its alerts mattered.
    """
    rows = client.get("/api/queue?probe=any&band=all&status=all"
                      "&sort=ratio&page_size=40").json()["rows"]
    ratios = [r["ratio"] for r in rows]
    assert ratios == sorted(ratios, reverse=True)
    for r in rows:
        assert r["ratio"] == pytest.approx(r["score"] / r["threshold"])


def test_queue_search_matches_a_known_payment(client):
    pid = client.get("/api/queue?band=all&status=all&page_size=1"
                     ).json()["rows"][0]["payment_id"]
    found = client.get(f"/api/queue?q={pid}&band=all&status=all").json()
    assert found["total"] >= 1
    assert any(r["payment_id"] == pid for r in found["rows"])


# ==========================================================================
# a case
# ==========================================================================
def test_case_carries_every_detector_and_no_target_in_the_features(client):
    pid = client.get("/api/queue?band=all&status=all&page_size=1"
                     ).json()["rows"][0]["payment_id"]
    case = client.get(f"/api/payments/{pid}").json()

    names = {d["name"] for d in case["detectors"]}
    assert names == set(client.get("/api/bootstrap").json()
                        and [p["name"] for p in
                             client.get("/api/bootstrap").json()["probes"]])
    # The feature panel must never show a target column. Same rule as the
    # featuriser's gate, asserted at the edge the user actually sees.
    assert not [c for c in case["features"] if c.startswith("y_")]
    assert case["truth"]["label"]                  # ground truth is separate


def test_case_404s_on_an_unknown_payment(client):
    assert client.get("/api/payments/pay_definitelyNotReal").status_code == 404


def test_explanation_matches_the_probe_score(client, probe_name):
    pid = client.get(f"/api/queue?probe={probe_name}&band=flagged"
                     f"&status=all&page_size=1").json()["rows"][0]["payment_id"]
    case = client.get(f"/api/payments/{pid}").json()
    ex = client.post(f"/api/payments/{pid}/explain",
                     json={"probe": probe_name}).json()

    filed = next(d for d in case["detectors"] if d["name"] == probe_name)
    assert ex["score"] == pytest.approx(filed["score"])
    assert ex["flagged"] is True
    assert ex["encoder_passes"] == len(case["feature_order"]) + 1
    assert {r["field"] for r in ex["reasons"]} == set(case["feature_order"])


# ==========================================================================
# decisions
# ==========================================================================
def test_decisions_are_append_only_and_set_the_current_status(client):
    pid = client.get("/api/queue?band=all&status=all&page_size=1"
                     ).json()["rows"][0]["payment_id"]

    first = client.post(f"/api/payments/{pid}/decision",
                        json={"action": "block", "note": "test block",
                              "analyst": "pytest"}).json()
    assert first["decision"]["status"] == "blocked"

    second = client.post(f"/api/payments/{pid}/decision",
                         json={"action": "reopen", "note": "test reopen",
                               "analyst": "pytest"}).json()
    assert second["decision"]["status"] == "open"
    # The block is still on the record - a reopen adds an entry, it does not
    # delete the first one. That is what makes the log auditable.
    assert len(second["history"]) == 2
    assert {d["action"] for d in second["history"]} == {"block", "reopen"}

    listed = client.get(f"/api/queue?q={pid}&band=all&status=open").json()
    assert any(r["payment_id"] == pid for r in listed["rows"])


def test_unknown_action_is_rejected(client):
    pid = client.get("/api/queue?band=all&status=all&page_size=1"
                     ).json()["rows"][0]["payment_id"]
    res = client.post(f"/api/payments/{pid}/decision", json={"action": "delete"})
    assert res.status_code == 422


# ==========================================================================
# operating points
# ==========================================================================
def test_threshold_override_moves_the_queue_but_not_the_committed_metrics(
        client, probe_name):
    """An analyst tuning a detector must not rewrite the published result."""
    committed = client.get(f"/api/probes/{probe_name}").json()
    before = client.get(f"/api/queue?probe={probe_name}&band=flagged"
                        f"&status=all").json()["total"]

    # A deliberately loose threshold: more alerts, same reported numbers.
    client.post(f"/api/probes/{probe_name}/threshold",
                json={"threshold": 0.30, "apply": True, "analyst": "pytest"})
    try:
        after = client.get(f"/api/queue?probe={probe_name}&band=flagged"
                           f"&status=all").json()["total"]
        detail = client.get(f"/api/probes/{probe_name}").json()

        assert after > before, "loosening the threshold produced no new alerts"
        assert detail["overridden"] is True
        assert detail["threshold"] == pytest.approx(0.30)
        assert detail["committed_threshold"] == pytest.approx(
            committed["committed_threshold"])
        assert detail["metrics"]["precision"] == pytest.approx(
            committed["metrics"]["precision"])
    finally:
        client.delete(f"/api/probes/{probe_name}/threshold")

    assert client.get(f"/api/probes/{probe_name}").json()["overridden"] is False


def test_threshold_preview_does_not_persist(client, probe_name):
    client.post(f"/api/probes/{probe_name}/threshold",
                json={"threshold": 0.42, "apply": False})
    assert client.get(f"/api/probes/{probe_name}").json()["overridden"] is False


# ==========================================================================
# live training
# ==========================================================================
def test_held_out_task_trains_and_is_not_already_on_disk(client):
    from kavach.probes.tasks import HELD_OUT_TASKS

    shipped = {p["name"] for p in client.get("/api/bootstrap").json()["probes"]}
    name = next(n for n in HELD_OUT_TASKS if n not in shipped)

    res = client.post("/api/tasks/train",
                      json={"mode": "held_out", "task": name})
    assert res.status_code == 200
    out = res.json()
    assert out["encoder_touched"] is False
    assert out["positives"]["train"] > 0
    assert 0.0 <= out["metrics"]["roc_auc"] <= 1.0
    # The claim being tested is that a new task costs a second, not a retrain.
    assert out["elapsed_seconds"] < 15


def test_a_task_defined_over_a_feature_is_rejected(client):
    """The guard that keeps a live-defined task from being circular."""
    res = client.post("/api/tasks/train",
                      json={"mode": "query", "name": "circular",
                            "query": "amount > 1000"})
    assert res.status_code == 400
    assert "circular" in res.json()["detail"]


def test_a_mirrored_target_is_rejected(client):
    res = client.post("/api/tasks/train",
                      json={"mode": "query", "name": "mirror",
                            "query": "y_failed == 1"})
    assert res.status_code == 400
    assert "mirrors the feature" in res.json()["detail"]


def test_too_few_pasted_examples_fails_with_a_readable_message(client):
    res = client.post("/api/tasks/train",
                      json={"mode": "paste", "name": "tiny",
                            "payment_ids": ["pay_nope", "pay_alsoNope"]})
    assert res.status_code == 400
    assert "at least 5" in res.json()["detail"]


def test_a_committed_probe_cannot_be_deleted(client):
    """Deleting one would silently invalidate every number in the README."""
    res = client.delete("/api/tasks/fraud_any")
    assert res.status_code == 400
    assert "committed probe" in res.json()["detail"]
    assert (CFG.artifact_dir / "probes" / "fraud_any.joblib").exists()


# ==========================================================================
# the static app is actually served
# ==========================================================================
def test_the_console_serves_its_own_frontend(client):
    index = client.get("/")
    assert index.status_code == 200
    body = index.text
    for asset in ("core.js", "queue.js", "case.js", "detectors.js",
                  "train.js", "evidence.js", "app.js", "app.css"):
        assert asset in body, f"{asset} is not referenced by index.html"
        assert client.get("/" + asset).status_code == 200, asset

def test_the_console_loads_nothing_from_the_network():
    """No CDN, no webfont, no external fetch.

    The console has to open on a laptop with no network - a venue's wifi is not
    allowed to be a dependency of a live demo. Matched against *loading*
    constructs specifically rather than the string "https://", because the
    pipeline panel legitimately prints ``https://api.razorpay.com`` as
    documentation text and a blunter check would forbid saying the word.
    """
    static = Path(__file__).resolve().parents[1] / "kavach" / "serve" / "static"
    offsite = re.compile(
        r"""(?:src|href)\s*=\s*["']\s*(?:https?:)?//"""     # <script src>, <link href>
        r"""|@import\s+(?:url\()?["']?\s*(?:https?:)?//"""  # css @import
        r"""|url\(\s*["']?\s*(?:https?:)?//"""              # css url()
        r"""|\bfetch\(\s*["'`]\s*(?:https?:)?//"""          # runtime fetch
        r"""|\bnew\s+(?:WebSocket|EventSource|Worker)\s*\(\s*["'`]\s*\w""",
        re.IGNORECASE)

    files = sorted(static.glob("*"))
    assert files, "no static assets found"
    for path in files:
        text = path.read_text(encoding="utf-8")
        hit = offsite.search(text)
        assert hit is None, (
            f"{path.name} loads from the network: {hit.group(0)!r}")
