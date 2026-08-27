"""Everything expensive, loaded exactly once, at process start.

The dashboard is a review tool, not a batch job: an analyst clicks through
alerts one at a time and every click has to answer in milliseconds. So the
encoder, the embedding cache, the probes and the scores for every payment are
resident in memory before the first request is served, and no request path is
ever allowed to rebuild any of them.

WHAT IS PRECOMPUTED AND WHY
---------------------------
* **Scores for every probe over every captured payment.** 34,743 rows against a
  128-dim embedding is one matrix product per probe - a few milliseconds - so
  there is no reason to do it lazily and every reason not to: it makes the queue
  a dataframe filter rather than a model call.
* **A customer index.** Case review always asks "what else has this identity
  done", and grouping 34,743 rows per request would be the slowest thing in the
  app.
* **A byte-offset index into the raw webhook stream**, when that file is present.
  ``events.jsonl`` is gitignored and regenerated, so the dashboard has to work
  without it - but when it is there, the case view shows the *actual* signed
  payload the receiver stored rather than one reconstructed from the feature
  row. Built on a background thread so it never delays startup.

WHAT IS NOT PRECOMPUTED
-----------------------
Explanations. A masked-field attribution is 43 encoder passes (~57ms) and is
only interesting for the row a human is currently looking at, so it is computed
on request. Precomputing 34,743 of them would cost half an hour and be thrown
away.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import CFG
from ..data.splits import Split, time_split
from ..eval.metrics import CostModel
from ..model.embed import EmbeddingCache, load_encoder
from ..probes.probe import Probe, ProbeRegistry
from ..probes.tasks import ALL_TASKS

#: Prefix that locates a payment id inside a raw webhook envelope. The last
#: four bytes are part of the value, so the id starts at ``len(NEEDLE) - 4``.
NEEDLE = b'"id":"pay_'

#: Risk bands used across the UI. Fractions of the way from 0 to the operating
#: threshold, then above it. A band is a triage aid, not a calibrated
#: probability - the probes are trained with ``class_weight="balanced"``, which
#: deliberately distorts the score into a ranking.
BANDS = ("cleared", "watch", "elevated", "flagged")


class NotReady(RuntimeError):
    """Raised when a request arrives before the artifacts are loaded."""


class AppState:
    """The loaded world. One instance per process, built by :meth:`load`."""

    def __init__(self) -> None:
        self.ready = False
        self.error: str | None = None
        self.progress: tuple[float, str] = (0.0, "cold")
        self.load_seconds = 0.0

        self.df: pd.DataFrame
        self.split: Split
        self.encoder = None
        self.schema = None
        self.cache: EmbeddingCache
        self.registry: ProbeRegistry
        self.probes: dict[str, Probe] = {}
        self.report: dict[str, Any] = {}
        self.pretrain: dict[str, Any] = {}
        self.ablation: dict[str, Any] = {}
        self.cost = CostModel()

        #: probe name -> score for every row of ``self.df``, row-aligned.
        self.scores: dict[str, np.ndarray] = {}
        #: split name -> embedding matrix, row-aligned with that split.
        self.X: dict[str, np.ndarray] = {}
        #: payment_id -> positional index into ``self.df``.
        self.row_of: dict[str, int] = {}
        #: customer_key -> positional indices, time-ordered.
        self.rows_of_customer: dict[str, np.ndarray] = {}
        #: payment_id -> byte offsets in events.jsonl (empty when absent).
        self.event_offsets: dict[str, list[int]] = {}
        self.events_indexed = False

    # ------------------------------------------------------------------ load
    def load(self) -> "AppState":
        t0 = time.time()
        try:
            self._load()
        except Exception as exc:                          # noqa: BLE001
            self.error = str(exc)
            self.progress = (1.0, "failed")
            return self
        self.load_seconds = time.time() - t0
        self.progress = (1.0, "ready")
        self.ready = True
        return self

    def _step(self, frac: float, label: str) -> None:
        self.progress = (frac, label)

    def _load(self) -> None:
        self._step(0.05, "reading the feature store")
        features = CFG.processed_dir / "features.parquet"
        if not features.exists():
            raise FileNotFoundError(
                f"no features at {features}. Run `python -m kavach.data.featurize` "
                f"(and `python -m kavach.ingest.capture --fresh` before it).")
        self.df = pd.read_parquet(features).sort_values(
            "ts", kind="stable").reset_index(drop=True)
        self.split = time_split(self.df)

        self._step(0.25, "loading the frozen encoder")
        self.encoder, self.schema = load_encoder()

        self._step(0.45, "loading embeddings")
        cache = EmbeddingCache()
        if cache.exists():
            cache.load()
        if not cache.exists() or len(cache) != len(self.df):
            self._step(0.50, "rebuilding the embedding cache (once, ~12s)")
            cache.build(self.encoder, self.schema, self.df)
            cache.save()
        self.cache = cache

        self._step(0.70, "loading probes")
        self.registry = ProbeRegistry()
        self.probes = {n: self.registry.load(n) for n in self.registry.names()}

        self.report = _read_json(CFG.artifact_dir / "probe_report.json",
                                 {"probes": {}})
        self.pretrain = _read_json(CFG.artifact_dir / "pretrain.json", {})
        self.ablation = _read_json(CFG.artifact_dir / "ablation.json", {})

        self._step(0.82, "scoring every captured payment")
        ids = self.df["payment_id"].to_numpy()
        matrix = self.cache.lookup(ids)
        self.scores = {n: p.score(matrix) for n, p in self.probes.items()}
        self.X = {
            "train": self.cache.lookup(self.split.train["payment_id"].to_numpy()),
            "val": self.cache.lookup(self.split.val["payment_id"].to_numpy()),
            "test": self.cache.lookup(self.split.test["payment_id"].to_numpy()),
        }

        self._step(0.94, "indexing identities")
        self.row_of = {str(pid): i for i, pid in enumerate(ids)}
        order = np.arange(len(self.df))
        self.rows_of_customer = {
            str(key): np.asarray(idx, dtype=np.int64) for key, idx in
            pd.Series(order).groupby(
                self.df["customer_key"].to_numpy()).apply(list).items()}

        #: test rows carry a flag so the queue can say which window a row is in
        self.test_ids = frozenset(self.split.test["payment_id"].tolist())
        self.val_ids = frozenset(self.split.val["payment_id"].tolist())

        self._step(0.98, "indexing the raw webhook stream")
        threading.Thread(target=self._index_events, daemon=True).start()

    # -------------------------------------------------------- raw event index
    def _index_events(self) -> None:
        """Map payment id -> byte offsets in events.jsonl, on a worker thread.

        The file is ~100MB and gitignored, so this is best-effort by design: a
        fresh clone has no raw stream and the case view falls back to
        reconstructing the payload from the feature row, clearly labelled as
        such. Never allowed to raise - a missing convenience must not take the
        dashboard down.
        """
        path = CFG.events_path
        if not path.exists():
            return
        offsets: dict[str, list[int]] = {}
        try:
            with path.open("rb") as fh:
                offset = 0
                for line in fh:
                    # Cheap prefilter: locate the id without parsing the JSON.
                    # json.loads on 95,509 envelopes costs ~40s; find() costs 2.
                    marker = line.find(NEEDLE)
                    if marker != -1:
                        start = marker + len(NEEDLE) - 4   # first byte of "pay_"
                        end = line.find(b'"', start)
                        pid = line[start:end].decode("ascii", "replace")
                        offsets.setdefault(pid, []).append(offset)
                    offset += len(line)
        except OSError:
            return
        self.event_offsets = offsets
        self.events_indexed = True

    def raw_events(self, payment_id: str, limit: int = 8) -> list[dict[str, Any]]:
        """The actual stored webhook envelopes for one payment, if indexed."""
        offsets = self.event_offsets.get(payment_id)
        if not offsets:
            return []
        out = []
        try:
            with CFG.events_path.open("rb") as fh:
                for offset in offsets[:limit]:
                    fh.seek(offset)
                    out.append(json.loads(fh.readline().decode("utf-8")))
        except (OSError, ValueError):
            return out
        return out

    # ------------------------------------------------------------- accessors
    def require(self) -> "AppState":
        if not self.ready:
            raise NotReady(self.error or f"still loading: {self.progress[1]}")
        return self

    def probe_names(self) -> list[str]:
        return sorted(self.probes)

    def committed_metrics(self, name: str) -> dict[str, Any]:
        """Held-out metrics as committed to ``probe_report.json``.

        Read from the file the README table is generated from rather than
        recomputed, so a number on screen can never disagree with the document
        by a decimal.
        """
        entry = self.report.get("probes", {}).get(name)
        if entry:
            return entry.get("test", {})
        return (self.probes[name].metrics or {}) if name in self.probes else {}

    def labels_for(self, name: str, frame: pd.DataFrame) -> np.ndarray:
        """Ground truth for a task over an arbitrary frame, or zeros."""
        if name in ALL_TASKS:
            return ALL_TASKS[name].labels(frame)
        return np.zeros(len(frame), dtype=int)

    def band(self, score: float, threshold: float) -> str:
        if score >= threshold:
            return "flagged"
        if threshold <= 0:
            return "cleared"
        ratio = score / threshold
        if ratio >= 0.85:
            return "elevated"
        if ratio >= 0.60:
            return "watch"
        return "cleared"

    def window_of(self, payment_id: str) -> str:
        if payment_id in self.test_ids:
            return "held-out"
        if payment_id in self.val_ids:
            return "validation"
        return "training"

    def consistency(self) -> list[str]:
        """Where the probe on disk disagrees with the committed report."""
        drift = []
        for name, probe in self.probes.items():
            live = (probe.metrics or {}).get("precision")
            filed = self.committed_metrics(name).get("precision")
            if live is None or filed is None:
                continue
            if abs(live - filed) > 1e-6:
                drift.append(f"{name}: probe on disk {live:.3f}, "
                             f"probe_report.json {filed:.3f}")
        return drift

    def reload_probes(self) -> None:
        """Re-read probes from disk and rescore. Used after a live deploy."""
        self.registry = ProbeRegistry()
        self.probes = {n: self.registry.load(n) for n in self.registry.names()}
        matrix = self.cache.lookup(self.df["payment_id"].to_numpy())
        self.scores = {n: p.score(matrix) for n, p in self.probes.items()}


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return default


#: The process-wide instance. Populated by the FastAPI lifespan hook.
STATE = AppState()
