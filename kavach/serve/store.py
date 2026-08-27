"""Analyst decisions and operating points, on disk.

A dashboard that only *displays* a model is a slideshow. What makes this a tool
is that the two things a risk analyst actually does - clear a case, and move a
detector's operating point - survive a page reload and a process restart.

SQLite, because the requirements are: no server to run, no extra dependency, one
file to delete when you want a clean demo, and durable enough that a decision
made in front of a panel is still there after a reload.

TWO KINDS OF STATE, KEPT SEPARATE
---------------------------------
**Decisions** are append-only. A case's status is its most recent decision, and
the earlier ones stay readable, because "who cleared this and why" is exactly
the question an audit asks six weeks later. Nothing is ever updated in place.

**Operating points** are per-probe overrides. The threshold that ships in
``artifacts/probes/*.joblib`` was chosen on validation and is what every number
in ``probe_report.json`` was measured at; an analyst moving the slider must not
silently rewrite the committed result. So an override lives here, the queue
honours it, and the reported metrics keep saying what they always said - with
the UI showing both numbers side by side whenever they differ.
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import CFG

#: What an analyst can do with a case. ``reopen`` exists so a decision can be
#: taken back without deleting the record of the first one.
ACTIONS = ("block", "allow", "escalate", "reopen")

#: Status implied by the latest action on a case.
STATUS_OF_ACTION = {"block": "blocked", "allow": "allowed",
                    "escalate": "escalated", "reopen": "open"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    payment_id  TEXT    NOT NULL,
    probe       TEXT,
    action      TEXT    NOT NULL,
    status      TEXT    NOT NULL,
    note        TEXT    NOT NULL DEFAULT '',
    analyst     TEXT    NOT NULL DEFAULT 'analyst',
    score       REAL,
    threshold   REAL,
    amount      REAL,
    created_at  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decisions_payment ON decisions(payment_id);
CREATE INDEX IF NOT EXISTS idx_decisions_created ON decisions(created_at DESC);

CREATE TABLE IF NOT EXISTS operating_points (
    probe       TEXT PRIMARY KEY,
    threshold   REAL NOT NULL,
    note        TEXT NOT NULL DEFAULT '',
    analyst     TEXT NOT NULL DEFAULT 'analyst',
    updated_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DecisionStore:
    """Append-only case decisions plus per-probe threshold overrides."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (CFG.data_dir / "decisions.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # One connection, guarded by a lock. Uvicorn runs handlers on a thread
        # pool, and SQLite connections are not safe to share across threads
        # without either a lock or a connection per thread; a lock is simpler
        # and this workload is a handful of writes per minute.
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.executescript(SCHEMA)
            self._db.commit()

    # ---------------------------------------------------------- decisions
    def record(self, *, payment_id: str, action: str, note: str = "",
               analyst: str = "analyst", probe: str | None = None,
               score: float | None = None, threshold: float | None = None,
               amount: float | None = None) -> dict[str, Any]:
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}; "
                             f"expected one of {', '.join(ACTIONS)}")
        row = {
            "payment_id": payment_id, "probe": probe, "action": action,
            "status": STATUS_OF_ACTION[action], "note": note.strip()[:2000],
            "analyst": (analyst or "analyst").strip()[:64] or "analyst",
            "score": score, "threshold": threshold, "amount": amount,
            "created_at": _now(),
        }
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO decisions (payment_id, probe, action, status, note,"
                " analyst, score, threshold, amount, created_at)"
                " VALUES (:payment_id, :probe, :action, :status, :note,"
                " :analyst, :score, :threshold, :amount, :created_at)", row)
            self._db.commit()
        return {"id": cur.lastrowid, **row}

    def history(self, payment_id: str) -> list[dict[str, Any]]:
        """Every decision on one case, newest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM decisions WHERE payment_id = ?"
                " ORDER BY id DESC", (payment_id,)).fetchall()
        return [dict(r) for r in rows]

    def statuses(self) -> dict[str, str]:
        """payment_id -> current status, for every case ever touched.

        One query rather than one per row: the queue needs the status of a few
        hundred payments per page and a per-row lookup would dominate the
        request. The subquery picks the highest id per payment, which is the
        most recent decision because the column is an autoincrement.
        """
        with self._lock:
            rows = self._db.execute(
                "SELECT d.payment_id, d.status FROM decisions d"
                " JOIN (SELECT payment_id, MAX(id) AS id FROM decisions"
                "       GROUP BY payment_id) latest"
                "   ON d.id = latest.id").fetchall()
        return {r["payment_id"]: r["status"] for r in rows}

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM decisions ORDER BY id DESC LIMIT ?",
                (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute(
                "SELECT d.status, COUNT(*) AS n FROM decisions d"
                " JOIN (SELECT payment_id, MAX(id) AS id FROM decisions"
                "       GROUP BY payment_id) latest"
                "   ON d.id = latest.id GROUP BY d.status").fetchall()
        return {r["status"]: r["n"] for r in rows}

    # --------------------------------------------------- operating points
    def set_operating_point(self, probe: str, threshold: float, *,
                            note: str = "", analyst: str = "analyst") -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO operating_points (probe, threshold, note, analyst,"
                " updated_at) VALUES (?, ?, ?, ?, ?)"
                " ON CONFLICT(probe) DO UPDATE SET threshold=excluded.threshold,"
                " note=excluded.note, analyst=excluded.analyst,"
                " updated_at=excluded.updated_at",
                (probe, float(threshold), note.strip()[:500],
                 (analyst or "analyst")[:64], _now()))
            self._db.commit()

    def clear_operating_point(self, probe: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM operating_points WHERE probe = ?",
                             (probe,))
            self._db.commit()

    def operating_points(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM operating_points").fetchall()
        return {r["probe"]: dict(r) for r in rows}

    def reset(self) -> None:
        """Wipe every decision and override. For a clean demo run."""
        with self._lock:
            self._db.executescript(
                "DELETE FROM decisions; DELETE FROM operating_points;")
            self._db.commit()


STORE = DecisionStore()
