"""The webhook receiver. This file is where the dataset comes from.

Run it, point either the local gateway or a real Razorpay Test Mode webhook
(via ngrok) at ``/webhook``, and every event lands as one JSON line in
``data/raw/events.jsonl``. Nothing about this file changes when live keys
arrive - the signature check, the dedupe and the append path are identical.

    uvicorn kavach.ingest.webhook_receiver:app --port 8000

Design decisions worth being able to defend:

* **Raw-body signature check.** ``await request.body()`` gives the exact bytes
  Razorpay signed. Parsing then re-serialising would reorder keys and break the
  HMAC, so verification happens before anything touches the JSON.
* **Verify, then store regardless, with the verdict recorded.** A dropped event
  is a hole in the training data we can never recover. An event that fails
  verification is still written, tagged ``signature_valid: false``, and excluded
  by the featuriser. That way an integration bug shows up as a visible column
  rather than as silently missing rows.
* **Idempotent on (event, entity id).** Razorpay retries delivery on non-2xx and
  can legitimately redeliver. Duplicates would inflate every velocity feature we
  compute, so they are dropped at the door and counted.
* **Append-only JSONL, flushed per line.** Crash-safe without a database, and
  the file is directly greppable when explaining a flagged decision.
"""
from __future__ import annotations

import json
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response

from ..config import CFG
from .signing import SIGNATURE_HEADER, verify

_lock = threading.Lock()
_seen: set[str] = set()
_stats: Counter[str] = Counter()
#: Held open for the process lifetime. Reopening per event costs a directory
#: lookup and an antivirus scan on every webhook, which on Windows dominates
#: everything else the receiver does.
_sink = None


def _dedupe_key(event: dict[str, Any]) -> str:
    """(event name, primary entity id) - stable across redeliveries."""
    name = event.get("event", "?")
    payload = event.get("payload") or {}
    for key in ("payment", "refund", "dispute", "order", "subscription"):
        entity = (payload.get(key) or {}).get("entity") or {}
        if entity.get("id"):
            return f"{name}:{entity['id']}"
    return f"{name}:{event.get('created_at')}"


def _load_existing(path: Path) -> None:
    """Rebuild the dedupe set on startup so a restart cannot duplicate rows."""
    if not path.exists():
        return
    n = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                _seen.add(_dedupe_key(json.loads(line)["event"]))
                n += 1
            except (json.JSONDecodeError, KeyError):
                _stats["malformed_on_load"] += 1
    _stats["loaded_from_disk"] = n


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _sink
    CFG.ensure_dirs()
    _load_existing(CFG.events_path)
    _sink = CFG.events_path.open("a", encoding="utf-8")
    print(f"[kavach] receiver up  {CFG.describe()}")
    print(f"[kavach] {_stats['loaded_from_disk']} events already on disk")
    try:
        yield
    finally:
        _sink.flush()
        _sink.close()


app = FastAPI(title="Kavach webhook receiver", version="1.0", lifespan=lifespan)


@app.post("/webhook")
async def webhook(request: Request) -> Response:
    raw = await request.body()
    signature = request.headers.get(SIGNATURE_HEADER)
    valid = verify(raw, signature, CFG.webhook_secret)

    try:
        event = json.loads(raw)
    except json.JSONDecodeError:
        _stats["unparseable"] += 1
        # 400 tells Razorpay not to bother retrying - the body will never parse.
        return Response(status_code=400, content='{"status":"unparseable"}',
                        media_type="application/json")

    key = _dedupe_key(event)
    record = {
        "received_at": time.time(),
        "source": "live" if CFG.live_mode else "mock",
        "signature_valid": valid,
        "event": event,
    }

    with _lock:
        if key in _seen:
            _stats["duplicate"] += 1
            return Response(status_code=200, content='{"status":"duplicate"}',
                            media_type="application/json")
        _seen.add(key)
        _sink.write(json.dumps(record, separators=(",", ":")) + "\n")
        _sink.flush()
        _stats[event.get("event", "?")] += 1
        _stats["total"] += 1
        if not valid:
            _stats["bad_signature"] += 1

    return Response(status_code=200, content='{"status":"ok"}',
                    media_type="application/json")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "mode": "live" if CFG.live_mode else "mock",
            "events_path": str(CFG.events_path)}


@app.get("/stats")
def stats() -> dict[str, Any]:
    with _lock:
        return {"counts": dict(_stats), "unique_events": len(_seen)}
