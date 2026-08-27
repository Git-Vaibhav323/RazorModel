"""Launch the Kavach risk console.

    python -m kavach.serve                 -> http://127.0.0.1:8500
    python -m kavach.serve --port 9000
    python -m kavach.serve --reload        -> dev only; reload re-warms the
                                              encoder on every edit

No ``--host 0.0.0.0`` default: the console reads a merchant's payment stream and
records risk decisions, so it binds to loopback unless someone deliberately asks
for otherwise.
"""
from __future__ import annotations

import argparse

import uvicorn

from ..config import CFG, stream_progress


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8500)
    ap.add_argument("--reload", action="store_true",
                    help="auto-reload on source changes (development only)")
    args = ap.parse_args()

    stream_progress()
    CFG.ensure_dirs()

    print(f"\n  Kavach risk console  ->  http://{args.host}:{args.port}")
    print(f"  {CFG.describe()}")
    print("  warming the encoder, embeddings and probes on startup...\n")

    uvicorn.run("kavach.serve.api:app", host=args.host, port=args.port,
                reload=args.reload, log_level="info")


if __name__ == "__main__":
    main()
