"""One command that produces the dataset: gateway + receiver + driver.

    python -m kavach.ingest.capture --customers 800 --days 45

Starts the local gateway and the webhook receiver as subprocesses, waits for
both to answer /health, drives the scripted traffic through them, prints what
the receiver actually recorded, and shuts everything down.

This is the offline path. With live Test Mode keys the receiver runs on its own
behind ngrok and Razorpay plays the part of the gateway - which is why the
receiver is a separate process here rather than a function call. The offline
topology is the same topology.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from urllib.parse import urlparse

import httpx

from ..config import CFG, stream_progress
from . import drive_traffic


def _wait_healthy(url: str, proc: subprocess.Popen, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            sys.exit(f"process exited early (code {proc.returncode}) before {url}")
        try:
            if httpx.get(url, timeout=1.5).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.35)
    sys.exit(f"timed out waiting for {url}")


def _spawn(module_app: str, port: int) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", module_app,
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--customers", type=int, default=4000)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--orders-per-customer", type=float, default=8.0)
    p.add_argument("--episode-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20260905)
    p.add_argument("--fresh", action="store_true",
                   help="delete any existing events.jsonl first")
    args = p.parse_args()

    stream_progress()
    CFG.ensure_dirs()
    if args.fresh and CFG.events_path.exists():
        CFG.events_path.unlink()
        print(f"[capture] removed {CFG.events_path}")

    if CFG.live_mode:
        sys.exit("RAZORPAY_API_BASE points at live Razorpay. Run the receiver "
                 "behind ngrok and drive traffic from the dashboard instead; "
                 "this command is the offline path.")

    gateway_port = urlparse(CFG.api_base).port or 8001
    receiver_port = urlparse(CFG.webhook_url).port or 8000
    receiver_health = CFG.webhook_url.replace("/webhook", "/health")

    print(f"[capture] {CFG.describe()}")
    receiver = _spawn("kavach.ingest.webhook_receiver:app", receiver_port)
    gateway = _spawn("kavach.ingest.mock_gateway:app", gateway_port)
    try:
        _wait_healthy(receiver_health, receiver)
        _wait_healthy(f"{CFG.api_base}/health", gateway)
        print(f"[capture] receiver :{receiver_port}  gateway :{gateway_port}")

        drive_traffic.run(
            args.customers, args.days, args.orders_per_customer,
            args.episode_scale, args.seed,
        )

        stats = httpx.get(f"{receiver_health.replace('/health', '/stats')}",
                          timeout=10.0).json()
        print("\n[capture] receiver recorded:")
        for k, v in sorted(stats["counts"].items(), key=lambda kv: -kv[1]):
            print(f"    {k:<28} {v:>8,}")
    finally:
        for proc in (gateway, receiver):
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        print("[capture] shut down")


if __name__ == "__main__":
    main()
