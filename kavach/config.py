"""Single source of truth for paths, endpoints and secrets.

Everything reads config from here so that switching between the offline mock
gateway and live Razorpay Test Mode is a one-line .env change and nothing else.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _path(env_key: str, default: str) -> Path:
    p = Path(os.getenv(env_key, default))
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class Config:
    # --- razorpay ---------------------------------------------------------
    key_id: str = os.getenv("RAZORPAY_KEY_ID", "").strip()
    key_secret: str = os.getenv("RAZORPAY_KEY_SECRET", "").strip()
    api_base: str = os.getenv("RAZORPAY_API_BASE", "http://127.0.0.1:8001").rstrip("/")
    webhook_secret: str = os.getenv("RAZORPAY_WEBHOOK_SECRET", "kavach_local_dev_secret")
    webhook_url: str = os.getenv("WEBHOOK_URL", "http://127.0.0.1:8000/webhook")

    # --- paths ------------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: _path("KAVACH_DATA_DIR", "data"))
    artifact_dir: Path = field(default_factory=lambda: _path("KAVACH_ARTIFACT_DIR", "artifacts"))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def events_path(self) -> Path:
        """The webhook stream. This file IS the dataset."""
        return self.raw_dir / "events.jsonl"

    @property
    def live_mode(self) -> bool:
        """True when pointed at real Razorpay Test Mode rather than the local gateway."""
        return bool(self.key_id) and "razorpay.com" in self.api_base

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.processed_dir, self.artifact_dir):
            d.mkdir(parents=True, exist_ok=True)

    def describe(self) -> str:
        where = (
            f"LIVE Razorpay Test Mode ({self.key_id[:12]}...)"
            if self.live_mode
            else f"OFFLINE mock gateway ({self.api_base})"
        )
        return f"source={where}  webhook_sink={self.webhook_url}  events={self.events_path}"


def stream_progress() -> None:
    """Make stdout safe and live for long-running steps. Every CLI calls this.

    Two Windows-specific problems, both of which only appear when stdout is a
    pipe rather than a terminal - so they survive interactive testing and then
    break `make all`:

    * **Block buffering.** Python buffers a piped stdout, so a twelve-minute
      pretraining run prints nothing and then everything at once, which is
      indistinguishable from a hang.
    * **cp1252.** A piped stdout defaults to the ANSI codepage, which cannot
      encode the rupee sign. Every cost line in this project carries one, so
      the run dies on a print statement after doing all the work.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace",
                               line_buffering=True)
        except (AttributeError, ValueError):
            pass  # not a real stream (captured under pytest); nothing to do


CFG = Config()
