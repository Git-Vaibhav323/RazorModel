"""Razorpay webhook signature scheme: HMAC-SHA256 over the RAW request body.

Both sides of the offline loop use this, and it is byte-for-byte the same check
Razorpay expects in live test mode, so the receiver needs no change when keys
arrive.

The one detail that trips people up: the HMAC must be computed over the exact
bytes that arrived, not over ``json.dumps(parsed_body)``. Re-serialising changes
key order and whitespace and the signature stops matching. Every function here
takes ``bytes`` for that reason.
"""
from __future__ import annotations

import hashlib
import hmac

SIGNATURE_HEADER = "X-Razorpay-Signature"


def sign(body: bytes, secret: str) -> str:
    """Return the hex HMAC-SHA256 Razorpay puts in ``X-Razorpay-Signature``."""
    return hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def verify(body: bytes, signature: str | None, secret: str) -> bool:
    """Constant-time verification of an inbound webhook signature."""
    if not signature:
        return False
    return hmac.compare_digest(sign(body, secret), signature)
