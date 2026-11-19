"""Daily quota of the free models on the hosted router.

Free-tier models allow a fixed number of calls per day on one account, so the hosted queue asks how many are
left before it starts a free model and waits for the next UTC day when the sample does not fit.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dtguards.transport import get_json

KEY_PATH = "/v1/key"


def free_quota_remaining(
    api_key: str,
    *,
    base_url: str,
    timeout: float = 30.0,
    fetch: Callable[..., Any] = get_json,
) -> int:
    """Free-model calls left today for ``api_key``; 0 when the router does not report the field."""
    reply = fetch(f"{base_url.rstrip('/')}{KEY_PATH}", headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)
    data = reply.get("data") or {}
    return int((data.get("free_model_daily_requests") or {}).get("remaining") or 0)
