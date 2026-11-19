"""Minimal JSON-over-HTTP transport (standard library only) used by every network client."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

from dtguards import __version__

USER_AGENT = f"dtguards/{__version__}"
ERROR_BODY_LIMIT = 300


class HttpError(RuntimeError):
    """An HTTP response with an error status; ``body`` holds the first characters of the reply."""

    def __init__(self, code: int, body: str) -> None:
        super().__init__(f"HTTP {code}: {body}")
        self.code = code
        self.body = body


def _send(url: str, body: Mapping[str, Any] | None, headers: Mapping[str, str] | None, timeout: float) -> bytes:
    """GET (without ``body``) or POST (with ``body``); raises :class:`HttpError` for an error status."""
    merged = {"User-Agent": USER_AGENT, **(headers or {})}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        merged.setdefault("Content-Type", "application/json")
    request = urllib.request.Request(url, data=data, headers=merged, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.read()
    except urllib.error.HTTPError as error:
        raise HttpError(error.code, error.read()[:ERROR_BODY_LIMIT].decode("utf-8", "replace")) from None


def request_json(
    url: str,
    *,
    body: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 60.0,
) -> Any:
    """GET (without ``body``) or POST (with ``body``) and decode the JSON reply.

    Raises :class:`HttpError` for an error status; transport failures propagate as ``urllib`` errors.
    """
    return json.loads(_send(url, body, headers, timeout))


def get_text(url: str, *, headers: Mapping[str, str] | None = None, timeout: float = 60.0) -> str:
    """GET ``url`` and decode the reply as UTF-8 text."""
    return _send(url, None, headers, timeout).decode("utf-8")


def post_json(
    url: str, body: Mapping[str, Any], *, headers: Mapping[str, str] | None = None, timeout: float = 60.0
) -> Any:
    """POST ``body`` as JSON and decode the JSON reply."""
    return request_json(url, body=body, headers=headers, timeout=timeout)


def get_json(url: str, *, headers: Mapping[str, str] | None = None, timeout: float = 60.0) -> Any:
    """GET ``url`` and decode the JSON reply."""
    return request_json(url, headers=headers, timeout=timeout)
