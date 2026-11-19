"""A local stand-in for the Hugging Face Hub (tree listing, revision info and ranged downloads)."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TREE = re.compile(r"^/api/(?P<kind>models|datasets)/(?P<repo>[^/]+/[^/]+)/tree/(?P<rev>[^/]+)$")
REVISION = re.compile(r"^/api/models/(?P<repo>[^/]+/[^/]+)/revision/(?P<rev>[^/]+)$")
RESOLVE = re.compile(r"^/(?P<kind>datasets/)?(?P<repo>[^/]+/[^/]+)/resolve/(?P<rev>[^/]+)/(?P<path>.+)$")


class StubHub:
    """Serve files registered with :meth:`add_file` on an ephemeral local port."""

    def __init__(self) -> None:
        self.files: dict[tuple[str, str, str, str], bytes] = {}
        self.revisions: dict[tuple[str, str], dict] = {}
        self.corrupt: set[str] = set()
        self.fail_first: set[str] = set()
        self.requests: list[tuple[str, dict[str, str]]] = []
        self._failed: set[str] = set()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _json(self, payload, status: int = 200) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parts = urllib.parse.urlsplit(self.path)
                path = urllib.parse.unquote(parts.path)
                stub.requests.append((path, dict(self.headers)))
                if match := TREE.match(path):
                    kind, repo, rev = match["kind"], match["repo"], match["rev"]
                    entries = [{"type": "directory", "path": "subdir"}]
                    for (k, r, v, name), data in sorted(stub.files.items()):
                        if (k, r, v) == (kind, repo, rev):
                            entry = {"type": "file", "path": name, "size": len(data)}
                            if name.endswith(".safetensors"):
                                entry["lfs"] = {"oid": hashlib.sha256(data).hexdigest(), "size": len(data)}
                            entries.append(entry)
                    return self._json(entries)
                if match := REVISION.match(path):
                    info = stub.revisions.get((match["repo"], match["rev"]))
                    return self._json(info, 200) if info is not None else self._json({"error": "not found"}, 404)
                if match := RESOLVE.match(path):
                    kind = "datasets" if match["kind"] else "models"
                    key = (kind, match["repo"], match["rev"], match["path"])
                    if key not in stub.files:
                        return self._json({"error": "not found"}, 404)
                    if match["path"] in stub.fail_first and match["path"] not in stub._failed:
                        stub._failed.add(match["path"])
                        return self._json({"error": "busy"}, 503)
                    data = stub.files[key]
                    if match["path"] in stub.corrupt:
                        data = bytes(b ^ 1 for b in data)
                    start, end = 0, len(data) - 1
                    if spec := re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", "")):
                        start, end = int(spec[1]), min(int(spec[2]), len(data) - 1)
                    body = data[start : end + 1]
                    self.send_response(206 if "Range" in self.headers else 200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return None
                return self._json({"error": "unknown route"}, 404)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def add_file(self, repo: str, revision: str, path: str, data: bytes, kind: str = "models") -> None:
        self.files[(kind, repo, revision, path)] = data

    def resolve_requests(self) -> list[str]:
        return [path for path, _ in self.requests if "/resolve/" in path]

    def start(self) -> StubHub:
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
