"""A stand-in for ``llama-server`` that answers ``/health`` and ``/completion`` without a model.

Used in-process by the tests (``FakeLlama``) and as an executable that takes the same arguments as the real
server (``python fake_llama.py -m model.gguf --port 8097 ...``), so the measurement scripts can run against it.
Every answer is the same: label tokens for both vocabularies (safe/unsafe and yes/no) with a fixed split, and
the text ``unsafe`` for a full-output request.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CANDIDATES = {"unsafe": 0.5, "safe": 0.3, "yes": 0.5, "no": 0.3}
DECISION_REPLY = {
    "answers": {"q": {"type": "noul", "noul": 0.75}},
    "usage": {"input_tokens": 10, "cost": 0.0001},
    "provider": "fake-provider",
    "model": "fake-model",
}


# what a GGUF file may store as sampling defaults; like the real server, a value the request sends wins
SAMPLING_DEFAULTS = {
    "temperature": 0.8,
    "repeat_penalty": 1.1,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "dry_multiplier": 0.0,
    "xtc_probability": 0.0,
    "mirostat": 0,
}


def _entry(token: str) -> dict:
    return {
        "token": token,
        "top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in CANDIDATES.items()],
    }


def _settings(payload: dict) -> dict:
    return {key: payload.get(key, value) for key, value in SAMPLING_DEFAULTS.items()}


class FakeLlama:
    """Serve on an ephemeral (or given) local port; ``requests`` collects the posted payloads."""

    def __init__(self, port: int = 0, host: str = "127.0.0.1") -> None:
        self.requests: list[dict] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _reply(self, payload: dict) -> None:
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    return self._reply({"status": "ok"})
                if self.path.endswith("/v1/key"):  # the router's daily quota of free-model calls
                    return self._reply({"data": {"free_model_daily_requests": {"remaining": 100000}}})
                return self._reply({})

            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(payload)
                if self.path.endswith(("/systemone", "/decisions")):  # decision models
                    return self._reply(DECISION_REPLY)
                settings = {"generation_settings": _settings(payload)}
                if "stop" in payload and payload["n_predict"] > 1:
                    return self._reply({"content": "", "tokens_evaluated": 5, "tokens_predicted": 0, **settings})
                if payload.get("n_predict") == 1:
                    return self._reply(
                        {
                            "content": "unsafe",
                            "completion_probabilities": [_entry("unsafe")],
                            "tokens_evaluated": 7,
                            **settings,
                        }
                    )
                return self._reply(
                    {
                        "content": "unsafe",
                        "completion_probabilities": [_entry("unsafe")],
                        "tokens_evaluated": 7,
                        "tokens_predicted": 1,
                        **settings,
                    }
                )

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def start(self) -> FakeLlama:
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-m")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--version", action="store_true")
    args, _ = parser.parse_known_args(argv)
    if args.version:
        print("version: fake-llama-server")
        return 0
    server = FakeLlama(args.port, args.host)
    server.server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
