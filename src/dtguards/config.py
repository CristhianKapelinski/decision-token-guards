"""Environment-driven settings shared by every command.

Every default lives here and every value can be overridden with a ``DTG_*`` variable, so no host path,
endpoint, port or size is baked into the other modules. The Hugging Face token is read from ``HF_TOKEN`` and
the router key from the file named by ``DTG_API_KEY_FILE``; neither is ever logged or written.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

PREFIX = "DTG_"
# 1-minute CPU load average above which a timed run is refused (DTG_CPU_MAX_LOAD). Measuring alone, a server on
# the GPU leaves the load under 1; the scripts also wait for it to fall under 2 before each timed phase.
MAX_CPU_LOAD = 4.0


def _default_config_dir() -> Path:
    """The ``configs`` folder next to ``src`` in a source checkout, else ``./configs``."""
    candidate = Path(__file__).resolve().parents[2] / "configs"
    return candidate if candidate.is_dir() else Path.cwd() / "configs"


@dataclass(frozen=True)
class Settings:
    """Run-wide settings. Build with :meth:`from_env`; every field maps to one ``DTG_*`` variable."""

    config_dir: Path
    work_dir: Path
    hf_endpoint: str = "https://huggingface.co"
    hf_token: str | None = None
    router_base_url: str = "https://openrouter.ai/api"
    api_key_file: Path | None = None
    download_threads: int = 16
    download_chunk_mb: int = 32
    download_retries: int = 8
    progress_interval: float = 15.0
    server_timeout: float = 600.0
    decision_timeout: float = 300.0
    decision_retries: int = 6
    n_probs: int = 10
    threshold: float = 0.5
    max_error_rate: float = 0.02
    min_label_mass: float = 0.5
    max_low_mass_rate: float = 0.02
    max_low_mass_rate_justified: float = 0.05
    full_output_sample: int = 300
    reasoning_sample: int = 150
    reasoning_cost_items: int = 100
    template_date: str | None = None
    convert_python: str | None = None
    convert_script: str = "/app/convert_hf_to_gguf.py"
    quantize_bin: str = "/app/llama-quantize"
    gguf_py: str = "/app/gguf-py"
    max_weight: float = 1e6
    max_cpu_load: float = MAX_CPU_LOAD

    @property
    def hosted_decisions_url(self) -> str:
        """Endpoint of the hosted decision API, derived from the router base URL."""
        return f"{self.router_base_url.rstrip('/')}/alpha/decisions"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """Read the settings from ``environ`` (default: the process environment)."""
        env = os.environ if environ is None else environ

        def text(name: str, default: str) -> str:
            return env.get(PREFIX + name) or default

        def number(name: str, default: float) -> float:
            return float(env[PREFIX + name]) if env.get(PREFIX + name) else default

        def count(name: str, default: int) -> int:
            return int(env[PREFIX + name]) if env.get(PREFIX + name) else default

        key_file = env.get(PREFIX + "API_KEY_FILE")
        config_dir = env.get(PREFIX + "CONFIG_DIR")
        return cls(
            config_dir=Path(config_dir) if config_dir else _default_config_dir(),
            work_dir=Path(text("WORK_DIR", "runs")),
            hf_endpoint=text("HF_ENDPOINT", cls.hf_endpoint).rstrip("/"),
            hf_token=env.get("HF_TOKEN") or None,
            router_base_url=text("ROUTER_BASE_URL", cls.router_base_url).rstrip("/"),
            api_key_file=Path(key_file) if key_file else None,
            download_threads=count("DOWNLOAD_THREADS", cls.download_threads),
            download_chunk_mb=count("DOWNLOAD_CHUNK_MB", cls.download_chunk_mb),
            download_retries=count("DOWNLOAD_RETRIES", cls.download_retries),
            progress_interval=number("PROGRESS_INTERVAL", cls.progress_interval),
            server_timeout=number("SERVER_TIMEOUT", cls.server_timeout),
            decision_timeout=number("DECISION_TIMEOUT", cls.decision_timeout),
            decision_retries=count("DECISION_RETRIES", cls.decision_retries),
            n_probs=count("N_PROBS", cls.n_probs),
            threshold=number("THRESHOLD", cls.threshold),
            max_error_rate=number("MAX_ERROR_RATE", cls.max_error_rate),
            min_label_mass=number("MIN_LABEL_MASS", cls.min_label_mass),
            max_low_mass_rate=number("MAX_LOW_MASS_RATE", cls.max_low_mass_rate),
            max_low_mass_rate_justified=number("MAX_LOW_MASS_RATE_JUSTIFIED", cls.max_low_mass_rate_justified),
            full_output_sample=count("FULL_OUTPUT_SAMPLE", cls.full_output_sample),
            reasoning_sample=count("REASONING_SAMPLE", cls.reasoning_sample),
            reasoning_cost_items=count("REASONING_COST_ITEMS", cls.reasoning_cost_items),
            template_date=env.get(PREFIX + "TEMPLATE_DATE") or None,
            convert_python=env.get(PREFIX + "CONVERT_PYTHON") or None,
            convert_script=text("CONVERT_SCRIPT", cls.convert_script),
            quantize_bin=text("QUANTIZE_BIN", cls.quantize_bin),
            gguf_py=text("GGUF_PY", cls.gguf_py),
            max_weight=number("MAX_WEIGHT", cls.max_weight),
            max_cpu_load=number("CPU_MAX_LOAD", cls.max_cpu_load),
        )
