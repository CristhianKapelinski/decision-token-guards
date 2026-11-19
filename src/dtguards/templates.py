"""Chat templates of the guards, pinned at the revision of the weights.

Each guard is prompted with its own official chat template. The template is read from the public Hub API
(which exposes ``tokenizer_config`` even for gated repositories) or, when it lives in a separate
``chat_template.jinja`` file, from that file at the same revision, and is committed under
``configs/templates/<name>.json`` with the repository, the revision and the BOS and EOS tokens.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from dtguards.config import Settings
from dtguards.queues import GuardEntry
from dtguards.transport import USER_AGENT, get_json, get_text

logger = logging.getLogger(__name__)

SEPARATE_TEMPLATE_FILE = "chat_template.jinja"
DEFAULT_TEMPLATE_NAME = "default"


def _headers(settings: Settings) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    if settings.hf_token:
        headers["Authorization"] = f"Bearer {settings.hf_token}"
    return headers


def fetch_template(name: str, repo: str, revision: str, settings: Settings) -> dict[str, Any]:
    """Template record of one guard; ``chat_template`` is ``None`` for guards that have none."""
    url = f"{settings.hf_endpoint}/api/models/{repo}/revision/{revision}"
    info = get_json(url, headers=_headers(settings), timeout=60)
    tokenizer = (info.get("config") or {}).get("tokenizer_config") or {}
    template = tokenizer.get("chat_template")
    if isinstance(template, list):  # several named templates: keep the default one
        template = next(
            (t["template"] for t in template if t.get("name") == DEFAULT_TEMPLATE_NAME), template[0]["template"]
        )
    if not template:
        try:
            template = get_text(
                f"{settings.hf_endpoint}/{repo}/resolve/{revision}/{SEPARATE_TEMPLATE_FILE}",
                headers=_headers(settings),
                timeout=60,
            )
        except Exception as error:
            logger.debug("no %s for %s: %s", SEPARATE_TEMPLATE_FILE, repo, error)
            template = None
    return {
        "name": name,
        "repo": repo,
        "revision": revision,
        "chat_template": template,
        "bos_token": tokenizer.get("bos_token"),
        "eos_token": tokenizer.get("eos_token"),
    }


def fetch_templates(entries: list[GuardEntry], out_dir: Path, settings: Settings | None = None) -> list[dict[str, Any]]:
    """Fetch and write ``<out_dir>/<name>.json`` for every guard of the queue."""
    settings = settings or Settings.from_env()
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for entry in entries:
        record = fetch_template(entry.name, entry.repo, entry.revision, settings)
        (out_dir / f"{entry.name}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        logger.info(
            "%s: template %s (%d characters)",
            entry.name,
            "ok" if record["chat_template"] else "ABSENT",
            len(record["chat_template"] or ""),
        )
        records.append(record)
    return records


def load_template(templates_dir: Path, name: str) -> dict[str, Any]:
    """The committed template record of ``name``, or an empty record for a guard with no template file."""
    path = templates_dir / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
