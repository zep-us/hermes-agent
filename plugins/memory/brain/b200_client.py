"""Optional b200 LiteLLM client for the Hermes BrainMemoryProvider.

This module is a thin, *fail-open* bridge from the local-first brain memory
provider to the b200 LiteLLM proxy. It uses the Python standard library only
(no ``httpx`` / no new dependencies) and NEVER raises: every public method
returns ``None`` on any disabled/error path and logs at ``debug`` level.

When ``B200_LITELLM_BASE_URL`` is unset/empty, :meth:`B200LiteLLMClient.from_env`
returns ``None`` and the provider stays 100% local-first (byte-identical to
today). When set, the client offers two augmentations:

* :meth:`embed`  -> BGE-M3 embeddings for semantic recall.
* :meth:`consolidation_advisory` -> Nemotron quality-tier judgment of
  ``{importance, durable, rationale}`` per memory during consolidation.

The chat extractor handles the Qwen3.5 reasoning-parser quirk universally
(``reasoning_content`` may carry the text while ``content`` is empty/null), so
swapping the analyst to the fast (Qwen) tier still parses correctly.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ── Fixed env contract ────────────────────────────────────────────────────
_FALSEY = {"0", "false", "no", ""}

# Verbatim from the b200 reference bench (bench-consolidation-routing.py):
# the offline-memory-consolidation-analyst contract. Do not edit casually —
# it is the proven prompt that distinguishes durable abstractions from
# disposable work residue.
_SYSTEM_PROMPT = (
    "You are an offline memory-consolidation analyst. For each memory, judge "
    "whether it is a DURABLE abstraction worth long-term retention (a reusable "
    "design principle, policy, schema, validator, or rule) versus disposable "
    "work residue (job payload, progress, transcript, prompt, trace, one-off "
    "task note). Return importance in [0,1] (1 = clearly durable and broadly "
    "reusable), durable boolean, and a one-sentence rationale. Judge only; do "
    "not rewrite memories.\n\n"
    "Output schema (STRICT):\n"
    "{\n"
    '  "results": [\n'
    '    {"id": "<memory-id>", "importance": <0..1>, "durable": <true|false>, '
    '"rationale": "<one sentence>"}\n'
    "  ]\n"
    "}\n\n"
    "Include EVERY memory from the input in the `results` array (same order). "
    "Output ONLY the JSON — no prose, no thinking, no markdown fences."
)

_EMBED_TIMEOUT_S = 10.0
_ADVISORY_TIMEOUT_S = 90.0


def _env_flag(name: str, default: str = "1") -> bool:
    """Read a boolean env flag; truthy unless one of the falsey sentinels."""
    return os.environ.get(name, default).strip().lower() not in _FALSEY


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _extract_message_text(message: Dict[str, Any]) -> str:
    """Robust chat-message text extraction (content-first).

    Reasoning-parser models (Nemotron ``nemotron_v3``, Qwen3.5 ``qwen3``) expose
    two fields: ``content`` holds the final answer, ``reasoning_content`` holds
    the thinking. We PREFER ``content`` — concatenating reasoning in front of it
    pollutes JSON parsing because the thinking routinely contains stray ``{``/``}``
    (e.g. the model restating the schema), which makes a greedy ``{...}`` scan
    span the reasoning and fail. We fall back to ``reasoning_content`` ONLY when
    ``content`` is empty/null — the Qwen3.5 quirk under a tight ``max_tokens``.
    """
    if not isinstance(message, dict):
        return ""
    content = message.get("content") or ""
    if content.strip():
        return content
    return message.get("reasoning_content") or ""


def _parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from model output, mirroring the bench ``grade()``.

    1) Try a direct ``json.loads``.
    2) On failure, scan for balanced ``{...}`` blocks and parse the LAST one
       that loads cleanly (reversed) — this tolerates stray prose/thinking
       wrapping the JSON.
    Returns a dict, or ``None`` if nothing parseable / not a dict.
    """
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    for match in reversed(list(re.finditer(r"\{[\s\S]*\}", text))):
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


class B200LiteLLMClient:
    """Stdlib-only, fail-open client for the b200 LiteLLM proxy.

    Construct via :meth:`from_env`. All network methods catch every exception
    and return ``None`` (logging at ``debug``); they never raise.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        embed_model: str,
        quality_model: str,
        fast_model: str,
        embed_search: bool,
        advisory: bool,
    ) -> None:
        # Normalize the base url so endpoint joins are clean. The env example
        # already includes the trailing ``/v1`` path segment.
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.embed_model = embed_model
        self.quality_model = quality_model
        self.fast_model = fast_model
        self.embed_search = embed_search
        self.advisory = advisory

    # ── Construction ──────────────────────────────────────────────────────
    @classmethod
    def from_env(cls) -> Optional["B200LiteLLMClient"]:
        """Build from the FIXED ENV CONTRACT, or ``None`` when disabled.

        Returns ``None`` (feature fully disabled, provider stays local-first)
        when ``B200_LITELLM_BASE_URL`` is unset/empty. Never raises — any
        parse error also yields ``None``.
        """
        try:
            base_url = os.environ.get("B200_LITELLM_BASE_URL", "").strip()
            if not base_url:
                return None
            return cls(
                base_url=base_url,
                api_key=os.environ.get("B200_LITELLM_API_KEY", "sk-zep-litellm-day2"),
                embed_model=os.environ.get("B200_EMBED_MODEL", "BAAI/bge-m3"),
                quality_model=os.environ.get(
                    "B200_QUALITY_MODEL", "Nemotron-Super-120B-NVFP4"
                ),
                fast_model=os.environ.get("B200_FAST_MODEL", "Qwen/Qwen3.5-35B-A3B"),
                # The flags default '1' only matter when base_url is set (we are
                # past the empty check), matching the env contract.
                embed_search=_env_flag("B200_MEMORY_EMBED_SEARCH", "1"),
                advisory=_env_flag("B200_MEMORY_ADVISORY", "1"),
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("B200LiteLLMClient.from_env failed: %s", exc)
            return None

    # ── Interface gate ────────────────────────────────────────────────────
    @property
    def enabled(self) -> bool:
        """True for a constructed instance (base_url is always set here)."""
        return bool(self.base_url)

    # ── Embeddings ────────────────────────────────────────────────────────
    def embed(self, texts: List[str]) -> Optional[List[List[float]]]:
        """Embed ``texts`` via BGE-M3; ``None`` on any failure/disabled.

        Preserves input order using the response ``index`` field. Returns
        ``None`` if the embedding count does not match ``len(texts)``.
        """
        if not self.enabled or not self.embed_search or not texts:
            return None
        body = {"model": self.embed_model, "input": list(texts)}
        data = self._post_json("/embeddings", body, _EMBED_TIMEOUT_S)
        if data is None:
            return None
        try:
            rows = data.get("data")
            if not isinstance(rows, list) or len(rows) != len(texts):
                return None
            ordered = sorted(rows, key=lambda d: d.get("index", 0))
            vectors: List[List[float]] = []
            for row in ordered:
                vec = row.get("embedding")
                if not isinstance(vec, list) or not vec:
                    return None
                vectors.append([float(x) for x in vec])
            if len(vectors) != len(texts):
                return None
            return vectors
        except Exception as exc:
            logger.debug("B200 embed parse failed: %s", exc)
            return None

    # ── Consolidation advisory (Nemotron quality tier) ────────────────────
    def consolidation_advisory(
        self, memories: List[Dict[str, str]]
    ) -> Optional[Dict[str, Dict[str, Any]]]:
        """Judge {importance, durable, rationale} for each memory.

        ``memories`` is ``[{"id": str, "text": str}, ...]``. Returns a dict
        keyed by ``memory_id``::

            {memory_id: {"importance": float, "durable": bool, "rationale": str}}

        or ``None`` on any failure/disabled. Never raises. Uses the quality
        tier (Nemotron) with ``response_format={"type": "json_object"}`` and
        the bench-proven analyst system prompt.
        """
        if not self.enabled or not self.advisory or not memories:
            return None
        user_payload = {
            "context": "hermes-brain-consolidation",
            "memories": [
                {"id": str(m.get("id")), "text": str(m.get("text", ""))}
                for m in memories
            ],
        }
        body = {
            "model": self.quality_model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload)},
            ],
            "temperature": 0,
            "max_tokens": 4096,
            "response_format": {"type": "json_object"},
        }
        data = self._post_json("/chat/completions", body, _ADVISORY_TIMEOUT_S)
        if data is None:
            return None
        try:
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                return None
            text = _extract_message_text(choices[0].get("message") or {})
            parsed = _parse_json_object(text)
            if parsed is None or not isinstance(parsed.get("results"), list):
                return None
            advisory: Dict[str, Dict[str, Any]] = {}
            for row in parsed["results"]:
                if not isinstance(row, dict):
                    continue
                rid = row.get("id")
                if not isinstance(rid, str) or not rid:
                    continue
                if "importance" not in row or "durable" not in row:
                    continue
                try:
                    importance = _clamp01(float(row.get("importance")))
                except (TypeError, ValueError):
                    continue
                advisory[rid] = {
                    "importance": importance,
                    "durable": bool(row.get("durable")),
                    "rationale": str(row.get("rationale", "")),
                }
            return advisory or None
        except Exception as exc:
            logger.debug("B200 consolidation_advisory parse failed: %s", exc)
            return None

    # ── Centralized fail-open POST ────────────────────────────────────────
    def _post_json(
        self, path: str, body: Dict[str, Any], timeout: float
    ) -> Optional[Dict[str, Any]]:
        """POST ``body`` as JSON to ``{base_url}{path}``; ``None`` on any error.

        Single choke-point for fail-open behavior: every network exception
        (URLError, HTTPError incl. 401 without the master key, timeout, JSON
        decode, etc.) is swallowed and logged at debug. Never raises.
        """
        url = f"{self.base_url}{path}"
        try:
            payload = json.dumps(body).encode("utf-8")
            request = urllib.request.Request(
                url,
                data=payload,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                    # Explicit UA: a Cloudflare-proxied endpoint (e.g. the b200
                    # LiteLLM tunnel at litellm.dodolabs.ai) blocks the default
                    # "Python-urllib/x.y" agent with HTTP 403 (Bot Fight Mode).
                    "User-Agent": "hermes-brain/1.0",
                },
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict):
                return parsed
            logger.debug("B200 POST %s returned non-object JSON", path)
            return None
        except urllib.error.HTTPError as exc:
            logger.debug("B200 POST %s HTTP %s", path, getattr(exc, "code", "?"))
            return None
        except Exception as exc:
            logger.debug("B200 POST %s failed: %s", path, exc)
            return None


# Note: ``math`` is imported for forward-compat / parity with the provider's
# stdlib-only contract; cosine math lives in the provider, not here.
_ = math
