"""Theta profile: the persisted per-agent experience profile for Brain memory.

Named for the hippocampal theta rhythm, whose phase separates encoding of new
experience from retrieval of stored experience. The profile summarizes the
episodic life-log into HONEST seniority signals: prefetch hits
(``kind == "memory.use"``) count only as retrieval, while explicit
``kind == "memory.decision"`` episodes — recorded when a recalled memory
actually changed the plan/tool choice/verification — gate L3 and above.

This module is the direct implementation of ``docs/brain-theta-profile.md``.
Pure functions over episode/long-term record lists; no I/O here (persistence
lives in the provider, following the ``b200_client.py`` sibling precedent).
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple
from urllib.parse import urlsplit

THETA_PROFILE_VERSION = 1
PHASE_WINDOW = 200
TASK_FAMILY_LIMIT = 10
EXPERTISE_LIMIT = 8

RETRIEVAL_KIND = "memory.use"
DECISION_KIND = "memory.decision"

# Lifecycle/retrieval bookkeeping kinds never form task families.
NON_TASK_KINDS = {"session_start", "session_end", RETRIEVAL_KIND, DECISION_KIND}

# Success detection aligned with the kinds that actually flow through
# sync_turn/record_event and the Zeude drain script (which emits
# zeude.<eventType> kinds such as zeude.slack.command.completed plus a
# status field). See docs/brain-theta-profile.md.
SUCCESS_KINDS = {"task.success", "task.complete", "dodo.task.completed"}
SUCCESS_KIND_SUFFIXES = (".completed", ".success", ".succeeded")
SUCCESS_STATUSES = {"completed", "success", "succeeded"}

# Always match the historical literal so existing artifact counts are stable.
DEFAULT_ARTIFACT_MARKER = "http://127.0.0.1:3100"

_FAMILY_TOKEN_RE = re.compile(r"[a-z0-9_:/.-]+", re.IGNORECASE)
_FAMILY_STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "with",
    "this",
    "from",
    "into",
    "user",
    "assistant",
    "message",
    "session",
    "turn",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _episode_metadata(episode: Dict[str, Any]) -> Dict[str, Any]:
    metadata = episode.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def artifact_markers() -> Tuple[str, ...]:
    """Content markers that identify artifact episodes.

    The historical literal stays first (backward compatible); hosts from
    FILE_HUB_URL/ZEP_HUB_URL are added when set. Read once per computation.
    """
    markers = [DEFAULT_ARTIFACT_MARKER]
    for env_name in ("FILE_HUB_URL", "ZEP_HUB_URL"):
        raw = (os.environ.get(env_name) or "").strip()
        if not raw:
            continue
        host = urlsplit(raw).netloc or raw
        if host and host not in markers:
            markers.append(host)
    return tuple(markers)


def task_family_key(episode: Dict[str, Any]) -> str:
    """Derive the task-family key: explicit metadata.taskFamily, else heuristic.

    Heuristic: kind + first 2 significant lowercase tokens (length >= 3,
    stopwords stripped) of the summary, falling back to content.
    """
    explicit = _episode_metadata(episode).get("taskFamily")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    kind = str(episode.get("kind") or "event")
    text = str(episode.get("summary") or episode.get("content") or "")
    tokens: List[str] = []
    for token in _FAMILY_TOKEN_RE.findall(text.lower()):
        if len(token) >= 3 and token not in _FAMILY_STOPWORDS:
            tokens.append(token)
        if len(tokens) == 2:
            break
    if not tokens:
        return kind
    return f"{kind}:{'-'.join(tokens)}"


def is_success(episode: Dict[str, Any]) -> bool:
    """Detect a successful task episode per docs/brain-theta-profile.md."""
    metadata = _episode_metadata(episode)
    if metadata.get("success") is True:
        return True
    if str(metadata.get("status") or "").strip().lower() in SUCCESS_STATUSES:
        return True
    kind = str(episode.get("kind") or "").strip().lower()
    if kind in SUCCESS_KINDS:
        return True
    return kind.endswith(SUCCESS_KIND_SUFFIXES)


def compute_task_families(episodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group task-shaped episodes into families with repeat-success counts."""
    families: Dict[str, Dict[str, Any]] = {}
    for episode in episodes:
        kind = str(episode.get("kind") or "")
        if kind in NON_TASK_KINDS:
            continue
        key = task_family_key(episode)
        entry = families.setdefault(
            key,
            {"family": key, "attempts": 0, "successes": 0, "repeatSuccesses": 0, "lastAt": ""},
        )
        entry["attempts"] += 1
        if is_success(episode):
            entry["successes"] += 1
        observed_at = str(_episode_metadata(episode).get("observedAt") or "")
        if observed_at > entry["lastAt"]:
            entry["lastAt"] = observed_at
    for entry in families.values():
        entry["repeatSuccesses"] = max(0, entry["successes"] - 1)
    return sorted(families.values(), key=lambda entry: (-entry["attempts"], entry["family"]))


def compute_signals(
    episodes: List[Dict[str, Any]],
    long_term: List[Dict[str, Any]],
    *,
    markers: Tuple[str, ...] | None = None,
) -> Dict[str, int]:
    """The six documented seniority signals plus retrievalHitCount, honestly."""
    markers = markers or artifact_markers()
    procedure_count = sum(
        1 for item in long_term if str(item.get("category") or "experience") == "procedure"
    )
    artifact_count = sum(
        1
        for episode in episodes
        if str(episode.get("kind") or "").startswith("file_hub.")
        or any(marker in str(episode.get("content") or "") for marker in markers)
    )
    return {
        "episodeCount": len(episodes),
        "longTermCount": len(long_term),
        "procedureCount": procedure_count,
        "artifactCount": artifact_count,
        "repeatSuccessCount": sum(
            entry["repeatSuccesses"] for entry in compute_task_families(episodes)
        ),
        "memoryUseDecisionCount": sum(
            1 for episode in episodes if episode.get("kind") == DECISION_KIND
        ),
        "retrievalHitCount": sum(
            1 for episode in episodes if episode.get("kind") == RETRIEVAL_KIND
        ),
    }


def compute_level(signals: Dict[str, int]) -> Tuple[str, List[str]]:
    """Honest ladder: highest passing gate wins, retrieval alone never reaches L3."""
    reasons: List[str] = []
    level = "L0 fresh"
    if signals["longTermCount"] > 0:
        level = "L1 onboarded"
        reasons.append("L1: promoted long-term memory exists")
    if signals["procedureCount"] > 0 or signals["longTermCount"] >= 5:
        level = "L2 practiced"
        reasons.append("L2: learned procedures or >=5 long-term memories")
    if signals["memoryUseDecisionCount"] > 0:
        level = "L3 senior"
        reasons.append("L3: explicit memory.decision episodes recorded")
    if (
        signals["memoryUseDecisionCount"] >= 3
        and signals["procedureCount"] >= 2
        and signals["repeatSuccessCount"] >= 1
    ):
        level = "L4 staff"
        reasons.append("L4: repeated memory decisions, procedures, and repeat successes")
    if not reasons:
        reasons.append("L0: no promoted long-term memory yet")
    if signals["retrievalHitCount"] > 0 and signals["memoryUseDecisionCount"] == 0:
        reasons.append(
            "retrieval hits recorded but no memory.decision episodes; "
            "retrieval alone does not reach L3 — use brain_memory record_decision"
        )
    return level, reasons


def compute_phase_balance(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Encoding vs retrieval phase rates over the last PHASE_WINDOW episodes."""
    window = episodes[-PHASE_WINDOW:]
    retrieval_count = sum(1 for episode in window if episode.get("kind") == RETRIEVAL_KIND)
    decision_count = sum(1 for episode in window if episode.get("kind") == DECISION_KIND)
    encoding_count = len(window) - retrieval_count - decision_count
    total = len(window)
    return {
        "encodingCount": encoding_count,
        "retrievalCount": retrieval_count,
        "decisionCount": decision_count,
        "retrievalRatio": round((retrieval_count + decision_count) / total, 4) if total else 0.0,
    }


def compute_expertise(long_term: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expertise concentrations from long-term record categories (top 8)."""
    counts: Dict[str, int] = {}
    for item in long_term:
        category = str(item.get("category") or "experience")
        counts[category] = counts.get(category, 0) + 1
    total = sum(counts.values())
    entries = [
        {"category": category, "count": count, "share": round(count / total, 4)}
        for category, count in counts.items()
    ]
    entries.sort(key=lambda entry: (-entry["count"], entry["category"]))
    return entries[:EXPERTISE_LIMIT]


def compute_theta_profile(
    agent_id: str,
    episodes: List[Dict[str, Any]],
    long_term: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Full theta profile payload per docs/brain-theta-profile.md."""
    signals = compute_signals(episodes, long_term)
    level, reasons = compute_level(signals)
    return {
        "version": THETA_PROFILE_VERSION,
        "agentId": agent_id,
        "updatedAt": _utc_now(),
        "signals": signals,
        "phase": compute_phase_balance(episodes),
        "taskFamilies": compute_task_families(episodes)[:TASK_FAMILY_LIMIT],
        "expertise": compute_expertise(long_term),
        "level": level,
        "levelReasons": reasons,
    }
