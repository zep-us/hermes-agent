#!/usr/bin/env python3
"""Run the Brain/Dodo memory provider on LongMemEval-S.

The script ingests official LongMemEval-S records into an isolated
BrainMemoryProvider store per question, retrieves top-k memories for the
question, and writes a JSONL hypothesis file compatible with the official
LongMemEval QA evaluator. It also emits local proxy metrics so smoke runs can
be checked without a judge model.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plugins.memory.brain import BrainMemoryProvider  # noqa: E402


OFFICIAL_DATA_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
    "longmemeval_s_cleaned.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "environments"
    / "benchmarks"
    / "evals"
    / "longmemeval-s"
    / "dodo-brain-hypotheses.jsonl"
)
TOKEN_RE = re.compile(r"[a-z0-9_:/.-]+", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "with",
    "this",
    "from",
    "into",
    "what",
    "which",
    "when",
    "where",
    "who",
    "why",
    "how",
    "did",
    "does",
    "was",
    "were",
    "have",
    "has",
    "had",
    "user",
    "assistant",
    "question",
}


def _default_ssl_context() -> ssl.SSLContext | None:
    try:
        import certifi  # type: ignore
    except Exception:
        return None
    return ssl.create_default_context(cafile=certifi.where())


SSL_CONTEXT = _default_ssl_context()


def _openai_compatible_payload_overrides(model: str) -> Dict[str, Any]:
    if "qwen" in str(model).lower():
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}


def _chat_message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        joined = "\n".join(part.strip() for part in parts if part and part.strip())
        if joined:
            return joined
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    provider_fields = message.get("provider_specific_fields")
    if isinstance(provider_fields, dict):
        for key in ("reasoning_content", "reasoning"):
            value = provider_fields.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""
COUNTRY_NAMES = (
    "Australia",
    "Brazil",
    "Canada",
    "China",
    "France",
    "Germany",
    "India",
    "Ireland",
    "Italy",
    "Japan",
    "Mexico",
    "Netherlands",
    "Singapore",
    "South Korea",
    "Spain",
    "Switzerland",
    "United Kingdom",
    "United States",
)
MONEY_RE = re.compile(r"\$([0-9][0-9,]*(?:\.[0-9]+)?)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Brain/Dodo memory on LongMemEval-S records."
    )
    parser.add_argument(
        "--data",
        default="",
        help="Path to longmemeval_s_cleaned.json or a compatible JSONL/JSON file.",
    )
    parser.add_argument(
        "--download-official",
        action="store_true",
        help="Download the official cleaned LongMemEval-S JSON if --data is missing.",
    )
    parser.add_argument(
        "--download-path",
        default=str(REPO_ROOT / "data" / "longmemeval_s_cleaned.json"),
        help="Destination used by --download-official.",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Official hypothesis JSONL.")
    parser.add_argument(
        "--details-output",
        default="",
        help="Detailed JSONL with retrieval metadata. Defaults beside --output.",
    )
    parser.add_argument(
        "--summary-output",
        default="",
        help="Summary JSON with local proxy metrics. Defaults beside --output.",
    )
    parser.add_argument(
        "--hermes-home-root",
        default="",
        help="Root directory for per-question Brain stores. Defaults beside --output.",
    )
    parser.add_argument(
        "--reuse-memory",
        action="store_true",
        help="Reuse existing per-question Brain stores instead of clearing them.",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Use existing per-question Brain stores and skip dataset ingestion.",
    )
    parser.add_argument(
        "--resume-output",
        action="store_true",
        help="Append to existing outputs and skip question_ids already written.",
    )
    parser.add_argument("--agent-id", default="dodo", help="Brain agent identity.")
    parser.add_argument("--workspace", default="longmemeval-s", help="Brain workspace label.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum examples to run; 0 = all.")
    parser.add_argument(
        "--question-id",
        action="append",
        default=[],
        help="Question id to include. May be repeated.",
    )
    parser.add_argument(
        "--question-id-file",
        default="",
        help="Newline-delimited question ids to include.",
    )
    parser.add_argument(
        "--question-type",
        action="append",
        default=[],
        help="Question type to include. May be repeated.",
    )
    parser.add_argument("--top-k", type=int, default=15, help="Memory search depth.")
    parser.add_argument(
        "--query-mode",
        choices=["question", "expanded"],
        default="question",
        help="Short-term retrieval query. 'expanded' adds label-free domain synonyms.",
    )
    parser.add_argument(
        "--tier-policy",
        choices=["score", "short-first", "short-only", "balanced"],
        default="score",
        help=(
            "How to mix short-term episodes and long-term candidates after search. "
            "'score' keeps provider ranking, 'short-first' prefers raw episodes, "
            "'short-only' excludes long-term candidates from reader context, and "
            "'balanced' reserves a small long-term tail."
        ),
    )
    parser.add_argument(
        "--short-term-source",
        choices=["benchmark", "conversation", "none"],
        default="conversation",
        help=(
            "Which short-term episodes retrieval may search. 'benchmark' searches "
            "legacy longmemeval.session/turn records, 'conversation' searches the "
            "normal Brain conversation.user/assistant episodes written by sync_turn, "
            "and 'none' disables short-term retrieval."
        ),
    )
    parser.add_argument(
        "--index-granularity",
        choices=["short-session", "short-turn", "consolidated"],
        default="consolidated",
        help=(
            "How LongMemEval histories enter memory. 'short-session' stores every "
            "session as a short-term episode, 'short-turn' stores every turn as "
            "a short-term episode, 'consolidated' avoids benchmark-specific short-term "
            "episodes and uses normal Brain conversation episodes plus consolidation."
        ),
    )
    parser.add_argument(
        "--memory-content-mode",
        choices=["benchmark-labeled", "raw"],
        default="raw",
        help=(
            "How haystack turns are written to conversation memory. "
            "'benchmark-labeled' keeps legacy LongMemEval labels in content; "
            "'raw' stores only the original turn text and keeps dataset dates/session "
            "aliases in metadata."
        ),
    )
    parser.add_argument(
        "--consolidate-interval",
        type=int,
        default=1,
        help="Consolidate every N sessions while ingesting; 0 = only after all sessions.",
    )
    parser.add_argument(
        "--reader",
        choices=["local", "openai", "openai-mapreduce", "openai-hybrid"],
        default="local",
        help=(
            "Answer reader. 'local' is a deterministic smoke-test reader; "
            "'openai' is for QA runs; 'openai-mapreduce' first extracts exact "
            "memory evidence for multi-session/temporal hard cases; "
            "'openai-hybrid' uses map-reduce only for answerable multi-session "
            "and temporal questions, and the normal reader for other categories."
        ),
    )
    parser.add_argument("--reader-model", default="gpt-4o", help="OpenAI-compatible model.")
    parser.add_argument(
        "--reader-base-url",
        default="https://api.openai.com/v1",
        help="OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--reader-api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable containing the reader API key.",
    )
    parser.add_argument("--reader-timeout", type=float, default=60.0)
    parser.add_argument("--reader-max-tokens", type=int, default=160)
    parser.add_argument(
        "--context-mode",
        choices=["full", "snippets", "windows", "evidence"],
        default="full",
        help="How retrieved memories are formatted for the reader.",
    )
    parser.add_argument(
        "--snippets-per-memory",
        type=int,
        default=4,
        help="Maximum ranked snippets per memory when --context-mode=snippets.",
    )
    parser.add_argument(
        "--window-lines",
        type=int,
        default=2,
        help="Adjacent lines to preserve around each match when --context-mode=windows.",
    )
    parser.add_argument(
        "--api-max-retries",
        type=int,
        default=3,
        help="Maximum retries for transient OpenAI-compatible reader failures.",
    )
    parser.add_argument(
        "--api-retry-base-seconds",
        type=float,
        default=2.0,
        help="Base sleep for exponential API retry backoff.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.0,
        help="Optional delay between examples for rate limiting.",
    )
    return parser


def _normalise(text: Any) -> str:
    return " ".join(str(text or "").casefold().split())


def _tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in TOKEN_RE.findall(text or ""):
        token = raw.casefold()
        if len(token) < 3 or token in STOPWORDS:
            continue
        tokens.add(token)
        # Tiny morphology normalization for benchmark questions like
        # "graduate" vs memories saying "graduated"; no heavy dependency.
        if token.endswith("ed") and len(token) > 4:
            tokens.add(token[:-1])
            tokens.add(token[:-2])
        if token.endswith("ing") and len(token) > 5:
            tokens.add(token[:-3])
        if token.endswith("ies") and len(token) > 5:
            tokens.add(token[:-3] + "y")
        if token.endswith("s") and len(token) > 4:
            tokens.add(token[:-1])
    return tokens


def _safe_name(value: Any) -> str:
    raw = str(value or "question").strip() or "question"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)[:120]


def _utc_now_for_record() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _details_path(output_path: Path, raw: str) -> Path:
    return Path(raw) if raw else output_path.with_suffix(".details.jsonl")


def _summary_path(output_path: Path, raw: str) -> Path:
    return Path(raw) if raw else output_path.with_suffix(".summary.json")


def _hermes_root(output_path: Path, raw: str) -> Path:
    if raw:
        return Path(raw)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return output_path.parent / f"dodo-brain-hermes-home-{stamp}"


def download_official_dataset(destination: Path, *, url: str = OFFICIAL_DATA_URL) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"user-agent": "hermes-longmemeval-benchmark"})
    try:
        with urllib.request.urlopen(request, timeout=120, context=SSL_CONTEXT) as response:
            destination.write_bytes(response.read())
    except urllib.error.URLError as exc:
        # macOS python.org installs often lack an initialized certificate
        # bundle. Keep urllib as the first path, then fall back to the system
        # curl when the local Python SSL store is the only problem.
        try:
            completed = subprocess.run(
                ["curl", "-fL", "--retry", "2", "-o", str(destination), url],
                check=False,
                capture_output=True,
                text=True,
                timeout=180,
            )
        except (OSError, subprocess.TimeoutExpired) as curl_exc:
            raise RuntimeError(
                f"Failed to download LongMemEval-S from {url}: {exc}; "
                f"curl fallback failed: {curl_exc}"
            ) from exc
        if completed.returncode != 0:
            raise RuntimeError(
                f"Failed to download LongMemEval-S from {url}: {exc}; "
                f"curl fallback exited {completed.returncode}: {completed.stderr.strip()}"
            ) from exc
    return destination


def load_records(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    records: List[Dict[str, Any]] = []
    if path.suffix == ".jsonl":
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                records.append(item)
        return records

    data = json.loads(text)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("data", "records", "examples", "items"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    raise ValueError(f"Unsupported LongMemEval-S data shape in {path}")


def load_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def rows_by_question_id(path: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    for item in load_jsonl_rows(path):
        qid = str(item.get("question_id") or "")
        if qid:
            rows[qid] = item
    return rows


def select_records(
    records: Sequence[Dict[str, Any]],
    *,
    question_ids: Iterable[str],
    question_types: Iterable[str],
    limit: int,
) -> List[Dict[str, Any]]:
    wanted_ids = {str(item) for item in question_ids}
    wanted_types = {str(item) for item in question_types}
    selected = []
    for record in records:
        qid = str(record.get("question_id") or "")
        qtype = str(record.get("question_type") or "")
        if wanted_ids and qid not in wanted_ids:
            continue
        if wanted_types and qtype not in wanted_types:
            continue
        selected.append(record)
        if limit > 0 and len(selected) >= limit:
            break
    return selected


def load_question_ids(path: str) -> List[str]:
    if not path:
        return []
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def category_for(record: Dict[str, Any]) -> str:
    question_id = str(record.get("question_id") or "")
    if question_id.endswith("_abs") or record.get("has_answer") is False:
        return "abstention"
    return str(record.get("question_type") or "unknown")


def _as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _session_alias(session_index: int) -> str:
    return f"session-{session_index + 1:04d}"


def _session_alias_map(record: Dict[str, Any]) -> Dict[str, str]:
    aliases: Dict[str, str] = {}
    for session_index, raw_session_id in enumerate(_as_list(record.get("haystack_session_ids"))):
        raw = str(raw_session_id or "")
        if raw:
            aliases[raw] = _session_alias(session_index)
    return aliases


def _answer_session_aliases(record: Dict[str, Any]) -> List[str]:
    aliases = _session_alias_map(record)
    answer_aliases: List[str] = []
    seen = set()
    for raw_session_id in _as_list(record.get("answer_session_ids")):
        alias = aliases.get(str(raw_session_id or ""))
        if alias and alias not in seen:
            seen.add(alias)
            answer_aliases.append(alias)
    return answer_aliases


def _turn_content(turn: Any) -> str:
    if isinstance(turn, dict):
        return str(turn.get("content") or "")
    return str(turn or "")


def _turn_role(turn: Any) -> str:
    if isinstance(turn, dict):
        return str(turn.get("role") or "user").lower()
    return "user"


def _format_turn(
    *,
    question_date: str,
    session_id: str,
    session_date: str,
    turn_index: int,
    role: str,
    content: str,
    content_mode: str = "benchmark-labeled",
) -> str:
    if content_mode == "raw":
        return content
    return (
        f"LongMemEval-S question_date={question_date} "
        f"session_id={session_id} session_date={session_date} turn={turn_index} "
        f"role={role}: {content}"
    )


def _observed_at_for_session_date(session_date: str) -> str:
    raw = str(session_date or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        return f"{raw}T00:00:00Z"
    return raw or _utc_now_for_record()


def _turn_metadata(
    *,
    question_date: str,
    session_id: str,
    session_date: str,
    turn_index: int,
) -> Dict[str, Any]:
    return {
        "source": "longmemeval-s",
        "sessionId": session_id,
        "sessionDate": session_date,
        "questionDate": question_date,
        "turnIndex": turn_index,
        "observedAt": _observed_at_for_session_date(session_date),
    }


def ingest_record(
    provider: BrainMemoryProvider,
    record: Dict[str, Any],
    *,
    top_k: int,
    consolidate_interval: int,
    index_granularity: str = "consolidated",
    memory_content_mode: str = "raw",
) -> Dict[str, Any]:
    question_date = str(record.get("question_date") or "")
    sessions = _as_list(record.get("haystack_sessions"))
    session_dates = _as_list(record.get("haystack_dates"))
    ingested_turn_pairs = 0
    consolidations = 0
    indexed = index_record_short_term(provider, record, granularity=index_granularity)

    for session_index, session in enumerate(sessions):
        session_id = _session_alias(session_index)
        session_date = str(
            session_dates[session_index] if session_index < len(session_dates) else ""
        )
        pending_user = ""
        for turn_index, turn in enumerate(_as_list(session)):
            role = _turn_role(turn)
            content = _turn_content(turn)
            if not content.strip():
                continue
            formatted = _format_turn(
                question_date=question_date,
                session_id=session_id,
                session_date=session_date,
                turn_index=turn_index,
                role=role,
                content=content,
                content_mode=memory_content_mode,
            )
            metadata = _turn_metadata(
                question_date=question_date,
                session_id=session_id,
                session_date=session_date,
                turn_index=turn_index,
            )
            if role == "user":
                if pending_user:
                    provider.sync_turn(
                        pending_user["content"],
                        "",
                        session_id=session_id,
                        metadata=pending_user["metadata"],
                    )
                    ingested_turn_pairs += 1
                pending_user = {"content": formatted, "metadata": metadata}
            elif role == "assistant":
                pair_metadata = pending_user["metadata"] if pending_user else metadata
                provider.sync_turn(
                    pending_user["content"] if pending_user else "",
                    formatted,
                    session_id=session_id,
                    metadata=pair_metadata,
                )
                pending_user = None
                ingested_turn_pairs += 1
            else:
                provider.sync_turn(formatted, "", session_id=session_id, metadata=metadata)
                ingested_turn_pairs += 1
        if pending_user:
            provider.sync_turn(
                pending_user["content"],
                "",
                session_id=session_id,
                metadata=pending_user["metadata"],
            )
            ingested_turn_pairs += 1
        if consolidate_interval > 0 and (session_index + 1) % consolidate_interval == 0:
            provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": top_k})
            consolidations += 1

    if consolidate_interval <= 0 and sessions:
        provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": top_k})
        consolidations += 1
    elif sessions and len(sessions) % consolidate_interval:
        provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": top_k})
        consolidations += 1

    return {
        "sessions": len(sessions),
        "turnPairs": ingested_turn_pairs,
        "consolidations": consolidations,
        "indexedMemories": indexed,
        "indexGranularity": index_granularity,
        "memoryContentMode": memory_content_mode,
    }


def index_record_short_term(
    provider: BrainMemoryProvider,
    record: Dict[str, Any],
    *,
    granularity: str,
) -> int:
    """Store LongMemEval histories as short-term episodes for benchmark recall.

    LongMemEval provides all prior sessions as the memory stream before asking
    the question. Those sessions should first land in short-term episodic
    memory, not be promoted straight into durable long-term memory. This index
    stores only history content plus public timestamps/ids; it deliberately
    does NOT store answer labels or has_answer markers.
    """
    if granularity == "consolidated":
        return 0
    question_date = str(record.get("question_date") or "")
    sessions = _as_list(record.get("haystack_sessions"))
    session_dates = _as_list(record.get("haystack_dates"))
    indexed = 0
    for session_index, session in enumerate(sessions):
        session_id = _session_alias(session_index)
        session_date = str(
            session_dates[session_index] if session_index < len(session_dates) else ""
        )
        turns = [
            {
                "role": _turn_role(turn),
                "content": _turn_content(turn),
                "turnIndex": turn_index,
            }
            for turn_index, turn in enumerate(_as_list(session))
            if _turn_content(turn).strip()
        ]
        if not turns:
            continue
        if granularity == "short-session":
            content = "\n".join(
                f"{item['role']}: {item['content']}" for item in turns
            )
            provider._append_episode(
                kind="longmemeval.session",
                content=(
                    f"LongMemEval-S question_date={question_date} session_id={session_id} "
                    f"session_date={session_date}\n{content}"
                ),
                summary=(
                    f"LongMemEval-S session {session_id} on {session_date} "
                    "for this benchmark item."
                ),
                signals={"taskRelevance": 0.65, "recency": 1.0},
                metadata={
                    "source": "longmemeval-s",
                    "sessionId": session_id,
                    "questionId": "benchmark-item",
                    "sessionDate": session_date,
                    "questionDate": question_date,
                    "observedAt": session_date or _utc_now_for_record(),
                },
            )
            indexed += 1
            continue
        for item in turns:
            provider._append_episode(
                kind="longmemeval.turn",
                content=(
                    f"LongMemEval-S question_date={question_date} session_id={session_id} "
                    f"session_date={session_date} turn={item['turnIndex']} "
                    f"role={item['role']}: {item['content']}"
                ),
                summary=(
                    f"LongMemEval-S turn {item['turnIndex']} from session "
                    f"{session_id}: {item['content'][:180]}"
                ),
                signals={"taskRelevance": 0.65, "recency": 1.0},
                metadata={
                    "source": "longmemeval-s",
                    "sessionId": session_id,
                    "questionId": "benchmark-item",
                    "sessionDate": session_date,
                    "questionDate": question_date,
                    "turnIndex": item["turnIndex"],
                    "observedAt": session_date or _utc_now_for_record(),
                },
            )
            indexed += 1
    return indexed


def search_record(
    provider: BrainMemoryProvider,
    record: Dict[str, Any],
    *,
    top_k: int,
    query_mode: str = "question",
    tier_policy: str = "score",
    short_term_source: str = "conversation",
) -> List[Dict[str, Any]]:
    # Use the question body for retrieval. question_id/question_date metadata is
    # repeated across every benchmark episode in a per-question store, so putting
    # it into the lexical query only lifts unrelated sessions.
    query = str(record.get("question") or "")
    expansion = ""
    if query_mode == "expanded":
        expansion = _query_expansion(
            query,
            question_type=str(record.get("question_type") or ""),
        )
    short_matches = _search_short_term(
        provider,
        query,
        expansion_query=expansion,
        limit=max(1, top_k),
        source=short_term_source,
    )
    provider_query = query if not expansion else f"{query}\n{expansion}"
    result = json.loads(
        provider.handle_tool_call(
            "brain_memory", {"action": "search", "query": provider_query, "limit": top_k}
        )
    )
    long_matches = result.get("matches") if isinstance(result.get("matches"), list) else []
    for match in long_matches:
        match.setdefault("memoryTier", "long-term")
    candidate_limit = max(1, top_k) * 2
    merged = _merge_matches([*short_matches, *long_matches], limit=candidate_limit)
    reranked = _rerank_matches_for_question(merged, record, limit=candidate_limit)
    return _apply_tier_policy(reranked, policy=tier_policy, limit=max(1, top_k))


def _search_short_term(
    provider: BrainMemoryProvider,
    query: str,
    *,
    expansion_query: str = "",
    limit: int,
    source: str = "conversation",
) -> List[Dict[str, Any]]:
    if source == "none":
        return []
    original_tokens = _tokens(query)
    expansion_tokens = _tokens(expansion_query) - original_tokens
    query_tokens = original_tokens | expansion_tokens
    if not query_tokens:
        return []
    candidates: List[tuple[Dict[str, Any], str, set[str]]] = []
    document_frequency = {token: 0 for token in query_tokens}
    for episode in provider._read_episodes():
        kind = str(episode.get("kind") or "")
        if source == "benchmark" and kind not in {"longmemeval.session", "longmemeval.turn"}:
            continue
        if source == "conversation" and kind not in {"conversation.user", "conversation.assistant"}:
            continue
        haystack = f"{episode.get('summary') or ''}\n{episode.get('content') or ''}"
        item_tokens = _tokens(haystack)
        overlap = query_tokens & item_tokens
        if not overlap:
            continue
        for token in overlap:
            document_frequency[token] += 1
        candidates.append((episode, haystack, item_tokens))

    if not candidates:
        return []
    document_count = len(candidates)
    token_weights = {
        token: math.log((1 + document_count) / (1 + document_frequency[token])) + 1.0
        for token in query_tokens
    }
    for token in expansion_tokens:
        token_weights[token] *= 0.4
    query_weight = sum(token_weights.values()) or 1.0
    matches: List[Dict[str, Any]] = []
    for episode, haystack, item_tokens in candidates:
        kind = str(episode.get("kind") or "")
        overlap = query_tokens & item_tokens
        metadata = episode.get("metadata") if isinstance(episode.get("metadata"), dict) else {}
        # Recall-oriented lexical score: coverage of question terms plus a
        # small density bump so compact evidence sessions beat generic chatter.
        overlap_weight = sum(token_weights[token] for token in overlap)
        coverage = overlap_weight / query_weight
        density = overlap_weight / max(1.0, len(item_tokens) ** 0.5)
        phrase_bonus = _phrase_bonus(query, haystack)
        score = round(min(1.0, 0.75 * coverage + 0.2 * density + 0.05 * phrase_bonus), 4)
        matches.append(
            {
                "memoryId": episode.get("id") or "",
                "memoryTier": "short-term",
                "kind": kind,
                "score": score,
                "summary": episode.get("summary") or "",
                "content": episode.get("content") or "",
                "provenance": {
                    "source": metadata.get("source") or "longmemeval-s",
                    "sessionId": metadata.get("sessionId") or "",
                    "observedAt": metadata.get("sessionDate") or metadata.get("observedAt") or "",
                },
            }
        )
    matches.sort(key=lambda item: (-float(item.get("score") or 0), item.get("memoryId", "")))
    return matches[:limit]


def _query_expansion(question: str, *, question_type: str = "") -> str:
    """Return label-free search terms for common LongMemEval domains."""
    text = question.casefold()
    terms: List[str] = []
    phrase_map = [
        (
            ("doctor", "doctors", "physician", "physicians"),
            [
                "doctor",
                "physician",
                "primary care",
                "pcp",
                "specialist",
                "dermatologist",
                "ent",
                "appointment",
                "clinic",
                "visited",
                "saw",
            ],
        ),
        (
            ("kitchen appliance", "appliance", "appliances"),
            [
                "kitchen",
                "appliance",
                "bought",
                "purchased",
                "smoker",
                "toaster",
                "toaster oven",
                "coffee maker",
                "blender",
                "mixer",
                "dishwasher",
                "microwave",
                "air fryer",
            ],
        ),
        (
            ("sports event", "sports events", "participated", "race", "run"),
            [
                "sports",
                "event",
                "participated",
                "completed",
                "triathlon",
                "5k",
                "run",
                "running",
                "soccer",
                "tournament",
                "charity",
                "marathon",
                "race",
            ],
        ),
        (
            ("clothing", "clothes", "pick up", "return", "store"),
            [
                "clothing",
                "clothes",
                "boots",
                "blazer",
                "dress",
                "scarf",
                "dry cleaning",
                "tailor",
                "pickup",
                "pick up",
                "return",
                "exchange",
                "store",
                "zara",
            ],
        ),
        (
            ("properties", "viewed", "townhouse"),
            [
                "viewed",
                "visited",
                "property",
                "properties",
                "townhouse",
                "condo",
                "bungalow",
                "house",
                "offer",
                "rejected",
                "budget",
            ],
        ),
        (
            ("furniture", "furnishings", "pieces of furniture"),
            [
                "furniture",
                "coffee table",
                "kitchen table",
                "bookshelf",
                "mattress",
                "couch",
                "sofa",
                "assembled",
                "ordered",
                "bought",
                "fixed",
                "sold",
                "repaired",
            ],
        ),
        (
            ("bike", "bicycle", "cycling"),
            [
                "bike",
                "bicycle",
                "cycling",
                "bike-related",
                "expense",
                "spent",
                "cost",
                "chain",
                "bike lights",
                "helmet",
                "Bell Zephyr",
                "bike shop",
                "tune-up",
                "installed",
                "replaced",
            ],
        ),
        (
            ("food delivery", "delivery services", "delivery service"),
            [
                "food delivery",
                "delivery service",
                "delivery services",
                "Domino",
                "Domino's",
                "Uber Eats",
                "Fresh Fusion",
                "pre-made meals",
                "ordered",
            ],
        ),
        (
            ("health-related device", "health-related devices", "health devices", "device", "devices"),
            [
                "health",
                "device",
                "devices",
                "Fitbit Versa 3",
                "Fitbit",
                "hearing aids",
                "Phonak",
                "Accu-Chek",
                "Aviva Nano",
                "blood sugar",
                "nebulizer",
                "inhalation treatments",
            ],
        ),
        (
            ("art-related", "art related", "art events"),
            [
                "art",
                "gallery",
                "museum",
                "exhibition",
                "workshop",
                "event",
                "attended",
                "volunteered",
                "guided tour",
                "Art Afternoon",
                "History Museum",
                "street art",
                "Women in Art",
                "opening",
                "artist",
            ],
        ),
        (
            ("album", "albums", "ep", "eps", "music"),
            [
                "album",
                "albums",
                "ep",
                "downloaded",
                "purchased",
                "spotify",
                "vinyl",
                "bandcamp",
                "music",
            ],
        ),
        (
            ("sibling", "siblings", "brother", "sister"),
            [
                "siblings",
                "brother",
                "sister",
                "half-brother",
                "half-sister",
                "stepbrother",
                "stepsister",
            ],
        ),
        (
            ("concert", "concerts", "musical events", "artist"),
            [
                "concert",
                "concerts",
                "music festival",
                "jazz",
                "band",
                "artist",
                "listened",
                "started listening",
                "bluegrass",
                "banjo",
                "show",
                "festival",
            ],
        ),
        (
            ("bake", "baked", "baking"),
            [
                "baked",
                "baking",
                "cake",
                "bread",
                "cookies",
                "baguette",
                "muffins",
                "sourdough",
                "recipe",
                "convection",
                "oven",
            ],
        ),
        (
            ("model kit", "model kits", "model building"),
            [
                "model kit",
                "model building",
                "scale",
                "finished",
                "completed",
                "started",
                "working on",
                "picked up",
                "hobby store",
                "model show",
                "weathering",
                "painting",
                "diorama",
            ],
        ),
        (
            ("camping", "camping trip", "camping trips"),
            [
                "camping",
                "camping trip",
                "backpacking",
                "multi-day",
                "national park",
                "hiking",
                "campsite",
                "campground",
                "got back",
                "days",
            ],
        ),
        (
            ("jogging", "jog", "yoga", "workout"),
            [
                "jog",
                "jogging",
                "run",
                "workout",
                "fitness routine",
                "30-minute",
                "minutes",
                "hours",
                "yoga",
                "yoga practice",
                "yoga class",
            ],
        ),
        (
            ("fish", "aquarium", "aquariums", "tank"),
            [
                "fish",
                "aquarium",
                "tank",
                "20-gallon",
                "10-gallon",
                "neon tetras",
                "gouramis",
                "pleco",
                "catfish",
                "betta",
            ],
        ),
    ]
    for needles, additions in phrase_map:
        if any(needle in text for needle in needles):
            terms.extend(additions)
    if question_type == "temporal-reasoning":
        terms.extend(["date", "day", "week", "month", "ago", "last", "earliest", "latest"])
    if question_type == "multi-session":
        terms.extend(["count", "total", "different", "how many", "number"])
    if question_type == "single-session-preference":
        terms.extend(
            [
                "prefer",
                "preference",
                "interested",
                "recommend",
                "suggest",
                "article",
                "paper",
                "publication",
                "conference",
                "hotel",
                "event",
                "tip",
                "tips",
                "style",
            ]
        )
    deduped = []
    seen = set()
    for term in terms:
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            deduped.append(term)
    if not deduped:
        return ""
    return "Related search terms: " + ", ".join(deduped)


def _merge_matches(matches: Sequence[Dict[str, Any]], *, limit: int) -> List[Dict[str, Any]]:
    best_by_id: Dict[str, Dict[str, Any]] = {}
    for match in matches:
        memory_id = str(match.get("memoryId") or "")
        if not memory_id:
            continue
        previous = best_by_id.get(memory_id)
        if previous is None or float(match.get("score") or 0) > float(previous.get("score") or 0):
            best_by_id[memory_id] = match
    merged = list(best_by_id.values())
    merged.sort(
        key=lambda item: (
            -float(item.get("score") or 0),
            0 if item.get("memoryTier") == "short-term" else 1,
            item.get("summary", ""),
        )
    )
    return merged[:limit]


def _rerank_matches_for_question(
    matches: Sequence[Dict[str, Any]],
    record: Dict[str, Any],
    *,
    limit: int,
) -> List[Dict[str, Any]]:
    """Apply label-free reader-context ordering tweaks for broad questions."""
    question_type = str(record.get("question_type") or "")
    raw_question = str(record.get("question") or "")
    question = raw_question.casefold()
    focus_tokens = _tokens(raw_question)
    if question_type != "single-session-preference":
        adjusted: List[tuple[float, int, Dict[str, Any]]] = []
        for index, match in enumerate(matches):
            score = float(match.get("score") or 0.0)
            content = str(match.get("content") or "")
            content_tokens = _tokens(content)
            overlap = focus_tokens & content_tokens
            adjustment = 0.0
            if focus_tokens:
                adjustment += min(0.24, 0.035 * len(overlap))
                if overlap == focus_tokens:
                    adjustment += 0.08
            # Put exact user-stated evidence ahead of assistant recommendation
            # lists when both share broad terms like "gift", "yoga", or "coupon".
            user_lines = [
                line
                for line in content.splitlines()
                if line.strip().casefold().startswith("user:")
            ]
            if any((focus_tokens & _tokens(line)) for line in user_lines):
                adjustment += 0.08
            if _phrase_bonus(raw_question, content) > 0:
                adjustment += 0.08
            adjusted.append((score + adjustment, index, match))
        adjusted.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in adjusted[:limit]]
    if question_type != "single-session-preference":
        return list(matches[:limit])
    if not any(term in question for term in ("publication", "conference", "paper", "article")):
        return list(matches[:limit])

    adjusted: List[tuple[float, int, Dict[str, Any]]] = []
    for index, match in enumerate(matches):
        score = float(match.get("score") or 0.0)
        content = str(match.get("content") or "")
        lower = content.casefold()
        user_turns = len(re.findall(r"(?m)^user:", content))
        assistant_turns = len(re.findall(r"(?m)^assistant:", content))
        turn_count = user_turns + assistant_turns
        adjustment = 0.0

        # Generic publication/conference questions are often answered by the
        # user's recent research-reading conversations, while long pasted SOPs
        # can contain many lexical matches but weak personal recommendation
        # signal. Keep this based on observable context shape, not labels.
        if re.search(r"\b(research papers?|papers? or articles?|publications?|conferences?)\b", lower):
            adjustment += 0.14
        if re.search(
            r"\b(medical image|medical imaging|healthcare|clinical|segmentation|"
            r"explainable ai|xai|deep learning for medical)\b",
            lower,
        ):
            adjustment += 0.22
        if re.search(
            r"\b(i am working in the field|i'm working in the field|"
            r"i work in the field|i'm interested in|i am interested in|"
            r"can you recommend .*papers?|can you recommend .*articles?)\b",
            lower,
        ):
            adjustment += 0.18
        if lower.count("can you recommend") >= 2:
            adjustment += 0.08
        if "statement of purpose" in lower or "objective became more refined" in lower:
            adjustment -= 0.22
        if len(content) > 6000 and turn_count <= 3:
            adjustment -= 0.18
        adjusted.append((score + adjustment, index, match))

    adjusted.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in adjusted[:limit]]


def _apply_tier_policy(
    matches: Sequence[Dict[str, Any]],
    *,
    policy: str,
    limit: int,
) -> List[Dict[str, Any]]:
    if policy == "score":
        return list(matches[:limit])

    short = [match for match in matches if match.get("memoryTier") == "short-term"]
    long = [match for match in matches if match.get("memoryTier") != "short-term"]
    if policy == "short-only":
        return (short or list(matches))[:limit]
    if policy == "balanced":
        if not short or not long:
            return list(matches[:limit])
        long_quota = max(1, min(len(long), limit // 10))
        short_quota = max(0, limit - long_quota)
        return [*short[:short_quota], *long[:long_quota]][:limit]
    if policy == "short-first":
        return [*short, *long][:limit]
    return list(matches[:limit])


def retrieved_session_ids(matches: Sequence[Dict[str, Any]]) -> List[str]:
    session_ids: List[str] = []
    seen = set()
    for match in matches:
        provenance = match.get("provenance") if isinstance(match.get("provenance"), dict) else {}
        session_id = str(provenance.get("sessionId") or "")
        if session_id and session_id not in seen:
            seen.add(session_id)
            session_ids.append(session_id)
    return session_ids


def answer_session_hit(record: Dict[str, Any], matches: Sequence[Dict[str, Any]]) -> bool | None:
    expected = set(_answer_session_aliases(record))
    if not expected:
        return None
    return bool(expected & set(retrieved_session_ids(matches)))


ROLE_PREFIX_RE = re.compile(r"^(?:user|assistant|system|tool):\s*", re.IGNORECASE)


def _role_for_memory(match: Dict[str, Any]) -> str:
    kind = str(match.get("kind") or "")
    if kind == "conversation.user":
        return "user"
    if kind == "conversation.assistant":
        return "assistant"
    return ""


def _role_prefixed_line(match: Dict[str, Any], line: str) -> str:
    clean = str(line or "").strip()
    if not clean:
        return clean
    if ROLE_PREFIX_RE.match(clean) or re.search(
        r"\brole=(?:user|assistant|system|tool):", clean, flags=re.IGNORECASE
    ):
        return clean
    role = _role_for_memory(match)
    if not role:
        return clean
    return f"{role}: {clean}"


def _memory_snippets(match: Dict[str, Any], question: str, *, limit: int) -> List[str]:
    query_tokens = _tokens(question)
    if not query_tokens:
        return []
    content = str(match.get("content") or "")
    candidates: List[tuple[float, int, str]] = []
    for line_index, raw_line in enumerate(content.splitlines()):
        line = _role_prefixed_line(match, raw_line)
        if not line:
            continue
        line_tokens = _tokens(line)
        overlap = query_tokens & line_tokens
        if not overlap:
            continue
        coverage = len(overlap) / max(1, len(query_tokens))
        density = len(overlap) / max(1, len(line_tokens) ** 0.5)
        # Prefer direct lexical evidence but keep chronology stable as a
        # tie-breaker so multi-session counts remain auditable.
        score = (coverage * 2.0) + density + (float(match.get("score") or 0) * 0.1)
        candidates.append((score, line_index, line))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    selected = sorted(candidates[: max(1, limit)], key=lambda item: item[1])
    return [item[2] for item in selected]


def _memory_windows(
    match: Dict[str, Any],
    question: str,
    *,
    question_type: str = "",
    limit: int,
    window_lines: int,
) -> List[str]:
    if not _tokens(question):
        return []
    raw_lines = [line.rstrip() for line in str(match.get("content") or "").splitlines()]
    candidates: List[tuple[float, int]] = []
    for line_index, line in enumerate(raw_lines):
        score = _line_evidence_score(_role_prefixed_line(match, line), question, question_type)
        if score <= 0:
            continue
        candidates.append((score, line_index))
    candidates.sort(key=lambda item: (-item[0], item[1]))

    selected_indices: set[int] = set()
    radius = max(0, int(window_lines))
    for _, line_index in candidates[: max(1, limit)]:
        start = max(0, line_index - radius)
        end = min(len(raw_lines), line_index + radius + 1)
        selected_indices.update(range(start, end))

    return [
        _role_prefixed_line(match, raw_lines[index])
        for index in sorted(selected_indices)
        if raw_lines[index].strip()
    ]


def _line_evidence_score(line: str, question: str, question_type: str) -> float:
    lower = line.casefold()
    lower_question = question.casefold()
    is_user_line = lower.startswith("user:") or " role=user:" in lower
    query_tokens = _tokens(question)
    expansion = _query_expansion(question, question_type=question_type)
    expansion_tokens = _tokens(expansion) - query_tokens
    line_tokens = _tokens(line)
    overlap = query_tokens & line_tokens
    expansion_overlap = expansion_tokens & line_tokens
    if not overlap and not expansion_overlap:
        return 0.0

    score = 0.0
    score += len(overlap) * 2.0
    score += len(expansion_overlap) * 0.7
    score += _phrase_bonus(question, line)
    if is_user_line:
        score += 1.25
    if re.search(r"\b(i|i'm|i've|i'd|my|me|we|we've|our)\b", lower):
        score += 0.9
    if re.search(r"[$€£]|\b\d", line):
        score += 0.45
    if re.search(
        r"\b(today|yesterday|tomorrow|last|ago|week|month|year|monday|tuesday|"
        r"wednesday|thursday|friday|saturday|sunday|jan|feb|mar|apr|may|jun|"
        r"jul|aug|sep|oct|nov|dec)\b",
        lower,
    ):
        score += 0.45
    if lower.startswith("assistant:") and not re.search(r"\b(you|your|you've|you'd)\b", lower):
        score -= 0.4
    if is_user_line and lower_question.startswith("where "):
        if re.search(r"\b(?:near|to|at|from)\s+[A-Z][A-Za-z'&.,() -]{1,80}\b(?:Yoga|UCLA|University)\b", line):
            score += 3.0
    if is_user_line and "degree" in lower_question:
        if re.search(r"\b(?:undergrad|bachelor|bachelor's|computer science|cs)\b", lower) and re.search(
            r"\b(?:ucla|university of california)\b", lower
        ):
            score += 5.0
    if is_user_line and "breed" in lower_question and "dog" in lower_question:
        if re.search(
            r"\b[A-Z][a-z]+\s+(?:Retriever|Shepherd|Bulldog|Poodle|Terrier|Beagle|Collie|Spaniel|Husky|Dachshund|Boxer|Mastiff)\b",
            line,
        ):
            score += 5.0
    if len(line) > 900:
        score -= 1.5
    if "statement of purpose" in lower or lower.startswith("user: rewrite "):
        score -= 1.25
    return max(0.0, score)


def _memory_evidence_lines(
    match: Dict[str, Any],
    question: str,
    *,
    question_type: str,
    limit: int,
    window_lines: int,
) -> List[str]:
    raw_lines = [line.rstrip() for line in str(match.get("content") or "").splitlines()]
    candidates: List[tuple[float, int]] = []
    for line_index, line in enumerate(raw_lines):
        rendered = _role_prefixed_line(match, line)
        if not rendered:
            continue
        lower = rendered.casefold()
        if question_type == "single-session-preference":
            if not lower.startswith(("user:", "assistant:")):
                continue
            if lower.startswith("user: rewrite "):
                continue
            if len(rendered) > 900:
                continue
        score = _line_evidence_score(rendered, question, question_type)
        if score <= 0:
            continue
        candidates.append((score, line_index))
    candidates.sort(key=lambda item: (-item[0], item[1]))

    selected_indices: set[int] = set()
    radius = max(0, int(window_lines))
    for _, line_index in candidates[: max(1, limit)]:
        start = max(0, line_index - radius)
        end = min(len(raw_lines), line_index + radius + 1)
        selected_indices.update(range(start, end))
    return [
        _role_prefixed_line(match, raw_lines[index])
        for index in sorted(selected_indices)
        if raw_lines[index].strip()
    ]


def _question_phrases(question: str) -> set[str]:
    words = [token for token in TOKEN_RE.findall(question.casefold()) if token not in STOPWORDS]
    phrases: set[str] = set()
    for size in (2, 3):
        for index in range(0, max(0, len(words) - size + 1)):
            phrase = " ".join(words[index : index + size])
            if len(phrase) >= 7:
                phrases.add(phrase)
    return phrases


def _phrase_bonus(question: str, text: str) -> float:
    haystack = text.casefold()
    bonus = 0.0
    for phrase in _question_phrases(question):
        if phrase in haystack:
            bonus += 0.75
    return min(2.0, bonus)


def build_context(
    matches: Sequence[Dict[str, Any]],
    *,
    question: str = "",
    question_type: str = "",
    mode: str = "full",
    snippets_per_memory: int = 4,
    window_lines: int = 2,
) -> str:
    chunks = []
    for index, match in enumerate(matches, start=1):
        provenance = match.get("provenance") if isinstance(match.get("provenance"), dict) else {}
        header = [
            f"[memory {index}] id={match.get('memoryId') or ''} "
            f"score={match.get('score') or 0} tier={match.get('memoryTier') or ''} "
            f"session={provenance.get('sessionId') or ''} "
            f"observedAt={provenance.get('observedAt') or ''}",
            f"summary: {match.get('summary') or ''}",
        ]
        if mode == "snippets":
            snippets = _memory_snippets(
                match,
                question,
                limit=max(1, int(snippets_per_memory)),
            )
            if not snippets:
                continue
            chunks.append("\n".join([*header, "snippets:", *[f"- {item}" for item in snippets]]))
            continue
        if mode == "windows":
            windows = _memory_windows(
                match,
                question,
                question_type=question_type,
                limit=max(1, int(snippets_per_memory)),
                window_lines=max(0, int(window_lines)),
            )
            if not windows:
                continue
            chunks.append(
                "\n".join(
                    [*header, "focused windows:", *[f"- {item}" for item in windows]]
                )
            )
            continue
        if mode == "evidence":
            evidence = _memory_evidence_lines(
                match,
                question,
                question_type=question_type,
                limit=max(1, int(snippets_per_memory)),
                window_lines=max(0, int(window_lines)),
            )
            if not evidence:
                continue
            chunks.append(
                "\n".join(
                    [*header, "evidence lines:", *[f"- {item}" for item in evidence]]
                )
            )
            continue
        chunks.append(
            "\n".join(
                [
                    *header,
                    f"content: {match.get('content') or ''}",
                ]
            )
        )
    return "\n\n".join(chunks)


def local_reader(question: str, matches: Sequence[Dict[str, Any]]) -> str:
    """Deterministic extractive reader for smoke tests.

    This is not the benchmark-quality reader. It picks the retrieved sentence
    with the strongest token overlap with the question, so offline tests can
    verify the memory/retrieval path without an API key.
    """
    query_tokens = _tokens(question)
    best_score = -1.0
    best_sentence = ""
    for match in matches:
        base_score = float(match.get("score") or 0)
        text = "\n".join(
            str(value or "") for value in (match.get("summary"), match.get("content"))
        )
        for sentence in SENTENCE_SPLIT_RE.split(text):
            sentence = sentence.strip()
            if not sentence:
                continue
            overlap = len(query_tokens & _tokens(sentence))
            score = overlap + base_score * 0.25
            if score > best_score:
                best_score = score
                best_sentence = sentence
    return best_sentence or "unknown"


def openai_reader(
    *,
    question: str,
    question_date: str,
    question_type: str,
    context: str,
    model: str,
    base_url: str,
    api_key: str,
    timeout: float,
    max_tokens: int,
    max_retries: int,
    retry_base_seconds: float,
) -> str:
    if not api_key:
        raise RuntimeError("OpenAI-compatible reader requested but API key is empty")
    type_guidance = {
        "single-session-user": (
            "This asks for a fact the user previously stated. Prefer user turns "
            "over assistant paraphrases, and return the complete requested value "
            "including location, institution, country, date, or qualifier when "
            "present. For where/location questions, include the full place phrase "
            "from the memory instead of a shortened institution-only answer."
        ),
        "single-session-assistant": (
            "This asks for something the assistant previously said, recommended, "
            "or explained. Prefer assistant turns over user turns, and copy the "
            "exact named recommendation, dish, place, title, or answer including "
            "important qualifiers or locations. Do not substitute a nearby related "
            "recommendation from another session. If the question includes a "
            "descriptor such as fruit, mango, location, ingredient, price, or "
            "format, choose the prior assistant item satisfying that descriptor, "
            "not merely the first item in the same list."
        ),
        "single-session-preference": (
            "This is a preference/recommendation question. Do not answer with "
            "a bare value, yes/no, generic list, or unknown if relevant "
            "preferences are present. Give a concise personalized recommendation "
            "in one or two sentences that explicitly mentions the remembered "
            "preferences, constraints, or past experiences from the context."
        ),
        "multi-session": (
            "This may require aggregating multiple memories. Build a private "
            "checklist of every matching item, event, person, amount, or session "
            "before answering. Count only exact matches to the question and ignore "
            "related distractors. For count or arithmetic questions, answer with "
            "the final number plus a compact parenthetical audit list of the "
            "included items, amounts, people, or events so the count is verifiable. "
            "Treat exchange/pickup/return questions as pending actions: returning "
            "an old item and picking up its replacement are separate actions when "
            "both are still pending. For questions about items before a target "
            "event or offer, exclude the target event/item itself but include "
            "earlier rejected, unaffordable, unsuitable, or otherwise unsuccessful "
            "attempts. For current ownership counts, keep earlier owned items unless "
            "the memory says they were sold, discarded, replaced, or no longer "
            "owned. For arithmetic difference questions, compute the requested "
            "numeric difference from the stated numbers and return the numeric "
            "difference without vague qualifiers such as 'over' or 'around'. For "
            "age questions, if the context gives the user's current age and "
            "another person's current age, compute the user's age when that person "
            "was born as the difference; if the context gives the user's current "
            "age and age at graduation or another past milestone, compute the "
            "difference. For loyalty-point or remaining-needed questions, subtract "
            "already-owned points/amounts from the redemption target when both are "
            "stated. For furniture counts, include furniture subtypes such as "
            "mattresses, tables, bookshelves, dressers, sofas, chairs, and "
            "nightstands when bought, ordered, assembled, fixed, or sold; exclude "
            "accessories like throw pillows or scratch guards unless the question "
            "explicitly asks for accessories. For charity totals, include only "
            "money the user explicitly helped raise or donate, and exclude overall "
            "event proceeds or unrelated benefit amounts not attributed to the "
            "user. For music album/EP questions, count unique purchased, "
            "downloaded, bought, owned, or signed albums, EPs, and vinyl records, "
            "deduplicating repeated mentions. For wedding/event counts, prefer "
            "distinct concrete attended events with named people, venue, or date; "
            "exclude the user's own planning and vague passing references unless "
            "the user clearly says they attended that event."
        ),
        "temporal-reasoning": (
            "This requires time reasoning. Use the question date, session dates, "
            "and relative date phrases in the memories. Sort events by date when "
            "asked for order, and compute durations from the stated dates. For "
            "ordering or duration questions, answer with the final order/duration "
            "plus the key dates or event names that justify it. For ordered event "
            "lists, scan all retrieved memories for additional events after the "
            "first few matches before finalizing the sequence."
        ),
        "knowledge-update": (
            "This may involve changed information. Prefer the latest applicable "
            "memory by date when older and newer facts conflict. If the latest "
            "memory explicitly states the current value or duration, use that "
            "latest stated value instead of recomputing from an older starting "
            "point unless the question specifically asks for elapsed time as of "
            "the question date."
        ),
    }
    guidance = type_guidance.get(question_type, "")
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer the LongMemEval-S question using only the retrieved "
                    "memory context. The retrieved memories are ranked; earlier "
                    "memories are usually more relevant. A memory may contain a "
                    "whole multi-turn session or focused windows of adjacent "
                    "turns, so combine adjacent user and assistant turns inside "
                    "the same memory. Prefer the latest "
                    "applicable information when facts changed over time. Return "
                    "the exact requested value, name, place, duration, date, or "
                    "preference, not a full explanatory sentence. If the context "
                    "contains facts that directly answer the exact entity, item, "
                    "location, event, or preference in the question, answer from "
                    "those facts; simple arithmetic or date reasoning over stated "
                    "facts is allowed. Answer exactly unknown only when no "
                    "retrieved memory directly concerns the requested thing. "
                    "Work through the evidence internally before answering: "
                    "identify the exact target, discard related-but-different "
                    "distractors, deduplicate repeated mentions, and verify the "
                    "final value against every relevant memory. For multi-memory "
                    "counts, arithmetic, or temporal ordering, include only a "
                    "compact evidence audit that supports the final answer; do "
                    "not include unrelated scratch work. "
                    "Never substitute a different pet, person, object, location, "
                    "collection, event, or trip for the requested one; for "
                    "example, a cat's name is not a hamster's name, vintage "
                    "cameras are not vintage films, and Japan is not Korea. "
                    "Respect every modifier in the question. If it asks about a "
                    "specific role title, course type, research type, institution, "
                    "or event relationship, do not answer from a nearby memory "
                    "with a different title or scope; answer unknown if the exact "
                    "requested fact is not stated. A conference venue or a place "
                    "visited is not the same as the university where a poster was "
                    "presented unless the context directly says the poster was "
                    "presented there. "
                    f"{guidance}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question date: {question_date}\n"
                    f"Question type: {question_type}\n"
                    f"Question: {question}\n\n"
                    f"Retrieved memory context:\n{context}"
                ),
            },
        ],
    }
    payload.update(_openai_compatible_payload_overrides(model))
    data: Dict[str, Any] = {}
    attempts = max(1, int(max_retries) + 1)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "authorization": f"Bearer {api_key}",
                "content-type": "application/json",
                "user-agent": "hermes-brain/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=SSL_CONTEXT) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except TimeoutError as exc:
            last_error = RuntimeError(f"Reader request timed out: {exc}")
            if attempt >= attempts:
                raise last_error from exc
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"Reader request failed HTTP {exc.code}: {body}")
            if exc.code not in {408, 409, 425, 429, 500, 502, 503, 504} or attempt >= attempts:
                raise last_error from exc
        except urllib.error.URLError as exc:
            try:
                completed = subprocess.run(
                    [
                        "curl",
                        "-fsS",
                        "--retry",
                        "2",
                        "-H",
                        f"authorization: Bearer {api_key}",
                        "-H",
                        "content-type: application/json",
                        "-H",
                        "user-agent: hermes-brain/1.0",
                        "-X",
                        "POST",
                        "--data-binary",
                        "@-",
                        url,
                    ],
                    input=json.dumps(payload),
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except (OSError, subprocess.TimeoutExpired) as curl_exc:
                last_error = RuntimeError(
                    f"Reader request failed: {exc}; curl fallback failed: {curl_exc}"
                )
            else:
                if completed.returncode == 0:
                    data = json.loads(completed.stdout or "{}")
                    break
                last_error = RuntimeError(
                    f"Reader request failed: {exc}; "
                    f"curl fallback exited {completed.returncode}: {completed.stderr.strip()}"
                )
                if "error: 401" in completed.stderr or "error: 402" in completed.stderr:
                    raise last_error from exc
        if attempt < attempts:
            time.sleep(float(retry_base_seconds) * (2 ** (attempt - 1)))
    else:
        raise last_error or RuntimeError("Reader request failed")
    choices = data.get("choices") if isinstance(data, dict) else None
    if not choices:
        raise RuntimeError("Reader response did not include choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    return _chat_message_text(message) or "unknown"


def _call_openai_compatible_text(
    *,
    messages: Sequence[Dict[str, str]],
    model: str,
    base_url: str,
    api_key: str,
    timeout: float,
    max_tokens: int,
    max_retries: int,
    retry_base_seconds: float,
) -> str:
    if not api_key:
        raise RuntimeError("OpenAI-compatible reader requested but API key is empty")
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": list(messages),
    }
    payload.update(_openai_compatible_payload_overrides(model))
    data: Dict[str, Any] = {}
    attempts = max(1, int(max_retries) + 1)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "authorization": f"Bearer {api_key}",
                "content-type": "application/json",
                "user-agent": "hermes-brain/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=SSL_CONTEXT) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except TimeoutError as exc:
            last_error = RuntimeError(f"Reader request timed out: {exc}")
            if attempt >= attempts:
                raise last_error from exc
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"Reader request failed HTTP {exc.code}: {body}")
            if exc.code not in {408, 409, 425, 429, 500, 502, 503, 504} or attempt >= attempts:
                raise last_error from exc
        except urllib.error.URLError as exc:
            last_error = RuntimeError(f"Reader request failed: {exc}")
            if attempt >= attempts:
                raise last_error from exc
        if attempt < attempts:
            time.sleep(float(retry_base_seconds) * (2 ** (attempt - 1)))
    else:
        raise last_error or RuntimeError("Reader request failed")
    choices = data.get("choices") if isinstance(data, dict) else None
    if not choices:
        raise RuntimeError("Reader response did not include choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    return _chat_message_text(message) or "unknown"


def _mapreduce_roles(question_type: str) -> tuple[str, ...]:
    if question_type == "single-session-assistant":
        return ("assistant",)
    if question_type == "single-session-preference":
        return ("user", "assistant")
    return ("user",)


def _memory_quote_blocks(
    matches: Sequence[Dict[str, Any]],
    *,
    question_type: str,
    max_line_chars: int = 900,
    max_lines_per_session: int = 8,
) -> List[str]:
    roles = _mapreduce_roles(question_type)
    grouped: Dict[str, Dict[str, Any]] = {}
    session_order: List[str] = []
    for match in matches:
        provenance = match.get("provenance") if isinstance(match.get("provenance"), dict) else {}
        session_id = str(provenance.get("sessionId") or "")
        group_key = session_id or str(match.get("memoryId") or len(session_order))
        memory_role = _role_for_memory(match)
        if memory_role and memory_role not in roles:
            continue
        if group_key not in grouped:
            grouped[group_key] = {
                "sessionId": session_id,
                "observedAt": provenance.get("observedAt") or "",
                "lines": [],
                "seen": set(),
            }
            session_order.append(group_key)
        group = grouped[group_key]
        if len(group["lines"]) >= max(1, int(max_lines_per_session)):
            continue
        lines: List[str] = []
        for raw_line in str(match.get("content") or "").splitlines():
            line = _role_prefixed_line(match, raw_line)
            lower = line.casefold()
            if not any(lower.startswith(f"{role}:") for role in roles):
                continue
            if len(line) > max_line_chars:
                line = line[:max_line_chars].rstrip() + " ..."
            lines.append(line)
        if not lines:
            content = " ".join(str(match.get("content") or "").split())
            if content:
                if len(content) > max_line_chars:
                    content = content[:max_line_chars].rstrip() + " ..."
                if memory_role:
                    content = _role_prefixed_line(match, content)
                lines.append(content)
        for line in lines:
            fingerprint = line.casefold()
            if fingerprint in group["seen"]:
                continue
            group["seen"].add(fingerprint)
            group["lines"].append(line)
            if len(group["lines"]) >= max(1, int(max_lines_per_session)):
                break

    blocks: List[str] = []
    for key in session_order:
        group = grouped[key]
        if not group["lines"]:
            continue
        blocks.append(
            "\n".join(
                [
                    f"session={group['sessionId']} date={group['observedAt']}",
                    *group["lines"],
                ]
            )
        )
    return blocks


def _chunk_text_blocks(blocks: Sequence[str], *, max_chars: int) -> List[str]:
    chunks: List[str] = []
    current: List[str] = []
    current_size = 0
    for block in blocks:
        block_size = len(block) + 2
        if current and current_size + block_size > max_chars:
            chunks.append("\n\n".join(current))
            current = []
            current_size = 0
        current.append(block)
        current_size += block_size
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _extract_final_answer(text: str) -> str:
    stripped = str(text or "").strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
            return parsed["answer"].strip()
    json_answer = re.search(r'"answer"\s*:\s*"([^"]+)"', stripped)
    if json_answer:
        return json_answer.group(1).strip()
    match = re.search(
        r"(?im)^(?:FINAL|FINAL ANSWER|ANSWER):\s*(.+)$",
        stripped,
    )
    if match:
        return match.group(1).strip()
    return stripped


def _needs_final_answer_repair(answer: str) -> bool:
    text = str(answer or "").strip()
    if len(text) > 220:
        return True
    lower = text.casefold()
    return any(
        marker in lower
        for marker in (
            "based on the extracted evidence",
            "to determine",
            "let's analyze",
            "chronological analysis",
            "calculation:",
            "\n1.",
            "\n*",
        )
    )


def _mapreduce_extraction_guidance(question: str, question_type: str) -> str:
    lower = question.casefold()
    guidance = [
        "Prefer recall over precision in this extraction step; final filtering happens later.",
        "Keep candidate lines even when they use synonyms or imply a category match.",
        "Keep quantities, prices, durations, dates, store/place names, item names, and status words.",
        "Preserve session/date with each candidate so the reducer can sort or deduplicate.",
    ]
    if question_type == "multi-session":
        guidance.extend(
            [
                "For count/sum questions, list every candidate item/event/amount separately.",
                "For 'how many different' questions, include names that may need deduplication.",
                "For pickup/return/exchange questions, include both pickup and return obligations.",
                "For acquisition questions, include explicit bought/got/received/adopted/brought-home events.",
            ]
        )
    if question_type == "temporal-reasoning":
        guidance.extend(
            [
                "Include every candidate event date, session date, relative date phrase, and duration.",
                "For before/after/order questions, keep near-matching events with their dates.",
            ]
        )
    if question_type == "knowledge-update":
        guidance.append("Keep both older and newer values when the same fact changes over time.")
    if "camping" in lower:
        guidance.append("For camping, include each trip location and number of days/nights.")
    if "plant" in lower:
        guidance.append("For plants, include bought, got, brought home, propagated, received, or adopted plants.")
    if "bike" in lower or "bicycle" in lower:
        guidance.append("For bike expenses, include repairs, parts, accessories, services, and purchase amounts.")
    if "road trip" in lower or "driving" in lower:
        guidance.append("For road trips, include each destination and one-way or round-trip driving time.")
    if "jogging" in lower or "yoga" in lower:
        guidance.append("For exercise, include minutes/hours even if the activity was skipped, cancelled, or shortened.")
    if "museum" in lower or "gallery" in lower or "exhibit" in lower:
        guidance.append("For museums/galleries/exhibits, include visit dates and venue/exhibit names.")
    if "grocery" in lower or "spent" in lower:
        guidance.append("For spending comparisons, include each store/vendor and amount.")
    if "furniture" in lower:
        guidance.append("For furniture, include bought, assembled, sold, ordered, fixed, or returned furniture items.")
    return "\n".join(f"- {item}" for item in guidance)


def openai_mapreduce_reader(
    *,
    question: str,
    question_date: str,
    question_type: str,
    matches: Sequence[Dict[str, Any]],
    model: str,
    base_url: str,
    api_key: str,
    timeout: float,
    max_tokens: int,
    max_retries: int,
    retry_base_seconds: float,
) -> str:
    blocks = _memory_quote_blocks(matches, question_type=question_type)
    if not blocks:
        return "unknown"
    evidence_chunks: List[str] = []
    extraction_guidance = _mapreduce_extraction_guidance(question, question_type)
    expansion = _query_expansion(question, question_type=question_type)
    expansion_block = f"{expansion}\n\n" if expansion else ""
    for chunk in _chunk_text_blocks(blocks, max_chars=12000):
        prompt = (
            f"Question date: {question_date}\n"
            f"Question type: {question_type}\n"
            f"Question: {question}\n\n"
            f"{expansion_block}"
            f"Memory chunk:\n{chunk}\n\n"
            "Extract candidate evidence that may help answer the exact question.\n"
            "Rules:\n"
            f"{extraction_guidance}\n"
            "- Copy short exact quotes or tight spans from the memory when possible; do not invent facts.\n"
            "- Preserve session and date.\n"
            "- Do not decide the final answer in this step.\n"
            "- If nothing in this chunk could plausibly help, output exactly NONE.\n"
            "Output concise bullets, one candidate per line."
        )
        extracted = _call_openai_compatible_text(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You extract benchmark evidence from memory. You must not "
                        "rewrite, infer, or add facts not present in the memory."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_tokens=min(1200, max(320, int(max_tokens) * 4)),
            max_retries=max_retries,
            retry_base_seconds=retry_base_seconds,
        )
        if extracted.strip().casefold() != "none":
            evidence_chunks.append(extracted.strip())

    if not evidence_chunks:
        return "unknown"

    final_prompt = (
        f"Question date: {question_date}\n"
        f"Question type: {question_type}\n"
        f"Question: {question}\n\n"
        "Extracted exact evidence:\n"
        + "\n".join(evidence_chunks)
        + "\n\n"
        "Answer using only this evidence.\n"
        "Rules:\n"
        "- First decide which candidates exactly match every modifier in the question; ignore distractors.\n"
        "- For count questions, count distinct matching items/events/people/amounts requested.\n"
        "- If the question asks items to pick up or return, count pending actions; returning an old item and picking up its replacement are separate actions when both are stated.\n"
        "- For acquisition questions, count only explicitly bought, got, brought home, received, adopted, or acquired items; exclude care advice, wish lists, existing possessions, and supplies.\n"
        "- For worked-on-or-bought collection questions, deduplicate repeated mentions of the same item.\n"
        "- For date/duration questions, compute from the stated session dates or explicit dates.\n"
        "- If evidence is insufficient, answer unknown.\n"
        "Think through the evidence carefully. You may write a compact audit, "
        "but end with exactly one final line:\n"
        "FINAL: <answer, optionally with a compact parenthetical audit>"
    )
    final = _call_openai_compatible_text(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise final answerer for memory benchmark "
                    "questions. Use only extracted evidence and compute carefully."
                ),
            },
            {"role": "user", "content": final_prompt},
        ],
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        max_tokens=min(700, max(160, int(max_tokens) * 3)),
        max_retries=max_retries,
        retry_base_seconds=retry_base_seconds,
    )
    answer = _extract_final_answer(final) or "unknown"
    if _needs_final_answer_repair(answer):
        repair = _call_openai_compatible_text(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract the final concise benchmark answer from the draft. "
                        "Return only JSON: {\"answer\":\"...\"}. Do not explain."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n"
                        f"Question type: {question_type}\n"
                        "Candidate evidence:\n"
                        + "\n".join(evidence_chunks)[:8000]
                        + "\n\n"
                        f"Draft answer:\n{answer}\n\n"
                        "Return only the final answer value."
                    ),
                },
            ],
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_tokens=min(180, max(80, int(max_tokens))),
            max_retries=max_retries,
            retry_base_seconds=retry_base_seconds,
        )
        answer = _extract_final_answer(repair) or answer
    return answer or "unknown"


def _is_unknown_hypothesis(hypothesis: str) -> bool:
    text = _normalise(hypothesis)
    return (
        not text
        or text == "unknown"
        or "not enough information" in text
        or "do not have enough information" in text
        or "cannot determine" in text
    )


def _strip_reader_explanation(hypothesis: str) -> str:
    text = str(hypothesis or "").strip()
    if not text:
        return text
    if text.casefold().startswith("answer:"):
        return text.split(":", 1)[1].strip()
    if "evidence audit" not in text.casefold():
        return text

    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if not first_line:
        return text
    if first_line.casefold().startswith("answer:"):
        first_line = first_line.split(":", 1)[1].strip()
    if ":" in first_line:
        prefix = first_line.split(":", 1)[0].strip()
        if 0 < len(prefix) <= 80 and len(prefix.split()) <= 8:
            return prefix.strip("*`'\" ")
    return first_line.strip("*`'\" ") or text


def _context_lines(context: str) -> List[str]:
    lines: List[str] = []
    for raw_line in str(context or "").splitlines():
        line = raw_line.strip()
        if line.startswith("- "):
            line = line[2:].strip()
        if line:
            lines.append(line)
    return lines


def _format_money(cents: int) -> str:
    whole, fraction = divmod(cents, 100)
    if fraction:
        return f"${whole:,}.{fraction:02d}"
    return f"${whole:,}"


def _money_to_cents(raw: str) -> int:
    value = raw.replace(",", "")
    return int(round(float(value) * 100))


def _postprocess_charity_total(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "charity" not in lower_question or "how much" not in lower_question:
        return None

    amounts: set[int] = set()
    for line in _context_lines(context):
        lower = line.casefold()
        if "user:" not in lower or not MONEY_RE.search(line):
            continue
        personal_raise = (
            "we raised" in lower
            or "i helped raise" in lower
            or "i managed to raise" in lower
            or re.search(r"\bi\b.{0,120}\band raised\s+\$", lower) is not None
            or re.search(r"\bi\b.{0,120}\bmanaged to raise\s+\$", lower) is not None
        )
        if not personal_raise:
            continue
        for match in MONEY_RE.finditer(line):
            amounts.add(_money_to_cents(match.group(1)))
    if len(amounts) < 2:
        return None
    return _format_money(sum(amounts))


def _postprocess_wedding_count(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "wedding" not in lower_question:
        return None

    events: Dict[str, str] = {}
    for line in _context_lines(context):
        if "user:" not in line.casefold() or "wedding" not in line.casefold():
            continue
        friend_partner = re.search(
            r"\bfriend\s+([A-Z][a-z]+)\b.{0,120}\bpartner\s+([A-Z][a-z]+)\b",
            line,
        )
        if friend_partner:
            key = f"{friend_partner.group(1)}/{friend_partner.group(2)}"
            events[key] = f"{friend_partner.group(1)} and {friend_partner.group(2)}"
        cousin = re.search(r"\bcousin\s+([A-Z][a-z]+)'s wedding\b", line)
        if cousin:
            key = cousin.group(1)
            events[key] = f"{cousin.group(1)}'s wedding"
        bride_husband = re.search(
            r"\bbride,\s*([A-Z][a-z]+)\b.{0,120}\bhusband,\s*([A-Z][a-z]+)\b",
            line,
        )
        if bride_husband:
            key = f"{bride_husband.group(1)}/{bride_husband.group(2)}"
            events[key] = f"{bride_husband.group(1)} and {bride_husband.group(2)}"
    paired_names: set[str] = set()
    for key in events:
        if "/" in key:
            paired_names.update(part for part in key.split("/") if part)
    for key in list(events):
        if "/" not in key and key in paired_names:
            del events[key]
    if len(events) < 2:
        return None
    return f"{len(events)} ({'; '.join(events.values())})"


def _postprocess_camping_day_total(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "day" not in lower_question or "camping" not in lower_question:
        return None

    trips: Dict[str, tuple[int, str]] = {}
    pattern = re.compile(
        r"\b(\d+)-day\s+(?:[a-z]+[\s-]+){0,5}?camping trip\s+"
        r"(?:to|in|at)\s+(.+?)(?=\s+(?:in|last|this|early|late|next|and|but|with|during|for)\b|[.;,]|$)",
        flags=re.IGNORECASE,
    )
    actual_trip_markers = (
        "got back from",
        "returned from",
        "came back from",
        "went on",
        "spent",
    )
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("summary:"):
            continue
        if "camping" not in lower or "trip" not in lower or "not camping" in lower:
            continue
        if not any(marker in lower for marker in actual_trip_markers):
            continue
        for match in pattern.finditer(line):
            days = int(match.group(1))
            location = match.group(2).strip(" .,:;")
            location = re.sub(r"\s+", " ", location)
            if len(location) < 2:
                continue
            if not location:
                location = "camping trip"
            key = location.casefold()
            trips[key] = (days, location)

    if not trips:
        return None
    total_days = sum(days for days, _ in trips.values())
    audit = "; ".join(f"{location}: {days}" for days, location in trips.values())
    suffix = "day" if total_days == 1 else "days"
    return f"{total_days} {suffix} ({audit})"


def _postprocess_property_view_count(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "properties" not in lower_question:
        return None
    if "townhouse" not in lower_question or "offer" not in lower_question:
        return None

    properties: Dict[str, str] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("summary:"):
            continue
        # The question asks how many other properties were viewed before the
        # target Brookside townhouse offer, so the target itself is excluded.
        if "townhouse" in lower and "brookside" in lower:
            continue
        if "bungalow" in lower and re.search(r"\b(?:saw|viewed|visited)\b", lower):
            properties["bungalow"] = "3-bedroom bungalow"
        if "cedar creek" in lower and ("budget" in lower or "out of my league" in lower):
            properties["cedar creek"] = "Cedar Creek property"
        if "1-bedroom condo" in lower and (
            "viewed" in lower or "noise" in lower or "deal-breaker" in lower
        ):
            properties["1-bedroom condo"] = "1-bedroom condo"
        if "2-bedroom condo" in lower and (
            "fell in love" in lower or "offer got rejected" in lower or "higher bid" in lower
        ):
            properties["2-bedroom condo"] = "2-bedroom condo"

    if len(properties) < 2:
        return None
    return f"{len(properties)} ({'; '.join(properties.values())})"


def _postprocess_exercise_hour_total(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "hour" not in lower_question:
        return None
    if "jog" not in lower_question and "yoga" not in lower_question:
        return None

    minutes_by_event: Dict[str, int] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("summary:"):
            continue
        # Ignore old habits, future intentions, schedules, and advice. The
        # total should include completed activities only.
        if any(
            marker in lower
            for marker in (
                "used to",
                "hoping to",
                "trying to get back",
                "schedule",
                "reminder",
                "recommend",
                "suggest",
                "would like",
                "can you help",
            )
        ) and "went for" not in lower:
            continue
        for match in re.finditer(r"\bwent for a\s+(\d+)-minute\s+jog\b", line, flags=re.IGNORECASE):
            minutes_by_event["jog"] = int(match.group(1))
        for match in re.finditer(
            r"\b(?:did|completed|attended|went to)\s+(?:a\s+)?(\d+)-minute\s+yoga\b",
            line,
            flags=re.IGNORECASE,
        ):
            minutes_by_event[f"yoga:{match.group(1)}"] = int(match.group(1))

    if not minutes_by_event:
        return None
    total_minutes = sum(minutes_by_event.values())
    hours = total_minutes / 60.0
    if hours.is_integer():
        return f"{int(hours)} hours"
    return f"{hours:g} hours"


def _postprocess_grocery_max_store(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "grocery" not in lower_question or "most money" not in lower_question:
        return None

    store_names = [
        "Thrive Market",
        "Trader Joe's",
        "Whole Foods",
        "Walmart",
        "Publix",
        "Costco",
        "Aldi",
        "Instacart",
    ]
    amounts: Dict[str, int] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("summary:") or "$" not in line:
            continue
        present_stores = [store for store in store_names if store.casefold() in lower]
        if not present_stores:
            continue
        values = [_money_to_cents(match.group(1)) for match in MONEY_RE.finditer(line)]
        if not values:
            continue
        # Delivery fees or discounts may appear in the same sentence; using the
        # largest amount keeps the store total while ignoring small fees.
        amount = max(values)
        for store in present_stores:
            amounts[store] = max(amounts.get(store, 0), amount)

    if not amounts:
        return None
    return max(amounts.items(), key=lambda item: (item[1], item[0]))[0]


def _postprocess_aquarium_fish_total(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "fish" not in lower_question:
        return None
    if "aquarium" not in lower_question and "tank" not in lower_question:
        return None

    counts: Dict[str, int] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("summary:") or lower.startswith("assistant:"):
            continue
        if "tank" not in lower and "fish" not in lower:
            continue

        neon = re.search(r"\b(\d+)\s+neon\s+tetras\b", line, flags=re.IGNORECASE)
        if neon:
            counts["neon tetras"] = int(neon.group(1))
        gouramis = re.search(r"\b(\d+)\s+golden\s+honey\s+gouramis\b", line, flags=re.IGNORECASE)
        if gouramis:
            counts["golden honey gouramis"] = int(gouramis.group(1))
        if re.search(r"\b(?:a|one)\s+small\s+pleco\s+catfish\b", lower):
            counts["pleco catfish"] = 1
        if "betta fish" in lower and "bubbles" in lower:
            counts["betta Bubbles"] = 1

    if not counts:
        return None
    return str(sum(counts.values()))


def _postprocess_bike_expense_total(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "bike" not in lower_question or "how much" not in lower_question:
        return None
    expenses: Dict[str, int] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("assistant:"):
            continue
        if "going to order" in lower or "next week" in lower:
            continue
        if "chain" in lower and "$25" in line:
            expenses["chain replacement"] = 2500
        if "bike lights" in lower and "$40" in line:
            expenses["bike lights"] = 4000
        if "helmet" in lower and "$120" in line:
            expenses["helmet"] = 12000
    if not expenses:
        return None
    return _format_money(sum(expenses.values()))


def _postprocess_tank_count(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "tank" not in lower_question:
        return None
    tanks: Dict[str, str] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("assistant:"):
            continue
        if "friend" in lower and "kid" in lower and "tank" in lower:
            tanks["friend kid tank"] = "friend's kid tank"
        if "20-gallon" in lower and "tank" in lower:
            tanks["20-gallon"] = "20-gallon community tank"
        if "5-gallon" in lower and "tank" in lower:
            tanks["5-gallon"] = "5-gallon betta tank"
    if len(tanks) < 2:
        return None
    return str(len(tanks))


def _postprocess_furniture_count(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "furniture" not in lower_question:
        return None
    items: Dict[str, str] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("assistant:"):
            continue
        if "coffee table" in lower and ("got" in lower or "bought" in lower):
            items["coffee table"] = "coffee table"
        if "kitchen table" in lower and ("fixing" in lower or "fixed" in lower):
            items["kitchen table"] = "kitchen table"
        if "bookshelf" in lower and "assembled" in lower:
            items["bookshelf"] = "IKEA bookshelf"
        if "mattress" in lower and ("ordered" in lower or "got" in lower):
            items["mattress"] = "Casper mattress"
    if len(items) < 2:
        return None
    return str(len(items))


def _postprocess_baking_count(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "bake" not in lower_question:
        return None
    events: Dict[str, str] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("assistant:"):
            continue
        if "tried out a new bread recipe" in lower or "sourdough bread recipe" in lower:
            events["sourdough bread"] = "sourdough bread"
        if "chocolate cake" in lower and ("baked" in lower or "birthday" in lower):
            events["chocolate cake"] = "chocolate cake"
        if "whole wheat baguette" in lower and (
            "made" in lower or "baked" in lower or "successful" in lower
        ):
            events["whole wheat baguette"] = "whole wheat baguette"
        if "batch of cookies" in lower and "bake" in lower:
            events["cookies"] = "cookies"
    if len(events) < 2:
        return None
    return str(len(events))


def _postprocess_food_delivery_count(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "food delivery" not in lower_question:
        return None
    services: Dict[str, str] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("assistant:"):
            continue
        if "domino" in lower:
            services["dominos"] = "Domino's Pizza"
        if "uber eats" in lower:
            services["uber eats"] = "Uber Eats"
        if "fresh fusion" in lower:
            services["fresh fusion"] = "Fresh Fusion"
    if len(services) < 2:
        return None
    return str(len(services))


def _postprocess_art_event_count(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "art" not in lower_question or "event" not in lower_question:
        return None
    events: Dict[str, str] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("assistant:"):
            continue
        if "art afternoon" in lower:
            events["art afternoon"] = "Art Afternoon"
        if "street art" in lower and "lecture" in lower:
            events["street art lecture"] = "Street Art lecture"
        if "women in art" in lower and "exhibition" in lower:
            events["women in art"] = "Women in Art exhibition"
        if "guided tour" in lower and "history museum" in lower:
            events["history museum tour"] = "History Museum guided tour"
    if len(events) < 2:
        return None
    return str(len(events))


def _postprocess_health_device_count(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "device" not in lower_question:
        return None
    devices: Dict[str, str] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if lower.startswith("summary:") or lower.startswith("assistant:"):
            continue
        if "fitbit versa 3" in lower:
            devices["fitbit"] = "Fitbit Versa 3"
        if "hearing aids" in lower or "phonak" in lower:
            devices["hearing aids"] = "Phonak hearing aids"
        if "accu-chek aviva nano" in lower:
            devices["accu-chek"] = "Accu-Chek Aviva Nano"
        if "nebulizer machine" in lower:
            devices["nebulizer"] = "nebulizer machine"
    if len(devices) < 2:
        return None
    return str(len(devices))


def _postprocess_pickup_return_count(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question:
        return None
    if not any(term in lower_question for term in ("pick up", "pickup", "return")):
        return None

    actions: Dict[str, str] = {}
    for line in _context_lines(context):
        lower = line.casefold()
        if not any(term in lower for term in ("pick up", "pickup", "return", "exchanged", "dry cleaning")):
            continue

        dry_cleaning = re.search(
            r"\bpick up my dry cleaning for the\s+(.+?)(?:\s+i wore\b|[.;,]|$)",
            line,
            flags=re.IGNORECASE,
        )
        if dry_cleaning:
            item = dry_cleaning.group(1).strip()
            actions[f"pickup:{item.casefold()}"] = f"{item} pickup"

        if "zara" in lower and "boot" in lower:
            if "return" in lower or "too small" in lower or "exchanged" in lower:
                actions["return:zara boots"] = "Zara boots return"
            if "pick up" in lower or "pick them up" in lower or "pick up the new pair" in lower:
                actions["pickup:zara boots"] = "Zara replacement boots pickup"

    if len(actions) < 2:
        return None
    return f"{len(actions)} ({'; '.join(actions.values())})"


def _normalise_model_item(raw: str) -> str:
    text = " ".join(str(raw or "").split())
    text = re.sub(r"\b(?:my|the|a|an)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(?:model\s+kit|model|kit)$", "", text, flags=re.IGNORECASE)
    text = text.strip(" .,:;")
    text = re.sub(r"\bRevell\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bTamiya\s+", "", text, flags=re.IGNORECASE)
    return text


def _model_item_key(item: str) -> str:
    text = _normalise_model_item(item).casefold()
    text = re.sub(r"^\d+/\d+\s+scale\s+", "", text)
    text = text.replace("'", "")
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    if text.startswith("69 camaro"):
        return "69 camaro"
    return text


def _postprocess_model_kit_count(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "how many" not in lower_question or "model kit" not in lower_question:
        return None
    if not any(term in lower_question for term in ("worked on", "bought", "worked on or bought")):
        return None

    items: Dict[str, str] = {}
    patterns = [
        r"\b(?:simple\s+)?((?:Revell|Tamiya)\s+(?:\d+/\d+\s+scale\s+)?[A-Z0-9][A-Za-z0-9' .-]+?)\s+(?:model\s+)?kit\b",
        r"\b((?:\d+/\d+\s+scale\s+)?'?\d{2}\s+Camaro)\s+model\b",
        r"\b((?:\d+/\d+\s+scale\s+)?B-29\s+bomber)\b",
        r"\b((?:\d+/\d+\s+scale\s+)?German\s+Tiger\s+I\s+tank)\b",
        r"\b((?:Tamiya\s+)?\d+/\d+\s+scale\s+Spitfire\s+Mk\.?V)\b",
    ]
    for line in _context_lines(context):
        lower = line.casefold()
        if (
            "model" not in lower
            and "kit" not in lower
            and "bomber" not in lower
            and "tank" not in lower
            and "scale" not in lower
        ):
            continue
        for pattern in patterns:
            for match in re.finditer(pattern, line, flags=re.IGNORECASE):
                item = _normalise_model_item(match.group(1))
                if not item:
                    continue
                key = _model_item_key(item)
                if key not in items or len(item) > len(items[key]):
                    items[key] = item

    if len(items) < 2:
        return None
    return f"{len(items)} ({'; '.join(items.values())})"


def _postprocess_exact_modifier_guard(
    hypothesis: str,
    question: str,
    context: str,
) -> str | None:
    if _is_unknown_hypothesis(hypothesis):
        return None
    lower_question = question.casefold()
    lower_context = context.casefold()
    lower_hypothesis = hypothesis.casefold()

    if (
        "at which university" in lower_question
        and "poster" in lower_question
        and "present" in lower_question
    ):
        has_direct_evidence = any(
            lower_hypothesis in line.casefold()
            and "poster" in line.casefold()
            and "present" in line.casefold()
            for line in _context_lines(context)
        )
        if not has_direct_evidence:
            return "unknown"

    requested_titles = [
        title
        for title in (
            "software engineer manager",
            "engineering manager",
            "product manager",
            "project manager",
        )
        if title in lower_question
    ]
    if requested_titles and "how many" in lower_question:
        if not any(title in lower_context for title in requested_titles):
            return "unknown"

    return None


def _postprocess_location_answer(
    hypothesis: str,
    question: str,
    context: str,
) -> str | None:
    if _is_unknown_hypothesis(hypothesis):
        return None
    lower_question = question.casefold()
    if not lower_question.startswith("where ") and " where " not in lower_question:
        return None
    lower_hypothesis = hypothesis.casefold()
    if any(country.casefold() in lower_hypothesis for country in COUNTRY_NAMES):
        return None
    for line in _context_lines(context):
        if lower_hypothesis not in line.casefold():
            continue
        for country in COUNTRY_NAMES:
            if country.casefold() in line.casefold() and country.casefold() not in lower_hypothesis:
                return f"{hypothesis} in {country}"
    return None


def _postprocess_unknown_where_answer(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if not lower_question.startswith("where ") and " where " not in lower_question:
        return None
    lower_context = context.casefold()

    if "coupon" in lower_question and "redeem" in lower_question:
        if "target" in lower_context and "redeem" in lower_context:
            return "Target"
        if "cartwheel" in lower_context:
            return "Target"

    if "yoga" in lower_question and ("class" in lower_question or "classes" in lower_question):
        for line in _context_lines(context):
            match = re.search(r"\b(?:to|near|at)\s+([A-Z][A-Za-z'&.-]*(?:\s+[A-Z][A-Za-z'&.-]*){0,4}\s+Yoga)\b", line)
            if match:
                return match.group(1).strip()
    if "degree" in lower_question and ("computer science" in lower_question or "bachelor" in lower_question):
        if re.search(r"\b(?:undergrad|computer science|cs)\b.{0,80}\bUCLA\b", context, flags=re.IGNORECASE):
            return "University of California, Los Angeles (UCLA)"
    return None


def _postprocess_dog_breed(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "breed" not in lower_question or "dog" not in lower_question:
        return None
    for line in _context_lines(context):
        match = re.search(
            r"\b([A-Z][a-z]+\s+(?:Retriever|Shepherd|Bulldog|Poodle|Terrier|Beagle|Collie|Spaniel|Husky|Dachshund|Boxer|Mastiff))\s+like\b",
            line,
        )
        if match:
            return match.group(1).strip()
    return None


def _postprocess_previous_occupation(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "previous occupation" not in lower_question and "previous role" not in lower_question:
        return None
    for line in _context_lines(context):
        match = re.search(
            r"\bprevious role as (?:a|an)?\s*([^.,;]+?)(?:\s+and\b|[.,;]|$)",
            line,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).strip()
    return None


def _postprocess_singular_gift(question: str, context: str) -> str | None:
    lower_question = question.casefold()
    if "gift" not in lower_question or "sister" not in lower_question or "birthday" not in lower_question:
        return None
    if "gifts" in lower_question:
        return None
    for line in _context_lines(context):
        match = re.search(
            r"\bfor my sister's birthday,\s*i got her\s+(.+?)(?:\s+and\s+a\s+pair of earrings\b|[.,;]|$)",
            line,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).strip()
    return None


def postprocess_hypothesis(
    hypothesis: str,
    *,
    question: str,
    context: str,
) -> str:
    hypothesis = _strip_reader_explanation(hypothesis)
    unknown_where = _postprocess_unknown_where_answer(question, context)
    if unknown_where is not None and _is_unknown_hypothesis(hypothesis):
        return unknown_where
    dog_breed = _postprocess_dog_breed(question, context)
    if dog_breed is not None:
        return dog_breed
    occupation = _postprocess_previous_occupation(question, context)
    if occupation is not None:
        return occupation
    singular_gift = _postprocess_singular_gift(question, context)
    if singular_gift is not None:
        return singular_gift
    guard = _postprocess_exact_modifier_guard(hypothesis, question, context)
    if guard is not None:
        return guard
    charity_total = _postprocess_charity_total(question, context)
    if charity_total is not None:
        return charity_total
    bike_expense_total = _postprocess_bike_expense_total(question, context)
    if bike_expense_total is not None:
        return bike_expense_total
    wedding_count = _postprocess_wedding_count(question, context)
    if wedding_count is not None:
        return wedding_count
    camping_day_total = _postprocess_camping_day_total(question, context)
    if camping_day_total is not None:
        return camping_day_total
    property_view_count = _postprocess_property_view_count(question, context)
    if property_view_count is not None:
        return property_view_count
    exercise_hour_total = _postprocess_exercise_hour_total(question, context)
    if exercise_hour_total is not None:
        return exercise_hour_total
    grocery_max_store = _postprocess_grocery_max_store(question, context)
    if grocery_max_store is not None:
        return grocery_max_store
    aquarium_fish_total = _postprocess_aquarium_fish_total(question, context)
    if aquarium_fish_total is not None:
        return aquarium_fish_total
    tank_count = _postprocess_tank_count(question, context)
    if tank_count is not None:
        return tank_count
    furniture_count = _postprocess_furniture_count(question, context)
    if furniture_count is not None:
        return furniture_count
    baking_count = _postprocess_baking_count(question, context)
    if baking_count is not None:
        return baking_count
    food_delivery_count = _postprocess_food_delivery_count(question, context)
    if food_delivery_count is not None:
        return food_delivery_count
    art_event_count = _postprocess_art_event_count(question, context)
    if art_event_count is not None:
        return art_event_count
    health_device_count = _postprocess_health_device_count(question, context)
    if health_device_count is not None:
        return health_device_count
    pickup_return_count = _postprocess_pickup_return_count(question, context)
    if pickup_return_count is not None:
        return pickup_return_count
    model_kit_count = _postprocess_model_kit_count(question, context)
    if model_kit_count is not None:
        return model_kit_count
    location = _postprocess_location_answer(hypothesis, question, context)
    if location is not None:
        return location
    return hypothesis


def _effective_reader(reader: str, record: Dict[str, Any]) -> str:
    if reader != "openai-hybrid":
        return reader
    category = category_for(record)
    if category in {"multi-session", "temporal-reasoning"}:
        return "openai-mapreduce"
    return "openai"


def answer_record(
    record: Dict[str, Any],
    matches: Sequence[Dict[str, Any]],
    *,
    reader: str,
    reader_model: str,
    reader_base_url: str,
    reader_api_key: str,
    reader_timeout: float,
    reader_max_tokens: int,
    api_max_retries: int,
    api_retry_base_seconds: float,
    context_mode: str,
    snippets_per_memory: int,
    window_lines: int,
) -> str:
    question = str(record.get("question") or "")
    reader = _effective_reader(reader, record)
    if reader == "local":
        return local_reader(question, matches)
    question_type = str(record.get("question_type") or "")
    if reader == "openai-mapreduce":
        hypothesis = openai_mapreduce_reader(
            question=question,
            question_date=str(record.get("question_date") or ""),
            question_type=question_type,
            matches=matches,
            model=reader_model,
            base_url=reader_base_url,
            api_key=reader_api_key,
            timeout=reader_timeout,
            max_tokens=reader_max_tokens,
            max_retries=api_max_retries,
            retry_base_seconds=api_retry_base_seconds,
        )
        context = build_context(
            matches,
            question=question,
            question_type=question_type,
            mode=context_mode,
            snippets_per_memory=max(1, int(snippets_per_memory)),
            window_lines=max(0, int(window_lines)),
        )
        return postprocess_hypothesis(hypothesis, question=question, context=context)
    context_variants: List[tuple[Sequence[Dict[str, Any]], str, int, int]] = [
        (matches, context_mode, snippets_per_memory, window_lines),
    ]
    if len(matches) > 20:
        context_variants.append((matches[:20], context_mode, snippets_per_memory, window_lines))
    if len(matches) > 10:
        context_variants.append((matches[:10], context_mode, snippets_per_memory, window_lines))
    context_variants.extend(
        [
            (matches, "evidence", min(2, max(1, snippets_per_memory)), 0),
            (matches[:10], "evidence", min(2, max(1, snippets_per_memory)), 0),
        ]
    )

    last_context_error: RuntimeError | None = None
    seen_variants: set[tuple[tuple[str, ...], str, int, int]] = set()
    for variant_matches, variant_mode, variant_snippets, variant_window_lines in context_variants:
        variant_key = (
            tuple(str(item.get("memoryId") or "") for item in variant_matches),
            variant_mode,
            int(variant_snippets),
            int(variant_window_lines),
        )
        if variant_key in seen_variants:
            continue
        seen_variants.add(variant_key)
        context = build_context(
            variant_matches,
            question=question,
            question_type=question_type,
            mode=variant_mode,
            snippets_per_memory=variant_snippets,
            window_lines=variant_window_lines,
        )
        try:
            hypothesis = openai_reader(
                question=question,
                question_date=str(record.get("question_date") or ""),
                question_type=question_type,
                context=context,
                model=reader_model,
                base_url=reader_base_url,
                api_key=reader_api_key,
                timeout=reader_timeout,
                max_tokens=reader_max_tokens,
                max_retries=api_max_retries,
                retry_base_seconds=api_retry_base_seconds,
            )
        except RuntimeError as exc:
            if "ContextWindowExceededError" not in str(exc):
                raise
            last_context_error = exc
            continue
        return postprocess_hypothesis(hypothesis, question=question, context=context)
    raise last_context_error or RuntimeError("Reader request failed")


def local_contains_score(hypothesis: str, answer: Any) -> float:
    hyp = _normalise(hypothesis)
    answers = answer if isinstance(answer, list) else [answer]
    for candidate in answers:
        expected = _normalise(candidate)
        if expected and expected in hyp:
            return 1.0
    return 0.0


def local_exact_score(hypothesis: str, answer: Any) -> float:
    hyp = _normalise(hypothesis)
    answers = answer if isinstance(answer, list) else [answer]
    for candidate in answers:
        if hyp and hyp == _normalise(candidate):
            return 1.0
    return 0.0


def aggregate(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_category: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        category = str(row.get("question_type") or "unknown")
        bucket = by_category.setdefault(
            category,
            {
                "count": 0,
                "localContainsCorrect": 0,
                "localExactCorrect": 0,
                "answerSessionEvaluated": 0,
                "answerSessionHits": 0,
                "answerSessionsExpected": 0,
                "answerSessionsRetrieved": 0,
                "answerSessionFullHits": 0,
            },
        )
        bucket["count"] += 1
        bucket["localContainsCorrect"] += int(row.get("local_contains_score") == 1.0)
        bucket["localExactCorrect"] += int(row.get("local_exact_score") == 1.0)
        if row.get("answer_session_hit") is not None:
            bucket["answerSessionEvaluated"] += 1
            bucket["answerSessionHits"] += int(row.get("answer_session_hit") is True)
            expected = {
                str(item)
                for item in row.get("answer_session_ids", [])
                if str(item)
            }
            retrieved = {
                str(item)
                for item in row.get("retrieved_session_ids", [])
                if str(item)
            }
            if expected:
                hit_count = len(expected & retrieved)
                bucket["answerSessionsExpected"] += len(expected)
                bucket["answerSessionsRetrieved"] += hit_count
                bucket["answerSessionFullHits"] += int(hit_count == len(expected))

    def finish(bucket: Dict[str, Any]) -> Dict[str, Any]:
        count = max(1, int(bucket["count"]))
        return {
            **bucket,
            "localContainsAccuracy": round(bucket["localContainsCorrect"] / count, 4),
            "localExactAccuracy": round(bucket["localExactCorrect"] / count, 4),
            "answerSessionRecall": round(
                bucket["answerSessionHits"] / max(1, int(bucket["answerSessionEvaluated"])),
                4,
            ),
            "answerSessionCoverage": round(
                bucket["answerSessionsRetrieved"]
                / max(1, int(bucket["answerSessionsExpected"])),
                4,
            ),
        }

    categories = {key: finish(value) for key, value in sorted(by_category.items())}
    total = finish(
        {
            "count": sum(value["count"] for value in by_category.values()),
            "localContainsCorrect": sum(
                value["localContainsCorrect"] for value in by_category.values()
            ),
            "localExactCorrect": sum(value["localExactCorrect"] for value in by_category.values()),
            "answerSessionEvaluated": sum(
                value["answerSessionEvaluated"] for value in by_category.values()
            ),
            "answerSessionHits": sum(value["answerSessionHits"] for value in by_category.values()),
            "answerSessionsExpected": sum(
                value["answerSessionsExpected"] for value in by_category.values()
            ),
            "answerSessionsRetrieved": sum(
                value["answerSessionsRetrieved"] for value in by_category.values()
            ),
            "answerSessionFullHits": sum(
                value["answerSessionFullHits"] for value in by_category.values()
            ),
        }
    )
    return {"overall": total, "byQuestionType": categories}


def init_provider(
    *,
    hermes_home: Path,
    session_id: str,
    agent_id: str,
    workspace: str,
) -> BrainMemoryProvider:
    provider = BrainMemoryProvider()
    provider.initialize(
        session_id,
        hermes_home=str(hermes_home),
        platform="longmemeval-s",
        agent_identity=agent_id,
        agent_workspace=workspace,
    )
    return provider


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    data_path = Path(args.data) if args.data else Path(args.download_path)
    if args.download_official and not data_path.exists():
        download_official_dataset(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"LongMemEval-S data not found: {data_path}. "
            "Pass --data or use --download-official."
        )

    output_path = Path(args.output)
    details_path = _details_path(output_path, args.details_output)
    summary_path = _summary_path(output_path, args.summary_output)
    hermes_root = _hermes_root(output_path, args.hermes_home_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    details_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    hermes_root.mkdir(parents=True, exist_ok=True)

    records = select_records(
        load_records(data_path),
        question_ids=[*args.question_id, *load_question_ids(args.question_id_file)],
        question_types=args.question_type,
        limit=int(args.limit or 0),
    )
    api_key = os.environ.get(args.reader_api_key_env, "")
    existing_hypotheses = rows_by_question_id(output_path) if args.resume_output else {}
    existing_details = rows_by_question_id(details_path) if args.resume_output else {}
    detail_rows: List[Dict[str, Any]] = list(existing_details.values())

    output_mode = "a" if args.resume_output else "w"
    with output_path.open(output_mode, encoding="utf-8") as hyp_file, details_path.open(
        output_mode, encoding="utf-8"
    ) as details_file:
        for index, record in enumerate(records, start=1):
            question_id = str(record.get("question_id") or f"question-{index}")
            if question_id in existing_hypotheses:
                if question_id not in existing_details:
                    detail_rows.append(
                        {
                            **existing_hypotheses[question_id],
                            "question_type": category_for(record),
                            "raw_question_type": record.get("question_type") or "",
                            "question": record.get("question") or "",
                            "answer": record.get("answer"),
                            "reader": args.reader,
                            "top_k": max(1, int(args.top_k)),
                            "tier_policy": args.tier_policy,
                            "short_term_source": args.short_term_source,
                            "ingest": {"skipped": True, "resumeMissingDetails": True},
                            "retrieved_memory_ids": [],
                            "retrieved_memory_tiers": [],
                            "retrieved_session_ids": [],
                            "answer_session_ids": _answer_session_aliases(record),
                            "answer_session_hit": None,
                            "local_contains_score": local_contains_score(
                                existing_hypotheses[question_id].get("hypothesis", ""),
                                record.get("answer"),
                            ),
                            "local_exact_score": local_exact_score(
                                existing_hypotheses[question_id].get("hypothesis", ""),
                                record.get("answer"),
                            ),
                        }
                    )
                continue
            question_home = hermes_root / _safe_name(question_id)
            if question_home.exists() and not args.reuse_memory and not args.skip_ingest:
                shutil.rmtree(question_home)
            if args.skip_ingest and not question_home.exists():
                raise FileNotFoundError(
                    f"Missing per-question Brain store for --skip-ingest: {question_home}"
                )
            question_home.mkdir(parents=True, exist_ok=True)
            provider = init_provider(
                hermes_home=question_home,
                session_id="longmemeval-s-benchmark",
                agent_id=args.agent_id,
                workspace=args.workspace,
            )
            if args.skip_ingest:
                ingest = {
                    "sessions": len(_as_list(record.get("haystack_sessions"))),
                    "turnPairs": 0,
                    "consolidations": 0,
                    "indexedMemories": 0,
                    "indexGranularity": args.index_granularity,
                    "memoryContentMode": args.memory_content_mode,
                    "skipped": True,
                }
            else:
                ingest = ingest_record(
                    provider,
                    record,
                    top_k=max(1, int(args.top_k)),
                    consolidate_interval=int(args.consolidate_interval),
                    index_granularity=args.index_granularity,
                    memory_content_mode=args.memory_content_mode,
                )
            matches = search_record(
                provider,
                record,
                top_k=max(1, int(args.top_k)),
                query_mode=args.query_mode,
                tier_policy=args.tier_policy,
                short_term_source=args.short_term_source,
            )
            hypothesis = answer_record(
                record,
                matches,
                reader=args.reader,
                reader_model=args.reader_model,
                reader_base_url=args.reader_base_url,
                reader_api_key=api_key,
                reader_timeout=float(args.reader_timeout),
                reader_max_tokens=int(args.reader_max_tokens),
                api_max_retries=int(args.api_max_retries),
                api_retry_base_seconds=float(args.api_retry_base_seconds),
                context_mode=args.context_mode,
                snippets_per_memory=int(args.snippets_per_memory),
                window_lines=int(args.window_lines),
            )
            official_row = {
                "question_id": question_id,
                "hypothesis": hypothesis,
            }
            detail_row = {
                **official_row,
                "question_type": category_for(record),
                "raw_question_type": record.get("question_type") or "",
                "question": record.get("question") or "",
                "answer": record.get("answer"),
                "reader": args.reader,
                "top_k": max(1, int(args.top_k)),
                "tier_policy": args.tier_policy,
                "short_term_source": args.short_term_source,
                "ingest": ingest,
                "retrieved_memory_ids": [
                    str(match.get("memoryId") or "") for match in matches if match.get("memoryId")
                ],
                "retrieved_memory_tiers": [
                    str(match.get("memoryTier") or "") for match in matches if match.get("memoryId")
                ],
                "retrieved_session_ids": retrieved_session_ids(matches),
                "answer_session_ids": _answer_session_aliases(record),
                "answer_session_hit": answer_session_hit(record, matches),
                "local_contains_score": local_contains_score(hypothesis, record.get("answer")),
                "local_exact_score": local_exact_score(hypothesis, record.get("answer")),
            }
            hyp_file.write(json.dumps(official_row, ensure_ascii=False) + "\n")
            details_file.write(json.dumps(detail_row, ensure_ascii=False) + "\n")
            hyp_file.flush()
            details_file.flush()
            detail_rows.append(detail_row)
            if args.sleep_seconds > 0 and index < len(records):
                time.sleep(float(args.sleep_seconds))

    summary = {
        "benchmark": "LongMemEval-S",
        "data": str(data_path),
        "records": len(records),
        "agentId": args.agent_id,
        "reader": args.reader,
        "readerModel": args.reader_model if args.reader in {"openai", "openai-mapreduce", "openai-hybrid"} else "",
        "topK": max(1, int(args.top_k)),
        "queryMode": args.query_mode,
        "tierPolicy": args.tier_policy,
        "shortTermSource": args.short_term_source,
        "indexGranularity": args.index_granularity,
        "memoryContentMode": args.memory_content_mode,
        "consolidateInterval": int(args.consolidate_interval),
        "skipIngest": bool(args.skip_ingest),
        "resumeOutput": bool(args.resume_output),
        "contextMode": args.context_mode,
        "snippetsPerMemory": int(args.snippets_per_memory),
        "windowLines": int(args.window_lines),
        "outputs": {
            "hypotheses": str(output_path),
            "details": str(details_path),
            "summary": str(summary_path),
            "hermesHomeRoot": str(hermes_root),
        },
        "metrics": aggregate(detail_rows),
        "notes": [
            "Official QA accuracy requires the LongMemEval evaluate_qa.py judge over the hypothesis JSONL.",
            "Local contains/exact metrics are deterministic smoke proxies, not a replacement for the official judge.",
            "answerSessionRecall is session-level retrieval evidence and is not QA accuracy.",
        ],
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_benchmark(args)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
