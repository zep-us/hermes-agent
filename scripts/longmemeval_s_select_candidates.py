#!/usr/bin/env python3
"""Select final LongMemEval-S hypotheses from multiple reader candidates."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.longmemeval_s_benchmark import _call_openai_compatible_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Use an LLM selector over candidate hypotheses.")
    parser.add_argument("--data", required=True, help="Cleaned LongMemEval-S JSON.")
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Candidate hypothesis JSONL. May be repeated.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--api-max-retries", type=int, default=3)
    parser.add_argument("--api-retry-base-seconds", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--question-id", action="append", default=[])
    return parser


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        row
        for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        if isinstance(row, dict)
    ]


def by_question_id(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("question_id") or ""): row for row in rows if row.get("question_id")}


def load_records(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list JSON in {path}")
    return [row for row in data if isinstance(row, dict)]


def parse_candidate(raw: str) -> Tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"--candidate must be LABEL=PATH, got {raw!r}")
    label, path = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Candidate label is empty in {raw!r}")
    return label, Path(path)


def extract_answer(text: str) -> str:
    stripped = str(text or "").strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
            return parsed["answer"].strip()
    match = re.search(r'"answer"\s*:\s*"([^"]+)"', stripped)
    if match:
        return match.group(1).strip()
    match = re.search(r"(?im)^(?:FINAL|ANSWER):\s*(.+)$", stripped)
    if match:
        return match.group(1).strip()
    return stripped


def system_prompt() -> str:
    return (
        "You are a memory benchmark answer selector. Given a question and "
        "candidate answers produced by memory readers, choose the candidate "
        "that best answers the exact question or synthesize a concise final "
        "answer only when the candidates contain enough evidence. Return only "
        "compact JSON: {\"answer\":\"...\"}."
    )


def user_prompt(record: Dict[str, Any], candidates: List[Tuple[str, str]]) -> str:
    lines = [
        f"Question date: {record.get('question_date') or ''}",
        f"Question type: {record.get('question_type') or ''}",
        f"Question: {record.get('question') or ''}",
        "",
        "Candidate answers:",
    ]
    for label, hypothesis in candidates:
        lines.append(f"- {label}: {hypothesis}")
    return "\n".join(lines)


def main() -> None:
    args = build_parser().parse_args()
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"{args.api_key_env} is empty")
    candidate_sets = [
        (label, by_question_id(load_jsonl(path))) for label, path in map(parse_candidate, args.candidate)
    ]
    if not candidate_sets:
        raise ValueError("At least one --candidate LABEL=PATH is required")
    wanted = {str(item) for item in args.question_id}
    records = [
        row
        for row in load_records(Path(args.data))
        if not wanted or str(row.get("question_id") or "") in wanted
    ]
    if args.limit > 0:
        records = records[: args.limit]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    details = output.with_suffix(output.suffix + ".details.jsonl")
    with output.open("w", encoding="utf-8") as hyp_handle, details.open(
        "w", encoding="utf-8"
    ) as detail_handle:
        for record in records:
            qid = str(record.get("question_id") or "")
            candidates: List[Tuple[str, str]] = []
            for label, rows in candidate_sets:
                row = rows.get(qid)
                if row is not None:
                    candidates.append((label, str(row.get("hypothesis") or "").strip()))
            if not candidates:
                answer = "unknown"
            else:
                raw = _call_openai_compatible_text(
                    messages=[
                        {"role": "system", "content": system_prompt()},
                        {"role": "user", "content": user_prompt(record, candidates)},
                    ],
                    model=args.model,
                    base_url=args.base_url,
                    api_key=api_key,
                    timeout=float(args.timeout),
                    max_tokens=max(16, int(args.max_tokens)),
                    max_retries=int(args.api_max_retries),
                    retry_base_seconds=float(args.api_retry_base_seconds),
                )
                answer = extract_answer(raw) or "unknown"
            hyp_row = {"question_id": qid, "hypothesis": answer}
            detail_row = {**hyp_row, "candidates": dict(candidates)}
            hyp_handle.write(json.dumps(hyp_row, ensure_ascii=False) + "\n")
            detail_handle.write(json.dumps(detail_row, ensure_ascii=False) + "\n")
            hyp_handle.flush()
            detail_handle.flush()
    print(json.dumps({"output": str(output), "details": str(details), "records": len(records)}))


if __name__ == "__main__":
    main()
