#!/usr/bin/env python3
"""Export sanitized LongMemEval-S teacher traces for reader distillation.

The exporter intentionally uses teacher hypotheses as targets, not official
reference answers. It reconstructs the reader input from a sanitized Brain
memory root and a matching details JSONL file, then writes ChatML-style JSONL
records suitable for SFT tooling.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.longmemeval_s_benchmark import build_context


LEAKAGE_RE = re.compile(
    r"answer_(?:[0-9a-f]{8}|ultrachat_[0-9]|sharegpt_[0-9])|has_answer|hasAnswer"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export sanitized LongMemEval-S teacher traces for Qwen/Dodo distillation."
    )
    parser.add_argument("--data", required=True, help="Cleaned LongMemEval-S JSON.")
    parser.add_argument("--teacher-hypotheses", required=True, help="Teacher hypothesis JSONL.")
    parser.add_argument("--teacher-details", required=True, help="Teacher details JSONL.")
    parser.add_argument("--teacher-eval", default="", help="Optional teacher judge JSONL.")
    parser.add_argument("--memory-root", required=True, help="Sanitized per-question Brain memory root.")
    parser.add_argument("--output", required=True, help="Output SFT JSONL.")
    parser.add_argument(
        "--include-incorrect",
        action="store_true",
        help="Include teacher rows judged incorrect. By default only correct/missing-eval rows are used.",
    )
    parser.add_argument("--context-mode", default="full", choices=["full", "snippets", "windows", "evidence"])
    parser.add_argument("--snippets-per-memory", type=int, default=8)
    parser.add_argument("--window-lines", type=int, default=1)
    parser.add_argument("--max-context-chars", type=int, default=24000)
    parser.add_argument("--fail-on-leakage", action="store_true", default=True)
    return parser


def load_jsonl(path: Path, *, skip_malformed: bool = False) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            if skip_malformed:
                continue
            raise ValueError(f"Malformed JSONL at {path}:{line_number}") from None
        if isinstance(item, dict):
            rows.append(item)
    return rows


def rows_by_question_id(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("question_id") or ""): row for row in rows if row.get("question_id")}


def load_records(path: Path) -> Dict[str, Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list JSON in {path}")
    return {str(row.get("question_id") or ""): row for row in data if isinstance(row, dict)}


def correct_question_ids(eval_path: Path) -> set[str]:
    if not eval_path:
        return set()
    correct: set[str] = set()
    for row in load_jsonl(eval_path):
        label = row.get("autoeval_label")
        if isinstance(label, dict) and label.get("label") is True:
            correct.add(str(row.get("question_id") or ""))
    return correct


def _safe_question_dir(question_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", question_id).strip("-") or "question"


def load_memory_index(question_home: Path) -> Dict[str, Dict[str, Any]]:
    brain = question_home / "brain"
    by_id: Dict[str, Dict[str, Any]] = {}
    for path in (brain / "episodes.jsonl", brain / "long-term-memory.jsonl"):
        if not path.exists():
            continue
        for row in load_jsonl(path, skip_malformed=True):
            memory_id = str(row.get("id") or row.get("memoryId") or "")
            if not memory_id:
                continue
            provenance = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            by_id[memory_id] = {
                "memoryId": memory_id,
                "memoryTier": "long-term" if "long-term" in path.name else "short-term",
                "score": row.get("score") or 0,
                "summary": row.get("summary") or "",
                "content": row.get("content") or "",
                "provenance": {
                    "source": provenance.get("source") or metadata.get("source") or "longmemeval-s",
                    "sessionId": provenance.get("sessionId") or metadata.get("sessionId") or "",
                    "observedAt": provenance.get("observedAt")
                    or metadata.get("sessionDate")
                    or metadata.get("observedAt")
                    or "",
                },
            }
    return by_id


def selected_matches(detail: Dict[str, Any], memory_root: Path) -> List[Dict[str, Any]]:
    qid = str(detail.get("question_id") or "")
    index = load_memory_index(memory_root / _safe_question_dir(qid))
    matches: List[Dict[str, Any]] = []
    for memory_id in detail.get("retrieved_memory_ids") or []:
        match = index.get(str(memory_id))
        if match is not None:
            matches.append(match)
    return matches


def system_prompt() -> str:
    return (
        "Answer the LongMemEval-S question using only the retrieved sanitized "
        "Brain memory context. Prefer raw short-term episode evidence over "
        "summary-like long-term memory when they disagree. Compute counts, "
        "sums, dates, and order carefully. Return the exact requested answer."
    )


def build_example(
    *,
    record: Dict[str, Any],
    detail: Dict[str, Any],
    hypothesis: str,
    matches: Sequence[Dict[str, Any]],
    context_mode: str,
    snippets_per_memory: int,
    window_lines: int,
    max_context_chars: int,
) -> Dict[str, Any]:
    question = str(record.get("question") or detail.get("question") or "")
    question_type = str(record.get("question_type") or detail.get("question_type") or "")
    context = build_context(
        matches,
        question=question,
        question_type=question_type,
        mode=context_mode,
        snippets_per_memory=snippets_per_memory,
        window_lines=window_lines,
    )
    if max_context_chars > 0 and len(context) > max_context_chars:
        context = context[:max_context_chars].rstrip() + "\n[context truncated]"
    user = (
        f"Question date: {record.get('question_date') or ''}\n"
        f"Question type: {question_type}\n"
        f"Question: {question}\n\n"
        f"Retrieved memory context:\n{context}"
    )
    return {
        "question_id": str(record.get("question_id") or detail.get("question_id") or ""),
        "question_type": question_type,
        "messages": [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": user},
            {"role": "assistant", "content": str(hypothesis or "").strip()},
        ],
    }


def assert_no_leakage(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    match = LEAKAGE_RE.search(text)
    if match:
        raise RuntimeError(f"Potential leakage marker {match.group(0)!r} found in {path}")


def main() -> None:
    args = build_parser().parse_args()
    records = load_records(Path(args.data))
    hypotheses = rows_by_question_id(load_jsonl(Path(args.teacher_hypotheses)))
    details = rows_by_question_id(load_jsonl(Path(args.teacher_details)))
    eval_correct = correct_question_ids(Path(args.teacher_eval)) if args.teacher_eval else set()
    require_correct = bool(args.teacher_eval) and not args.include_incorrect
    memory_root = Path(args.memory_root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    with output.open("w", encoding="utf-8") as handle:
        for qid, hypothesis_row in hypotheses.items():
            if require_correct and qid not in eval_correct:
                skipped += 1
                continue
            record = records.get(qid)
            detail = details.get(qid)
            if record is None or detail is None:
                skipped += 1
                continue
            matches = selected_matches(detail, memory_root)
            if not matches:
                skipped += 1
                continue
            example = build_example(
                record=record,
                detail=detail,
                hypothesis=str(hypothesis_row.get("hypothesis") or ""),
                matches=matches,
                context_mode=args.context_mode,
                snippets_per_memory=max(1, int(args.snippets_per_memory)),
                window_lines=max(0, int(args.window_lines)),
                max_context_chars=int(args.max_context_chars),
            )
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
            written += 1

    if args.fail_on_leakage:
        assert_no_leakage(output)
    print(json.dumps({"output": str(output), "written": written, "skipped": skipped}, indent=2))


if __name__ == "__main__":
    main()
