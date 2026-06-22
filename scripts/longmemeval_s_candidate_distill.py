#!/usr/bin/env python3
"""Export candidate-selector SFT data for LongMemEval-S.

This dataset teaches a model to choose or synthesize a final answer from
multiple memory-reader hypotheses. Targets come from sanitized teacher
hypotheses, not official reference answers.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


LEAKAGE_RE = re.compile(
    r"answer_(?:[0-9a-f]{8}|ultrachat_[0-9]|sharegpt_[0-9])|has_answer|hasAnswer"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export candidate selector distillation JSONL.")
    parser.add_argument("--data", required=True, help="Cleaned LongMemEval-S JSON.")
    parser.add_argument("--teacher-hypotheses", required=True, help="Sanitized teacher JSONL.")
    parser.add_argument("--teacher-eval", default="", help="Optional teacher judge JSONL.")
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Candidate hypothesis JSONL. May be repeated.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-incorrect-teacher", action="store_true")
    return parser


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        row
        for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        if isinstance(row, dict)
    ]


def by_question_id(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("question_id") or ""): row for row in rows if row.get("question_id")}


def load_records(path: Path) -> Dict[str, Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list JSON in {path}")
    return {str(row.get("question_id") or ""): row for row in data if isinstance(row, dict)}


def parse_candidate(raw: str) -> Tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"--candidate must be LABEL=PATH, got {raw!r}")
    label, path = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Candidate label is empty in {raw!r}")
    return label, Path(path)


def correct_teacher_ids(path: Path) -> set[str]:
    correct: set[str] = set()
    for row in load_jsonl(path):
        label = row.get("autoeval_label")
        if isinstance(label, dict) and label.get("label") is True:
            correct.add(str(row.get("question_id") or ""))
    return correct


def system_prompt() -> str:
    return (
        "You are a memory benchmark answer selector. Given a question and "
        "candidate answers produced by memory readers, choose the candidate "
        "that best answers the exact question or synthesize a concise final "
        "answer only when the candidates contain enough evidence. Return only "
        "the final answer, not an explanation."
    )


def build_example(
    *,
    record: Dict[str, Any],
    teacher: Dict[str, Any],
    candidates: List[Tuple[str, str]],
) -> Dict[str, Any]:
    question_id = str(record.get("question_id") or "")
    question_type = str(record.get("question_type") or "")
    lines = [
        f"Question date: {record.get('question_date') or ''}",
        f"Question type: {question_type}",
        f"Question: {record.get('question') or ''}",
        "",
        "Candidate answers:",
    ]
    for label, hypothesis in candidates:
        lines.append(f"- {label}: {hypothesis}")
    return {
        "question_id": question_id,
        "question_type": question_type,
        "messages": [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": "\n".join(lines)},
            {"role": "assistant", "content": str(teacher.get("hypothesis") or "").strip()},
        ],
    }


def assert_no_leakage(path: Path) -> None:
    match = LEAKAGE_RE.search(path.read_text(encoding="utf-8"))
    if match:
        raise RuntimeError(f"Potential leakage marker {match.group(0)!r} found in {path}")


def main() -> None:
    args = build_parser().parse_args()
    records = load_records(Path(args.data))
    teacher_rows = by_question_id(load_jsonl(Path(args.teacher_hypotheses)))
    required_teacher_ids = (
        correct_teacher_ids(Path(args.teacher_eval))
        if args.teacher_eval and not args.include_incorrect_teacher
        else set(teacher_rows)
    )
    candidate_sets = [
        (label, by_question_id(load_jsonl(path))) for label, path in map(parse_candidate, args.candidate)
    ]
    if not candidate_sets:
        raise ValueError("At least one --candidate LABEL=PATH is required")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    with output.open("w", encoding="utf-8") as handle:
        for qid in sorted(required_teacher_ids):
            record = records.get(qid)
            teacher = teacher_rows.get(qid)
            if record is None or teacher is None:
                skipped += 1
                continue
            candidates: List[Tuple[str, str]] = []
            for label, rows in candidate_sets:
                row = rows.get(qid)
                if row is not None:
                    candidates.append((label, str(row.get("hypothesis") or "").strip()))
            if not candidates:
                skipped += 1
                continue
            handle.write(
                json.dumps(
                    build_example(record=record, teacher=teacher, candidates=candidates),
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    assert_no_leakage(output)
    print(json.dumps({"output": str(output), "written": written, "skipped": skipped}, indent=2))


if __name__ == "__main__":
    main()
