#!/usr/bin/env python3
"""Gate LongMemEval-S artifacts against the Qwen/Nemotron 95% target."""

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

from scripts.longmemeval_s_judge import aggregate, load_json_or_jsonl  # noqa: E402


LEAKAGE_RE = re.compile(
    r"answer_(?:[0-9a-f]{8}|ultrachat_[0-9]|sharegpt_[0-9])|has_answer|hasAnswer"
)
ORACLE_NAME_RE = re.compile(r"oracle|reference|answer[-_]?key", re.IGNORECASE)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fail unless a LongMemEval-S judged artifact clears the score gate."
    )
    parser.add_argument("--hypotheses", required=True, help="Hypothesis JSONL/JSON artifact.")
    parser.add_argument("--eval-results", required=True, help="Judge JSONL/JSON artifact.")
    parser.add_argument("--references", required=True, help="Official LongMemEval-S reference JSON.")
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--min-count", type=int, default=500)
    parser.add_argument(
        "--require-model-regex",
        default=r"(?i)(qwen|nemotron)",
        help="Regex that every autoeval_label.model must match. Empty disables.",
    )
    parser.add_argument(
        "--scan",
        action="append",
        default=[],
        help="Additional file to scan for leakage markers. May be repeated.",
    )
    parser.add_argument(
        "--allow-oracle-name",
        action="store_true",
        help="Allow artifact path names containing oracle/reference/answer-key.",
    )
    return parser


def _read_jsonl_or_json(path: Path) -> List[Dict[str, Any]]:
    try:
        return load_json_or_jsonl(path)
    except json.JSONDecodeError:
        rows: List[Dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                rows.append(item)
        return rows


def _qid(row: Dict[str, Any]) -> str:
    return str(row.get("question_id") or "")


def _by_qid(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        qid = _qid(row)
        if qid:
            by_id[qid] = row
    return by_id


def _labelled_rows(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [row for row in rows if isinstance(row.get("autoeval_label"), dict)]


def _scan_file(path: Path) -> List[str]:
    if not path.exists():
        return [f"scan file missing: {path}"]
    text = path.read_text(encoding="utf-8", errors="replace")
    match = LEAKAGE_RE.search(text)
    if not match:
        return []
    return [f"leakage marker {match.group(0)!r} found in {path}"]


def _model_failures(rows: Sequence[Dict[str, Any]], pattern: str) -> List[str]:
    if not pattern:
        return []
    regex = re.compile(pattern)
    failures = []
    for row in rows:
        label = row.get("autoeval_label") if isinstance(row.get("autoeval_label"), dict) else {}
        model = str(label.get("model") or "")
        if not regex.search(model):
            failures.append(f"{_qid(row)} model {model!r} does not match {pattern!r}")
            if len(failures) >= 10:
                failures.append("additional model mismatches omitted")
                break
    return failures


def evaluate_gate(args: argparse.Namespace) -> Dict[str, Any]:
    hyp_path = Path(args.hypotheses)
    eval_path = Path(args.eval_results)
    ref_path = Path(args.references)
    hypothesis_rows = _read_jsonl_or_json(hyp_path)
    eval_rows = _read_jsonl_or_json(eval_path)
    labelled = _labelled_rows(eval_rows)
    references = _by_qid(_read_jsonl_or_json(ref_path))
    metrics = aggregate(labelled, references)

    failures: List[str] = []
    scan_paths = [hyp_path, eval_path, *[Path(item) for item in args.scan]]
    for path in scan_paths:
        failures.extend(_scan_file(path))

    if not args.allow_oracle_name:
        seen_oracle_paths: set[str] = set()
        for path in [hyp_path, eval_path]:
            path_text = str(path)
            if path_text in seen_oracle_paths:
                continue
            seen_oracle_paths.add(path_text)
            if ORACLE_NAME_RE.search(str(path)):
                failures.append(f"oracle/reference-like artifact name is not allowed: {path}")

    hyp_ids = {_qid(row) for row in hypothesis_rows if _qid(row)}
    eval_ids = {_qid(row) for row in labelled if _qid(row)}
    missing_eval_ids = sorted(hyp_ids - eval_ids)
    if missing_eval_ids:
        failures.append(
            f"{len(missing_eval_ids)} hypothesis rows are missing judged labels "
            f"(first: {', '.join(missing_eval_ids[:5])})"
        )

    unknown_ref_ids = sorted(eval_ids - set(references))
    if unknown_ref_ids:
        failures.append(
            f"{len(unknown_ref_ids)} judged rows are missing from references "
            f"(first: {', '.join(unknown_ref_ids[:5])})"
        )

    failures.extend(_model_failures(labelled, str(args.require_model_regex or "")))

    count = int(metrics.get("count") or 0)
    accuracy = float(metrics.get("overallAccuracy") or 0.0)
    if count < int(args.min_count):
        failures.append(f"judged count {count} is below required {int(args.min_count)}")
    if accuracy < float(args.threshold):
        failures.append(f"overall accuracy {accuracy:.4f} is below threshold {float(args.threshold):.4f}")

    return {
        "passed": not failures,
        "threshold": float(args.threshold),
        "minCount": int(args.min_count),
        "hypotheses": str(hyp_path),
        "evalResults": str(eval_path),
        "references": str(ref_path),
        "metrics": metrics,
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = evaluate_gate(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
