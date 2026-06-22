import json

from scripts.longmemeval_s_score_gate import build_parser, evaluate_gate


def _write_json(path, rows):
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def _write_jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _reference_rows():
    return [
        {
            "question_id": "q1",
            "question_type": "single-session-user",
            "question": "Q1",
            "answer": "A1",
        },
        {
            "question_id": "q2",
            "question_type": "multi-session",
            "question": "Q2",
            "answer": "A2",
        },
        {
            "question_id": "q3_abs",
            "question_type": "multi-session",
            "question": "Q3",
            "answer": "Not available",
        },
    ]


def _hypothesis_rows():
    return [
        {"question_id": "q1", "hypothesis": "A1"},
        {"question_id": "q2", "hypothesis": "A2"},
        {"question_id": "q3_abs", "hypothesis": "unknown"},
    ]


def _eval_rows(*, model="qwen35b-b200", labels=(True, True, True)):
    return [
        {
            "question_id": qid,
            "hypothesis": qid,
            "autoeval_label": {"model": model, "label": label, "raw_response": "yes" if label else "no"},
        }
        for qid, label in zip(["q1", "q2", "q3_abs"], labels)
    ]


def _args(tmp_path, *extra):
    refs = _write_json(tmp_path / "refs.json", _reference_rows())
    hyps = _write_jsonl(tmp_path / "hyps.jsonl", _hypothesis_rows())
    evals = _write_jsonl(tmp_path / "evals.jsonl", _eval_rows())
    return build_parser().parse_args(
        [
            "--references",
            str(refs),
            "--hypotheses",
            str(hyps),
            "--eval-results",
            str(evals),
            "--threshold",
            "0.95",
            "--min-count",
            "3",
            *extra,
        ]
    )


def test_score_gate_passes_qwen_full_threshold_fixture(tmp_path):
    result = evaluate_gate(_args(tmp_path))

    assert result["passed"] is True
    assert result["metrics"]["overallAccuracy"] == 1.0
    assert result["metrics"]["count"] == 3


def test_score_gate_fails_low_score_and_missing_count(tmp_path):
    refs = _write_json(tmp_path / "refs.json", _reference_rows())
    hyps = _write_jsonl(tmp_path / "hyps.jsonl", _hypothesis_rows())
    evals = _write_jsonl(tmp_path / "evals.jsonl", _eval_rows(labels=(True, False, True)))
    args = build_parser().parse_args(
        [
            "--references",
            str(refs),
            "--hypotheses",
            str(hyps),
            "--eval-results",
            str(evals),
            "--threshold",
            "0.95",
            "--min-count",
            "500",
        ]
    )

    result = evaluate_gate(args)

    assert result["passed"] is False
    assert any("below threshold" in failure for failure in result["failures"])
    assert any("below required 500" in failure for failure in result["failures"])


def test_score_gate_fails_non_qwen_nemotron_model(tmp_path):
    refs = _write_json(tmp_path / "refs.json", _reference_rows())
    hyps = _write_jsonl(tmp_path / "hyps.jsonl", _hypothesis_rows())
    evals = _write_jsonl(tmp_path / "evals.jsonl", _eval_rows(model="gpt-5.5"))
    args = build_parser().parse_args(
        [
            "--references",
            str(refs),
            "--hypotheses",
            str(hyps),
            "--eval-results",
            str(evals),
            "--threshold",
            "0.95",
            "--min-count",
            "3",
        ]
    )

    result = evaluate_gate(args)

    assert result["passed"] is False
    assert any("does not match" in failure for failure in result["failures"])


def test_score_gate_fails_leakage_and_oracle_names(tmp_path):
    refs = _write_json(tmp_path / "refs.json", _reference_rows())
    hyps = _write_jsonl(tmp_path / "oracle-hyps.jsonl", _hypothesis_rows())
    evals = _write_jsonl(tmp_path / "evals.jsonl", _eval_rows())
    leaked = tmp_path / "distill.jsonl"
    leaked.write_text('{"messages":[{"content":"has_answer false"}]}\n', encoding="utf-8")
    args = build_parser().parse_args(
        [
            "--references",
            str(refs),
            "--hypotheses",
            str(hyps),
            "--eval-results",
            str(evals),
            "--threshold",
            "0.95",
            "--min-count",
            "3",
            "--scan",
            str(leaked),
        ]
    )

    result = evaluate_gate(args)

    assert result["passed"] is False
    assert any("leakage marker" in failure for failure in result["failures"])
    assert any("oracle/reference-like" in failure for failure in result["failures"])


def test_score_gate_reads_jsonl_even_without_jsonl_suffix(tmp_path):
    refs = _write_json(tmp_path / "refs.json", _reference_rows())
    hyps = _write_jsonl(tmp_path / "hyps", _hypothesis_rows())
    evals = _write_jsonl(tmp_path / "evals.qwen35b", _eval_rows())
    args = build_parser().parse_args(
        [
            "--references",
            str(refs),
            "--hypotheses",
            str(hyps),
            "--eval-results",
            str(evals),
            "--threshold",
            "0.95",
            "--min-count",
            "3",
        ]
    )

    result = evaluate_gate(args)

    assert result["passed"] is True
    assert result["metrics"]["count"] == 3
