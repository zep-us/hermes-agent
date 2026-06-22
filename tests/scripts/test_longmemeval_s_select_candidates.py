import json

import pytest

from scripts.longmemeval_s_select_candidates import (
    by_question_id,
    extract_answer,
    load_jsonl,
    parse_candidate,
    user_prompt,
)


def test_extract_answer_accepts_json_final_and_raw_text():
    assert extract_answer('{"answer":"Busan"}') == "Busan"
    assert extract_answer('prefix {"answer":"3 weeks"} suffix') == "3 weeks"
    assert extract_answer("Audit\nFINAL: 2") == "2"
    assert extract_answer("ANSWER: Golden Retriever") == "Golden Retriever"
    assert extract_answer("plain answer") == "plain answer"


def test_parse_candidate_requires_labelled_path():
    label, path = parse_candidate("v31=/tmp/hypotheses.jsonl")
    assert label == "v31"
    assert str(path) == "/tmp/hypotheses.jsonl"

    with pytest.raises(ValueError):
        parse_candidate("/tmp/hypotheses.jsonl")
    with pytest.raises(ValueError):
        parse_candidate(" =/tmp/hypotheses.jsonl")


def test_load_jsonl_and_user_prompt_include_candidates(tmp_path):
    path = tmp_path / "candidates.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"question_id": "q1", "hypothesis": "Busan"}),
                json.dumps({"question_id": "q2", "hypothesis": "Seoul"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rows = by_question_id(load_jsonl(path))
    prompt = user_prompt(
        {
            "question_id": "q1",
            "question_date": "2026-01-01",
            "question_type": "single-session-user",
            "question": "Which city?",
        },
        [("v27", rows["q1"]["hypothesis"]), ("v31", "unknown")],
    )

    assert rows["q2"]["hypothesis"] == "Seoul"
    assert "Question: Which city?" in prompt
    assert "- v27: Busan" in prompt
    assert "- v31: unknown" in prompt

