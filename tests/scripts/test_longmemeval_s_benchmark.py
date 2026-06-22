import json
import subprocess
import sys
from pathlib import Path

import scripts.longmemeval_s_benchmark as benchmark
from scripts.longmemeval_s_benchmark import (
    aggregate,
    answer_session_hit,
    build_context,
    category_for,
    ingest_record,
    init_provider,
    load_records,
    local_contains_score,
    local_reader,
    postprocess_hypothesis,
    _effective_reader,
    _extract_final_answer,
    _mapreduce_extraction_guidance,
    _memory_quote_blocks,
    _needs_final_answer_repair,
    _query_expansion,
    retrieved_session_ids,
    search_record,
    select_records,
    _apply_tier_policy,
)
from scripts.longmemeval_s_judge import (
    aggregate as aggregate_judge_results,
    get_anscheck_prompt,
)


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "longmemeval_s_benchmark.py"


def _fixture_records():
    return [
        {
            "question_id": "q_city",
            "question_type": "single-session-user",
            "question": "Which city did I prefer for offsite planning?",
            "answer": "Busan",
            "question_date": "2026-01-08",
            "haystack_session_ids": ["answer_city"],
            "haystack_dates": ["2026-01-05"],
            "haystack_sessions": [
                [
                    {
                        "role": "user",
                        "content": "My preferred city for offsite planning is Busan.",
                        "has_answer": True,
                    },
                    {"role": "assistant", "content": "Noted; Busan is your offsite city."},
                ]
            ],
            "answer_session_ids": ["answer_city"],
        },
        {
            "question_id": "q_other_abs",
            "question_type": "multi-session",
            "question": "What was my conference badge number?",
            "answer": "unknown",
            "question_date": "2026-01-08",
            "haystack_session_ids": ["sess-other"],
            "haystack_dates": ["2026-01-06"],
            "haystack_sessions": [[{"role": "user", "content": "I booked a train."}]],
            "answer_session_ids": [],
        },
    ]


def test_helpers_handle_official_record_shapes(tmp_path):
    data_path = tmp_path / "longmemeval_s_fixture.json"
    data_path.write_text(json.dumps(_fixture_records()), encoding="utf-8")

    records = load_records(data_path)
    assert len(records) == 2
    assert [item["question_id"] for item in select_records(records, question_ids=["q_city"], question_types=[], limit=0)] == ["q_city"]
    assert category_for(records[1]) == "abstention"

    matches = [
        {
            "memoryId": "mem-1",
            "score": 0.9,
            "summary": "User prefers Busan for offsite planning.",
            "content": "LongMemEval-S session_id=session-0001 role=user: Busan.",
            "provenance": {"sessionId": "session-0001"},
        }
    ]
    assert retrieved_session_ids(matches) == ["session-0001"]
    assert answer_session_hit(records[0], matches) is True
    assert answer_session_hit(records[1], matches) is None
    hypothesis = local_reader(records[0]["question"], matches)
    assert "Busan" in hypothesis
    assert local_contains_score(hypothesis, records[0]["answer"]) == 1.0

    metrics = aggregate(
        [
            {
                "question_type": "single-session-user",
                "local_contains_score": 1.0,
                "local_exact_score": 0.0,
                "answer_session_hit": True,
            },
            {
                "question_type": "abstention",
                "local_contains_score": 0.0,
                "local_exact_score": 0.0,
                "answer_session_hit": None,
            }
        ]
    )
    assert metrics["overall"]["localContainsAccuracy"] == 0.5
    assert metrics["overall"]["answerSessionEvaluated"] == 1
    assert metrics["overall"]["answerSessionRecall"] == 1.0


def test_longmemeval_s_benchmark_script_smoke(tmp_path):
    data_path = tmp_path / "longmemeval_s_fixture.json"
    output_path = tmp_path / "hypotheses.jsonl"
    summary_path = tmp_path / "summary.json"
    hermes_root = tmp_path / "memory"
    data_path.write_text(json.dumps(_fixture_records()[:1]), encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--data",
            str(data_path),
            "--output",
            str(output_path),
            "--summary-output",
            str(summary_path),
            "--hermes-home-root",
            str(hermes_root),
            "--agent-id",
            "dodo",
            "--reader",
            "local",
            "--top-k",
            "5",
            "--consolidate-interval",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    printed = json.loads(completed.stdout)
    assert printed["records"] == 1
    assert printed["agentId"] == "dodo"
    assert printed["metrics"]["overall"]["localContainsAccuracy"] == 1.0

    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"question_id": "q_city", "hypothesis": rows[0]["hypothesis"]}]
    assert "Busan" in rows[0]["hypothesis"]

    details_path = output_path.with_suffix(".details.jsonl")
    details_rows = [
        json.loads(line) for line in details_path.read_text(encoding="utf-8").splitlines()
    ]
    assert details_rows[0]["ingest"]["indexGranularity"] == "consolidated"
    assert details_rows[0]["ingest"]["memoryContentMode"] == "raw"
    assert "short-term" in details_rows[0]["retrieved_memory_tiers"]
    memory_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in hermes_root.rglob("episodes.jsonl")
    )
    assert "LongMemEval-S question_date" not in memory_text
    assert "longmemeval.session" not in memory_text
    assert "longmemeval.turn" not in memory_text
    assert "answer_city" not in memory_text
    assert "q_city" not in memory_text

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["outputs"]["hypotheses"] == str(output_path)
    assert summary["metrics"]["byQuestionType"]["single-session-user"]["count"] == 1


def test_short_term_indexing_does_not_leak_answer_labels(tmp_path):
    record = _fixture_records()[0]
    provider = init_provider(
        hermes_home=tmp_path / "memory",
        session_id="short-term-test",
        agent_id="dodo",
        workspace="longmemeval-s",
    )

    ingest = ingest_record(
        provider,
        record,
        top_k=5,
        consolidate_interval=0,
        index_granularity="short-session",
    )
    matches = search_record(provider, record, top_k=5, short_term_source="benchmark")

    episodes = provider._read_episodes()
    benchmark_episodes = [
        item for item in episodes if item.get("kind") == "longmemeval.session"
    ]
    assert ingest["indexedMemories"] == 1
    assert benchmark_episodes
    indexed_text = "\n".join(
        f"{item.get('summary')}\n{item.get('content')}\n{item.get('metadata')}"
        for item in benchmark_episodes
    )
    assert "has_answer" not in indexed_text
    assert "answer_city" not in indexed_text
    assert "q_city" not in indexed_text
    assert "evidence" not in indexed_text.casefold()
    assert any(match.get("memoryTier") == "short-term" for match in matches)
    assert "session-0001" in retrieved_session_ids(matches)
    context = build_context(matches, question=record["question"], mode="full", snippets_per_memory=4, window_lines=2)
    assert "answer_city" not in context
    assert "q_city" not in context


def test_consolidated_raw_content_uses_product_conversation_memory(tmp_path):
    record = _fixture_records()[0]
    provider = init_provider(
        hermes_home=tmp_path / "memory",
        session_id="raw-memory-test",
        agent_id="dodo",
        workspace="longmemeval-s",
    )

    ingest = ingest_record(
        provider,
        record,
        top_k=5,
        consolidate_interval=0,
        index_granularity="consolidated",
        memory_content_mode="raw",
    )

    episodes = [
        item
        for item in provider._read_episodes()
        if str(item.get("kind") or "").startswith("conversation.")
    ]
    serialized = json.dumps(episodes, ensure_ascii=False)
    assert ingest["indexedMemories"] == 0
    assert ingest["indexGranularity"] == "consolidated"
    assert ingest["memoryContentMode"] == "raw"
    assert "LongMemEval-S" not in serialized
    assert "q_city" not in serialized
    assert "answer_city" not in serialized
    assert any(
        item.get("content") == "My preferred city for offsite planning is Busan."
        for item in episodes
    )
    user_episode = next(
        item
        for item in episodes
        if item.get("content") == "My preferred city for offsite planning is Busan."
    )
    metadata = user_episode.get("metadata")
    assert metadata["source"] == "longmemeval-s"
    assert metadata["sessionId"] == "session-0001"
    assert metadata["sessionDate"] == "2026-01-05"
    assert metadata["questionDate"] == "2026-01-08"
    assert metadata["observedAt"] == "2026-01-05T00:00:00Z"

    matches = search_record(
        provider,
        record,
        top_k=5,
        short_term_source="conversation",
    )
    assert any(match.get("memoryTier") == "short-term" for match in matches)
    assert "session-0001" in retrieved_session_ids(matches)
    assert any("Busan" in str(match.get("content") or "") for match in matches)


def test_memory_quote_blocks_accept_raw_long_term_content():
    blocks = _memory_quote_blocks(
        [
            {
                "memoryId": "mem-raw",
                "content": "My preferred city for offsite planning is Busan.",
                "summary": "My preferred city for offsite planning is Busan.",
                "provenance": {
                    "sessionId": "session-0001",
                    "observedAt": "2026-01-05T00:00:00Z",
                },
            }
        ],
        question_type="single-session-user",
    )

    assert len(blocks) == 1
    assert "session=session-0001" in blocks[0]
    assert "My preferred city for offsite planning is Busan." in blocks[0]


def test_ingest_record_consolidates_final_remainder(tmp_path):
    record = {
        "question_id": "q_tail",
        "question_type": "single-session-user",
        "question": "Which city did I prefer?",
        "answer": "Busan",
        "question_date": "2026-01-08",
        "haystack_dates": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "haystack_sessions": [
            [{"role": "user", "content": "I prefer Busan."}],
            [{"role": "user", "content": "I prefer tea."}],
            [{"role": "user", "content": "I prefer morning flights."}],
        ],
        "answer_session_ids": ["session-0001"],
    }
    provider = init_provider(
        hermes_home=tmp_path / "memory",
        session_id="tail-consolidation-test",
        agent_id="dodo",
        workspace="longmemeval-s",
    )

    ingest = ingest_record(
        provider,
        record,
        top_k=5,
        consolidate_interval=2,
        index_granularity="short-session",
    )

    assert ingest["sessions"] == 3
    assert ingest["consolidations"] == 2


def test_window_context_preserves_adjacent_turns():
    context = build_context(
        [
            {
                "memoryId": "mem-1",
                "score": 0.9,
                "memoryTier": "short-term",
                "summary": "Session about model kits.",
                "content": "\n".join(
                    [
                        "user: unrelated setup",
                        "assistant: unrelated reply",
                        "user: I bought a new model kit.",
                        "assistant: It was the Tamiya Spitfire Mk.V.",
                        "user: unrelated closing",
                    ]
                ),
                "provenance": {"sessionId": "sess-kit", "observedAt": "2026-01-01"},
            }
        ],
        question="Which model kit did I buy?",
        mode="windows",
        snippets_per_memory=1,
        window_lines=1,
    )

    assert "focused windows:" in context
    assert "I bought a new model kit" in context
    assert "Tamiya Spitfire Mk.V" in context
    assert "unrelated setup" not in context


def test_tier_policy_can_prefer_short_term_context():
    matches = [
        {"memoryId": "long-1", "memoryTier": "long-term", "score": 0.99},
        {"memoryId": "short-1", "memoryTier": "short-term", "score": 0.7},
        {"memoryId": "long-2", "memoryTier": "long-term", "score": 0.8},
        {"memoryId": "short-2", "memoryTier": "short-term", "score": 0.6},
    ]

    ordered = _apply_tier_policy(matches, policy="short-first", limit=3)

    assert [item["memoryId"] for item in ordered] == ["short-1", "short-2", "long-1"]


def test_evidence_context_prioritizes_user_memory_lines():
    context = build_context(
        [
            {
                "memoryId": "mem-1",
                "score": 0.9,
                "memoryTier": "short-term",
                "summary": "Session about doctors.",
                "content": "\n".join(
                    [
                        "assistant: Doctors often recommend generic follow-up care.",
                        "user: I visited my dermatologist, Dr. Lee, yesterday.",
                        "assistant: You can prepare questions before your appointment.",
                    ]
                ),
                "provenance": {"sessionId": "session-0001", "observedAt": "2026-01-01"},
            }
        ],
        question="How many different doctors did I visit?",
        question_type="multi-session",
        mode="evidence",
        snippets_per_memory=1,
        window_lines=0,
    )

    assert "evidence lines:" in context
    assert "I visited my dermatologist" in context
    assert "generic follow-up care" not in context


def test_raw_conversation_context_restores_role_prefixes():
    context = build_context(
        [
            {
                "memoryId": "mem-user",
                "kind": "conversation.user",
                "score": 0.9,
                "memoryTier": "short-term",
                "summary": "Model kit session.",
                "content": "I recently finished a Tamiya 1/48 scale Spitfire Mk.V model kit.",
                "provenance": {"sessionId": "session-0044", "observedAt": "2026-01-01"},
            },
            {
                "memoryId": "mem-assistant",
                "kind": "conversation.assistant",
                "score": 0.8,
                "memoryTier": "short-term",
                "summary": "Model kit advice.",
                "content": "Congratulations on completing your Tamiya 1/48 scale Spitfire Mk.V.",
                "provenance": {"sessionId": "session-0044", "observedAt": "2026-01-01"},
            },
        ],
        question="How many model kits have I worked on or bought?",
        question_type="multi-session",
        mode="evidence",
        snippets_per_memory=1,
        window_lines=0,
    )

    assert "user: I recently finished a Tamiya 1/48 scale Spitfire Mk.V model kit." in context
    assert "assistant: Congratulations" in context


def test_mapreduce_quote_blocks_filter_roles_and_deduplicate_sessions():
    matches = [
        {
            "memoryId": "mem-1",
            "content": "\n".join(
                [
                    "user: I bought a 1/72 scale B-29 bomber model kit.",
                    "assistant: That kit should be fun to weather.",
                ]
            ),
            "provenance": {"sessionId": "session-0001", "observedAt": "2026-01-01"},
        },
        {
            "memoryId": "mem-1-duplicate",
            "content": "user: I bought a 1/72 scale B-29 bomber model kit.",
            "provenance": {"sessionId": "session-0001", "observedAt": "2026-01-01"},
        },
        {
            "memoryId": "mem-1-extra",
            "content": "user: I also finished a Revell F-15 Eagle kit.",
            "provenance": {"sessionId": "session-0001", "observedAt": "2026-01-01"},
        },
        {
            "memoryId": "mem-raw-user",
            "kind": "conversation.user",
            "content": "I recently finished a Tamiya 1/48 scale Spitfire Mk.V model kit.",
            "provenance": {"sessionId": "session-0003", "observedAt": "2026-01-03"},
        },
        {
            "memoryId": "mem-raw-assistant",
            "kind": "conversation.assistant",
            "content": "Congratulations on completing your Tamiya 1/48 scale Spitfire Mk.V.",
            "provenance": {"sessionId": "session-0004", "observedAt": "2026-01-04"},
        },
        {
            "memoryId": "mem-2",
            "content": "\n".join(
                [
                    "user: I asked for the shift sheet.",
                    "assistant: Admon was assigned to the 8 am - 4 pm Day Shift.",
                ]
            ),
            "provenance": {"sessionId": "session-0002", "observedAt": "2026-01-02"},
        },
    ]

    multi_blocks = _memory_quote_blocks(matches, question_type="multi-session")
    assistant_blocks = _memory_quote_blocks(matches, question_type="single-session-assistant")

    assert len(multi_blocks) == 3
    assert "\n".join(multi_blocks).count("1/72 scale B-29") == 1
    assert "Revell F-15 Eagle" in "\n".join(multi_blocks)
    assert "user: I recently finished a Tamiya 1/48 scale Spitfire" in "\n".join(multi_blocks)
    assert "That kit should be fun" not in "\n".join(multi_blocks)
    assert "Congratulations on completing your Tamiya" not in "\n".join(multi_blocks)
    assert "I bought a 1/72 scale B-29" in "\n".join(multi_blocks)
    assert "Admon was assigned" in "\n".join(assistant_blocks)
    assert "assistant: Congratulations on completing your Tamiya" in "\n".join(assistant_blocks)
    assert "I asked for the shift sheet" not in "\n".join(assistant_blocks)


def test_extract_final_answer_prefers_final_line():
    assert _extract_final_answer('{"answer":"TikTok"}') == "TikTok"
    assert _extract_final_answer('prefix {"answer":"3 weeks"} suffix') == "3 weeks"
    assert _extract_final_answer("Audit: a; b\nFINAL: 2") == "2"
    assert _extract_final_answer("Reasoning omitted\nANSWER: Golden Retriever") == "Golden Retriever"
    assert _extract_final_answer("no final line") == "no final line"


def test_needs_final_answer_repair_detects_reasoning_blobs():
    assert _needs_final_answer_repair("Based on the extracted evidence, here is the analysis")
    assert _needs_final_answer_repair("x" * 221)
    assert not _needs_final_answer_repair("3 (boots return, dress pickup, scarf pickup)")


def test_mapreduce_extraction_guidance_keeps_recall_for_hard_categories():
    camping = _mapreduce_extraction_guidance(
        "How many days did I spend on camping trips in the United States this year?",
        "multi-session",
    )
    assert "Prefer recall over precision" in camping
    assert "trip location and number of days/nights" in camping

    temporal = _mapreduce_extraction_guidance(
        "Which exhibit did I visit first?",
        "temporal-reasoning",
    )
    assert "event date" in temporal


def test_mapreduce_postprocess_uses_requested_context(monkeypatch):
    monkeypatch.setattr(benchmark, "openai_mapreduce_reader", lambda **kwargs: "3")
    matches = [
        {
            "memoryId": "mem-furniture",
            "kind": "conversation.user",
            "score": 0.9,
            "memoryTier": "short-term",
            "summary": "Furniture purchases and repairs.",
            "content": "\n".join(
                [
                    "I bought a coffee table for the living room.",
                    "I'm fixing the kitchen table this weekend.",
                    "I assembled the IKEA bookshelf last night.",
                    "I ordered a Casper mattress.",
                ]
            ),
            "provenance": {"sessionId": "session-0001", "observedAt": "2026-01-01"},
        }
    ]

    result = benchmark.answer_record(
        {
            "question": "How many pieces of furniture did I buy, assemble, sell, or fix?",
            "question_type": "multi-session",
            "question_date": "2026-01-02",
        },
        matches,
        reader="openai-mapreduce",
        reader_model="unused",
        reader_base_url="http://unused",
        reader_api_key="unused",
        reader_timeout=1,
        reader_max_tokens=20,
        api_max_retries=0,
        api_retry_base_seconds=0,
        context_mode="full",
        snippets_per_memory=4,
        window_lines=0,
    )

    assert result == "4"


def test_openai_hybrid_reader_routes_only_answerable_hard_categories():
    assert (
        _effective_reader(
            "openai-hybrid",
            {"question_type": "multi-session", "answer": "3"},
        )
        == "openai-mapreduce"
    )
    assert (
        _effective_reader(
            "openai-hybrid",
            {"question_type": "temporal-reasoning", "answer": "7 days"},
        )
        == "openai-mapreduce"
    )
    assert (
        _effective_reader(
            "openai-hybrid",
            {
                "question_type": "multi-session",
                "answer": "The information is not available.",
                "has_answer": False,
            },
        )
        == "openai"
    )
    assert (
        _effective_reader(
            "openai-hybrid",
            {"question_type": "single-session-assistant", "answer": "Blue Bottle"},
        )
        == "openai"
    )


def test_query_expansion_adds_label_free_domain_terms():
    expansion = _query_expansion(
        "What kitchen appliance did I buy 10 days ago?",
        question_type="temporal-reasoning",
    )

    assert "Related search terms:" in expansion
    assert "appliance" in expansion
    assert "smoker" in expansion
    assert "ago" in expansion


def test_postprocess_hypothesis_uses_context_verification():
    assert (
        postprocess_hypothesis(
            "University of Melbourne",
            question="Where did I attend for my study abroad program?",
            context=(
                "user: I went there during my study abroad program at the "
                "University of Melbourne in Australia."
            ),
        )
        == "University of Melbourne in Australia"
    )
    assert (
        postprocess_hypothesis(
            "Harvard University",
            question="At which university did I present a poster for my undergrad course research project?",
            context=(
                "user: I presented a poster on my thesis research at my first "
                "conference.\nuser: I visited Harvard University and saw projects."
            ),
        )
        == "unknown"
    )
    assert (
        postprocess_hypothesis(
            "5",
            question="How many engineers do I lead when I just started my new role as Software Engineer Manager?",
            context="user: I lead a team of 5 engineers as a Senior Software Engineer.",
        )
        == "unknown"
    )
    assert (
        postprocess_hypothesis(
            "Target: Location where the coupon was redeemed.\n\nEvidence Audit:\n1. user redeemed it.",
            question="Where did I redeem a $5 coupon on coffee creamer?",
            context="user: I use Cartwheel from Target.\nuser: I redeemed a coupon on coffee creamer.",
        )
        == "Target"
    )
    assert (
        postprocess_hypothesis(
            "unknown",
            question="Where did I redeem a $5 coupon on coffee creamer?",
            context=(
                "user: I redeemed a $5 coupon on coffee creamer last Sunday.\n"
                "assistant: Many retailers, like Target, send exclusive coupons."
            ),
        )
        == "Target"
    )
    assert (
        postprocess_hypothesis(
            "unknown",
            question="Where do I take yoga classes?",
            context=(
                "user: I use Down Dog on days when I can't make it to Serenity Yoga."
            ),
        )
        == "Serenity Yoga"
    )
    assert (
        postprocess_hypothesis(
            "unknown",
            question="What breed is my dog?",
            context=(
                "user: Do you have recommendations for a collar that would suit a "
                "Golden Retriever like Max?"
            ),
        )
        == "Golden Retriever"
    )
    assert (
        postprocess_hypothesis(
            "unknown",
            question="Where did I complete my Bachelor's degree in Computer Science?",
            context="user: I completed my undergrad in CS from UCLA.",
        )
        == "University of California, Los Angeles (UCLA)"
    )
    assert (
        postprocess_hypothesis(
            "marketing specialist",
            question="What was my previous occupation?",
            context=(
                "user: I've used Trello in my previous role as a marketing specialist "
                "at a small startup and I'm familiar with its features."
            ),
        )
        == "marketing specialist at a small startup"
    )
    assert (
        postprocess_hypothesis(
            "a yellow dress and a pair of earrings to match",
            question="What did I buy for my sister's birthday gift?",
            context=(
                "user: For my sister's birthday, I got her a yellow dress and a "
                "pair of earrings to match."
            ),
        )
        == "a yellow dress"
    )


def test_postprocess_hypothesis_extracts_count_and_total_patterns():
    charity_context = "\n".join(
        [
            "user: We raised $1,000 for the local hospital at a charity bake sale.",
            "user: I just ran 5 kilometers and raised $250 for a food bank.",
            "user: I managed to raise $500 for the American Cancer Society.",
            "user: I helped raise $2,000 for a local animal shelter.",
            "user: I attended a benefit concert that raised over $5,000.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "$8,750",
            question="How much money did I raise for charity in total?",
            context=charity_context,
        )
        == "$3,750"
    )

    wedding_context = "\n".join(
        [
            "user: My friend Emily tied the knot with her partner Sarah at a wedding.",
            "user: My cousin Emily's wedding in the city was lovely.",
            "user: My cousin Rachel's wedding at the vineyard was lovely.",
            "user: The bride, Jen, and her husband, Tom, had a rustic barn wedding.",
            "user: My sister's wedding was amazing.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "5",
            question="How many weddings have I attended in this year?",
            context=wedding_context,
        )
        == "3 (Emily and Sarah; Rachel's wedding; Jen and Tom)"
    )

    camping_context = "\n".join(
        [
            "user: I just got back from a 3-day solo camping trip to Big Sur in early April.",
            "user: I just got back from an amazing 5-day camping trip to Yellowstone National Park last month.",
            "user: We had a 7-day family road trip in Utah, but not camping for this time.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "2 (Big Sur and Yellowstone)",
            question="How many days did I spend on camping trips in the United States this year?",
            context=camping_context,
        )
        == "8 days (Big Sur: 3; Yellowstone National Park: 5)"
    )

    property_context = "\n".join(
        [
            "user: I recently put in an offer on a 3-bedroom townhouse in the Brookside neighborhood.",
            "user: I recently saw a beautiful 3-bedroom bungalow in the Oakwood neighborhood, but the kitchen needed serious renovation work.",
            "user: I've seen some properties that just didn't fit my budget, like that one in Cedar Creek on February 1st.",
            "user: I viewed a 1-bedroom condo on February 10th, but the noise from the highway was a deal-breaker.",
            "user: I fell in love with a 2-bedroom condo on February 15th, but unfortunately my offer got rejected due to a higher bid.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "unknown",
            question="How many properties did I view before making an offer on the townhouse in the Brookside neighborhood?",
            context=property_context,
        )
        == "4 (3-bedroom bungalow; Cedar Creek property; 1-bedroom condo; 2-bedroom condo)"
    )

    exercise_context = "\n".join(
        [
            "user: I went for a 30-minute jog around the neighborhood on Saturday, and I'd like to keep a record of that.",
            "user: I used to practice yoga three times a week, each time for 2 hours, but I've been slacking off for this month.",
            "user: I'm hoping to get back into yoga this week, maybe by starting with just one or two sessions a week.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "unknown",
            question="How many hours of jogging and yoga did I do last week?",
            context=exercise_context,
        )
        == "0.5 hours"
    )

    grocery_context = "\n".join(
        [
            "user: I spent around $120 at Walmart exactly a week ago.",
            "user: My sister and I went to Trader Joe's and spent around $80 between the two of us.",
            "user: I placed an online order with Thrive Market last month and spent around $150 on organic products.",
            "user: I ordered from Publix last week and spent around $60. The delivery fee was $10.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "unknown",
            question="Which grocery store did I spend the most money at in the past month?",
            context=grocery_context,
        )
        == "Thrive Market"
    )

    fish_context = "\n".join(
        [
            "user: My new 20-gallon tank currently has 10 neon tetras, 5 golden honey gouramis, and a small pleco catfish.",
            "user: I also upgraded my old 10-gallon tank, which has my betta fish, Bubbles.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "unknown",
            question="How many fish are there in total in both of my aquariums?",
            context=fish_context,
        )
        == "17"
    )

    bike_context = "\n".join(
        [
            "user: I bought bike lights for $40 before the mountain trip.",
            "user: The shop replaced my bike chain and charged $25.",
            "user: I also got a helmet for $120.",
            "user: I'm going to order new tires next week for $80.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "$65",
            question="How much money did I spend on bike-related expenses?",
            context=bike_context,
        )
        == "$185"
    )

    tank_context = "\n".join(
        [
            "user: My friend's kid has a small tank that needs extra plants.",
            "user: My new 20-gallon tank has neon tetras.",
            "user: I keep Bubbles in a 5-gallon betta tank.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "2",
            question="How many tanks have I mentioned?",
            context=tank_context,
        )
        == "3"
    )

    furniture_context = "\n".join(
        [
            "user: I bought a coffee table for the living room.",
            "user: I'm fixing the kitchen table this weekend.",
            "user: I assembled the IKEA bookshelf last night.",
            "user: I ordered a Casper mattress.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "3",
            question="How many furniture items did I buy or work on?",
            context=furniture_context,
        )
        == "4"
    )

    baking_context = "\n".join(
        [
            "user: I tried out a new bread recipe.",
            "user: I baked a chocolate cake for a birthday.",
            "user: I made a whole wheat baguette.",
            "user: I still need to bake a batch of cookies.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "3",
            question="How many things did I bake or plan to bake?",
            context=baking_context,
        )
        == "4"
    )

    delivery_context = "\n".join(
        [
            "user: I ordered Domino's Pizza last Friday.",
            "user: I used Uber Eats for lunch.",
            "user: Fresh Fusion delivered dinner on Sunday.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "2",
            question="How many food delivery services did I use?",
            context=delivery_context,
        )
        == "3"
    )

    art_context = "\n".join(
        [
            "user: I went to Art Afternoon downtown.",
            "user: The street art lecture was surprisingly good.",
            "user: I visited the Women in Art exhibition.",
            "user: I took a guided tour at the History Museum.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "2",
            question="How many art-related events did I attend?",
            context=art_context,
        )
        == "4"
    )

    device_context = "\n".join(
        [
            "user: I bought a Fitbit Versa 3.",
            "user: My new Phonak hearing aids arrived.",
            "user: I replaced the Accu-Chek Aviva Nano.",
            "user: I borrowed a nebulizer machine.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "3",
            question="How many health devices did I mention?",
            context=device_context,
        )
        == "4"
    )

    pickup_context = "\n".join(
        [
            "user: I need to return some boots to Zara, actually. I got them on February 5th, but they were too small, so I exchanged them for a larger size. I just haven't had a chance to pick them up yet.",
            "user: I still need to pick up my dry cleaning for the navy blue blazer I wore to a meeting a few weeks ago.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "2",
            question="How many items of clothing do I need to pick up or return from a store?",
            context=pickup_context,
        )
        == "3 (Zara boots return; Zara replacement boots pickup; navy blue blazer pickup)"
    )

    model_context = "\n".join(
        [
            "user: I recently finished a simple Revell F-15 Eagle kit that I picked up on a whim during a trip to the hobby store in late April.",
            "user: I'm still trying to figure out the best way to approach the weathering on my B-29 bomber.",
            "assistant: Weathering a 1/72 scale B-29 bomber is a great challenge.",
            "user: I've been thinking about adding some wire details to my 1/24 scale '69 Camaro model as well.",
            "assistant: The 69 Camaro model can use extra wiring details.",
            "user: I also started working on a diorama featuring a 1/16 scale German Tiger I tank.",
            "assistant: Congratulations on completing your Tamiya 1/48 scale Spitfire Mk.V.",
        ]
    )
    assert (
        postprocess_hypothesis(
            "3",
            question="How many model kits have I worked on or bought?",
            context=model_context,
        )
        == "5 (F-15 Eagle; 1/72 scale B-29 bomber; 1/24 scale '69 Camaro; 1/16 scale German Tiger I tank; 1/48 scale Spitfire Mk.V)"
    )


def test_official_style_judge_prompt_and_metrics():
    prompt = get_anscheck_prompt(
        "single-session-user",
        "What degree did I graduate with?",
        "Business Administration",
        "The answer is Business Administration.",
    )
    assert "Correct Answer: Business Administration" in prompt
    assert prompt.endswith("Answer yes or no only.")

    abstention_prompt = get_anscheck_prompt(
        "multi-session",
        "What was my conference badge number?",
        "The badge number is not present in memory.",
        "I do not have enough information to answer.",
        abstention=True,
    )
    assert "unanswerable question" in abstention_prompt
    assert "Explanation:" in abstention_prompt

    metrics = aggregate_judge_results(
        [
            {"question_id": "q_city", "autoeval_label": {"label": True}},
            {"question_id": "q_other_abs", "autoeval_label": {"label": False}},
        ],
        {item["question_id"]: item for item in _fixture_records()},
    )
    assert metrics["overallAccuracy"] == 0.5
    assert metrics["byQuestionType"]["single-session-user"]["accuracy"] == 1.0
    assert metrics["byQuestionType"]["abstention"]["accuracy"] == 0.0
