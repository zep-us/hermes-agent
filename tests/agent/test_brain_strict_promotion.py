import json
import sqlite3

from plugins.memory.brain import (
    BrainMemoryProvider,
    _graph_search_enabled,
    _strict_promotion_enabled,
    _strict_promotion_gate,
)


HIGH_CANDIDATE = {
    "memoryId": "ep-high",
    "kind": "memory.write",
    "content": "Durable rule: upload IR decks to local file-hub 3100 and reply with the view URL.",
    "summary": "File-hub upload rule for IR decks.",
    "score": 0.9,
    "signals": {"explicitMemoryWrite": 1.0, "taskRelevance": 0.8, "stability": 0.9},
    "metadata": {"sessionId": "session-strict"},
}

LOW_CANDIDATE = {
    "memoryId": "ep-low",
    "kind": "conversation.assistant",
    "content": "Okay, working on it now.",
    "summary": "Assistant acknowledgement.",
    "score": 0.4,
    "signals": {"taskRelevance": 0.3},
    "metadata": {"sessionId": "session-strict"},
}


def _fake_run_brain(candidates, edges=None):
    def run_brain(events, *, top_k):
        return {
            "status": "completed",
            "longTermCandidates": list(candidates),
            "runtimeAuthorization": {"authorized": True, "source": "agent-brain-api"},
            "graph": {"edges": list(edges or [])},
        }

    return run_brain


def _provider(tmp_path, session_id):
    provider = BrainMemoryProvider()
    provider.initialize(session_id, hermes_home=str(tmp_path), agent_identity="dodo")
    return provider


def test_strict_promotion_gate_thresholds():
    passes, evaluation = _strict_promotion_gate(HIGH_CANDIDATE, None)
    assert passes is True
    assert evaluation["importance"] == 0.9
    assert evaluation["stability"] == 0.9

    passes, evaluation = _strict_promotion_gate(LOW_CANDIDATE, None)
    assert passes is False
    assert evaluation["importance"] == 0.3

    # Family fallback: with only a stability-family signal, the importance
    # channel falls back to the unclassified non-ephemeral aggregate — empty
    # here, so a conservative 0.0 (and the gate fails).
    boundary = {"memoryId": "ep-boundary", "score": 0.6, "signals": {"sessionBoundary": 0.6}}
    passes, evaluation = _strict_promotion_gate(boundary, None)
    assert passes is False
    assert evaluation["importance"] == 0.0
    assert evaluation["stability"] == 0.6
    assert evaluation["promotionScore"] == 0.3

    # An advisory verdict overrides the importance channel.
    passes, evaluation = _strict_promotion_gate(LOW_CANDIDATE, {"importance": 0.95})
    assert evaluation["importance"] == 0.95


def test_strict_promotion_gates_out_plain_conversation_turns():
    # The recency=1.0 signal every conversation turn carries is ephemeral: it
    # must not leak into the stability fallback, otherwise plain turns pass
    # strict mode (importance 0.7, stability fallback 0.85 pre-fix).
    conversation = {
        "memoryId": "ep-user-turn",
        "kind": "conversation.user",
        "content": "ir deck 만들어줘",
        "summary": "User turn",
        "score": 0.85,
        "signals": {"taskRelevance": 0.7, "recency": 1.0},
        "metadata": {"sessionId": "session-strict"},
    }
    passes, evaluation = _strict_promotion_gate(conversation, None)
    assert passes is False
    assert evaluation["importance"] == 0.7
    assert evaluation["stability"] == 0.0
    assert evaluation["promotionScore"] == 0.35


def test_strict_and_graph_env_flags_disable_case_insensitively(monkeypatch):
    for value in ("0", "false", "False", "FALSE", "no", "off", "OFF", ""):
        monkeypatch.setenv("BRAIN_STRICT_PROMOTION", value)
        monkeypatch.setenv("BRAIN_GRAPH_SEARCH", value)
        assert _strict_promotion_enabled() is False, f"strict should be disabled by {value!r}"
        assert _graph_search_enabled() is False, f"graph search should be disabled by {value!r}"
    for value in ("1", "true", "TRUE", "on"):
        monkeypatch.setenv("BRAIN_STRICT_PROMOTION", value)
        monkeypatch.setenv("BRAIN_GRAPH_SEARCH", value)
        assert _strict_promotion_enabled() is True
        assert _graph_search_enabled() is True


def test_strict_promotion_flag_off_keeps_promote_all(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAIN_STRICT_PROMOTION", raising=False)
    monkeypatch.delenv("B200_LITELLM_BASE_URL", raising=False)
    provider = _provider(tmp_path, "session-strict-off")
    provider._run_brain = _fake_run_brain([HIGH_CANDIDATE, LOW_CANDIDATE])

    result = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))
    assert result["promoted"] == 2
    assert result["strictPromotion"] == {"enabled": False, "gatedOut": 0}
    promoted_ids = {item["memoryId"] for item in result["longTermCandidates"]}
    assert promoted_ids == {"ep-high", "ep-low"}


def test_strict_promotion_flag_on_filters_low_importance(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_STRICT_PROMOTION", "1")
    monkeypatch.delenv("B200_LITELLM_BASE_URL", raising=False)
    provider = _provider(tmp_path, "session-strict-on")
    provider._run_brain = _fake_run_brain([HIGH_CANDIDATE, LOW_CANDIDATE])

    result = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))
    assert result["promoted"] == 1
    assert result["strictPromotion"] == {"enabled": True, "gatedOut": 1}
    promoted = result["longTermCandidates"]
    assert promoted[0]["memoryId"] == "ep-high"
    assert promoted[0]["strictPromotion"]["promotionScore"] >= 0.65


def test_consolidation_persists_graph_edges(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAIN_STRICT_PROMOTION", raising=False)
    provider = _provider(tmp_path, "session-graph-real")
    provider.sync_turn(
        "Slack에서 IR deck 만들어줘",
        "IR deck 생성 완료: http://127.0.0.1:3100/view/deck.html",
        session_id="session-graph-real",
    )
    result = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))
    assert result["brainRuntimeAuthorization"]["source"] == "agent-brain-api"

    db_path = tmp_path / "brain" / "memory.db"
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT src_id, dst_id, weight, kind FROM brain_graph_edges").fetchall()
    assert rows
    kinds = {row[3] for row in rows}
    assert kinds & {"event-reference", "session-continuity", "session-continuity:reverse", "shared-concept"}

    # Re-consolidation upserts rather than duplicating (PK src/dst/kind).
    json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))
    with sqlite3.connect(db_path) as conn:
        unique = conn.execute(
            "SELECT COUNT(*) - COUNT(DISTINCT src_id || dst_id || kind) FROM brain_graph_edges"
        ).fetchone()[0]
    assert unique == 0


def test_consolidation_survives_malformed_graph_edges(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAIN_STRICT_PROMOTION", raising=False)
    monkeypatch.delenv("B200_LITELLM_BASE_URL", raising=False)
    provider = _provider(tmp_path, "session-graph-garbage")
    edges = [
        # Non-numeric weight: pre-fix this raised ValueError out of
        # _persist_graph_edges BEFORE promotion and aborted consolidation.
        {"from": "ep-high", "to": "ep-low", "weight": "not-a-number", "relation": "shared-concept"},
        {"from": "ep-high", "to": "", "weight": 0.5, "relation": "shared-concept"},
        "not-a-dict-edge",
        {"from": "ep-high", "to": "ep-low", "weight": float("nan"), "relation": "shared-concept"},
        {"from": "ep-high", "to": "ep-low", "weight": 0.7, "relation": "event-reference"},
    ]
    provider._run_brain = _fake_run_brain([HIGH_CANDIDATE, LOW_CANDIDATE], edges=edges)

    result = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))

    # Promotion proceeds even when the graph mirror is garbage.
    assert result["promoted"] == 2
    db_path = tmp_path / "brain" / "memory.db"
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT src_id, dst_id, weight, kind FROM brain_graph_edges").fetchall()
    # Only the one well-formed edge is mirrored; garbage edges are skipped.
    assert rows == [("ep-high", "ep-low", 0.7, "event-reference")]


def test_graph_search_expansion_is_flag_gated_and_additive(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAIN_GRAPH_SEARCH", raising=False)
    provider = _provider(tmp_path, "session-graph-search")
    provider._append_long_term(
        {
            "memoryId": "mem-alpha",
            "agentId": "dodo",
            "category": "experience",
            "content": "alpha rocket telemetry pipeline",
            "summary": "alpha rocket telemetry pipeline",
            "score": 0.5,
            "provenance": {"consolidatedAt": "2026-06-10T00:00:00Z"},
        }
    )
    provider._append_long_term(
        {
            "memoryId": "mem-zebra",
            "agentId": "dodo",
            "category": "experience",
            "content": "zebra warehouse manifest",
            "summary": "zebra warehouse manifest",
            # Stored score 0 keeps the record lexically unreachable for this
            # query (the 0.3 record-score blend would otherwise leak it in).
            "score": 0,
            "provenance": {"consolidatedAt": "2026-06-10T00:00:01Z"},
        }
    )
    db_path = tmp_path / "brain" / "memory.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO brain_graph_edges (src_id, dst_id, weight, kind, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            ("mem-alpha", "mem-zebra", 0.7, "shared-concept", "2026-06-10T00:00:02Z"),
        )

    # Flag off: lexical-only, the unrelated neighbor never appears.
    baseline = provider._search_long_term("rocket telemetry", limit=5)
    assert [item["memoryId"] for item in baseline] == ["mem-alpha"]

    monkeypatch.setenv("BRAIN_GRAPH_SEARCH", "1")
    expanded = provider._search_long_term("rocket telemetry", limit=5)
    assert [item["memoryId"] for item in expanded] == ["mem-alpha", "mem-zebra"]
    # Base match untouched; neighbor scored parent_score * weight * 0.3.
    assert expanded[0]["score"] == baseline[0]["score"]
    assert expanded[1]["score"] == round(baseline[0]["score"] * 0.7 * 0.3, 4)
    assert expanded[1]["graphNeighborOf"] == "mem-alpha"
