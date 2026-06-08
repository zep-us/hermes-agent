import json
import sqlite3
from pathlib import Path

from plugins.memory.brain import BrainMemoryProvider


def test_brain_memory_provider_records_and_consolidates(tmp_path):
    provider = BrainMemoryProvider()
    provider.initialize(
        "session-1",
        hermes_home=str(tmp_path),
        platform="slack",
        agent_identity="hermes-senior",
        agent_workspace="ax",
    )

    provider.sync_turn(
        "ir deck 만들어줘. file-hub 3100에 업로드하고 Slack에 URL 보내줘.",
        "IR deck 생성 완료: http://127.0.0.1:3100/view/ax-ir-deck.html",
        session_id="session-1",
    )
    result = provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": 3})
    payload = json.loads(result)

    assert payload["agentId"] == "hermes-senior"
    assert payload["episodeCount"] >= 3
    assert payload["promoted"] >= 1

    search = json.loads(
        provider.handle_tool_call(
            "brain_memory",
            {"action": "search", "query": "file-hub Slack IR deck", "limit": 2},
        )
    )
    assert search["matches"]
    assert any("IR deck" in match["summary"] or "IR deck" in match["content"] for match in search["matches"])

    prefetch = provider.prefetch("Slack file-hub IR deck", session_id="session-1")
    assert "Relevant Brain long-term memories" in prefetch


def test_brain_memory_provider_captures_delegation_and_memory_write(tmp_path):
    provider = BrainMemoryProvider()
    provider.initialize("session-2", hermes_home=str(tmp_path), agent_identity="hermes")

    provider.on_memory_write(
        "add",
        "project",
        "사용자는 로컬 file-hub 3100을 실제 업로드 대상으로 본다.",
        metadata={"source": "slack-e2e"},
    )
    provider.on_delegation(
        "Zeude sandbox에 IR deck 생성을 위임",
        "sandbox가 HTML을 만들고 3100 URL을 반환",
        child_session_id="child-1",
    )

    status = json.loads(provider.handle_tool_call("brain_memory", {"action": "status"}))
    assert status["episodeCount"] >= 4
    assert status["seniority"]["level"] == "L0 fresh"

    consolidated = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))
    assert consolidated["promoted"] >= 1


def test_brain_memory_provider_records_external_events_and_memory_use(tmp_path):
    provider = BrainMemoryProvider()
    provider.initialize("session-3", hermes_home=str(tmp_path), agent_identity="hermes")

    recorded = json.loads(
        provider.handle_tool_call(
            "brain_memory",
            {
                "action": "record_event",
                "kind": "file_hub.upload",
                "content": "Uploaded IR deck to http://127.0.0.1:3100/view/deck.html",
                "summary": "IR deck uploaded to local file-hub 3100.",
            },
        )
    )
    assert recorded["recorded"] is True

    consolidated = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))
    assert consolidated["promoted"] >= 1

    prefetch = provider.prefetch("local file-hub 3100 deck", session_id="session-3")
    assert "Relevant Brain long-term memories" in prefetch

    status = json.loads(provider.handle_tool_call("brain_memory", {"action": "status"}))
    assert status["seniority"]["artifactCount"] >= 1
    assert status["seniority"]["memoryUseDecisionCount"] >= 1
    assert status["seniority"]["level"] == "L3 senior"


def test_brain_memory_provider_persists_sqlite_across_instances(tmp_path):
    first = BrainMemoryProvider()
    first.initialize("session-4", hermes_home=str(tmp_path), agent_identity="hermes")
    first.sync_turn(
        "Slack에서 IR deck 만들어줘",
        "IR deck 생성 완료: http://127.0.0.1:3100/view/deck.html",
        session_id="session-4",
    )
    first_result = json.loads(first.handle_tool_call("brain_memory", {"action": "consolidate"}))
    assert first_result["promoted"] >= 1

    db_path = tmp_path / "brain" / "memory.db"
    assert db_path.exists()
    with sqlite3.connect(db_path) as conn:
        episode_count = conn.execute("SELECT COUNT(*) FROM brain_episodes").fetchone()[0]
        ltm_count = conn.execute("SELECT COUNT(*) FROM brain_long_term_memory").fetchone()[0]
    assert episode_count >= 3
    assert ltm_count >= 1

    second = BrainMemoryProvider()
    second.initialize("session-4", hermes_home=str(tmp_path), agent_identity="hermes")
    search = json.loads(
        second.handle_tool_call(
            "brain_memory",
            {"action": "search", "query": "Slack IR deck 3100", "limit": 5},
        )
    )
    assert search["matches"]

    second_result = json.loads(second.handle_tool_call("brain_memory", {"action": "consolidate"}))
    assert second_result["promoted"] >= 0
    with sqlite3.connect(db_path) as conn:
        stable_ltm_count = conn.execute("SELECT COUNT(*) FROM brain_long_term_memory").fetchone()[0]
        unique_ltm_count = conn.execute("SELECT COUNT(DISTINCT memory_id) FROM brain_long_term_memory").fetchone()[0]
    assert stable_ltm_count == unique_ltm_count


def test_brain_memory_provider_uses_bundled_brain_runtime_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv("HERMES_BRAIN_ROOT", raising=False)

    provider = BrainMemoryProvider()
    provider.initialize("session-vendor", hermes_home=str(tmp_path), agent_identity="dodo")
    provider.sync_turn(
        "Slack packaging workflow를 기억해",
        "Dodo recorded the Slack packaging workflow for future recall.",
        session_id="session-vendor",
    )

    result = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": 3}))
    assert result["status"] == "completed"
    assert result["brainRuntimeAuthorization"]["source"] == "agent-brain-api"
    assert result["promoted"] >= 1

    status = json.loads(provider.handle_tool_call("brain_memory", {"action": "status"}))
    assert status["brainRoot"]
    assert Path(status["brainRoot"]).joinpath("src", "agent-api.js").exists()
