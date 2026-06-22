import json
import sqlite3

from plugins.memory.brain import BrainMemoryProvider
from plugins.memory.brain.theta_profile import (
    compute_level,
    compute_phase_balance,
    compute_signals,
    compute_task_families,
    compute_theta_profile,
    is_success,
    task_family_key,
)


def _episode(kind, content="", summary="", metadata=None, signals=None):
    return {
        "id": f"mem-{kind}-{len(content)}-{len(summary)}",
        "kind": kind,
        "content": content,
        "summary": summary or content,
        "references": [],
        "signals": signals or {},
        "metadata": metadata or {},
    }


def test_task_family_key_prefers_explicit_metadata():
    episode = _episode("file_hub.upload", "anything", metadata={"taskFamily": "ir-deck"})
    assert task_family_key(episode) == "ir-deck"


def test_task_family_key_heuristic_uses_kind_and_tokens():
    episode = _episode("file_hub.upload", summary="Uploaded IR deck to file-hub")
    assert task_family_key(episode) == "file_hub.upload:uploaded-deck"
    bare = _episode("sandbox.command", summary="")
    assert task_family_key(bare) == "sandbox.command"


def test_is_success_detection_rules():
    assert is_success(_episode("dodo.task.completed", "done"))
    assert is_success(_episode("task.success", "done"))
    assert is_success(_episode("zeude.slack.command.completed", "done"))
    assert is_success(_episode("external.event", "done", metadata={"success": True}))
    assert is_success(_episode("external.event", "done", metadata={"status": "completed"}))
    assert not is_success(_episode("conversation.user", "please do the thing"))
    assert not is_success(_episode("external.event", "done", metadata={"status": "failed"}))


def test_repeat_success_count_sums_successes_beyond_first_per_family():
    episodes = [
        _episode("dodo.task.completed", "deck v1", metadata={"taskFamily": "ir-deck"}),
        _episode("dodo.task.completed", "deck v2", metadata={"taskFamily": "ir-deck"}),
        _episode("dodo.task.completed", "deck v3", metadata={"taskFamily": "ir-deck"}),
        _episode("task.success", "report", metadata={"taskFamily": "weekly-report"}),
        _episode("conversation.user", "unrelated ask", metadata={"taskFamily": "ir-deck"}),
    ]
    families = compute_task_families(episodes)
    by_name = {entry["family"]: entry for entry in families}
    assert by_name["ir-deck"]["attempts"] == 4
    assert by_name["ir-deck"]["successes"] == 3
    assert by_name["ir-deck"]["repeatSuccesses"] == 2
    assert by_name["weekly-report"]["repeatSuccesses"] == 0
    signals = compute_signals(episodes, [])
    assert signals["repeatSuccessCount"] == 2


def test_signals_count_retrieval_and_decisions_separately(monkeypatch):
    monkeypatch.delenv("FILE_HUB_URL", raising=False)
    monkeypatch.delenv("ZEP_HUB_URL", raising=False)
    episodes = [
        _episode("memory.use", "Retrieved 2 Brain memories"),
        _episode("memory.use", "Retrieved 1 Brain memory"),
        _episode("memory.decision", "Recalled procedure changed tool choice"),
        _episode("file_hub.upload", "Uploaded to http://127.0.0.1:3100/view/x.html"),
    ]
    signals = compute_signals(episodes, [{"category": "procedure"}])
    assert signals["retrievalHitCount"] == 2
    assert signals["memoryUseDecisionCount"] == 1
    assert signals["artifactCount"] == 1
    assert signals["procedureCount"] == 1


def test_artifact_markers_include_file_hub_url_host(monkeypatch):
    monkeypatch.setenv("FILE_HUB_URL", "http://files.internal:9000")
    monkeypatch.delenv("ZEP_HUB_URL", raising=False)
    episodes = [
        _episode("external.event", "Uploaded report to http://files.internal:9000/view/r.html"),
        _episode("external.event", "Uploaded deck to http://127.0.0.1:3100/view/d.html"),
    ]
    signals = compute_signals(episodes, [])
    assert signals["artifactCount"] == 2


def test_honest_ladder_levels():
    base = {
        "episodeCount": 0,
        "longTermCount": 0,
        "procedureCount": 0,
        "artifactCount": 0,
        "repeatSuccessCount": 0,
        "memoryUseDecisionCount": 0,
        "retrievalHitCount": 0,
    }
    assert compute_level(base)[0] == "L0 fresh"
    assert compute_level({**base, "longTermCount": 1})[0] == "L1 onboarded"
    assert compute_level({**base, "longTermCount": 5})[0] == "L2 practiced"
    assert compute_level({**base, "longTermCount": 1, "procedureCount": 1})[0] == "L2 practiced"
    # Retrieval alone NEVER reaches L3.
    level, reasons = compute_level({**base, "longTermCount": 5, "retrievalHitCount": 10})
    assert level == "L2 practiced"
    assert any("retrieval alone" in reason for reason in reasons)
    assert compute_level({**base, "memoryUseDecisionCount": 1})[0] == "L3 senior"
    # L4 requires decisions, procedures, AND a repeat success.
    assert (
        compute_level({**base, "memoryUseDecisionCount": 3, "procedureCount": 2})[0]
        == "L3 senior"
    )
    assert (
        compute_level(
            {**base, "memoryUseDecisionCount": 3, "procedureCount": 2, "repeatSuccessCount": 1}
        )[0]
        == "L4 staff"
    )


def test_phase_balance_rolling_window():
    episodes = [_episode("memory.use", f"old hit {index}") for index in range(50)]
    episodes += [_episode("conversation.user", f"turn {index}") for index in range(200)]
    phase = compute_phase_balance(episodes)
    # Window covers only the most recent 200 episodes: all encoding.
    assert phase["encodingCount"] == 200
    assert phase["retrievalCount"] == 0
    assert phase["decisionCount"] == 0
    assert phase["retrievalRatio"] == 0.0

    mixed = [_episode("conversation.user", "ask")] * 2
    mixed += [_episode("memory.use", "hit")] * 2
    mixed += [_episode("memory.decision", "decision")]
    balanced = compute_phase_balance(mixed)
    assert balanced["encodingCount"] == 2
    assert balanced["retrievalCount"] == 2
    assert balanced["decisionCount"] == 1
    assert balanced["retrievalRatio"] == 0.6


def test_compute_theta_profile_payload_shape():
    episodes = [
        _episode("dodo.task.completed", "deck v1", metadata={"taskFamily": "ir-deck"}),
        _episode("dodo.task.completed", "deck v2", metadata={"taskFamily": "ir-deck"}),
        _episode("memory.decision", "Recalled deck procedure changed plan"),
    ]
    long_term = [{"category": "procedure"}, {"category": "experience"}]
    profile = compute_theta_profile("dodo", episodes, long_term)
    assert profile["version"] == 1
    assert profile["agentId"] == "dodo"
    assert profile["updatedAt"].endswith("Z")
    assert profile["signals"]["repeatSuccessCount"] == 1
    assert profile["signals"]["memoryUseDecisionCount"] == 1
    assert profile["phase"]["decisionCount"] == 1
    assert profile["taskFamilies"][0]["family"] == "ir-deck"
    assert {entry["category"] for entry in profile["expertise"]} == {"procedure", "experience"}
    assert sum(entry["share"] for entry in profile["expertise"]) == 1.0
    assert profile["level"] == "L3 senior"
    assert profile["levelReasons"]


def test_record_decision_tool_action_writes_decision_episode(tmp_path):
    provider = BrainMemoryProvider()
    provider.initialize("session-theta-1", hermes_home=str(tmp_path), agent_identity="dodo")

    missing = json.loads(provider.handle_tool_call("brain_memory", {"action": "record_decision"}))
    assert missing.get("error")

    # A memory_id alone is not a decision: the description is always required.
    id_only = json.loads(
        provider.handle_tool_call(
            "brain_memory",
            {"action": "record_decision", "memory_id": "mem-prior-deck"},
        )
    )
    assert "description" in id_only.get("error", "")

    decision = json.loads(
        provider.handle_tool_call(
            "brain_memory",
            {
                "action": "record_decision",
                "memory_id": "mem-prior-deck",
                "description": "Recalled the 3100 upload procedure; switched to file-hub upload.",
            },
        )
    )
    assert decision["recorded"] is True

    episodes = provider._read_episodes()
    decisions = [episode for episode in episodes if episode["kind"] == "memory.decision"]
    assert len(decisions) == 1
    assert decisions[0]["references"] == ["mem-prior-deck"]
    assert decisions[0]["metadata"]["recalledMemoryId"] == "mem-prior-deck"
    # The referenced memory is not in the long-term store -> annotated honestly.
    assert decisions[0]["metadata"]["recalledMemoryFound"] is False

    status = json.loads(provider.handle_tool_call("brain_memory", {"action": "status"}))
    assert status["seniority"]["memoryUseDecisionCount"] == 1
    assert status["seniority"]["level"] == "L3 senior"
    assert status["thetaProfile"]["signals"]["memoryUseDecisionCount"] == 1


def test_record_event_rejects_reserved_bookkeeping_kinds(tmp_path):
    provider = BrainMemoryProvider()
    provider.initialize("session-theta-reserved", hermes_home=str(tmp_path), agent_identity="dodo")

    for kind in ("memory.decision", "memory.use"):
        rejected = json.loads(
            provider.handle_tool_call(
                "brain_memory",
                {"action": "record_event", "kind": kind, "content": "smuggled bookkeeping"},
            )
        )
        assert "record_decision" in rejected.get("error", ""), kind

    # Neither L3 minting nor retrievalHitCount pollution happened.
    episodes = provider._read_episodes()
    assert not [e for e in episodes if e["kind"] in ("memory.decision", "memory.use")]
    status = json.loads(provider.handle_tool_call("brain_memory", {"action": "status"}))
    assert status["seniority"]["memoryUseDecisionCount"] == 0
    assert status["seniority"]["retrievalHitCount"] == 0
    assert status["seniority"]["level"] != "L3 senior"


def test_theta_profile_persistence_roundtrip(tmp_path):
    provider = BrainMemoryProvider()
    provider.initialize("session-theta-2", hermes_home=str(tmp_path), agent_identity="dodo")
    provider.handle_tool_call(
        "brain_memory",
        {
            "action": "record_event",
            "kind": "dodo.task.completed",
            "content": "Generated weekly report and uploaded it.",
            "summary": "Weekly report completed.",
        },
    )

    profile = json.loads(provider.handle_tool_call("brain_memory", {"action": "profile"}))
    assert profile["version"] == 1
    assert profile["agentId"] == "dodo"

    db_path = tmp_path / "brain" / "memory.db"
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT agent_id, profile_json FROM brain_theta_profile"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "dodo"
    assert json.loads(rows[0][1])["signals"]["episodeCount"] == profile["signals"]["episodeCount"]

    mirror = json.loads((tmp_path / "brain" / "theta-profile.json").read_text(encoding="utf-8"))
    assert mirror["agentId"] == "dodo"

    # A fresh provider over the same store recomputes a consistent profile.
    second = BrainMemoryProvider()
    second.initialize("session-theta-2", hermes_home=str(tmp_path), agent_identity="dodo")
    again = json.loads(second.handle_tool_call("brain_memory", {"action": "profile"}))
    assert again["signals"]["episodeCount"] >= profile["signals"]["episodeCount"]


def test_consolidate_refreshes_theta_profile(tmp_path):
    provider = BrainMemoryProvider()
    provider.initialize("session-theta-3", hermes_home=str(tmp_path), agent_identity="dodo")
    provider.sync_turn(
        "Slack에서 IR deck 만들어줘",
        "IR deck 생성 완료: http://127.0.0.1:3100/view/deck.html",
        session_id="session-theta-3",
    )
    result = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))
    assert result["promoted"] >= 1

    mirror = json.loads((tmp_path / "brain" / "theta-profile.json").read_text(encoding="utf-8"))
    assert mirror["signals"]["longTermCount"] >= 1
    assert mirror["level"] != "L0 fresh"
