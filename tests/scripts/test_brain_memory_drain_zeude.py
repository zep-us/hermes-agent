import json

from plugins.memory.brain import BrainMemoryProvider
from scripts.brain_memory_drain_zeude import (
    drain_events,
    event_to_memory_args,
    load_checkpoint,
    save_checkpoint,
    watch_loop,
)


def make_provider(tmp_path):
    provider = BrainMemoryProvider()
    provider.initialize(
        "sbx-test",
        hermes_home=str(tmp_path),
        platform="zeude-drain",
        agent_identity="hermes",
        agent_workspace="ax",
    )
    return provider


def test_event_to_memory_args_preserves_slack_and_file_hub_payload():
    args = event_to_memory_args(
        {
            "id": "evt-1",
            "sandboxId": "sbx-1",
            "tenantId": "T1",
            "ownerUserId": "U1",
            "eventType": "slack.command.completed",
            "commandName": "chat",
            "status": "ok",
            "createdAt": "2026-05-25T00:00:00Z",
            "payload": {
                "channel": "C1",
                "responseText": "IR deck 생성 완료: http://127.0.0.1:3100/view/deck.html",
            },
        }
    )

    assert args["action"] == "record_event"
    assert args["kind"] == "zeude.slack.command.completed"
    assert "http://127.0.0.1:3100/view/deck.html" in args["content"]
    assert "command=chat" in args["summary"]


def test_drain_events_records_once_and_checkpoint_roundtrips(tmp_path):
    provider = make_provider(tmp_path)
    events = [
        {
            "id": "evt-1",
            "sandboxId": "sbx-test",
            "tenantId": "T1",
            "ownerUserId": "U1",
            "eventType": "slack.message.received",
            "createdAt": "2026-05-25T00:00:00Z",
            "payload": {"text": "ir deck 만들어줘"},
        },
        {
            "id": "evt-2",
            "sandboxId": "sbx-test",
            "tenantId": "T1",
            "ownerUserId": "U1",
            "eventType": "slack.command.completed",
            "commandName": "chat",
            "status": "ok",
            "createdAt": "2026-05-25T00:00:01Z",
            "payload": {"responseText": "IR deck 생성 완료"},
        },
    ]
    seen = set()

    first = drain_events(events, provider, seen_ids=seen, limit=10)
    second = drain_events(events, provider, seen_ids=seen, limit=10)

    assert first["recorded"] == 2
    assert second["recorded"] == 0
    assert seen == {"evt-1", "evt-2"}

    save_checkpoint(tmp_path, "sbx-test", seen)
    assert load_checkpoint(tmp_path, "sbx-test") == {"evt-1", "evt-2"}

    status = json.loads(provider.handle_tool_call("brain_memory", {"action": "status"}))
    assert status["episodeCount"] >= 3


def test_watch_loop_polls_until_max_iterations(monkeypatch, tmp_path, capsys):
    provider = make_provider(tmp_path)
    calls = {"count": 0}

    def fake_fetch(_zeude_url, _sandbox_id, *, control_token=""):
        calls["count"] += 1
        return [
            {
                "id": f"evt-{calls['count']}",
                "sandboxId": "sbx-test",
                "tenantId": "T1",
                "ownerUserId": "U1",
                "eventType": "slack.command.completed",
                "createdAt": f"2026-05-25T00:00:0{calls['count']}Z",
                "payload": {"responseText": "IR deck 생성 완료"},
            }
        ]

    monkeypatch.setattr("scripts.brain_memory_drain_zeude.fetch_sandbox_events", fake_fetch)
    args = type("Args", (), {
        "zeude_url": "http://127.0.0.1:3102",
        "sandbox_id": "sbx-test",
        "control_token": "",
        "limit": 10,
        "consolidate": False,
        "no_checkpoint": True,
        "max_iterations": 2,
        "interval_seconds": 1,
    })()

    result = watch_loop(args, provider, tmp_path, set(), sleep=lambda _seconds: None)

    assert result["iterations"] == 2
    assert result["totalRecorded"] == 2
    output_lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["iteration"] for line in output_lines] == [1, 2]
