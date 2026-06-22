import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "brain_memory_event.py"


def run_script(*args: str) -> dict:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def run_script_raw(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.live_system_guard_bypass
def test_brain_memory_event_script_records_and_searches(tmp_path):
    hermes_home = str(tmp_path)

    recorded = run_script(
        "--hermes-home",
        hermes_home,
        "--agent-id",
        "hermes",
        "--session-id",
        "zeude-sync",
        "--workspace",
        "ax",
        "--platform",
        "zeude",
        "record",
        "--kind",
        "zeude.skill_sync",
        "--content",
        "Zeude synced the IR deck skill into the sandbox before Slack execution.",
        "--summary",
        "Zeude skill sync completed.",
        "--consolidate",
    )
    assert recorded["recorded"] is True
    assert recorded["consolidation"]["promoted"] >= 1

    status = run_script("--hermes-home", hermes_home, "status")
    assert status["episodeCount"] >= 2
    assert status["longTermCount"] >= 1

    search = run_script("--hermes-home", hermes_home, "search", "--query", "IR deck skill sync")
    assert search["matches"]


@pytest.mark.live_system_guard_bypass
@pytest.mark.parametrize("reserved_kind", ["memory.decision", "memory.use"])
def test_brain_memory_event_script_rejects_reserved_kinds(tmp_path, reserved_kind):
    completed = run_script_raw(
        "--hermes-home",
        str(tmp_path),
        "record",
        "--kind",
        reserved_kind,
        "--content",
        "smuggled bookkeeping event",
        "--consolidate",
    )
    # Clean failure surface: exit 1, error JSON on stderr, nothing recorded.
    assert completed.returncode == 1
    error = json.loads(completed.stderr)
    assert "record_decision" in error["error"]
    assert completed.stdout.strip() == ""


@pytest.mark.live_system_guard_bypass
def test_brain_memory_event_script_profile(tmp_path):
    hermes_home = str(tmp_path)

    run_script(
        "--hermes-home",
        hermes_home,
        "--agent-id",
        "dodo",
        "record",
        "--kind",
        "dodo.task.completed",
        "--content",
        "Weekly report generated and uploaded to file-hub.",
        "--summary",
        "Weekly report completed.",
    )

    profile = run_script("--hermes-home", hermes_home, "--agent-id", "dodo", "profile")
    assert profile["version"] == 1
    assert profile["agentId"] == "dodo"
    assert profile["signals"]["episodeCount"] >= 2
    assert profile["level"].startswith("L")

    status = run_script("--hermes-home", hermes_home, "--agent-id", "dodo", "status")
    assert status["thetaProfile"]["agentId"] == "dodo"
    assert status["seniority"]["retrievalHitCount"] == 0
