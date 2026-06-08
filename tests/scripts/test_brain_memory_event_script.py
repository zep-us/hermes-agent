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
