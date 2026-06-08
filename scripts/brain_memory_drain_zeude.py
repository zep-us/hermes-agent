#!/usr/bin/env python3
"""Drain Zeude sandbox events into Hermes Brain memory."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plugins.memory.brain import BrainMemoryProvider  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Drain Zeude sandbox events into Hermes Brain memory.")
    parser.add_argument("--zeude-url", default="http://127.0.0.1:3102", help="Zeude dashboard base URL.")
    parser.add_argument("--sandbox-id", required=True, help="Sandbox id to drain.")
    parser.add_argument("--control-token", default="", help="Optional AX control-plane bearer token.")
    parser.add_argument("--hermes-home", default="", help="Hermes home directory. Defaults to ~/.hermes.")
    parser.add_argument("--agent-id", default="hermes", help="Agent identity for memory scoping.")
    parser.add_argument("--workspace", default="ax", help="Workspace name for metadata.")
    parser.add_argument("--limit", type=int, default=100, help="Maximum newest events to inspect.")
    parser.add_argument("--consolidate", action="store_true", help="Run consolidation after recording events.")
    parser.add_argument("--no-checkpoint", action="store_true", help="Do not read or update drain checkpoint.")
    parser.add_argument("--watch", action="store_true", help="Keep polling Zeude instead of exiting after one drain.")
    parser.add_argument("--interval-seconds", type=float, default=30.0, help="Polling interval for --watch.")
    parser.add_argument("--max-iterations", type=int, default=0, help="Testing guard for --watch; 0 means forever.")
    return parser


def fetch_sandbox_events(zeude_url: str, sandbox_id: str, *, control_token: str = "") -> list[dict[str, Any]]:
    url = f"{zeude_url.rstrip('/')}/api/sandboxes/{urllib.parse.quote(sandbox_id)}/events"
    request = urllib.request.Request(url)
    if control_token:
        request.add_header("authorization", f"Bearer {control_token}")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Zeude events request failed HTTP {exc.code}") from exc
    events = body.get("events")
    if not isinstance(events, list):
        raise RuntimeError("Zeude events response did not include an events array")
    return [event for event in events if isinstance(event, dict)]


def checkpoint_path(hermes_home: Path) -> Path:
    return hermes_home / "brain" / "zeude-drain-checkpoints.json"


def load_checkpoint(hermes_home: Path, sandbox_id: str) -> set[str]:
    path = checkpoint_path(hermes_home)
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    seen = data.get(sandbox_id, [])
    return {str(item) for item in seen if item}


def save_checkpoint(hermes_home: Path, sandbox_id: str, seen_ids: set[str]) -> None:
    path = checkpoint_path(hermes_home)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, list[str]] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = {
                    str(key): [str(item) for item in value]
                    for key, value in loaded.items()
                    if isinstance(value, list)
                }
        except json.JSONDecodeError:
            data = {}
    data[sandbox_id] = sorted(seen_ids)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def event_to_memory_args(event: dict[str, Any]) -> dict[str, str]:
    event_type = str(event.get("eventType") or event.get("event_type") or "sandbox.event")
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
    command_name = event.get("commandName") or event.get("command_name")
    status = event.get("status")
    created_at = event.get("createdAt") or event.get("created_at")
    summary_bits = [event_type]
    if command_name:
        summary_bits.append(f"command={command_name}")
    if status:
        summary_bits.append(f"status={status}")
    summary = " ".join(summary_bits)
    content = "\n".join(
        [
            f"Zeude sandbox event: {event_type}",
            f"Sandbox: {event.get('sandboxId') or event.get('sandbox_id') or 'unknown'}",
            f"Tenant: {event.get('tenantId') or event.get('tenant_id') or 'unknown'}",
            f"Owner: {event.get('ownerUserId') or event.get('owner_user_id') or 'unknown'}",
            f"Command: {command_name or 'n/a'}",
            f"Status: {status or 'n/a'}",
            f"Created at: {created_at or 'unknown'}",
            f"Payload: {json.dumps(payload, ensure_ascii=False, sort_keys=True)}",
        ]
    )
    return {
        "action": "record_event",
        "kind": f"zeude.{event_type}",
        "content": content,
        "summary": summary,
    }


def init_provider(args: argparse.Namespace, hermes_home: Path) -> BrainMemoryProvider:
    provider = BrainMemoryProvider()
    provider.initialize(
        args.sandbox_id,
        hermes_home=str(hermes_home),
        platform="zeude-drain",
        agent_identity=args.agent_id,
        agent_workspace=args.workspace,
    )
    return provider


def drain_events(
    events: list[dict[str, Any]],
    provider: BrainMemoryProvider,
    *,
    seen_ids: set[str],
    limit: int,
) -> dict[str, Any]:
    recorded_ids: list[str] = []
    inspected = 0
    for event in sorted(events[: max(1, limit)], key=lambda item: str(item.get("createdAt") or item.get("created_at") or "")):
        event_id = str(event.get("id") or "")
        if not event_id or event_id in seen_ids:
            continue
        inspected += 1
        result = json.loads(provider.handle_tool_call("brain_memory", event_to_memory_args(event)))
        if result.get("recorded"):
            seen_ids.add(event_id)
            recorded_ids.append(event_id)
    return {
        "inspected": inspected,
        "recorded": len(recorded_ids),
        "recordedIds": recorded_ids,
    }


def drain_once(args: argparse.Namespace, provider: BrainMemoryProvider, hermes_home: Path, seen: set[str]) -> dict[str, Any]:
    events = fetch_sandbox_events(args.zeude_url, args.sandbox_id, control_token=args.control_token)
    result = drain_events(events, provider, seen_ids=seen, limit=args.limit)
    if args.consolidate and result["recorded"]:
        result["consolidation"] = json.loads(
            provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": 5})
        )
    if not args.no_checkpoint:
        save_checkpoint(hermes_home, args.sandbox_id, seen)
    return result


def watch_loop(
    args: argparse.Namespace,
    provider: BrainMemoryProvider,
    hermes_home: Path,
    seen: set[str],
    *,
    sleep=time.sleep,
) -> dict[str, Any]:
    iterations = 0
    total_recorded = 0
    last_result: dict[str, Any] | None = None
    while True:
        iterations += 1
        last_result = drain_once(args, provider, hermes_home, seen)
        total_recorded += int(last_result.get("recorded") or 0)
        print(json.dumps({
            "iteration": iterations,
            **last_result,
            "totalRecorded": total_recorded,
        }, ensure_ascii=False), flush=True)
        if args.max_iterations and iterations >= args.max_iterations:
            break
        sleep(max(1.0, float(args.interval_seconds)))
    return {
        "iterations": iterations,
        "totalRecorded": total_recorded,
        "lastResult": last_result or {},
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    hermes_home = Path(args.hermes_home or Path.home() / ".hermes")
    provider = init_provider(args, hermes_home)
    seen = set() if args.no_checkpoint else load_checkpoint(hermes_home, args.sandbox_id)
    if args.watch:
        watch_loop(args, provider, hermes_home, seen)
        return 0
    result = drain_once(args, provider, hermes_home, seen)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
