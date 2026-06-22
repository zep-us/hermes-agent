#!/usr/bin/env python3
"""Headless Brain memory event ingestion for Hermes runtimes.

This script lets non-interactive surfaces such as Zeude, sandbox bootstrap
scripts, or file-hub upload callbacks write the same episodic life-log used by
the Hermes ``brain`` memory provider.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plugins.memory.brain import BrainMemoryProvider  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record or query Hermes Brain memory events.")
    parser.add_argument("--hermes-home", default="", help="Hermes home directory. Defaults to ~/.hermes.")
    parser.add_argument("--agent-id", default="hermes", help="Agent identity for memory scoping.")
    parser.add_argument("--session-id", default="headless", help="Session id for the event.")
    parser.add_argument("--workspace", default="hermes", help="Workspace name for metadata.")
    parser.add_argument("--platform", default="headless", help="Runtime platform name.")

    subcommands = parser.add_subparsers(dest="command", required=True)

    record = subcommands.add_parser("record", help="Record one episodic event.")
    record.add_argument(
        "--kind",
        required=True,
        help="Event kind, e.g. file_hub.upload. Reserved bookkeeping kinds (memory.decision, memory.use) are rejected.",
    )
    record.add_argument("--content", required=True, help="Event content.")
    record.add_argument("--summary", default="", help="Optional event summary.")
    record.add_argument("--consolidate", action="store_true", help="Run idle consolidation after recording.")
    record.add_argument("--limit", type=int, default=5, help="Top-K consolidation limit.")

    search = subcommands.add_parser("search", help="Search long-term memory.")
    search.add_argument("--query", required=True)
    search.add_argument("--limit", type=int, default=5)

    consolidate = subcommands.add_parser("consolidate", help="Run idle consolidation.")
    consolidate.add_argument("--limit", type=int, default=5)

    subcommands.add_parser("status", help="Print Brain memory status.")

    subcommands.add_parser("profile", help="Print the persisted theta profile.")
    return parser


def init_provider(args: argparse.Namespace) -> BrainMemoryProvider:
    provider = BrainMemoryProvider()
    provider.initialize(
        args.session_id,
        hermes_home=args.hermes_home or str(Path.home() / ".hermes"),
        platform=args.platform,
        agent_identity=args.agent_id,
        agent_workspace=args.workspace,
    )
    return provider


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    provider = init_provider(args)

    if args.command == "record":
        result = json.loads(
            provider.handle_tool_call(
                "brain_memory",
                {
                    "action": "record_event",
                    "kind": args.kind,
                    "content": args.content,
                    "summary": args.summary,
                },
            )
        )
        if result.get("error"):
            # Surface tool errors (e.g. reserved bookkeeping kinds such as
            # memory.decision/memory.use) cleanly: stderr + exit 1, and do not
            # run consolidation on an event that was never recorded.
            print(json.dumps(result, ensure_ascii=False), file=sys.stderr)
            return 1
        if args.consolidate:
            result["consolidation"] = json.loads(
                provider.handle_tool_call(
                    "brain_memory",
                    {"action": "consolidate", "limit": args.limit},
                )
            )
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result.get("recorded") else 1

    if args.command == "search":
        print(
            provider.handle_tool_call(
                "brain_memory",
                {"action": "search", "query": args.query, "limit": args.limit},
            )
        )
        return 0

    if args.command == "consolidate":
        print(provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": args.limit}))
        return 0

    if args.command == "status":
        print(provider.handle_tool_call("brain_memory", {"action": "status"}))
        return 0

    if args.command == "profile":
        print(provider.handle_tool_call("brain_memory", {"action": "profile"}))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
