#!/usr/bin/env python3
"""Launch reproducible B200 LoRA jobs for LongMemEval-S.

The script keeps the Qwen/Nemotron LongMemEval experiment restartable: it
checks sanitized local SFT data, uploads the fixed trainer plus data to B200,
and starts training or serving inside named tmux sessions.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "environments" / "benchmarks" / "evals" / "longmemeval-s"
DEFAULT_EVIDENCE_DATA = EVAL_DIR / "distill-gpt55-v20-correct482-evidence1500-chatml.jsonl"
DEFAULT_SELECTOR_DATA = EVAL_DIR / "distill-gpt55-v20-candidate-selector482-chatml.jsonl"
DEFAULT_TRAINER = REPO_ROOT / "scripts" / "longmemeval_s_train_lora.py"
LEAKAGE_RE = re.compile(
    r"answer_(?:[0-9a-f]{8}|ultrachat_[0-9]|sharegpt_[0-9])|has_answer|hasAnswer"
)


def _default_ssl_context() -> ssl.SSLContext | None:
    try:
        import certifi  # type: ignore
    except Exception:
        return None
    return ssl.create_default_context(cafile=certifi.where())


SSL_CONTEXT = _default_ssl_context()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Upload/start B200 LongMemEval-S LoRA jobs.")
    parser.add_argument(
        "action",
        choices=[
            "preflight",
            "upload",
            "train",
            "serve",
            "status",
            "diagnose",
            "wait-ready",
            "wait-and-train",
            "commands",
            "pipeline-plan",
            "all",
        ],
        help=(
            "'all' runs preflight, upload, and train; 'commands' prints local eval commands; "
            "'diagnose' checks local connectivity without requiring SSH success."
        ),
    )
    parser.add_argument("--host", default="59.150.35.1")
    parser.add_argument("--port", type=int, default=47801)
    parser.add_argument("--user", default="zep_jaeg")
    parser.add_argument("--key", default=str(Path.home() / "zep/b200/ZEP-DAY1_key"))
    parser.add_argument("--remote-dir", default="/NHNHOME/WORKSPACE/0426030053_A/longmemeval_distill")
    parser.add_argument(
        "--remote-train-python",
        default="/NHNHOME/WORKSPACE/0426030053_A/venv-train-longmemeval-clean/bin/python",
    )
    parser.add_argument("--remote-vllm-bin", default="/NHNHOME/WORKSPACE/0426030053_A/venv/bin/vllm")
    parser.add_argument("--hf-home", default="/NHNHOME/WORKSPACE/0426030053_A/hf-cache")
    parser.add_argument("--trainer", default=str(DEFAULT_TRAINER))
    parser.add_argument(
        "--train-data",
        default=str(DEFAULT_EVIDENCE_DATA),
        help="SFT JSONL path or alias: evidence1500, candidate-selector.",
    )
    parser.add_argument(
        "--extra-upload",
        action="append",
        default=[],
        help="Additional local file to upload. May be repeated.",
    )
    parser.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B")
    parser.add_argument("--gpu", default="7")
    parser.add_argument("--run-id", default="", help="Defaults to timestamped qwen35b-longmem-v2.")
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--prompt-head-tokens", type=int, default=192)
    parser.add_argument("--max-examples", type=int, default=482)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--serve-port", type=int, default=49013)
    parser.add_argument("--served-model-name", default="", help="Defaults to qwen35b-longmem-<run-id>.")
    parser.add_argument("--adapter-dir", default="", help="Remote LoRA adapter path for serve.")
    parser.add_argument("--data", default=str(REPO_ROOT / "data" / "longmemeval_s_cleaned.json"))
    parser.add_argument("--eval-dir", default=str(EVAL_DIR))
    parser.add_argument(
        "--memory-root",
        default=str(EVAL_DIR / "full-b200-dodo-v27-memory"),
        help="Existing per-question Brain store to reuse during eval.",
    )
    parser.add_argument(
        "--hard-multi-id-file",
        default=str(EVAL_DIR / "full-b200-dodo-v27-retry-full-24.ids"),
    )
    parser.add_argument(
        "--hard-temporal-id-file",
        default=str(EVAL_DIR / "full-b200-dodo-v28-mapreduce-temporal-24.ids"),
    )
    parser.add_argument("--reader-api-key-env", default="LOCAL_VLLM_API_KEY")
    parser.add_argument("--judge-api-key-env", default="B200_LITELLM_API_KEY")
    parser.add_argument("--local-reader-base-url", default="")
    parser.add_argument("--local-judge-base-url", default="http://127.0.0.1:48080/v1")
    parser.add_argument("--judge-model", default="Qwen/Qwen3.5-35B-A3B")
    parser.add_argument("--judge-model-label", default="qwen35b")
    parser.add_argument("--nemotron-judge-model", default="Nemotron-Super-120B-NVFP4")
    parser.add_argument("--nemotron-judge-model-label", default="nemotron")
    parser.add_argument(
        "--candidate",
        action="append",
        default=None,
        metavar="LABEL=PATH",
        help="Candidate hypothesis file for selector evaluation. May be repeated.",
    )
    parser.add_argument("--ssh-retries", type=int, default=1)
    parser.add_argument("--ssh-retry-sleep", type=float, default=15.0)
    parser.add_argument("--vpn-service", default="VPN")
    parser.add_argument("--cloudflare-base-url", default="https://litellm.dodolabs.ai/v1")
    parser.add_argument(
        "--cloudflare-api-key-file",
        default=str(Path.home() / ".cache" / "b200cf" / "litellm_key"),
    )
    parser.add_argument("--diagnose-timeout", type=float, default=8.0)
    parser.add_argument(
        "--wait-timeout-seconds",
        type=float,
        default=3600.0,
        help="Maximum wall time for wait-ready; use 0 for a single readiness check.",
    )
    parser.add_argument("--wait-interval-seconds", type=float, default=30.0)
    parser.add_argument(
        "--require-cloudflare",
        action="store_true",
        help="For wait-ready, require public LiteLLM as well as B200 SSH.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def shell_quote(value: Any) -> str:
    return shlex.quote(str(value))


def resolve_run_id(raw: str) -> str:
    if raw:
        return raw
    return "qwen35b-longmem-v2-" + time.strftime("%Y%m%d-%H%M%S")


def resolve_train_data(value: str) -> Path:
    aliases = {
        "evidence1500": DEFAULT_EVIDENCE_DATA,
        "candidate-selector": DEFAULT_SELECTOR_DATA,
        "selector": DEFAULT_SELECTOR_DATA,
    }
    return aliases.get(value, Path(value)).resolve()


def local_upload_files(args: argparse.Namespace) -> List[Path]:
    files = [
        Path(args.trainer).resolve(),
        resolve_train_data(args.train_data),
    ]
    for extra in args.extra_upload:
        files.append(Path(extra).resolve())
    return files


def assert_files_ready(paths: Sequence[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files: " + ", ".join(missing))
    for path in paths:
        if path.suffix == ".jsonl":
            match = LEAKAGE_RE.search(path.read_text(encoding="utf-8"))
            if match:
                raise RuntimeError(f"Potential leakage marker {match.group(0)!r} found in {path}")


def ssh_base(args: argparse.Namespace) -> List[str]:
    return [
        "ssh",
        "-i",
        args.key,
        "-p",
        str(args.port),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        f"{args.user}@{args.host}",
    ]


def scp_base(args: argparse.Namespace) -> List[str]:
    return ["scp", "-i", args.key, "-P", str(args.port)]


def run_command(command: Sequence[str], *, dry_run: bool) -> subprocess.CompletedProcess[str] | None:
    if dry_run:
        print(json.dumps({"dry_run": list(command)}, ensure_ascii=False))
        return None
    return subprocess.run(command, check=True, text=True)


def wait_for_ssh(args: argparse.Namespace) -> None:
    attempts = max(1, int(args.ssh_retries))
    last_error = ""
    for attempt in range(1, attempts + 1):
        completed = subprocess.run(
            [*ssh_base(args), "echo ok"],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode == 0:
            return
        last_error = (completed.stderr or completed.stdout or "").strip()
        if attempt < attempts:
            time.sleep(max(0.0, float(args.ssh_retry_sleep)))
    raise RuntimeError(f"B200 SSH unavailable after {attempts} attempts: {last_error}")


def _run_probe(command: Sequence[str], *, timeout: float) -> Dict[str, Any]:
    def trim(value: str) -> str:
        text = str(value or "").strip()
        if len(text) <= 1200:
            return text
        return text[:1200] + "...<truncated>"

    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            check=False,
            timeout=max(0.1, float(timeout)),
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "error": f"timeout after {timeout:g}s",
            "stdout": trim(exc.stdout) if isinstance(exc.stdout, str) else "",
            "stderr": trim(exc.stderr) if isinstance(exc.stderr, str) else "",
        }
    except OSError as exc:
        return {"ok": False, "error": str(exc), "stdout": "", "stderr": ""}
    return {
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout": trim(completed.stdout or ""),
        "stderr": trim(completed.stderr or ""),
    }


def _first_line(text: str) -> str:
    for line in str(text or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def vpn_probe(args: argparse.Namespace) -> Dict[str, Any]:
    result = _run_probe(
        ["scutil", "--nc", "status", args.vpn_service],
        timeout=min(float(args.diagnose_timeout), 5.0),
    )
    status = _first_line(result.get("stdout", ""))
    result["stdout"] = status
    return {
        **result,
        "service": args.vpn_service,
        "status": status or "unknown",
        "connected": status == "Connected",
    }


def route_probe(args: argparse.Namespace) -> Dict[str, Any]:
    result = _run_probe(
        ["route", "-n", "get", args.host],
        timeout=min(float(args.diagnose_timeout), 5.0),
    )
    stdout = str(result.get("stdout") or "")
    interface = ""
    gateway = ""
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("interface:"):
            interface = stripped.split(":", 1)[1].strip()
        if stripped.startswith("gateway:"):
            gateway = stripped.split(":", 1)[1].strip()
    return {**result, "host": args.host, "interface": interface, "gateway": gateway}


def ssh_banner_probe(args: argparse.Namespace) -> Dict[str, Any]:
    started = time.monotonic()
    sock: socket.socket | None = None
    try:
        sock = socket.create_connection(
            (args.host, int(args.port)),
            timeout=max(0.1, float(args.diagnose_timeout)),
        )
        sock.settimeout(max(0.1, float(args.diagnose_timeout)))
        banner = sock.recv(200).decode("utf-8", errors="replace").strip()
        return {
            "ok": banner.startswith("SSH-"),
            "host": args.host,
            "port": int(args.port),
            "phase": "banner",
            "elapsedSeconds": round(time.monotonic() - started, 3),
            "banner": banner[:80],
        }
    except socket.timeout as exc:
        return {
            "ok": False,
            "host": args.host,
            "port": int(args.port),
            "phase": "timeout",
            "elapsedSeconds": round(time.monotonic() - started, 3),
            "error": str(exc) or "timed out",
        }
    except OSError as exc:
        return {
            "ok": False,
            "host": args.host,
            "port": int(args.port),
            "phase": "connect",
            "elapsedSeconds": round(time.monotonic() - started, 3),
            "error": str(exc),
        }
    finally:
        if sock is not None:
            sock.close()


def _read_secret_file(path: str) -> str:
    if not path:
        return ""
    secret_path = Path(path).expanduser()
    if not secret_path.exists():
        return ""
    return secret_path.read_text(encoding="utf-8").strip()


def models_probe(base_url: str, *, api_key: str, timeout: float) -> Dict[str, Any]:
    if not base_url:
        return {"ok": False, "baseUrl": base_url, "error": "base URL is empty"}
    url = f"{base_url.rstrip('/')}/models"
    headers = {"user-agent": "hermes-brain/1.0"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(
            request,
            timeout=max(0.1, float(timeout)),
            context=SSL_CONTEXT,
        ) as response:
            body = response.read().decode("utf-8", errors="replace")
            data = json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {
            "ok": False,
            "baseUrl": base_url,
            "status": exc.code,
            "error": body.strip()[:200],
        }
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "baseUrl": base_url, "error": str(exc)}
    model_ids = [
        str(item.get("id"))
        for item in data.get("data", [])
        if isinstance(item, dict) and item.get("id")
    ]
    expected = ["Qwen/Qwen3.5-35B-A3B", "Nemotron-Super-120B-NVFP4", "BAAI/bge-m3"]
    return {
        "ok": True,
        "baseUrl": base_url,
        "status": 200,
        "modelCount": len(model_ids),
        "expectedModels": {model: model in model_ids for model in expected},
    }


def diagnose(args: argparse.Namespace, run_id: str) -> Dict[str, Any]:
    api_key = _read_secret_file(args.cloudflare_api_key_file)
    checks = {
        "vpn": vpn_probe(args),
        "route": route_probe(args),
        "sshBanner": ssh_banner_probe(args),
        "localLiteLLM": models_probe(
            "http://127.0.0.1:48080/v1",
            api_key=api_key,
            timeout=min(float(args.diagnose_timeout), 5.0),
        ),
        "cloudflareLiteLLM": models_probe(
            args.cloudflare_base_url,
            api_key=api_key,
            timeout=float(args.diagnose_timeout),
        ),
    }
    blocking: List[str] = []
    next_actions: List[str] = []
    if checks["vpn"].get("connected") is False:
        blocking.append("vpn_disconnected")
        next_actions.append(
            f"Reconnect FortiClient VPN until `scutil --nc status {shell_quote(args.vpn_service)}` reports Connected."
        )
    if not checks["sshBanner"].get("ok"):
        blocking.append("b200_ssh_banner_unavailable")
        next_actions.append(
            f"Verify B200 sshd/NAT for {args.host}:{int(args.port)} from the NHN console."
        )
    if not checks["cloudflareLiteLLM"].get("ok"):
        blocking.append("cloudflare_litellm_unavailable")
        next_actions.append(
            "On B200, restart the Cloudflare tunnel: "
            "tmux new-session -d -s cftunnel '$HOME/bin/cloudflared tunnel --config $HOME/.cloudflared/config.yml run'"
        )
    if checks["sshBanner"].get("ok"):
        next_actions.append(
            shell_command(
                [
                    "python3",
                    "scripts/longmemeval_s_b200_lora_job.py",
                    "all",
                    "--run-id",
                    f"{run_id}-reader",
                    "--train-data",
                    "evidence1500",
                    "--ssh-retries",
                    "12",
                ]
            )
        )
    return {
        "run_id": run_id,
        "checks": checks,
        "canTrainOnB200": bool(checks["sshBanner"].get("ok")),
        "canUsePublicLiteLLM": bool(checks["cloudflareLiteLLM"].get("ok")),
        "blocking": blocking,
        "nextActions": next_actions,
    }


def _is_ready(snapshot: Dict[str, Any], *, require_cloudflare: bool) -> bool:
    if not snapshot.get("canTrainOnB200"):
        return False
    if require_cloudflare and not snapshot.get("canUsePublicLiteLLM"):
        return False
    return True


def wait_ready(args: argparse.Namespace, run_id: str) -> Dict[str, Any]:
    timeout = max(0.0, float(args.wait_timeout_seconds))
    interval = max(1.0, float(args.wait_interval_seconds))
    require_cloudflare = bool(args.require_cloudflare)
    started = time.monotonic()
    deadline = started + timeout
    attempts = 0
    last_snapshot: Dict[str, Any] = {}

    while True:
        attempts += 1
        last_snapshot = diagnose(args, run_id)
        ready = _is_ready(last_snapshot, require_cloudflare=require_cloudflare)
        progress = {
            "attempt": attempts,
            "elapsedSeconds": round(time.monotonic() - started, 3),
            "ready": ready,
            "blocking": last_snapshot.get("blocking", []),
        }
        print(json.dumps(progress, ensure_ascii=False), file=sys.stderr, flush=True)
        if ready:
            return {
                **last_snapshot,
                "ready": True,
                "attempts": attempts,
                "elapsedSeconds": progress["elapsedSeconds"],
                "requireCloudflare": require_cloudflare,
            }
        if timeout <= 0 or time.monotonic() >= deadline:
            return {
                **last_snapshot,
                "ready": False,
                "attempts": attempts,
                "elapsedSeconds": round(time.monotonic() - started, 3),
                "requireCloudflare": require_cloudflare,
                "timedOut": timeout > 0,
            }
        time.sleep(min(interval, max(0.0, deadline - time.monotonic())))


def remote_output_dir(args: argparse.Namespace, run_id: str) -> str:
    return f"{args.remote_dir.rstrip('/')}/{run_id}"


def remote_train_shell(args: argparse.Namespace, run_id: str) -> str:
    data_path = f"{args.remote_dir.rstrip('/')}/{resolve_train_data(args.train_data).name}"
    output_dir = remote_output_dir(args, run_id)
    parts = [
        f"CUDA_VISIBLE_DEVICES={shell_quote(args.gpu)}",
        f"HF_HOME={shell_quote(args.hf_home)}",
        shell_quote(args.remote_train_python),
        "longmemeval_s_train_lora.py",
        "--data",
        shell_quote(data_path),
        "--output-dir",
        shell_quote(output_dir),
        "--model",
        shell_quote(args.model),
        "--max-seq-len",
        str(int(args.max_seq_len)),
        "--prompt-head-tokens",
        str(int(args.prompt_head_tokens)),
        "--max-examples",
        str(int(args.max_examples)),
        "--max-steps",
        str(int(args.max_steps)),
        "--grad-accum",
        str(int(args.grad_accum)),
        "--lora-r",
        str(int(args.lora_r)),
        "--lora-alpha",
        str(int(args.lora_alpha)),
        "--lr",
        str(float(args.lr)),
    ]
    return " ".join(parts)


def remote_serve_shell(args: argparse.Namespace, run_id: str) -> str:
    adapter_dir = args.adapter_dir or remote_output_dir(args, run_id)
    served_name = args.served_model_name or f"qwen35b-longmem-{run_id}"
    lora_module = f"{served_name}={adapter_dir}"
    parts = [
        f"CUDA_VISIBLE_DEVICES={shell_quote(args.gpu)}",
        f"HF_HOME={shell_quote(args.hf_home)}",
        shell_quote(args.remote_vllm_bin),
        "serve",
        shell_quote(args.model),
        "--port",
        str(int(args.serve_port)),
        "--host",
        "0.0.0.0",
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.85",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "8",
        "--enable-prefix-caching",
        "--enable-lora",
        "--lora-modules",
        shell_quote(lora_module),
        "--served-model-name",
        shell_quote(served_name),
    ]
    return " ".join(parts)


def served_model_name(args: argparse.Namespace, run_id: str) -> str:
    return args.served_model_name or f"qwen35b-longmem-{run_id}"


def local_reader_base_url(args: argparse.Namespace) -> str:
    return args.local_reader_base_url or f"http://127.0.0.1:{int(args.serve_port)}/v1"


def selector_candidates(args: argparse.Namespace) -> List[str]:
    if args.candidate:
        return list(args.candidate)
    return [
        f"v27={EVAL_DIR / 'full-b200-dodo-v27-hypotheses.jsonl'}",
        f"v31={EVAL_DIR / 'full-b200-dodo-v31-mapreduce-recall-repair-hypotheses.jsonl'}",
        f"v33={EVAL_DIR / 'full-b200-dodo-v33-router-v27single-v31multi-temporal-hypotheses.jsonl'}",
    ]


def shell_command(parts: Sequence[Any], *, env: Dict[str, str] | None = None) -> str:
    prefix = ""
    if env:
        prefix = " ".join(f"{key}={shell_quote(value)}" for key, value in env.items()) + " "
    return prefix + " ".join(shell_quote(part) for part in parts)


def _script_command(args: argparse.Namespace, action: str, *, run_id: str, train_data: str) -> str:
    parts: List[Any] = [
        "python3",
        "scripts/longmemeval_s_b200_lora_job.py",
        action,
        "--run-id",
        run_id,
        "--train-data",
        train_data,
        "--model",
        args.model,
        "--gpu",
        args.gpu,
        "--serve-port",
        str(int(args.serve_port)),
        "--ssh-retries",
        str(int(args.ssh_retries)),
    ]
    if action == "serve":
        parts.extend(["--served-model-name", f"qwen35b-longmem-{run_id}"])
    return shell_command(parts)


def _wait_ready_command(args: argparse.Namespace, *, run_id: str, require_cloudflare: bool) -> str:
    parts: List[Any] = [
        "python3",
        "scripts/longmemeval_s_b200_lora_job.py",
        "wait-ready",
        "--run-id",
        run_id,
        "--host",
        args.host,
        "--port",
        str(int(args.port)),
        "--user",
        args.user,
        "--key",
        args.key,
        "--vpn-service",
        args.vpn_service,
        "--cloudflare-base-url",
        args.cloudflare_base_url,
        "--cloudflare-api-key-file",
        args.cloudflare_api_key_file,
        "--diagnose-timeout",
        str(float(args.diagnose_timeout)),
        "--wait-timeout-seconds",
        str(float(args.wait_timeout_seconds)),
        "--wait-interval-seconds",
        str(float(args.wait_interval_seconds)),
    ]
    if require_cloudflare:
        parts.append("--require-cloudflare")
    return shell_command(parts)


def _with_route(args: argparse.Namespace, *, train_data: str, served_model_name: str) -> argparse.Namespace:
    values = dict(vars(args))
    values["train_data"] = train_data
    values["served_model_name"] = served_model_name
    return argparse.Namespace(**values)


def eval_commands(args: argparse.Namespace, run_id: str) -> Dict[str, str]:
    eval_dir = Path(args.eval_dir)
    hard_multi_output = eval_dir / f"{run_id}-hard-multi24.jsonl"
    hard_temporal_output = eval_dir / f"{run_id}-hard-temporal24.jsonl"
    full_output = eval_dir / f"{run_id}-full500.jsonl"
    selector_full_output = eval_dir / f"{run_id}-selector-full500.jsonl"
    reader_env = {args.reader_api_key_env: "local"}
    tunnel = shell_command(
        [
            "ssh",
            "-i",
            args.key,
            "-p",
            str(args.port),
            "-N",
            "-L",
            f"{int(args.serve_port)}:127.0.0.1:{int(args.serve_port)}",
            "-L",
            "48080:127.0.0.1:48080",
            f"{args.user}@{args.host}",
        ]
    )

    def benchmark(output: Path, id_file: str | None) -> str:
        parts: List[Any] = [
            "python3",
            "scripts/longmemeval_s_benchmark.py",
            "--data",
            args.data,
            "--output",
            str(output),
            "--hermes-home-root",
            args.memory_root,
            "--skip-ingest",
            "--reuse-memory",
            "--reader",
            "openai-hybrid",
            "--reader-model",
            served_model_name(args, run_id),
            "--reader-base-url",
            local_reader_base_url(args),
            "--reader-api-key-env",
            args.reader_api_key_env,
            "--reader-timeout",
            "120",
            "--reader-max-tokens",
            "220",
            "--api-max-retries",
            "2",
            "--top-k",
            "40",
            "--query-mode",
            "expanded",
            "--tier-policy",
            "short-first",
            "--context-mode",
            "windows",
            "--snippets-per-memory",
            "8",
            "--window-lines",
            "2",
        ]
        if id_file:
            parts.extend(["--question-id-file", id_file])
        return shell_command(parts, env=reader_env)

    def judge(hypotheses: Path, *, model: str, model_label: str) -> str:
        return shell_command(
            [
                "python3",
                "scripts/longmemeval_s_judge.py",
                str(hypotheses),
                args.data,
                "--metric-model",
                model,
                "--metric-model-label",
                model_label,
                "--metric-base-url",
                args.local_judge_base_url,
                "--metric-api-key-env",
                args.judge_api_key_env,
                "--timeout",
                "90",
                "--api-max-retries",
                "2",
            ]
        )

    def gate(hypotheses: Path, *, model_label: str, min_count: int, threshold: float) -> str:
        return shell_command(
            [
                "python3",
                "scripts/longmemeval_s_score_gate.py",
                "--hypotheses",
                str(hypotheses),
                "--eval-results",
                f"{hypotheses}.eval-results-{model_label}",
                "--references",
                args.data,
                "--threshold",
                str(float(threshold)),
                "--min-count",
                str(int(min_count)),
                "--scan",
                str(resolve_train_data(args.train_data)),
            ]
        )

    def selector(output: Path) -> str:
        parts: List[Any] = [
            "python3",
            "scripts/longmemeval_s_select_candidates.py",
            "--data",
            args.data,
            "--output",
            str(output),
            "--model",
            served_model_name(args, run_id),
            "--base-url",
            local_reader_base_url(args),
            "--api-key-env",
            args.reader_api_key_env,
            "--timeout",
            "120",
            "--max-tokens",
            "128",
            "--api-max-retries",
            "2",
        ]
        for candidate in selector_candidates(args):
            parts.extend(["--candidate", candidate])
        return shell_command(parts, env=reader_env)

    return {
        "open_tunnel": tunnel,
        "run_hard_multi24": benchmark(hard_multi_output, args.hard_multi_id_file),
        "judge_hard_multi24": judge(
            hard_multi_output,
            model=args.judge_model,
            model_label=args.judge_model_label,
        ),
        "gate_hard_multi24": gate(
            hard_multi_output,
            model_label=args.judge_model_label,
            min_count=24,
            threshold=0.95,
        ),
        "judge_nemotron_hard_multi24": judge(
            hard_multi_output,
            model=args.nemotron_judge_model,
            model_label=args.nemotron_judge_model_label,
        ),
        "gate_nemotron_hard_multi24": gate(
            hard_multi_output,
            model_label=args.nemotron_judge_model_label,
            min_count=24,
            threshold=0.95,
        ),
        "run_hard_temporal24": benchmark(hard_temporal_output, args.hard_temporal_id_file),
        "judge_hard_temporal24": judge(
            hard_temporal_output,
            model=args.judge_model,
            model_label=args.judge_model_label,
        ),
        "gate_hard_temporal24": gate(
            hard_temporal_output,
            model_label=args.judge_model_label,
            min_count=24,
            threshold=0.95,
        ),
        "judge_nemotron_hard_temporal24": judge(
            hard_temporal_output,
            model=args.nemotron_judge_model,
            model_label=args.nemotron_judge_model_label,
        ),
        "gate_nemotron_hard_temporal24": gate(
            hard_temporal_output,
            model_label=args.nemotron_judge_model_label,
            min_count=24,
            threshold=0.95,
        ),
        "run_full500": benchmark(full_output, None),
        "judge_full500": judge(
            full_output,
            model=args.judge_model,
            model_label=args.judge_model_label,
        ),
        "gate_full500": gate(
            full_output,
            model_label=args.judge_model_label,
            min_count=500,
            threshold=0.95,
        ),
        "judge_nemotron_full500": judge(
            full_output,
            model=args.nemotron_judge_model,
            model_label=args.nemotron_judge_model_label,
        ),
        "gate_nemotron_full500": gate(
            full_output,
            model_label=args.nemotron_judge_model_label,
            min_count=500,
            threshold=0.95,
        ),
        "run_selector_full500": selector(selector_full_output),
        "judge_selector_full500": judge(
            selector_full_output,
            model=args.judge_model,
            model_label=args.judge_model_label,
        ),
        "gate_selector_full500": gate(
            selector_full_output,
            model_label=args.judge_model_label,
            min_count=500,
            threshold=0.95,
        ),
        "judge_nemotron_selector_full500": judge(
            selector_full_output,
            model=args.nemotron_judge_model,
            model_label=args.nemotron_judge_model_label,
        ),
        "gate_nemotron_selector_full500": gate(
            selector_full_output,
            model_label=args.nemotron_judge_model_label,
            min_count=500,
            threshold=0.95,
        ),
    }


def pipeline_plan(args: argparse.Namespace, run_id: str) -> Dict[str, Any]:
    routes = {
        "reader_evidence1500": {
            "run_id": f"{run_id}-reader",
            "train_data": "evidence1500",
        },
        "candidate_selector": {
            "run_id": f"{run_id}-selector",
            "train_data": "candidate-selector",
        },
    }
    planned: Dict[str, Any] = {
        "run_id": run_id,
        "routes": {},
        "order": [
            "wait_ready_train",
            "train",
            "serve",
            "open_tunnel",
            "run_hard_multi24",
            "wait_ready_judge",
            "judge_hard_multi24",
            "gate_hard_multi24",
            "judge_nemotron_hard_multi24",
            "gate_nemotron_hard_multi24",
            "run_hard_temporal24",
            "judge_hard_temporal24",
            "gate_hard_temporal24",
            "judge_nemotron_hard_temporal24",
            "gate_nemotron_hard_temporal24",
            "run_full500",
            "judge_full500",
            "gate_full500",
            "judge_nemotron_full500",
            "gate_nemotron_full500",
            "run_selector_full500",
            "judge_selector_full500",
            "gate_selector_full500",
            "judge_nemotron_selector_full500",
            "gate_nemotron_selector_full500",
        ],
    }
    for route_name, route in routes.items():
        route_run_id = str(route["run_id"])
        train_data = str(route["train_data"])
        served_name = f"qwen35b-longmem-{route_run_id}"
        route_args = _with_route(
            args,
            train_data=train_data,
            served_model_name=served_name,
        )
        commands = eval_commands(route_args, route_run_id)
        planned["routes"][route_name] = {
            "run_id": route_run_id,
            "train_data": train_data,
            "served_model_name": served_name,
            "wait_ready_train": _wait_ready_command(
                args,
                run_id=route_run_id,
                require_cloudflare=False,
            ),
            "train": _script_command(args, "all", run_id=route_run_id, train_data=train_data),
            "serve": _script_command(args, "serve", run_id=route_run_id, train_data=train_data),
            "wait_ready_judge": _wait_ready_command(
                args,
                run_id=route_run_id,
                require_cloudflare=True,
            ),
            **commands,
        }
    return planned


def start_remote_tmux(
    args: argparse.Namespace,
    *,
    session: str,
    shell: str,
    latest_key: str,
) -> None:
    log_path = f"{args.remote_dir.rstrip('/')}/{session}.log"
    wrapped = f"{shell} 2>&1 | tee -a {shell_quote(log_path)}"
    remote = (
        f"mkdir -p {shell_quote(args.remote_dir)} && "
        f"cd {shell_quote(args.remote_dir)} && "
        f"tmux new-session -d -s {shell_quote(session)} {shell_quote(wrapped)} && "
        f"printf '%s\\n' {shell_quote(session)} > {shell_quote(args.remote_dir + '/' + latest_key)}"
    )
    run_command([*ssh_base(args), remote], dry_run=args.dry_run)


def upload(args: argparse.Namespace) -> None:
    files = local_upload_files(args)
    assert_files_ready(files)
    run_command([*ssh_base(args), f"mkdir -p {shell_quote(args.remote_dir)}"], dry_run=args.dry_run)
    run_command(
        [*scp_base(args), *[str(path) for path in files], f"{args.user}@{args.host}:{args.remote_dir}/"],
        dry_run=args.dry_run,
    )


def status(args: argparse.Namespace) -> None:
    remote = (
        f"cd {shell_quote(args.remote_dir)} 2>/dev/null || exit 0; "
        "printf 'latest train: '; cat latest_train_session.txt 2>/dev/null || true; "
        "printf 'latest serve: '; cat latest_serve_session.txt 2>/dev/null || true; "
        "tmux ls 2>/dev/null || true"
    )
    run_command([*ssh_base(args), remote], dry_run=args.dry_run)


def wait_and_train(args: argparse.Namespace, run_id: str) -> Dict[str, Any]:
    files = local_upload_files(args)
    assert_files_ready(files)
    ready = wait_ready(args, run_id)
    if not ready.get("ready"):
        return {**summarize(args, run_id), "ready": ready, "started": False}

    upload(args)
    session = f"train-{run_id}"
    start_remote_tmux(
        args,
        session=session,
        shell=remote_train_shell(args, run_id),
        latest_key="latest_train_session.txt",
    )
    return {
        **summarize(args, run_id),
        "ready": ready,
        "started": True,
        "train_session": session,
    }


def summarize(args: argparse.Namespace, run_id: str) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "remote_dir": args.remote_dir,
        "output_dir": remote_output_dir(args, run_id),
        "train_data": str(resolve_train_data(args.train_data)),
        "model": args.model,
        "gpu": args.gpu,
        "dry_run": bool(args.dry_run),
    }


def main() -> None:
    args = build_parser().parse_args()
    run_id = resolve_run_id(args.run_id)
    if args.action in {"preflight", "upload", "all"}:
        assert_files_ready(local_upload_files(args))
    if args.action in {"preflight", "upload", "train", "serve", "status", "all"} and not args.dry_run:
        wait_for_ssh(args)

    if args.action == "preflight":
        print(json.dumps({**summarize(args, run_id), "ssh": "ok"}, indent=2))
        return
    if args.action in {"upload", "all"}:
        upload(args)
    if args.action in {"train", "all"}:
        session = f"train-{run_id}"
        start_remote_tmux(
            args,
            session=session,
            shell=remote_train_shell(args, run_id),
            latest_key="latest_train_session.txt",
        )
        print(json.dumps({**summarize(args, run_id), "train_session": session}, indent=2))
    if args.action == "serve":
        session = f"serve-{run_id}"
        start_remote_tmux(
            args,
            session=session,
            shell=remote_serve_shell(args, run_id),
            latest_key="latest_serve_session.txt",
        )
        print(json.dumps({**summarize(args, run_id), "serve_session": session}, indent=2))
    if args.action == "status":
        status(args)
    if args.action == "diagnose":
        print(json.dumps(diagnose(args, run_id), indent=2, ensure_ascii=False))
    if args.action == "wait-ready":
        result = wait_ready(args, run_id)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if not result.get("ready"):
            raise SystemExit(2)
    if args.action == "wait-and-train":
        result = wait_and_train(args, run_id)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if not result.get("started"):
            raise SystemExit(2)
    if args.action == "commands":
        print(json.dumps(eval_commands(args, run_id), indent=2, ensure_ascii=False))
    if args.action == "pipeline-plan":
        print(json.dumps(pipeline_plan(args, run_id), indent=2, ensure_ascii=False))


def cli_main() -> None:
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    cli_main()
