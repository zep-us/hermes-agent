import pytest

import scripts.longmemeval_s_b200_lora_job as job
from scripts.longmemeval_s_b200_lora_job import (
    assert_files_ready,
    build_parser,
    diagnose,
    eval_commands,
    pipeline_plan,
    remote_serve_shell,
    remote_train_shell,
    resolve_train_data,
    wait_and_train,
    wait_ready,
)


def _args(action="train", *extra):
    return build_parser().parse_args([action, "--run-id", "unit-run", *extra])


def test_resolve_train_data_aliases():
    assert resolve_train_data("evidence1500").name.endswith("evidence1500-chatml.jsonl")
    assert resolve_train_data("candidate-selector").name.endswith("candidate-selector482-chatml.jsonl")


def test_remote_train_shell_targets_fixed_trainer_inputs():
    args = _args(
        "train",
        "--gpu",
        "6",
        "--max-steps",
        "7",
        "--prompt-head-tokens",
        "33",
        "--train-data",
        "evidence1500",
    )

    shell = remote_train_shell(args, "unit-run")

    assert "CUDA_VISIBLE_DEVICES=6" in shell
    assert "longmemeval_s_train_lora.py" in shell
    assert "distill-gpt55-v20-correct482-evidence1500-chatml.jsonl" in shell
    assert "--prompt-head-tokens 33" in shell
    assert "--max-steps 7" in shell
    assert "/longmemeval_distill/unit-run" in shell


def test_remote_serve_shell_uses_lora_adapter_and_served_name():
    args = _args(
        "serve",
        "--served-model-name",
        "qwen35b-longmem-test",
        "--adapter-dir",
        "/remote/adapter",
        "--serve-port",
        "49999",
    )

    shell = remote_serve_shell(args, "unit-run")

    assert "--enable-lora" in shell
    assert "qwen35b-longmem-test=/remote/adapter" in shell
    assert "--served-model-name qwen35b-longmem-test" in shell
    assert "--port 49999" in shell


def test_assert_files_ready_rejects_reference_leakage(tmp_path):
    leaked = tmp_path / "leaked.jsonl"
    leaked.write_text('{"messages":[{"content":"has_answer: true"}]}\n', encoding="utf-8")

    with pytest.raises(RuntimeError, match="Potential leakage marker"):
        assert_files_ready([leaked])


def test_eval_commands_cover_hard_subsets_full_run_and_judge():
    args = _args(
        "commands",
        "--serve-port",
        "49999",
        "--served-model-name",
        "qwen35b-longmem-test",
    )

    commands = eval_commands(args, "unit-run")

    assert "49999:127.0.0.1:49999" in commands["open_tunnel"]
    assert "full-b200-dodo-v27-retry-full-24.ids" in commands["run_hard_multi24"]
    assert "full-b200-dodo-v28-mapreduce-temporal-24.ids" in commands["run_hard_temporal24"]
    assert "unit-run-full500.jsonl" in commands["run_full500"]
    assert "--reader-model qwen35b-longmem-test" in commands["run_full500"]
    assert "--metric-model Qwen/Qwen3.5-35B-A3B" in commands["judge_full500"]
    assert "--metric-model Nemotron-Super-120B-NVFP4" in commands["judge_nemotron_full500"]
    assert ".eval-results-nemotron" in commands["gate_nemotron_full500"]
    assert "longmemeval_s_score_gate.py" in commands["gate_full500"]
    assert "--min-count 500" in commands["gate_full500"]
    assert "--threshold 0.95" in commands["gate_full500"]
    assert "longmemeval_s_select_candidates.py" in commands["run_selector_full500"]
    assert "--candidate v27=" in commands["run_selector_full500"]
    assert "--candidate v31=" in commands["run_selector_full500"]
    assert "--candidate v33=" in commands["run_selector_full500"]
    assert "unit-run-selector-full500.jsonl" in commands["gate_selector_full500"]
    assert "unit-run-selector-full500.jsonl.eval-results-nemotron" in commands[
        "gate_nemotron_selector_full500"
    ]


def test_eval_commands_can_use_custom_selector_candidates(tmp_path):
    candidate_a = tmp_path / "a.jsonl"
    candidate_b = tmp_path / "b.jsonl"
    args = _args(
        "commands",
        "--candidate",
        f"a={candidate_a}",
        "--candidate",
        f"b={candidate_b}",
    )

    commands = eval_commands(args, "unit-run")

    assert f"--candidate a={candidate_a}" in commands["run_selector_full500"]
    assert f"--candidate b={candidate_b}" in commands["run_selector_full500"]
    assert "--candidate v27=" not in commands["run_selector_full500"]


def test_eval_commands_allow_custom_nemotron_judge_model():
    args = _args(
        "commands",
        "--nemotron-judge-model",
        "custom-nemotron",
        "--nemotron-judge-model-label",
        "nemo-custom",
    )

    commands = eval_commands(args, "unit-run")

    assert "--metric-model custom-nemotron" in commands["judge_nemotron_full500"]
    assert ".eval-results-nemo-custom" in commands["gate_nemotron_full500"]


def test_pipeline_plan_covers_reader_and_selector_routes_in_order():
    args = _args(
        "pipeline-plan",
        "--serve-port",
        "49999",
        "--ssh-retries",
        "12",
    )

    plan = pipeline_plan(args, "unit-pipeline")

    assert set(plan["routes"]) == {"reader_evidence1500", "candidate_selector"}
    assert plan["order"][0:4] == ["wait_ready_train", "train", "serve", "open_tunnel"]
    assert "wait_ready_judge" in plan["order"]
    assert plan["order"][-2:] == [
        "judge_nemotron_selector_full500",
        "gate_nemotron_selector_full500",
    ]
    reader = plan["routes"]["reader_evidence1500"]
    selector = plan["routes"]["candidate_selector"]
    assert "wait-ready --run-id unit-pipeline-reader" in reader["wait_ready_train"]
    assert "--require-cloudflare" not in reader["wait_ready_train"]
    assert "wait-ready --run-id unit-pipeline-reader" in reader["wait_ready_judge"]
    assert "--require-cloudflare" in reader["wait_ready_judge"]
    assert "all --run-id unit-pipeline-reader --train-data evidence1500" in reader["train"]
    assert "serve --run-id unit-pipeline-reader --train-data evidence1500" in reader["serve"]
    assert "--served-model-name qwen35b-longmem-unit-pipeline-reader" in reader["serve"]
    assert "all --run-id unit-pipeline-selector --train-data candidate-selector" in selector["train"]
    assert "unit-pipeline-selector-selector-full500.jsonl" in selector["gate_selector_full500"]


def test_diagnose_reports_network_blockers_without_leaking_key(monkeypatch, tmp_path):
    key_file = tmp_path / "litellm_key"
    key_file.write_text("secret-test-key", encoding="utf-8")
    args = _args(
        "diagnose",
        "--cloudflare-api-key-file",
        str(key_file),
        "--cloudflare-base-url",
        "https://litellm.example.test/v1",
    )

    monkeypatch.setattr(
        job,
        "vpn_probe",
        lambda args: {"ok": True, "status": "Disconnected", "connected": False},
    )
    monkeypatch.setattr(
        job,
        "route_probe",
        lambda args: {"ok": True, "host": args.host, "interface": "en7", "gateway": "192.0.2.1"},
    )
    monkeypatch.setattr(
        job,
        "ssh_banner_probe",
        lambda args: {"ok": False, "phase": "timeout", "error": "timed out"},
    )

    def fake_models_probe(base_url, *, api_key, timeout):
        assert api_key == "secret-test-key"
        return {"ok": False, "baseUrl": base_url, "status": 530, "error": "error code: 1033"}

    monkeypatch.setattr(job, "models_probe", fake_models_probe)

    result = diagnose(args, "unit-run")

    assert result["canTrainOnB200"] is False
    assert result["canUsePublicLiteLLM"] is False
    assert "vpn_disconnected" in result["blocking"]
    assert "b200_ssh_banner_unavailable" in result["blocking"]
    assert "cloudflare_litellm_unavailable" in result["blocking"]
    rendered = repr(result)
    assert "cftunnel" in rendered
    assert "secret-test-key" not in rendered


def test_wait_ready_single_check_requires_b200_ssh(monkeypatch, capsys):
    args = _args("wait-ready", "--wait-timeout-seconds", "0")
    monkeypatch.setattr(
        job,
        "diagnose",
        lambda args, run_id: {
            "run_id": run_id,
            "canTrainOnB200": False,
            "canUsePublicLiteLLM": True,
            "blocking": ["b200_ssh_banner_unavailable"],
        },
    )

    result = wait_ready(args, "unit-run")

    assert result["ready"] is False
    assert result["attempts"] == 1
    assert result["timedOut"] is False
    assert "b200_ssh_banner_unavailable" in result["blocking"]
    assert '"ready": false' in capsys.readouterr().err


def test_wait_ready_can_require_cloudflare(monkeypatch):
    args = _args(
        "wait-ready",
        "--wait-timeout-seconds",
        "0",
        "--require-cloudflare",
    )
    monkeypatch.setattr(
        job,
        "diagnose",
        lambda args, run_id: {
            "run_id": run_id,
            "canTrainOnB200": True,
            "canUsePublicLiteLLM": False,
            "blocking": ["cloudflare_litellm_unavailable"],
        },
    )

    result = wait_ready(args, "unit-run")

    assert result["ready"] is False
    assert result["requireCloudflare"] is True
    assert "cloudflare_litellm_unavailable" in result["blocking"]


def test_wait_ready_polls_until_ready(monkeypatch):
    args = _args("wait-ready", "--wait-timeout-seconds", "60", "--wait-interval-seconds", "1")
    snapshots = [
        {
            "run_id": "unit-run",
            "canTrainOnB200": False,
            "canUsePublicLiteLLM": False,
            "blocking": ["vpn_disconnected"],
        },
        {
            "run_id": "unit-run",
            "canTrainOnB200": True,
            "canUsePublicLiteLLM": False,
            "blocking": ["cloudflare_litellm_unavailable"],
        },
    ]

    monkeypatch.setattr(job, "diagnose", lambda args, run_id: snapshots.pop(0))
    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)

    result = wait_ready(args, "unit-run")

    assert result["ready"] is True
    assert result["attempts"] == 2


def test_wait_and_train_does_not_start_when_readiness_fails(monkeypatch):
    args = _args("wait-and-train", "--wait-timeout-seconds", "0")
    monkeypatch.setattr(job, "assert_files_ready", lambda paths: None)
    monkeypatch.setattr(
        job,
        "wait_ready",
        lambda args, run_id: {"ready": False, "blocking": ["vpn_disconnected"]},
    )
    monkeypatch.setattr(
        job,
        "upload",
        lambda args: pytest.fail("upload should not run before readiness"),
    )

    result = wait_and_train(args, "unit-run")

    assert result["started"] is False
    assert result["ready"]["ready"] is False


def test_wait_and_train_uploads_and_starts_remote_training(monkeypatch):
    args = _args("wait-and-train", "--train-data", "evidence1500")
    calls = []
    monkeypatch.setattr(job, "assert_files_ready", lambda paths: calls.append(("ready_files", len(paths))))
    monkeypatch.setattr(job, "wait_ready", lambda args, run_id: {"ready": True})
    monkeypatch.setattr(job, "upload", lambda args: calls.append(("upload", args.train_data)))

    def fake_start_remote_tmux(args, *, session, shell, latest_key):
        calls.append(("tmux", session, "longmemeval_s_train_lora.py" in shell, latest_key))

    monkeypatch.setattr(job, "start_remote_tmux", fake_start_remote_tmux)

    result = wait_and_train(args, "unit-run")

    assert result["started"] is True
    assert result["train_session"] == "train-unit-run"
    assert calls[0][0] == "ready_files"
    assert calls[1] == ("upload", "evidence1500")
    assert calls[2] == ("tmux", "train-unit-run", True, "latest_train_session.txt")
