#!/usr/bin/env python3
"""Official-style QA judge for LongMemEval-S hypotheses.

The upstream LongMemEval evaluator hardcodes OpenAI's public API. This script
keeps the same answer-checking prompt and output shape, but allows any
OpenAI-compatible endpoint so local runs can use OpenRouter or a proxy.
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


DEFAULT_MODEL = "gpt-4o-2024-08-06"
DEFAULT_MODEL_LABEL = "gpt-4o-2024-08-06"


def _default_ssl_context() -> ssl.SSLContext | None:
    try:
        import certifi  # type: ignore
    except Exception:
        return None
    return ssl.create_default_context(cafile=certifi.where())


SSL_CONTEXT = _default_ssl_context()


def _openai_compatible_payload_overrides(model: str) -> Dict[str, Any]:
    if "qwen" in str(model).lower():
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}


def _chat_message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        joined = "\n".join(part.strip() for part in parts if part and part.strip())
        if joined:
            return joined
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    provider_fields = message.get("provider_specific_fields")
    if isinstance(provider_fields, dict):
        for key in ("reasoning_content", "reasoning"):
            value = provider_fields.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Judge LongMemEval-S hypotheses with the official QA prompt."
    )
    parser.add_argument("hypotheses", help="JSONL/JSON file with question_id and hypothesis.")
    parser.add_argument("references", help="Official LongMemEval-S reference JSON/JSONL.")
    parser.add_argument(
        "--output",
        default="",
        help="Evaluation log JSONL. Defaults to <hypotheses>.eval-results-<model-label>.",
    )
    parser.add_argument(
        "--metric-model",
        default=DEFAULT_MODEL,
        help="OpenAI-compatible judge model identifier.",
    )
    parser.add_argument(
        "--metric-model-label",
        default=DEFAULT_MODEL_LABEL,
        help="Model label written into autoeval_label.model.",
    )
    parser.add_argument(
        "--metric-base-url",
        default="https://api.openai.com/v1",
        help="OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--metric-api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable containing the metric API key.",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-tokens", type=int, default=10)
    parser.add_argument(
        "--api-max-retries",
        type=int,
        default=3,
        help="Maximum retries for transient OpenAI-compatible judge failures.",
    )
    parser.add_argument(
        "--api-retry-base-seconds",
        type=float,
        default=2.0,
        help="Base sleep for exponential API retry backoff.",
    )
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0, help="Maximum rows to judge; 0 = all.")
    parser.add_argument(
        "--question-id",
        action="append",
        default=[],
        help="Question id to include. May be repeated.",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Keep labels already present in --output and judge only missing rows.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every judged question, answer, hypothesis, and label.",
    )
    return parser


def load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [
            item
            for item in (json.loads(line) for line in text.splitlines() if line.strip())
            if isinstance(item, dict)
        ]
    data = json.loads(text)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("data", "records", "examples", "items"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    raise ValueError(f"Unsupported JSON shape in {path}")


def select_hypotheses(
    hypotheses: Sequence[Dict[str, Any]],
    *,
    question_ids: Iterable[str],
    limit: int,
) -> List[Dict[str, Any]]:
    wanted_ids = {str(item) for item in question_ids}
    selected: List[Dict[str, Any]] = []
    for row in hypotheses:
        qid = str(row.get("question_id") or "")
        if wanted_ids and qid not in wanted_ids:
            continue
        selected.append(dict(row))
        if limit > 0 and len(selected) >= limit:
            break
    return selected


def get_anscheck_prompt(
    task: str,
    question: Any,
    answer: Any,
    response: Any,
    *,
    abstention: bool = False,
) -> str:
    """Return the official LongMemEval QA answer-checking prompt."""
    if not abstention:
        if task in ["single-session-user", "single-session-assistant", "multi-session"]:
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            return template.format(question, answer, response)
        if task == "temporal-reasoning":
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            return template.format(question, answer, response)
        if task == "knowledge-update":
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            return template.format(question, answer, response)
        if task == "single-session-preference":
            template = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            return template.format(question, answer, response)
        raise NotImplementedError(f"Unsupported LongMemEval task: {task}")

    template = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
    return template.format(question, answer, response)


def call_metric_model(
    *,
    prompt: str,
    model: str,
    base_url: str,
    api_key: str,
    timeout: float,
    max_tokens: int,
    max_retries: int,
    retry_base_seconds: float,
) -> str:
    if not api_key:
        raise RuntimeError("Metric model API key is empty")
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "n": 1,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    payload.update(_openai_compatible_payload_overrides(model))
    data: Dict[str, Any] = {}
    attempts = max(1, int(max_retries) + 1)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "authorization": f"Bearer {api_key}",
                "content-type": "application/json",
                "user-agent": "hermes-brain/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=SSL_CONTEXT) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except TimeoutError as exc:
            last_error = RuntimeError(f"Judge request timed out: {exc}")
            if attempt >= attempts:
                raise last_error from exc
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"Judge request failed HTTP {exc.code}: {body}")
            if exc.code not in {408, 409, 425, 429, 500, 502, 503, 504} or attempt >= attempts:
                raise last_error from exc
        except urllib.error.URLError as exc:
            try:
                completed = subprocess.run(
                    [
                        "curl",
                        "-fsS",
                        "--retry",
                        "2",
                        "-H",
                        f"authorization: Bearer {api_key}",
                        "-H",
                        "content-type: application/json",
                        "-H",
                        "user-agent: hermes-brain/1.0",
                        "-X",
                        "POST",
                        "--data-binary",
                        "@-",
                        url,
                    ],
                    input=json.dumps(payload),
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except (OSError, subprocess.TimeoutExpired) as curl_exc:
                last_error = RuntimeError(
                    f"Judge request failed: {exc}; curl fallback failed: {curl_exc}"
                )
            else:
                if completed.returncode == 0:
                    data = json.loads(completed.stdout or "{}")
                    break
                last_error = RuntimeError(
                    f"Judge request failed: {exc}; "
                    f"curl fallback exited {completed.returncode}: {completed.stderr.strip()}"
                )
                if "error: 401" in completed.stderr or "error: 402" in completed.stderr:
                    raise last_error from exc
        if attempt < attempts:
            time.sleep(float(retry_base_seconds) * (2 ** (attempt - 1)))
    else:
        raise last_error or RuntimeError("Judge request failed")
    choices = data.get("choices") if isinstance(data, dict) else None
    if not choices:
        raise RuntimeError("Judge response did not include choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    return _chat_message_text(message)


def _existing_labels(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    labels: Dict[str, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("autoeval_label"), dict):
            qid = str(row.get("question_id") or "")
            if qid:
                labels[qid] = row
    return labels


def category_for(reference: Dict[str, Any]) -> str:
    if str(reference.get("question_id") or "").endswith("_abs"):
        return "abstention"
    return str(reference.get("question_type") or "unknown")


def aggregate(rows: Sequence[Dict[str, Any]], references: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    buckets: Dict[str, Dict[str, Any]] = {}
    labels: List[int] = []
    for row in rows:
        label = row.get("autoeval_label")
        if not isinstance(label, dict):
            continue
        is_correct = 1 if label.get("label") is True else 0
        labels.append(is_correct)
        ref = references.get(str(row.get("question_id") or ""), {})
        category = category_for(ref)
        bucket = buckets.setdefault(category, {"count": 0, "correct": 0})
        bucket["count"] += 1
        bucket["correct"] += is_correct

    by_category = {}
    for category, bucket in sorted(buckets.items()):
        count = max(1, int(bucket["count"]))
        by_category[category] = {
            **bucket,
            "accuracy": round(bucket["correct"] / count, 4),
        }
    task_categories = [
        item
        for key, item in by_category.items()
        if key != "abstention" and int(item.get("count") or 0) > 0
    ]
    return {
        "overallAccuracy": round(sum(labels) / max(1, len(labels)), 4),
        "count": len(labels),
        "taskAveragedAccuracy": round(
            sum(float(item["accuracy"]) for item in task_categories) / max(1, len(task_categories)),
            4,
        ),
        "byQuestionType": by_category,
    }


def run_judge(args: argparse.Namespace) -> Dict[str, Any]:
    hyp_path = Path(args.hypotheses)
    ref_path = Path(args.references)
    output_path = (
        Path(args.output)
        if args.output
        else Path(f"{args.hypotheses}.eval-results-{args.metric_model_label}")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    hypotheses = select_hypotheses(
        load_json_or_jsonl(hyp_path),
        question_ids=args.question_id,
        limit=int(args.limit or 0),
    )
    references = {
        str(item.get("question_id") or ""): item
        for item in load_json_or_jsonl(ref_path)
        if item.get("question_id")
    }
    api_key = os.environ.get(args.metric_api_key_env, "")
    existing = _existing_labels(output_path) if args.reuse_existing else {}
    rows: List[Dict[str, Any]] = []

    mode = "a" if args.reuse_existing and output_path.exists() else "w"
    with output_path.open(mode, encoding="utf-8") as out_file:
        for index, row in enumerate(hypotheses, start=1):
            qid = str(row.get("question_id") or "")
            if not qid:
                continue
            if qid not in references:
                print(f"Warning: skipping {qid} as it is not in reference data.", file=sys.stderr)
                continue
            if qid in existing:
                rows.append(existing[qid])
                continue

            ref = references[qid]
            prompt = get_anscheck_prompt(
                str(ref.get("question_type") or ""),
                ref.get("question") or "",
                ref.get("answer"),
                row.get("hypothesis") or "",
                abstention=qid.endswith("_abs"),
            )
            eval_response = call_metric_model(
                prompt=prompt,
                model=args.metric_model,
                base_url=args.metric_base_url,
                api_key=api_key,
                timeout=float(args.timeout),
                max_tokens=int(args.max_tokens),
                max_retries=int(args.api_max_retries),
                retry_base_seconds=float(args.api_retry_base_seconds),
            )
            labelled = dict(row)
            labelled["autoeval_label"] = {
                "model": args.metric_model_label,
                "label": "yes" in eval_response.lower(),
                "raw_response": eval_response,
            }
            rows.append(labelled)
            out_file.write(json.dumps(labelled, ensure_ascii=False) + "\n")
            out_file.flush()
            if args.verbose:
                print(
                    json.dumps(
                        {
                            "question_id": qid,
                            "question": ref.get("question") or "",
                            "answer": ref.get("answer"),
                            "hypothesis": row.get("hypothesis") or "",
                            "autoeval_label": labelled["autoeval_label"]["label"],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    flush=True,
                )
            if args.sleep_seconds > 0 and index < len(hypotheses):
                time.sleep(float(args.sleep_seconds))

    summary = {
        "hypotheses": str(hyp_path),
        "references": str(ref_path),
        "output": str(output_path),
        "metricModel": args.metric_model,
        "metricModelLabel": args.metric_model_label,
        "metrics": aggregate(rows, references),
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_judge(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
