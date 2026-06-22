#!/usr/bin/env python3
"""Minimal Qwen LoRA SFT runner for LongMemEval-S teacher traces."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a small LoRA adapter on ChatML JSONL.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--prompt-head-tokens", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def load_rows(path: Path, *, max_examples: int, seed: int) -> List[Dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_examples > 0 and len(rows) > max_examples:
        rng = random.Random(seed)
        rows = rng.sample(rows, max_examples)
    return rows


def render_chat(tokenizer: Any, messages: List[Dict[str, str]], *, include_answer: bool) -> str:
    if include_answer:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)


def _truncate_prompt_ids(
    prompt_ids: List[int],
    *,
    budget: int,
    head_tokens: int,
) -> List[int]:
    if budget <= 0:
        return []
    if len(prompt_ids) <= budget:
        return list(prompt_ids)
    head_budget = max(0, min(int(head_tokens), budget // 2))
    tail_budget = budget - head_budget
    if head_budget == 0:
        return list(prompt_ids[-tail_budget:])
    if tail_budget == 0:
        return list(prompt_ids[:head_budget])
    return [*prompt_ids[:head_budget], *prompt_ids[-tail_budget:]]


def encode_example(
    tokenizer: Any,
    row: Dict[str, Any],
    max_seq_len: int,
    *,
    prompt_head_tokens: int = 192,
) -> Dict[str, Any]:
    encoded = encode_example_ids(
        tokenizer,
        row,
        max_seq_len,
        prompt_head_tokens=prompt_head_tokens,
    )
    import torch

    return {
        "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
        "labels": torch.tensor(encoded["labels"], dtype=torch.long),
    }


def encode_example_ids(
    tokenizer: Any,
    row: Dict[str, Any],
    max_seq_len: int,
    *,
    prompt_head_tokens: int = 192,
) -> Dict[str, List[int]]:
    messages = row["messages"]
    full_text = render_chat(tokenizer, messages, include_answer=True)
    prompt_text = render_chat(tokenizer, messages, include_answer=False)
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    prefix_len = 0
    for left, right in zip(prompt_ids, full_ids):
        if left != right:
            break
        prefix_len += 1
    answer_ids = list(full_ids[prefix_len:])
    if not answer_ids:
        answer_ids = tokenizer(str(messages[-1].get("content") or ""), add_special_tokens=False)[
            "input_ids"
        ]
    if not answer_ids:
        raise RuntimeError(f"Empty assistant target for row {row.get('question_id')}")

    # Keep the answer target intact and truncate the prompt from the left. A
    # normal full-sequence truncation keeps the beginning of long memory
    # contexts and can silently drop the supervised assistant answer.
    max_seq_len = max(2, int(max_seq_len))
    if len(answer_ids) >= max_seq_len:
        input_ids = answer_ids[-max_seq_len:]
        labels = list(input_ids)
    else:
        prompt_budget = max_seq_len - len(answer_ids)
        prompt_kept = _truncate_prompt_ids(
            list(prompt_ids),
            budget=prompt_budget,
            head_tokens=prompt_head_tokens,
        )
        input_ids = [*prompt_kept, *answer_ids]
        labels = [-100] * len(prompt_kept) + list(answer_ids)
    return {"input_ids": input_ids, "labels": labels}


def collate(batch: List[Dict[str, Any]], pad_token_id: int) -> Dict[str, Any]:
    import torch

    max_len = max(item["input_ids"].numel() for item in batch)
    input_ids = []
    labels = []
    attention_mask = []
    for item in batch:
        length = item["input_ids"].numel()
        pad = max_len - length
        input_ids.append(torch.nn.functional.pad(item["input_ids"], (0, pad), value=pad_token_id))
        labels.append(torch.nn.functional.pad(item["labels"], (0, pad), value=-100))
        attention_mask.append(torch.cat([torch.ones(length), torch.zeros(pad)]).long())
    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(attention_mask),
    }


def main() -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = load_rows(Path(args.data), max_examples=args.max_examples, seed=args.seed)
    encoded = [
        encode_example(
            tokenizer,
            row,
            args.max_seq_len,
            prompt_head_tokens=max(0, int(args.prompt_head_tokens)),
        )
        for row in rows
    ]
    encoded = [item for item in encoded if item["input_ids"].numel() > 1]
    if not encoded:
        raise RuntimeError("No trainable examples after tokenization")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.train()

    loader = DataLoader(
        encoded,
        batch_size=max(1, args.batch_size),
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = 0
    running = 0.0
    accum = max(1, args.grad_accum)
    while steps < args.max_steps:
        for batch in loader:
            batch = {key: value.to(model.device) for key, value in batch.items()}
            loss = model(**batch).loss / accum
            loss.backward()
            running += float(loss.detach().cpu()) * accum
            if (steps + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            steps += 1
            if steps % 5 == 0 or steps == 1:
                denom = 5 if steps % 5 == 0 else 1
                print(json.dumps({"step": steps, "loss": running / denom}))
                running = 0.0
            if steps >= args.max_steps:
                break

    if steps % accum != 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    print(json.dumps({"saved": str(output), "steps": steps, "examples": len(encoded)}))


if __name__ == "__main__":
    main()
