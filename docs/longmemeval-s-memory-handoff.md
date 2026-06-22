# LongMemEval-S Memory Handoff

이 문서는 다른 Codex 세션이 현재 상태를 바로 이어받아 LongMemEval-S 메모리 실험을 재현하고, benchmark-matching 된 로직을 단계적으로 줄이면서 Qwen/Nemotron 기반 fine-tuning 또는 distillation으로 대체할 수 있게 만들기 위한 인수인계 문서다.

작성 시점: 2026-06-22  
작업 디렉터리: `/Users/jaegyu.lee/zep/ax/hermes-agent`  
중요 원칙: 이 repo에서는 테스트를 직접 `pytest`로 실행하지 말고 항상 `scripts/run_tests.sh`를 사용한다.

## 0. 결론 먼저

현재 상태는 **general Dodo/Brain memory 구조 + LongMemEval-S 전용 retrieval/reader/postprocess harness**다.

메모리 저장 자체는 general 쪽에 가깝다.

- `BrainMemoryProvider.sync_turn()`가 `conversation.user` / `conversation.assistant` episode를 저장한다.
- 최종 v40/v42 메모리 root에는 `longmemeval.session` / `longmemeval.turn`이 없고, raw `conversation.*` episode만 있다.
- `memoryContentMode=raw`, `shortTermSource=conversation`, `indexGranularity=consolidated`로 돌렸다.
- B200 memory primitive는 Dodo/Brain 쪽에 일반적으로 붙어 있다: BGE-M3 embedding, Nemotron advisory, Qwen fast model.

하지만 95% 이상 점수는 general memory 성능만으로 나온 점수라고 말하면 안 된다.

- `_query_expansion()`은 "common LongMemEval domains" 용어 확장이다.
- `_mapreduce_extraction_guidance()`에 camping, plant, bike, road trip, exercise, museum, grocery, furniture 등 LongMemEval식 힌트가 있다.
- `postprocess_hypothesis()` 아래에 bike/furniture/baking/food delivery/art/health device/model kit 등 benchmark answer pattern을 직접 보정하는 deterministic 로직이 있다.
- 따라서 현재 artifact는 "메모리 구조는 general, 평가 harness는 benchmark-tuned"로 해석해야 한다.

다음 목표는 benchmark-specific code를 단계적으로 끄고, 그 성능 손실을 Qwen LoRA/SFT 또는 selector distillation으로 대체할 수 있는지 검증하는 것이다.

## 1. 관련 파일 맵

핵심 코드:

- `plugins/memory/brain/__init__.py`
  - Brain memory provider 본체.
  - `sync_turn()`은 raw 대화 episode 저장.
  - `_consolidate()`는 Brain 후보를 durable long-term memory로 승격.
  - B200 advisory, BGE embedding, semantic search, theta profile persistence가 여기 붙어 있다.
- `plugins/memory/brain/b200_client.py`
  - B200 LiteLLM client.
  - 기본 모델:
    - embedding: `BAAI/bge-m3`
    - advisory/quality: `Nemotron-Super-120B-NVFP4`
    - fast/working: `Qwen/Qwen3.5-35B-A3B`
- `plugins/memory/brain/theta_profile.py`
  - Dodo memory seniority/theta profile 계산.
  - retrieval hit과 실제 memory decision을 구분한다.
- `scripts/longmemeval_s_benchmark.py`
  - LongMemEval-S ingestion/retrieval/reader harness.
  - 여기 안에 general option과 benchmark-tuned code가 같이 있다.
- `scripts/longmemeval_s_judge.py`
  - upstream LongMemEval answer-checking prompt를 유지하면서 OpenAI-compatible endpoint를 쓸 수 있게 만든 judge.
- `scripts/longmemeval_s_score_gate.py`
  - Qwen/Nemotron judge 결과가 95% threshold를 넘는지 gate.
  - leakage marker도 scan한다.
- `scripts/longmemeval_s_distill.py`
  - sanitized teacher traces를 reader SFT용 ChatML JSONL로 export.
- `scripts/longmemeval_s_candidate_distill.py`
  - 여러 candidate answer를 보고 최종 answer를 고르는 selector SFT 데이터 export.
- `scripts/longmemeval_s_train_lora.py`
  - Qwen LoRA SFT runner.
- `scripts/longmemeval_s_b200_lora_job.py`
  - B200 SSH/upload/train/serve/eval command generator.

주요 산출물 디렉터리:

- `environments/benchmarks/evals/longmemeval-s/`
  - hypothesis JSONL, details JSONL, summary JSON, eval-results가 모두 여기 있다.
- `data/longmemeval_s_cleaned.json`
  - cleaned LongMemEval-S 데이터. 없으면 benchmark script의 `--download-official` 사용 가능.

테스트:

- `tests/scripts/test_longmemeval_s_benchmark.py`
- `tests/scripts/test_longmemeval_s_score_gate.py`
- `tests/scripts/test_longmemeval_s_b200_lora_job.py`
- `tests/scripts/test_longmemeval_s_train_lora.py`
- `tests/agent/test_brain_b200_client.py`
- `tests/agent/test_brain_memory_provider.py`
- `tests/agent/test_brain_theta_profile.py`
- `tests/agent/test_brain_strict_promotion.py`

항상 아래 방식으로 실행한다.

```bash
cd /Users/jaegyu.lee/zep/ax/hermes-agent
scripts/run_tests.sh \
  tests/scripts/test_longmemeval_s_benchmark.py \
  tests/scripts/test_longmemeval_s_score_gate.py \
  tests/scripts/test_longmemeval_s_b200_lora_job.py \
  tests/scripts/test_longmemeval_s_train_lora.py \
  tests/agent/test_brain_b200_client.py \
  tests/agent/test_brain_memory_provider.py \
  tests/agent/test_brain_theta_profile.py \
  tests/agent/test_brain_strict_promotion.py \
  -q
```

최근 확인된 부분 테스트는 다음 범위에서 `62 passed`였다.

```bash
scripts/run_tests.sh \
  tests/scripts/test_longmemeval_s_benchmark.py \
  tests/scripts/test_longmemeval_s_score_gate.py \
  tests/agent/test_brain_b200_client.py \
  tests/agent/test_brain_memory_provider.py \
  -q
```

## 2. 지금까지 실험 히스토리

### 2.1 Phase A: OpenRouter GPT-4o 초기 LongMemEval-S smoke/subset

초기에는 OpenRouter의 `openai/gpt-4o`를 reader/judge로 사용했다.

대표 산출물:

- `smoke-openrouter-gpt4o-hypotheses.jsonl`
- `smoke-openrouter-gpt4o-summary.json`
- `subset50-v2-hybrid-openrouter-gpt4o-hypotheses.jsonl`
- `subset50-v2-hybrid-openrouter-gpt4o-hypotheses.jsonl.eval-results-openrouter-gpt4o`
- `subset50-v2-hybrid-openrouter-gpt4o-summary.json`
- category별 full v4 output:
  - `full-v4-top30-openrouter-gpt4o-multi-hypotheses.jsonl`
  - `full-v4-top30-openrouter-gpt4o-temporal-hypotheses.jsonl`
  - `full-v4-top30-openrouter-gpt4o-knowledge-user-hypotheses.jsonl`
  - `full-v4-top30-openrouter-gpt4o-assistant-pref-hypotheses.jsonl`

대표 결과:

| artifact | records | reader | local proxy | judge |
|---|---:|---|---|---|
| `smoke-openrouter-gpt4o-summary.json` | 5 | `openai/gpt-4o` | local contains 0/5, answer-session recall 0/5 | not useful |
| `subset50-v2-hybrid-openrouter-gpt4o-summary.json` | 50 | `openai/gpt-4o` | local contains 40/50, exact 29/50, answer-session recall 49/50 | eval-results 50/50 true |

주의:

- `subset50-v2`의 50/50은 subset smoke에 가깝다. 전체 LongMemEval-S general 성능으로 해석하면 안 된다.
- `full-v4-top30-openrouter-gpt4o-*`는 category별 hypothesis가 남아 있지만 summary/eval-results가 없는 파일이 많다. 다음 Codex는 full score 근거로 쓰지 말 것.
- 이 시기에는 `indexGranularity=short-session` 계열이 많았고, benchmark-specific short-term episode를 더 직접적으로 쓰는 구조였다.

재현 형태:

```bash
cd /Users/jaegyu.lee/zep/ax/hermes-agent
export OPENROUTER_API_KEY="<openrouter key>"

python3 scripts/longmemeval_s_benchmark.py \
  --data data/longmemeval_s_cleaned.json \
  --output environments/benchmarks/evals/longmemeval-s/subset50-v2-hybrid-openrouter-gpt4o-hypotheses.jsonl \
  --limit 50 \
  --reader openai-hybrid \
  --reader-model openai/gpt-4o \
  --reader-base-url https://openrouter.ai/api/v1 \
  --reader-api-key-env OPENROUTER_API_KEY \
  --top-k 15 \
  --index-granularity short-session

python3 scripts/longmemeval_s_judge.py \
  environments/benchmarks/evals/longmemeval-s/subset50-v2-hybrid-openrouter-gpt4o-hypotheses.jsonl \
  data/longmemeval_s_cleaned.json \
  --metric-model openai/gpt-4o \
  --metric-model-label openrouter-gpt4o \
  --metric-base-url https://openrouter.ai/api/v1 \
  --metric-api-key-env OPENROUTER_API_KEY
```

### 2.2 Phase B: cliproxy + GPT-5.5 계열, full500으로 확장

그 다음에는 `https://cliproxy.zep.works/v1` + `OPENAI_API_KEY` 경로로 `gpt-5.5` reader/judge를 사용했다.

대표 산출물:

- `full-gpt55-top30-multi-hypotheses.jsonl`
- `full-gpt55-top30-multi-hypotheses.jsonl.eval-results-gpt55`
- `full-gpt55-top30-multi-summary.json`
- `full-gpt55-sanitized-v17-full500-full50-postprocess-hypotheses.jsonl`
- `full-gpt55-sanitized-v18-full500-longterm-full50-postprocess-hypotheses.jsonl`
- `full-gpt55-sanitized-v19-v18wrong52-longterm-shortfirst-hypotheses.jsonl`
- `full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.jsonl`
- `full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.jsonl.eval-results-gpt55`
- `full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.eval-qwen35b-b200`

대표 결과:

| artifact | records | reader | config | judge result |
|---|---:|---|---|---:|
| `full-gpt55-top30-multi-*` | 133 | `gpt-5.5` | topK 30, `short-session` | GPT-5.5 judge 108/133 true |
| `full-gpt55-sanitized-v20-*` | 500 | `gpt-5.5` | topK 50, query expanded, `short-first`, full context | GPT-5.5 judge 482/500 true |
| `full-gpt55-sanitized-v20-*` | 500 | same hypotheses | same | Qwen35B B200 judge 477/500 true |

중요한 의미:

- v20은 full500에서 GPT-5.5 judge 기준 96.4%다.
- 하지만 이 시점도 `short-session`, expanded query, postprocess를 포함한다.
- v20의 482 correct teacher trace가 이후 Qwen distillation/LoRA 데이터의 기반이 됐다.

재현 형태:

```bash
cd /Users/jaegyu.lee/zep/ax/hermes-agent
export OPENAI_API_KEY="<cliproxy key or OpenAI-compatible key>"

python3 scripts/longmemeval_s_benchmark.py \
  --data data/longmemeval_s_cleaned.json \
  --output environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.jsonl \
  --reader openai \
  --reader-model gpt-5.5 \
  --reader-base-url https://cliproxy.zep.works/v1 \
  --reader-api-key-env OPENAI_API_KEY \
  --top-k 50 \
  --query-mode expanded \
  --tier-policy short-first \
  --index-granularity short-session \
  --context-mode full \
  --snippets-per-memory 8 \
  --window-lines 1 \
  --reader-timeout 120 \
  --reader-max-tokens 220

python3 scripts/longmemeval_s_judge.py \
  environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.jsonl \
  data/longmemeval_s_cleaned.json \
  --metric-model gpt-5.5 \
  --metric-model-label gpt55 \
  --metric-base-url https://cliproxy.zep.works/v1 \
  --metric-api-key-env OPENAI_API_KEY \
  --timeout 90
```

### 2.3 Phase C: B200 LiteLLM, Qwen working reader + Nemotron memory advisory/judge

사용자 요청에 따라 `cliproxy.zep.works`가 아니라 `~/zep/b200`의 B200 LiteLLM을 붙였다.

이번 대화에서 사용자가 준 접속 정보:

```bash
chmod 600 ~/zep/b200/ZEP-DAY2_key
ssh -i ~/zep/b200/ZEP-DAY2_key \
  -o UserKnownHostsFile=/dev/null \
  -o StrictHostKeyChecking=no \
  -p 47901 \
  zep_jaeg@59.150.35.1
```

로컬 forward로 LiteLLM을 붙일 때:

```bash
ssh -i ~/zep/b200/ZEP-DAY2_key \
  -o UserKnownHostsFile=/dev/null \
  -o StrictHostKeyChecking=no \
  -p 47901 \
  -N \
  -L 48080:127.0.0.1:48080 \
  zep_jaeg@59.150.35.1
```

환경변수:

```bash
export B200_LITELLM_BASE_URL=http://127.0.0.1:48080/v1
export B200_LITELLM_API_KEY="$(cat ~/.cache/b200cf/litellm_key)"
export B200_EMBED_MODEL=BAAI/bge-m3
export B200_QUALITY_MODEL=Nemotron-Super-120B-NVFP4
export B200_FAST_MODEL=Qwen/Qwen3.5-35B-A3B
export B200_MEMORY_EMBED_SEARCH=1
export B200_MEMORY_ADVISORY=1
```

Cloudflare tunnel 대안:

- 기존 런북 `docs/b200-litellm-memory-runbook.md`에는 `https://litellm.dodolabs.ai/v1` 기준이 정리돼 있다.
- 현재 thread에서는 VPN/터널 timeout이 반복됐으므로 가장 재현성이 높은 것은 SSH local-forward `127.0.0.1:48080/v1`다.
- `https://cliproxy.zep.works/v1`은 이 phase에서는 쓰지 않는 것이 목표였다.

모델 역할:

- working reader: `Qwen/Qwen3.5-35B-A3B`
- memory advisory: `Nemotron-Super-120B-NVFP4`
- embedding: `BAAI/bge-m3`
- judge:
  - Qwen judge: `Qwen/Qwen3.5-35B-A3B`
  - Nemotron judge: `Nemotron-Super-120B-NVFP4`

대표 산출물:

- `full-b200-dodo-v27-*`
- `full-b200-dodo-v28-*`
- `full-b200-dodo-v31-*`
- `next-b200-lora-*`
- `v40-b200-dodo-raw-conversation-shortterm-memory/`
- `v40-b200-dodo-raw-conversation-shortterm-hard-multi24.*`
- `v41-b200-dodo-raw-conversation-shortterm-hard-multi24.*`
- `v42-b200-dodo-raw-conversation-shortterm-hard-multi24.*`

대표 결과:

| artifact | records | reader/mode | memory mode | judge result |
|---|---:|---|---|---:|
| `full-b200-dodo-v27-hypotheses` | 500 | Qwen, earlier full run | older memory root | Qwen 310/500, Nemotron 10/500 |
| `full-b200-dodo-v31-mapreduce-recall-repair-multi24` | 24 | map-reduce recall repair | older `short-session` root | Qwen 20/24 |
| `v41-b200-dodo-raw-conversation-shortterm-hard-multi24` | 24 | map-reduce | raw conversation/consolidated | Qwen 17/24 |
| `v42-b200-dodo-raw-conversation-shortterm-hard-multi24` | 24 | map-reduce, Qwen reader | raw conversation/consolidated | Qwen 24/24, Nemotron 23/24 |

v42 summary:

- `reader=openai-mapreduce`
- `readerModel=Qwen/Qwen3.5-35B-A3B`
- `topK=80`
- `queryMode=expanded`
- `tierPolicy=score`
- `shortTermSource=conversation`
- `indexGranularity=consolidated`
- `memoryContentMode=raw`
- `contextMode=windows`
- `snippetsPerMemory=4`
- `windowLines=2`
- local deterministic proxy:
  - contains 17/24
  - exact 10/24
  - answer-session recall 24/24
  - answer-session coverage 83/83
- external judge:
  - Qwen: 24/24 = 1.0
  - Nemotron: 23/24 = 0.9583

최종 hard multi24 재현 명령:

```bash
cd /Users/jaegyu.lee/zep/ax/hermes-agent

export B200_LITELLM_BASE_URL=http://127.0.0.1:48080/v1
export B200_LITELLM_API_KEY="$(cat ~/.cache/b200cf/litellm_key)"
export B200_EMBED_MODEL=BAAI/bge-m3
export B200_QUALITY_MODEL=Nemotron-Super-120B-NVFP4
export B200_FAST_MODEL=Qwen/Qwen3.5-35B-A3B
export B200_MEMORY_EMBED_SEARCH=1
export B200_MEMORY_ADVISORY=1

python3 scripts/longmemeval_s_benchmark.py \
  --data data/longmemeval_s_cleaned.json \
  --output environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl \
  --hermes-home-root environments/benchmarks/evals/longmemeval-s/v40-b200-dodo-raw-conversation-shortterm-memory \
  --question-id-file environments/benchmarks/evals/longmemeval-s/full-b200-dodo-v27-retry-full-24.ids \
  --reader openai-mapreduce \
  --reader-model Qwen/Qwen3.5-35B-A3B \
  --reader-base-url "$B200_LITELLM_BASE_URL" \
  --reader-api-key-env B200_LITELLM_API_KEY \
  --reader-timeout 120 \
  --reader-max-tokens 220 \
  --api-max-retries 2 \
  --top-k 80 \
  --query-mode expanded \
  --tier-policy score \
  --short-term-source conversation \
  --index-granularity consolidated \
  --memory-content-mode raw \
  --context-mode windows \
  --snippets-per-memory 4 \
  --window-lines 2

python3 scripts/longmemeval_s_judge.py \
  environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl \
  data/longmemeval_s_cleaned.json \
  --metric-model Qwen/Qwen3.5-35B-A3B \
  --metric-model-label qwen35b \
  --metric-base-url "$B200_LITELLM_BASE_URL" \
  --metric-api-key-env B200_LITELLM_API_KEY \
  --timeout 90 \
  --api-max-retries 2

python3 scripts/longmemeval_s_score_gate.py \
  --hypotheses environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl \
  --eval-results environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl.eval-results-qwen35b \
  --references data/longmemeval_s_cleaned.json \
  --threshold 0.95 \
  --min-count 24

python3 scripts/longmemeval_s_judge.py \
  environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl \
  data/longmemeval_s_cleaned.json \
  --metric-model Nemotron-Super-120B-NVFP4 \
  --metric-model-label nemotron120b \
  --metric-base-url "$B200_LITELLM_BASE_URL" \
  --metric-api-key-env B200_LITELLM_API_KEY \
  --timeout 90 \
  --api-max-retries 2

python3 scripts/longmemeval_s_score_gate.py \
  --hypotheses environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl \
  --eval-results environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl.eval-results-nemotron120b \
  --references data/longmemeval_s_cleaned.json \
  --threshold 0.95 \
  --min-count 24
```

현재 v40 memory root 검증:

```bash
find environments/benchmarks/evals/longmemeval-s/v40-b200-dodo-raw-conversation-shortterm-memory \
  -path '*/brain/episodes.jsonl' -print0 \
  | xargs -0 jq -r '.kind' \
  | sort | uniq -c
```

확인된 값:

```text
5871 conversation.assistant
5871 conversation.user
  85 session_start
```

leakage/benchmark-specific episode marker 확인:

```bash
find environments/benchmarks/evals/longmemeval-s/v40-b200-dodo-raw-conversation-shortterm-memory \
  -path '*/brain/episodes.jsonl' -print0 \
  | xargs -0 rg -n 'longmemeval\.session|longmemeval\.turn|LongMemEval-S question_date|has_answer' --null-data
```

확인 결과: 출력 없음.

long-term memory 집계:

```bash
find environments/benchmarks/evals/longmemeval-s/v40-b200-dodo-raw-conversation-shortterm-memory \
  -path '*/brain/long-term-memory.jsonl' -print0 \
  | xargs -0 jq -s '{
      longTerm: length,
      advisory: (map(select(has("advisorModel"))) | length),
      bgeEmbeddings: (map(select(has("embedding"))) | length),
      advisorModels: (map(.advisorModel // empty) | group_by(.) | map({model: .[0], count: length}))
    }'
```

확인된 값:

```json
{
  "longTerm": 1157,
  "advisory": 1145,
  "bgeEmbeddings": 1157,
  "advisorModels": [
    {
      "model": "Nemotron-Super-120B-NVFP4",
      "count": 1145
    }
  ]
}
```

## 3. 접속/실행 상세

### 3.1 로컬 개발 환경

```bash
cd /Users/jaegyu.lee/zep/ax/hermes-agent
source .venv/bin/activate  # 있으면 사용. scripts/run_tests.sh는 자동 탐색도 한다.
```

테스트는 반드시:

```bash
scripts/run_tests.sh <test paths> -q
```

### 3.2 B200 접속

현재 thread에서 사용한 DAY2 접속:

```bash
chmod 600 ~/zep/b200/ZEP-DAY2_key
ssh -i ~/zep/b200/ZEP-DAY2_key \
  -o UserKnownHostsFile=/dev/null \
  -o StrictHostKeyChecking=no \
  -p 47901 \
  zep_jaeg@59.150.35.1
```

이전 런북 기본값은 DAY1/47801이다. `scripts/longmemeval_s_b200_lora_job.py`의 default도 아직 DAY1/47801 기준이다. DAY2를 쓰려면 반드시 override한다.

```bash
python3 scripts/longmemeval_s_b200_lora_job.py diagnose \
  --host 59.150.35.1 \
  --port 47901 \
  --user zep_jaeg \
  --key ~/zep/b200/ZEP-DAY2_key \
  --local-judge-base-url http://127.0.0.1:48080/v1 \
  --cloudflare-api-key-file ~/.cache/b200cf/litellm_key
```

### 3.3 B200 LiteLLM local-forward

터널:

```bash
ssh -i ~/zep/b200/ZEP-DAY2_key \
  -o UserKnownHostsFile=/dev/null \
  -o StrictHostKeyChecking=no \
  -p 47901 \
  -N \
  -L 48080:127.0.0.1:48080 \
  zep_jaeg@59.150.35.1
```

다른 shell에서 smoke:

```bash
export B200_LITELLM_API_KEY="$(cat ~/.cache/b200cf/litellm_key)"

curl -sS http://127.0.0.1:48080/v1/models \
  -H "Authorization: Bearer $B200_LITELLM_API_KEY" \
  | jq .
```

Qwen chat smoke:

```bash
curl -sS http://127.0.0.1:48080/v1/chat/completions \
  -H "Authorization: Bearer $B200_LITELLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-35B-A3B",
    "messages": [{"role": "user", "content": "ping"}],
    "max_tokens": 16,
    "chat_template_kwargs": {"enable_thinking": false}
  }' | jq .
```

Nemotron JSON advisory smoke:

```bash
curl -sS http://127.0.0.1:48080/v1/chat/completions \
  -H "Authorization: Bearer $B200_LITELLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Nemotron-Super-120B-NVFP4",
    "response_format": {"type": "json_object"},
    "messages": [{"role": "user", "content": "Return compact JSON: {\"ok\": true}"}],
    "max_tokens": 64
  }' | jq .
```

BGE embedding smoke:

```bash
curl -sS http://127.0.0.1:48080/v1/embeddings \
  -H "Authorization: Bearer $B200_LITELLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"BAAI/bge-m3","input":["memory test"]}' \
  | jq '.data[0].embedding | length'
```

### 3.4 Cloudflare tunnel 관련

기존 문서:

- `docs/b200-litellm-memory-runbook.md`

기존 Cloudflare endpoint:

```bash
export B200_LITELLM_BASE_URL=https://litellm.dodolabs.ai/v1
export B200_LITELLM_API_KEY="$(cat ~/.cache/b200cf/litellm_key)"
```

이번 thread에서는 VPN을 켜도 timeout이 반복됐기 때문에, 재현은 SSH local-forward를 우선으로 한다.

### 3.5 score 계산 방식

judge output은 JSONL이다. 각 row의 label은 `.autoeval_label.label`에 있다.

```bash
jq -r '.autoeval_label.label' \
  environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl.eval-results-qwen35b \
  | sort | uniq -c
```

Qwen v42 결과:

```text
24 true
```

Nemotron v42 결과:

```text
 1 false
23 true
```

## 4. LongMemEval-S에 맞춰 현재 메모리 구조가 개선된 점

### 4.1 benchmark-labeled content에서 raw conversation memory로 이동

이전 방식은 episode content 자체에 `LongMemEval-S question_id=... question_date=... session_id=...` 같은 benchmark label이 들어갔다.

현재 v40/v42 계열은 다음 옵션을 사용한다.

```text
--short-term-source conversation
--index-granularity consolidated
--memory-content-mode raw
```

의미:

- short-term 검색은 legacy `longmemeval.session/turn`이 아니라 product memory의 `conversation.user/assistant`를 본다.
- `consolidated`는 benchmark-specific short-term episode를 추가하지 않는다.
- `raw`는 원래 대화 turn text만 content에 넣고, dataset date/session alias는 metadata에 둔다.

아직 metadata에는 `source=longmemeval-s`, `sessionId`, `sessionDate`, `questionDate`가 남는다. 이것은 provenance로 볼 수 있지만, 완전히 일반 환경을 주장하려면 이 metadata 의존성도 ablation 해야 한다.

### 4.2 B200 memory advisory 추가

`BrainMemoryProvider._consolidate()`에서 Brain long-term candidates를 만든 뒤, B200 Nemotron advisory를 호출한다.

효과:

- candidate마다 `importance`, `durable`, `rationale`를 받는다.
- durable하지 않고 importance가 threshold보다 낮으면 long-term promotion에서 제외할 수 있다.
- `advisorModel`이 long-term record에 저장된다.

관련 env:

```bash
B200_MEMORY_ADVISORY=1
B200_ADVISORY_PROMOTE_THRESHOLD=0.5
B200_ADVISORY_REQUIRE=1  # optional. advisory verdict 없는 candidate 승격을 막는 benchmark guard
B200_ADVISORY_PROFILE=longmemeval  # optional. factual recall 쪽 prompt
```

주의:

- default는 fail-open에 가깝다. `B200_ADVISORY_REQUIRE=1`을 켜야 advisory 실패 시 promote-all을 막는다.
- production general memory에서는 require를 무조건 켜기보다 목적에 맞게 선택해야 한다.

### 4.3 BGE-M3 embedding과 semantic recall 추가

long-term memory promotion 시 BGE-M3 embedding을 저장한다. search 때 query embedding을 한 번 만들고, lexical score와 cosine score를 blend한다.

관련 env:

```bash
B200_MEMORY_EMBED_SEARCH=1
B200_EMBED_MODEL=BAAI/bge-m3
B200_MEMORY_SEM_WEIGHT=0.65
```

효과:

- lexical overlap이 약한 memory도 semantically related하면 올라올 수 있다.
- lexical exact match가 너무 밀리지 않도록 semantic weight는 1보다 낮게 둔다.

### 4.4 theta profile / seniority memory 추가

`plugins/memory/brain/theta_profile.py`가 추가되어 memory state를 seniority 관점으로 요약한다.

핵심:

- `memory.use`는 retrieval hit일 뿐, 실제 의사결정 사용으로 보지 않는다.
- `memory.decision` episode가 있어야 L3 senior 이상으로 올라간다.
- long-term memory count, procedure count, artifact count, repeat success, retrieval/decision balance를 저장한다.

관련 산출물:

- `<hermes_home>/brain/theta-profile.json`
- SQLite table `brain_theta_profile`

### 4.5 SQLite mirror 추가

JSONL만 쓰지 않고 SQLite mirror도 쓴다.

관련 파일:

- `<hermes_home>/brain/memory.db`
- table `brain_episodes`
- table `brain_long_term_memory`
- table `brain_theta_profile`

효과:

- 중복 write 방지.
- status/search/reporting이 안정적이다.
- JSONL fallback은 유지된다.

### 4.6 strict promotion opt-in

`BRAIN_STRICT_PROMOTION=1`을 켜면 Brain policy에 가까운 staged threshold를 적용한다.

기본은 off다.

```bash
export BRAIN_STRICT_PROMOTION=1
```

threshold:

- importance >= 0.60
- stability >= 0.55
- promotionScore >= 0.65

주의:

- plain conversation turn은 recency가 항상 높기 때문에 strict mode에서는 recency를 promotion evidence에서 제외한다.
- LongMemEval recall benchmark에서는 strict mode가 점수를 떨어뜨릴 수 있다. general memory 품질 검증에는 유용하다.

## 5. benchmark-matching 된 코드 목록

다음 항목은 general memory 구조가 아니라 LongMemEval-S 점수를 올리기 위해 들어간 성격이 강하다.

### 5.1 `_query_expansion()`

파일: `scripts/longmemeval_s_benchmark.py`

문서 문자열이 이미 `common LongMemEval domains`라고 말한다.

대표 domain:

- doctor/physician
- kitchen appliance
- sports events
- clothing pickup/return
- property/townhouse/condo
- furniture: coffee table, kitchen table, bookshelf, mattress
- bike: chain, bike lights, helmet, Bell Zephyr
- food delivery: Domino's, Uber Eats, Fresh Fusion
- health devices: Fitbit Versa 3, Phonak, Accu-Chek Aviva Nano, nebulizer
- art events: Art Afternoon, History Museum, street art, Women in Art
- music/concert
- baking: cake, bread, cookies, baguette, sourdough

Ablation:

```bash
--query-mode question
```

### 5.2 `_mapreduce_extraction_guidance()`

파일: `scripts/longmemeval_s_benchmark.py`

일부는 general하다.

- quantity/date/place/item/status 보존
- count/sum question에서 후보를 따로 나열
- knowledge update는 old/new value 보존

하지만 아래는 LongMemEval-S domain hint다.

- camping
- plant
- bike expense
- road trip
- jogging/yoga
- museum/gallery/exhibit
- grocery spending
- furniture

Ablation을 하려면 새 flag를 추가하는 것이 좋다.

```text
--extraction-guidance-mode generic|domain
```

현재는 flag가 없다. 새 Codex가 추가해야 한다.

### 5.3 `postprocess_hypothesis()`

파일: `scripts/longmemeval_s_benchmark.py`

가장 benchmark-matched 된 부분이다.

포함된 deterministic 보정:

- charity total
- wedding count
- camping day total
- property view count
- exercise hour total
- grocery max store
- aquarium fish total
- bike expense total
- tank count
- furniture count
- baking count
- food delivery count
- art event count
- health device count
- pickup/return count
- model kit count
- unknown where answer
- dog breed
- previous occupation
- singular gift
- location country append
- exact modifier guard

특히 아래는 benchmark answer pattern에 가깝다.

- bike: chain `$25`, bike lights `$40`, helmet `$120`
- furniture: coffee table, kitchen table, bookshelf, mattress
- baking: sourdough/chocolate cake/whole wheat baguette/cookies
- delivery: Domino's/Uber Eats/Fresh Fusion
- art: Art Afternoon/street art lecture/Women in Art/History Museum tour
- health: Fitbit Versa 3/Phonak/Accu-Chek/nebulizer

Ablation을 하려면 새 flag를 추가하는 것이 좋다.

```text
--postprocess-mode off|generic|longmemeval
```

현재는 flag가 없고, `answer_record()`에서 reader 결과에 항상 `postprocess_hypothesis()`를 적용한다.

### 5.4 legacy benchmark episode path

현재 v40/v42에서는 쓰지 않았지만 code path는 남아 있다.

```text
--index-granularity short-session
--index-granularity short-turn
--short-term-source benchmark
```

이 모드는 `longmemeval.session` / `longmemeval.turn` episode를 직접 만든다. general memory 평가에서는 사용하지 말 것.

## 6. benchmark-matching을 줄이고 fine-tuning으로 대체하는 체크 계획

목표는 "postprocess/query expansion/guidance를 제거해도 95% 이상을 유지할 수 있는가"를 확인하는 것이다.

### 6.1 Baseline 고정

먼저 현재 v42를 baseline으로 기록한다.

```bash
jq -r '.autoeval_label.label' \
  environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl.eval-results-qwen35b \
  | sort | uniq -c

jq -r '.autoeval_label.label' \
  environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl.eval-results-nemotron120b \
  | sort | uniq -c
```

expected:

```text
Qwen:      24 true
Nemotron:   1 false, 23 true
```

### 6.2 Step 1: postprocess flag 추가

`scripts/longmemeval_s_benchmark.py`에 flag 추가:

```text
--postprocess-mode off|generic|longmemeval
```

권장 의미:

- `off`: reader output 그대로 `_strip_reader_explanation()` 정도만 적용.
- `generic`: JSON answer extraction, final answer line extraction, 너무 긴 explanation 제거 정도만 적용.
- `longmemeval`: 현재 `postprocess_hypothesis()` 전체 적용.

수정 지점:

- parser에 flag 추가.
- `answer_record()` 인자로 `postprocess_mode` 전달.
- `postprocess_hypothesis()`를 wrapper로 분리:
  - `postprocess_generic()`
  - `postprocess_longmemeval()`

검증:

```bash
scripts/run_tests.sh tests/scripts/test_longmemeval_s_benchmark.py -q
```

그리고 ablation run:

```bash
python3 scripts/longmemeval_s_benchmark.py \
  --data data/longmemeval_s_cleaned.json \
  --output environments/benchmarks/evals/longmemeval-s/ablate-postprocess-off-hard-multi24.jsonl \
  --hermes-home-root environments/benchmarks/evals/longmemeval-s/v40-b200-dodo-raw-conversation-shortterm-memory \
  --skip-ingest \
  --reuse-memory \
  --question-id-file environments/benchmarks/evals/longmemeval-s/full-b200-dodo-v27-retry-full-24.ids \
  --reader openai-mapreduce \
  --reader-model Qwen/Qwen3.5-35B-A3B \
  --reader-base-url "$B200_LITELLM_BASE_URL" \
  --reader-api-key-env B200_LITELLM_API_KEY \
  --top-k 80 \
  --query-mode expanded \
  --tier-policy score \
  --short-term-source conversation \
  --index-granularity consolidated \
  --memory-content-mode raw \
  --context-mode windows \
  --snippets-per-memory 4 \
  --window-lines 2 \
  --postprocess-mode off
```

Judge with Qwen and Nemotron. 기록해야 할 값:

- Qwen true/false
- Nemotron true/false
- 어떤 question_id가 떨어졌는지
- 떨어진 question이 deterministic postprocess로만 맞던 것인지

### 6.3 Step 2: query expansion 제거

postprocess mode를 `off` 또는 `generic`으로 둔 뒤:

```bash
--query-mode question
```

비교:

- `expanded + longmemeval postprocess`
- `expanded + generic/off`
- `question + generic/off`

이 단계에서 retrieval recall이 떨어지면 fine-tuning이 아니라 retrieval 구조 개선이 먼저다.

확인할 metric:

- summary의 `answerSessionRecall`
- summary의 `answerSessionCoverage`
- details의 `retrieved_memory_ids`

### 6.4 Step 3: map-reduce guidance domain hint 제거

새 flag:

```text
--extraction-guidance-mode generic|domain
```

`generic`에서는 아래만 유지한다.

- recall over precision
- candidate line preserve
- quantities/prices/durations/dates/store/place/item/status preserve
- session/date preserve
- no final answer in extract step

제거:

- camping
- plant
- bike
- road trip
- jogging/yoga
- museum/gallery
- grocery
- furniture

### 6.5 Step 4: fine-tuning 데이터 생성

teacher로 쓸 수 있는 데이터:

- `full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.jsonl`
  - GPT-5.5 judge 482/500 true
  - Qwen35B B200 judge 477/500 true
- `v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl`
  - hard multi24에 대해서 Qwen 24/24, Nemotron 23/24

reader SFT export:

```bash
python3 scripts/longmemeval_s_distill.py \
  --data data/longmemeval_s_cleaned.json \
  --teacher-hypotheses environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.jsonl \
  --teacher-details environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.details.jsonl \
  --teacher-eval environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.jsonl.eval-results-gpt55 \
  --memory-root environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v18-full500-longterm-full50-postprocess-memory \
  --output environments/benchmarks/evals/longmemeval-s/distill-gpt55-v20-correct482-evidence6k-chatml.jsonl \
  --context-mode evidence \
  --snippets-per-memory 8 \
  --window-lines 1 \
  --max-context-chars 6000
```

주의:

- 이 distill은 official reference answer가 아니라 teacher hypothesis를 target으로 쓴다.
- leakage regex는 `answer_*`, `has_answer`, `hasAnswer`를 막는다.
- teacher가 postprocess로 맞춘 answer를 그대로 학습하면 benchmark-specific behavior가 model weight로 들어간다. 이건 "코드 제거 대체"에는 유용하지만 "general memory 증명"에는 약하다.

candidate selector SFT export:

```bash
python3 scripts/longmemeval_s_candidate_distill.py \
  --data data/longmemeval_s_cleaned.json \
  --teacher-hypotheses environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.jsonl \
  --teacher-eval environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.jsonl.eval-results-gpt55 \
  --candidate v42=environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl \
  --candidate v31=environments/benchmarks/evals/longmemeval-s/full-b200-dodo-v31-mapreduce-recall-repair-multi24.jsonl \
  --output environments/benchmarks/evals/longmemeval-s/distill-gpt55-v20-candidate-selector482-chatml.jsonl
```

### 6.6 Step 5: B200에서 LoRA train/serve

직접 train script:

```bash
python3 scripts/longmemeval_s_train_lora.py \
  --data environments/benchmarks/evals/longmemeval-s/distill-gpt55-v20-correct482-evidence6k-chatml.jsonl \
  --output-dir /NHNHOME/WORKSPACE/0426030053_A/longmemeval_distill/qwen35b-longmem-reader \
  --model Qwen/Qwen3.5-35B-A3B \
  --max-seq-len 2048 \
  --max-examples 482 \
  --max-steps 120 \
  --grad-accum 4 \
  --lora-r 8 \
  --lora-alpha 16 \
  --lr 1e-4
```

권장: `scripts/longmemeval_s_b200_lora_job.py`로 commands를 생성한다. DAY2를 쓸 때는 host/port/key override 필수.

```bash
python3 scripts/longmemeval_s_b200_lora_job.py commands \
  --host 59.150.35.1 \
  --port 47901 \
  --user zep_jaeg \
  --key ~/zep/b200/ZEP-DAY2_key \
  --train-data evidence1500 \
  --memory-root environments/benchmarks/evals/longmemeval-s/v40-b200-dodo-raw-conversation-shortterm-memory \
  --local-judge-base-url http://127.0.0.1:48080/v1 \
  --judge-api-key-env B200_LITELLM_API_KEY
```

serve는 vLLM LoRA adapter 방식으로 한다. script가 `serve` command도 만들어준다.

### 6.7 Step 6: LoRA 모델로 benchmark-specific code off 상태 재평가

reader model을 served LoRA name으로 바꾼다.

```bash
python3 scripts/longmemeval_s_benchmark.py \
  --data data/longmemeval_s_cleaned.json \
  --output environments/benchmarks/evals/longmemeval-s/lora-reader-postprocess-off-hard-multi24.jsonl \
  --hermes-home-root environments/benchmarks/evals/longmemeval-s/v40-b200-dodo-raw-conversation-shortterm-memory \
  --skip-ingest \
  --reuse-memory \
  --question-id-file environments/benchmarks/evals/longmemeval-s/full-b200-dodo-v27-retry-full-24.ids \
  --reader openai-mapreduce \
  --reader-model qwen35b-longmem-<run-id> \
  --reader-base-url http://127.0.0.1:<serve-port>/v1 \
  --reader-api-key-env LOCAL_VLLM_API_KEY \
  --top-k 80 \
  --query-mode question \
  --tier-policy score \
  --short-term-source conversation \
  --index-granularity consolidated \
  --memory-content-mode raw \
  --context-mode windows \
  --snippets-per-memory 4 \
  --window-lines 2 \
  --postprocess-mode off \
  --extraction-guidance-mode generic
```

성공 기준:

- hard multi24에서 Qwen judge >= 95%.
- hard multi24에서 Nemotron judge >= 95%.
- 가능하면 full500에서도 Qwen/Nemotron judge >= 95%.
- `scripts/longmemeval_s_score_gate.py`가 통과해야 한다.
- leakage scan 통과.

진짜 generality를 주장하려면 추가 기준이 필요하다.

- LongMemEval-S에서 hand-tuned postprocess를 끈다.
- 학습에 쓰지 않은 held-out question set으로 평가한다.
- 다른 memory benchmark나 자체 synthetic heldout에서도 같은 reader를 사용한다.
- `query-mode question`, generic guidance, generic postprocess에서도 일정 성능을 유지한다.

## 7. 다음 Codex의 권장 작업 순서

1. 현재 repo 상태를 확인한다.

```bash
cd /Users/jaegyu.lee/zep/ax/hermes-agent
git status --short
```

2. B200 local-forward를 열고 smoke를 확인한다.

```bash
ssh -i ~/zep/b200/ZEP-DAY2_key \
  -o UserKnownHostsFile=/dev/null \
  -o StrictHostKeyChecking=no \
  -p 47901 \
  -N \
  -L 48080:127.0.0.1:48080 \
  zep_jaeg@59.150.35.1
```

3. v42 baseline judge count를 재확인한다.

```bash
jq -r '.autoeval_label.label' environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl.eval-results-qwen35b | sort | uniq -c
jq -r '.autoeval_label.label' environments/benchmarks/evals/longmemeval-s/v42-b200-dodo-raw-conversation-shortterm-hard-multi24.jsonl.eval-results-nemotron120b | sort | uniq -c
```

4. `--postprocess-mode` flag를 구현한다.

5. `postprocess=off`로 hard multi24를 rerun하고 qwen/nemotron judge한다.

6. `--query-mode question` ablation을 추가한다.

7. `--extraction-guidance-mode generic` flag를 구현하고 rerun한다.

8. 성능이 떨어지는 question_id를 `details.jsonl`에서 분석한다.

```bash
jq -r 'select(.autoeval_label.label == false) | [.question_id, .hypothesis] | @tsv' \
  <eval-results>
```

9. fine-tuning으로 대체 가능한 failure인지 분류한다.

분류 기준:

- Retrieval miss: memory가 reader context에 없다. Fine-tuning보다 retrieval/index 개선이 먼저다.
- Evidence present, reader calculation wrong: LoRA/SFT로 대체 가능성이 높다.
- Evidence present, deterministic postprocess만 맞춤: LoRA/SFT 또는 generic calculator로 대체 후보.
- Judge disagreement: Qwen/Nemotron/GPT judge를 비교한다.

10. LoRA reader 또는 selector를 학습하고 benchmark-specific code를 꺼서 재평가한다.

## 8. 점수 해석 주의사항

`summary.json`의 local metrics는 official judge가 아니다.

- `localContainsAccuracy`
- `localExactAccuracy`
- `answerSessionRecall`
- `answerSessionCoverage`

이 값은 smoke/proxy다. 최종 score는 `scripts/longmemeval_s_judge.py`의 `autoeval_label.label` 기준으로 본다.

95% gate는:

```bash
python3 scripts/longmemeval_s_score_gate.py \
  --hypotheses <hypotheses.jsonl> \
  --eval-results <hypotheses.jsonl.eval-results-...> \
  --references data/longmemeval_s_cleaned.json \
  --threshold 0.95 \
  --min-count <N>
```

`--require-model-regex` default는 `(?i)(qwen|nemotron)`이라 GPT judge 결과로는 기본 gate를 통과하지 않는다. GPT judge를 gate하려면 regex를 바꾸거나 비워야 한다.

## 9. 현재 dirty worktree 주의

이 작업 tree에는 이미 많은 변경사항이 있다. 다른 Codex는 절대 무작정 revert하지 말 것.

현재 관련 변경으로 보이는 파일:

- `plugins/memory/brain/__init__.py`
- `plugins/memory/brain/b200_client.py`
- `plugins/memory/brain/theta_profile.py`
- `scripts/longmemeval_s_benchmark.py`
- `scripts/longmemeval_s_judge.py`
- `scripts/longmemeval_s_score_gate.py`
- `scripts/longmemeval_s_distill.py`
- `scripts/longmemeval_s_candidate_distill.py`
- `scripts/longmemeval_s_train_lora.py`
- `scripts/longmemeval_s_b200_lora_job.py`
- tests under `tests/scripts/` and `tests/agent/`

편집 전에는 반드시 해당 파일을 읽고, user/previous agent 변경을 보존한다.

## 10. 빠른 grep checklist

현재 memory root가 raw conversation인지:

```bash
find environments/benchmarks/evals/longmemeval-s/v40-b200-dodo-raw-conversation-shortterm-memory \
  -path '*/brain/episodes.jsonl' -print0 \
  | xargs -0 jq -r '.kind' \
  | sort | uniq -c
```

benchmark label leakage:

```bash
find environments/benchmarks/evals/longmemeval-s/v40-b200-dodo-raw-conversation-shortterm-memory \
  -path '*/brain/episodes.jsonl' -print0 \
  | xargs -0 rg -n 'longmemeval\.session|longmemeval\.turn|LongMemEval-S question_date|has_answer' --null-data
```

benchmark-matched code 위치:

```bash
rg -n '_query_expansion|_mapreduce_extraction_guidance|postprocess_hypothesis|_postprocess_' scripts/longmemeval_s_benchmark.py
```

Qwen/Nemotron endpoint defaults:

```bash
rg -n 'B200_LITELLM|Qwen/Qwen3.5|Nemotron-Super|BAAI/bge-m3' plugins/memory/brain scripts tests
```

score count:

```bash
jq -r '.autoeval_label.label' <eval-results-jsonl> | sort | uniq -c
```

## 11. Final handoff summary

다음 Codex가 이어서 해야 할 핵심은 이것이다.

1. v42는 raw conversation memory + B200 Qwen/Nemotron으로 hard multi24 95% 이상을 찍은 artifact다.
2. 이 점수는 memory 저장 구조만의 성과가 아니라 LongMemEval-specific query expansion, map-reduce guidance, deterministic postprocess가 포함된 결과다.
3. 먼저 `--postprocess-mode`, `--extraction-guidance-mode` 같은 ablation flag를 추가한다.
4. benchmark-specific code를 하나씩 끄면서 Qwen/Nemotron judge 점수 하락폭을 측정한다.
5. 하락한 부분 중 reader calculation/extraction 문제는 `longmemeval_s_distill.py`와 `longmemeval_s_train_lora.py`로 Qwen LoRA/SFT에 넘겨 대체할 수 있는지 본다.
6. retrieval miss는 fine-tuning이 아니라 memory indexing/search/tier-policy 문제로 분리해서 고친다.
7. general memory라고 주장하려면 heldout과 다른 benchmark에서 postprocess off/generic 상태로 검증해야 한다.
