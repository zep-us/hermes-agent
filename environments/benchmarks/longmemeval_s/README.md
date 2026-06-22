# LongMemEval-S Brain/Dodo Memory Benchmark

LongMemEval-S evaluates long-term chat memory over timestamped multi-session
histories. This repo ships a provider-level runner for the Brain-backed Dodo
memory flow rather than an Atropos environment: each question gets an isolated
Brain store, raw history sessions are stored as short-term episodes, Brain
consolidation can promote durable long-term candidates, top-k memories are
retrieved across both tiers, and a hypothesis JSONL is written for the official
LongMemEval QA evaluator.

## Data

The official cleaned dataset is published by the LongMemEval authors:

```bash
python scripts/longmemeval_s_benchmark.py \
  --download-official \
  --data data/longmemeval_s_cleaned.json \
  --limit 3
```

For a full run, pass the downloaded JSON explicitly:

```bash
python scripts/longmemeval_s_benchmark.py \
  --data data/longmemeval_s_cleaned.json \
  --output environments/benchmarks/evals/longmemeval-s/dodo-brain-hypotheses.jsonl \
  --agent-id dodo \
  --reader openai \
  --reader-base-url "${OPENAI_BASE_URL:-https://cliproxy.zep.works/v1}" \
  --reader-api-key-env OPENAI_API_KEY \
  --reader-model gpt-5.5 \
  --top-k 50 \
  --query-mode expanded \
  --tier-policy short-first \
  --context-mode full \
  --snippets-per-memory 8 \
  --window-lines 1 \
  --consolidate-interval 0
```

`--reader local` is the default and is only a deterministic smoke-test reader.
Use `--reader openai` or another OpenAI-compatible endpoint for QA hypotheses
intended for the official evaluator.

Reader context modes:

- `full`: passes each retrieved memory in full. This gives the reader maximum
  evidence, but large top-k runs can hit endpoint context or timeout limits.
- `snippets`: passes only lines with direct question-token overlap. This is
  compact but can drop adjacent user/assistant turns.
- `windows`: passes matching lines plus nearby turns. This is the recommended
  mode for compact diagnostics because it keeps short-term conversation
  adjacency while trimming unrelated long sessions.
- `evidence`: passes high-signal evidence lines, prioritizing user memory lines,
  numbers, dates, and domain-token overlap. This is useful for multi-session
  count/arithmetic diagnostics where full sessions are too large but narrow
  windows include too much generic assistant text.

Retrieval query modes:

- `question`: searches with the question text only.
- `expanded`: adds label-free domain search terms for common LongMemEval
  categories such as doctors, kitchen appliances, sports events, clothing, and
  music. This improves recall for questions whose answer session uses a
  concrete term like "smoker" or "dermatologist" while the question uses a broad
  category like "appliance" or "doctor".

Tier policies:

- `score`: keeps the provider's mixed short/long ranking. This is useful for
  diagnostics, but can over-promote long-term summaries on count and temporal
  questions.
- `short-first`: preserves both tiers in retrieval while ordering raw
  short-term episodes before long-term candidates for the reader context. This
  is the verified full-run policy for API QA claims.
- `balanced`: keeps a small long-term tail after the strongest short-term
  evidence.
- `short-only`: excludes long-term candidates from reader context.

To regenerate hypotheses from an existing memory run without appending duplicate
episodes, reuse the same `--hermes-home-root` with `--skip-ingest`:

```bash
python scripts/longmemeval_s_benchmark.py \
  --data data/longmemeval_s_cleaned.json \
  --output environments/benchmarks/evals/longmemeval-s/dodo-brain-hypotheses.jsonl \
  --hermes-home-root environments/benchmarks/evals/longmemeval-s/dodo-brain-memory \
  --agent-id dodo \
  --reader openai \
  --reader-base-url "${OPENAI_BASE_URL:-https://cliproxy.zep.works/v1}" \
  --reader-api-key-env OPENAI_API_KEY \
  --reader-model gpt-5.5 \
  --top-k 50 \
  --query-mode expanded \
  --tier-policy short-first \
  --context-mode full \
  --skip-ingest
```

## Outputs

- `*.jsonl`: official-compatible rows with `question_id` and `hypothesis`.
- `*.details.jsonl`: per-question retrieval metadata, answer session recall,
  local proxy scores, and ingest counts.
- `*.summary.json`: category breakdowns and paths for the run.

The summary includes three distinct signals:

- `localContainsAccuracy` / `localExactAccuracy`: deterministic smoke proxies.
  They are useful for tests and quick regressions, not benchmark claims.
- `answerSessionRecall`: whether retrieved memory includes an evidence session.
  This is retrieval evidence, not QA accuracy; no-evidence abstention rows are
  excluded from its denominator.
- Official QA accuracy: run the LongMemEval `evaluate_qa.py` judge over the
  generated hypothesis JSONL.

This repo also includes an OpenAI-compatible wrapper around the official
answer-checking prompt:

```bash
python scripts/longmemeval_s_judge.py \
  environments/benchmarks/evals/longmemeval-s/dodo-brain-hypotheses.jsonl \
  data/longmemeval_s_cleaned.json \
  --metric-base-url "${OPENAI_BASE_URL:-https://cliproxy.zep.works/v1}" \
  --metric-api-key-env OPENAI_API_KEY \
  --metric-model gpt-5.5 \
  --metric-model-label gpt-5.5
```

## Notes

The runner preserves LongMemEval dates but aliases every raw session ID to a
per-question value such as `session-0001` before writing memory or reader
context. This avoids leaking official answer-session markers such as
`answer_*`. It also omits raw question IDs from memory text because abstention
rows can be encoded in those IDs. It deliberately does not store `has_answer`
labels or evidence markers in memory text. Each question uses a separate Hermes
home under the run directory to prevent cross-question leakage.

Earlier local artifacts generated before this sanitization may still contain
raw LongMemEval session IDs in memory text and reader context. Treat those
artifacts as exploratory only; regenerate hypotheses with the current runner
before making benchmark claims.
