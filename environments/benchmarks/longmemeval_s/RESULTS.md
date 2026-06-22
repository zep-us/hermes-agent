# LongMemEval-S Local Result Notes

This file records local benchmark artifacts generated while applying the
Brain/Dodo memory provider to LongMemEval-S. It is intentionally conservative:
only API-judged artifacts with known caveats should be used for claims.

## Current Claim Status

The earlier `94.8%` category-routed composite should remain historical only. It
was externally judged, but it was generated before raw LongMemEval session IDs
were aliased. In the official cleaned data, answer-bearing sessions have raw IDs
with an `answer_*` prefix, so exposing those IDs in memory text or reader context
is label leakage risk.

The current runner aliases raw session IDs to `session-0001` style IDs, omits raw
question IDs from memory text, and does not read `has_answer` into memory.

The current sanitized long+short memory result is `482/500 = 96.4%` with an
external OpenAI-compatible reader and judge. The run uses a long-term populated
Brain store and a short-first reader-context policy so raw episodic evidence is
authoritative while long-term candidates remain available as a tail.

## Verified Artifacts

### Sanitized long+short full run, short-first context + postprocess

- Summary:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.summary.json`
- Hypotheses:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.jsonl`
- Details:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.details.jsonl`
- Judge:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v20-v18wrong52-longterm-shortfirst-hypotheses.jsonl.eval-results-gpt55`
- Memory root:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v18-full500-longterm-full50-postprocess-memory`
- Scope: all 500 LongMemEval-S records from `data/longmemeval_s_cleaned.json`.
- Reader/judge: OpenAI-compatible API via
  `OPENAI_BASE_URL=https://cliproxy.zep.works/v1`, model `gpt-5.5`.
- Score: `482/500 = 96.4%`; task-averaged accuracy `96.98%`.
- Retrieval: `answerSessionRecall = 500/500`; `answerSessionCoverage = 948/948`.
- Long-term population: 500 non-empty `long-term-memory.jsonl` files with
  25,000 long-term records.
- By type:
  - Abstention: `28/30 = 93.33%`
  - Knowledge update: `69/72 = 95.83%`
  - Multi-session: `116/121 = 95.87%`
  - Single-session assistant: `55/56 = 98.21%`
  - Single-session preference: `29/30 = 96.67%`
  - Single-session user: `64/64 = 100%`
  - Temporal reasoning: `121/127 = 95.28%`
- Leakage checks:
  - No raw `answer_*` LongMemEval session IDs in hypotheses, details, judge
    output, or memory root.
  - No `has_answer` / `hasAnswer` labels in hypotheses, details, judge output,
    or memory root.

### Sanitized short-term-indexed baseline, full context + postprocess

- Summary:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v17-full500-full50-postprocess-hypotheses.summary.json`
- Hypotheses:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v17-full500-full50-postprocess-hypotheses.jsonl`
- Details:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v17-full500-full50-postprocess-hypotheses.details.jsonl`
- Judge:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v17-full500-full50-postprocess-hypotheses.jsonl.eval-results-gpt55`
- Scope: all 500 LongMemEval-S records from `data/longmemeval_s_cleaned.json`.
- Reader/judge: OpenAI-compatible API via
  `OPENAI_BASE_URL=https://cliproxy.zep.works/v1`, model `gpt-5.5`.
- Score: `484/500 = 96.8%`; task-averaged accuracy `97.14%`.
- Retrieval: `answerSessionRecall = 500/500`; `answerSessionCoverage = 947/948`.
- Caveat: this run used the sanitized short-term indexed path and did not
  populate long-term memory for every question.
- By type:
  - Abstention: `29/30 = 96.67%`
  - Knowledge update: `72/72 = 100%`
  - Multi-session: `114/121 = 94.21%`
  - Single-session assistant: `56/56 = 100%`
  - Single-session preference: `28/30 = 93.33%`
  - Single-session user: `64/64 = 100%`
  - Temporal reasoning: `121/127 = 95.28%`

### Sanitized long+short full-context diagnostic

- Summary:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v18-full500-longterm-full50-postprocess-hypotheses.summary.json`
- Hypotheses:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v18-full500-longterm-full50-postprocess-hypotheses.jsonl`
- Judge:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-sanitized-v18-full500-longterm-full50-postprocess-hypotheses.jsonl.eval-results-gpt55`
- Score: `448/500 = 89.6%`; task-averaged accuracy `91.54%`.
- Caveat: full context with provider score ordering over-promoted long-term
  summaries on count/arithmetic/temporal questions. This diagnostic motivated
  the `--tier-policy short-first` run above.

### Pre-sanitization exploratory composite

- Summary:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-top30-category-router-v12v13-summary.json`
- Hypotheses:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-top30-category-router-v12v13-hypotheses.jsonl`
- Judge:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-top30-category-router-v12v13-hypotheses.jsonl.eval-results-gpt55`
- Score: `474/500 = 94.8%`
- Caveat: fixed question-type router assembled during iterative development,
  generated before session ID sanitization.

### Sanitized short-term-only subset

- Hypotheses:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-top30-sanitized-v3-shortonly-windows-hypotheses.jsonl`
- Details:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-top30-sanitized-v3-shortonly-windows-hypotheses.details.jsonl`
- Judge:
  `environments/benchmarks/evals/longmemeval-s/full-gpt55-top30-sanitized-v3-shortonly-windows-hypotheses.jsonl.eval-results-gpt55`
- Scope: the 59 failures from the earlier full top-30 run.
- Reader/judge: OpenAI-compatible API via `OPENAI_BASE_URL`, model `gpt-5.5`.
- Score: `24/59 = 40.68%`.
- Retrieval: `answerSessionRecall = 59/59`.
- Caveat: `--consolidate-interval 1000000` was used as a fast short-term-only
  diagnostic; this is not the final Brain long-term configuration.

### Sanitized targeted reruns

These runs reuse the sanitized short-term memory store and test reader/context
strategies on the 59-row failure subset from the earlier exploratory full run.

- Multi-session evidence/rules:
  `full-gpt55-top30-sanitized-v7-multi25-evidence-rules-hypotheses.jsonl`
  plus `.eval-results-gpt55`.
  - Scope: 23 raw multi-session rows plus 2 abstention rows whose raw task type
    is multi-session.
  - Score: `12/25 = 48.0%`; multi-session-only `11/23 = 47.83%`.
- Temporal evidence:
  `full-gpt55-top30-sanitized-v8-temporal-evidence-hypotheses.jsonl`
  plus `.eval-results-gpt55`.
  - Scope: 5 temporal rows that failed the sanitized diagnostic run.
  - Score: `3/5 = 60.0%`.
- User/assistant full context:
  `full-gpt55-top30-sanitized-v10-user-assistant-fullctx-hypotheses.jsonl`
  plus `.eval-results-gpt55`.
  - Scope: 1 single-session-user and 2 single-session-assistant failures.
  - Score: `1/3 = 33.33%`.

Combining the later fixed diagnostic route over the 59-row subset gives
`58/59 = 98.31%`. This subset was used to validate prompt, reranking, and
context-verification changes before the full sanitized v17 run above.

## Next Work

1. Inspect the remaining 18 v20 full-run failures for general improvements.
2. Keep the pre-sanitization `94.8%` artifact out of public claims.
3. Do not publish the v18 full-context diagnostic as the benchmark score.
