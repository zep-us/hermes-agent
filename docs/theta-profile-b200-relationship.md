# Theta Profile, Brain Memory, and B200

This note explains how the current Brain memory code, the persisted theta
profile, and the optional B200 LiteLLM path relate to each other.

## Short version

`theta_profile.py` is a derived read model over the Brain memory store. It does
not call B200 and it does not decide what gets promoted into long-term memory.
It reads the same local episodes and long-term records that the provider already
keeps, computes honest seniority signals, then persists a profile snapshot.

B200 is an optional consolidation/search augmentation. When configured, it can
judge candidate memories, attach embeddings, and improve semantic recall. That
can change the long-term memory records that theta later counts, but B200 never
directly mints theta seniority.

## Data flow

1. `BrainMemoryProvider` records local episodes under `$HERMES_HOME/brain`.
   Normal conversation turns, tool events, delegation, memory writes, and
   prefetches become `brain_episodes`.
2. `consolidate` runs the bundled Brain runtime over episodes and produces
   long-term candidates.
3. If B200 is enabled, the provider can:
   - call B200 advisory to judge `importance`, `durable`, and `rationale`;
   - gate low-importance non-durable candidates;
   - attach BGE-M3 embeddings to promoted records;
   - fail open to local behavior unless stricter benchmark flags are enabled.
4. Promoted records are stored in `brain_long_term_memory` and
   `long-term-memory.jsonl`.
5. `_refresh_theta_profile()` recomputes the theta profile from the local
   episodes plus long-term records and writes:
   - SQLite row: `brain_theta_profile`;
   - JSON mirror: `theta-profile.json`.

## Theta profile responsibilities

Theta profile lives in `plugins/memory/brain/theta_profile.py`. Its job is to
summarize agent experience, not to perform retrieval or consolidation.

It computes:

- `episodeCount`: total local life-log episodes.
- `longTermCount`: promoted long-term records.
- `procedureCount`: long-term records with `category == "procedure"`.
- `artifactCount`: file-hub-like artifact events or artifact URLs.
- `repeatSuccessCount`: repeated successful task-family completions.
- `retrievalHitCount`: `memory.use` prefetch episodes.
- `memoryUseDecisionCount`: explicit `memory.decision` episodes only.
- phase balance, task families, expertise concentration, level, and reasons.

The main honesty rule is strict: retrieval alone cannot reach L3. `memory.use`
is only retrieval evidence. L3 and L4 require explicit `record_decision`, which
writes `kind="memory.decision"` after a recalled memory actually changes the
plan, tool choice, or verification.

## B200 responsibilities

B200 lives behind `plugins/memory/brain/b200_client.py` and is optional. The
provider remains local-first when `B200_LITELLM_BASE_URL` is unset.

Current B200 roles:

- Embeddings: `B200_MEMORY_EMBED_SEARCH=1` stores BGE-M3 vectors in the existing
  JSON record payload and uses cosine scoring during search.
- Advisory: `B200_MEMORY_ADVISORY=1` asks a quality model to judge candidate
  durability before promotion.
- Advisory profiles: `B200_ADVISORY_PROFILE=technical` keeps the default
  design-rule memory policy; `lifelog` and `longmemeval` switch the retention
  prompt toward user-fact/factual-recall memory.
- Benchmark guard: `B200_ADVISORY_REQUIRE=1` stops silent promote-all behavior
  when advisory coverage is missing. This is useful for controlled evals, not
  the default product path.
- Batch/retry controls: `B200_ADVISORY_BATCH_SIZE`,
  `B200_ADVISORY_MAX_TOKENS`, and `B200_ADVISORY_MAX_RETRIES`.

B200 can indirectly affect theta signals by changing what long-term records
exist. For example, a stricter advisory can reduce `longTermCount`; an accepted
procedure record can raise `procedureCount`; embeddings can improve later
retrieval and therefore increase `retrievalHitCount`. B200 does not increment
`memoryUseDecisionCount`.

## Current provider integration

The provider exposes one `brain_memory` tool with these relevant actions:

- `status`: returns legacy status plus `thetaProfile`.
- `profile`: returns the theta profile directly.
- `record_event`: writes external task/runtime episodes, but rejects reserved
  bookkeeping kinds `memory.use` and `memory.decision`.
- `record_decision`: writes explicit `memory.decision` episodes and is the only
  path that can honestly move the agent to L3+.
- `consolidate`: promotes long-term memory, optionally using B200 advisory,
  embeddings, strict promotion, and graph mirroring, then refreshes theta.

`prefetch()` still writes `memory.use` when long-term memories are retrieved.
That is intentionally preserved for retrieval accounting, but it no longer
counts as a memory-use decision.

## Strict promotion and graph search

Two provider flags are related but separate from B200:

- `BRAIN_STRICT_PROMOTION=1` applies staged importance/stability/promotion-score
  thresholds before long-term promotion. Default is off, preserving promote-all
  local behavior.
- `BRAIN_GRAPH_SEARCH=1` expands search results with one-hop graph neighbors
  from `brain_graph_edges`. Default is off and expansion is additive only.

These features can also indirectly affect theta by changing long-term records
or retrieval results, but they do not alter theta's level rules.

## LongMemEval-S relationship

The LongMemEval-S harness exercises the same provider-level memory flow with
isolated Hermes homes per question. The current verified long+short memory run
uses a sanitized memory store, short-first reader context, and external
OpenAI-compatible reader/judge calls. The theta profile is useful operational
metadata for such runs because it reports how populated the memory store is and
whether retrieval is being treated honestly, but it is not the QA judge and it
does not by itself improve answer accuracy.

In benchmark terms:

- B200/advisory/strict promotion affect what memory is retained.
- Search/tier policy affect what evidence reaches the reader.
- Theta profile explains the resulting memory state and seniority semantics.

## Practical invariant

If a result says the agent is L3/L4, there must be real `memory.decision`
episodes. If a run only retrieved memories via prefetch, theta should show
`retrievalHitCount > 0`, `memoryUseDecisionCount == 0`, and a level no higher
than the long-term/procedure gates allow.
