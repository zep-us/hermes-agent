# Brain Theta Profile

The theta profile is the persisted per-agent experience profile derived from
the Brain memory life-log. It is named for the hippocampal theta rhythm, whose
phase separates **encoding** of new experience from **retrieval** of stored
experience: a senior agent is not one that merely retrieves, but one whose
retrieval phase demonstrably changes the work it does next.

This document is the spec that `plugins/memory/brain/theta_profile.py`
implements directly. Code and spec must change together.

## Motivation

`website/docs/developer-guide/brain-seniority-memory.md` defines six seniority
signals and the rule that *retrieval is not enough; Brain must explain how
memory changed work* (per `~/zep/brain/docs/agent-life-log-memory-boundary.md`).
The Phase 1 provider violated that rule: every prefetch hit was recorded as a
"memory-use decision", so an agent reached L3 by retrieval alone, and
`repeat_success_count` was documented but never computed. The theta profile
fixes both gaps (HANDOFF Phase 2) with honest, explicitly-defined semantics.

## Signal definitions (honest semantics)

All counts are full scans of the agent's episodes + long-term records, exactly
like `_seniority_metrics`. Cheap recompute is acceptable at MVP scale.

| Signal | Definition |
| --- | --- |
| `episodeCount` | total life-log episodes |
| `longTermCount` | promoted long-term records |
| `procedureCount` | long-term records with `category == "procedure"` |
| `artifactCount` | episodes with kind prefix `file_hub.` OR an artifact-host marker in content |
| `repeatSuccessCount` | sum over task families of successes beyond the first |
| `memoryUseDecisionCount` | episodes with `kind == "memory.decision"` ONLY — explicit, agent-recorded decisions |
| `retrievalHitCount` | episodes with `kind == "memory.use"` — prefetch hits; retrieval, NOT decisions |

Honesty rule: `prefetch()` keeps recording `kind="memory.use"` episodes exactly
as before, but those are retrieval evidence and count only toward
`retrievalHitCount`. A `kind="memory.decision"` episode is written ONLY through
the `brain_memory` tool action `record_decision`, where the agent states which
recalled memory changed its plan/tool choice/verification and how. This is
enforced: `record_event` (tool action and `scripts/brain_memory_event.py`)
rejects the reserved bookkeeping kinds `memory.decision` and `memory.use` with
an error directing the caller to `record_decision`.

Artifact-host markers: the literal `http://127.0.0.1:3100` is always matched
(backward compatible), plus the host of `FILE_HUB_URL` and `ZEP_HUB_URL` when
those env vars are set. Hosts are read once per profile computation.

## Phase balance

Computed over a rolling window of the most recent 200 episodes:

- `encodingCount`: episodes whose kind is neither `memory.use` nor
  `memory.decision` (new experience being written).
- `retrievalCount`: `memory.use` episodes in the window.
- `decisionCount`: `memory.decision` episodes in the window.
- `retrievalRatio`: `(retrievalCount + decisionCount) / windowSize`, rounded to
  4 places; `0.0` for an empty log.

A healthy senior agent shows a non-trivial retrieval ratio with a non-zero
decision count; a high retrieval ratio with zero decisions is the dishonesty
signature the profile exists to expose.

## Task families and repeat-success detection

A task family groups episodes that represent the same kind of work.

Family key, per episode:

1. Explicit: `metadata.taskFamily` when present and non-empty (preferred —
   surfaces that know their task family should set it).
2. Heuristic: `"{kind}:{tok1}-{tok2}"` where `tok1/tok2` are the first two
   significant lowercase tokens (length >= 3, stopwords stripped) of the
   episode summary (falling back to content). With no significant tokens the
   kind alone is the family.

Lifecycle/retrieval bookkeeping episodes (`session_start`, `session_end`,
`memory.use`, `memory.decision`) never form task families.

Success detection — aligned with the kinds that actually flow through
`sync_turn` / `record_event` / the Zeude drain script (which emits
`zeude.<eventType>` kinds such as `zeude.slack.command.completed` and a
`status` field):

- `metadata.success is true`, OR
- `metadata.status` in `{completed, success, succeeded}`, OR
- kind in `{task.success, task.complete, dodo.task.completed}`, OR
- kind ends with `.completed`, `.success`, or `.succeeded`.

Per family: `attempts` = episode count, `successes` = success-episode count,
`repeatSuccesses = max(0, successes - 1)` (a repeat success is a success beyond
the first in the same family), `lastAt` = max `metadata.observedAt`.
`repeatSuccessCount` is the sum of `repeatSuccesses` over all families.

## Expertise concentrations

From long-term record categories (`episodic`, `semantic`, `procedure`,
`experience`): per category `{category, count, share}` where
`share = count / longTermCount` (4 places). Top 8 by count.

## Level ladder (honest L3/L4 gates)

Levels keep their Phase 1 labels. The HIGHEST gate that passes wins
(same override-in-order structure as the existing `_seniority_metrics`):

| Level | Gate |
| --- | --- |
| `L0 fresh` | default |
| `L1 onboarded` | `longTermCount > 0` |
| `L2 practiced` | `procedureCount > 0` or `longTermCount >= 5` |
| `L3 senior` | `memoryUseDecisionCount > 0` |
| `L4 staff` | `memoryUseDecisionCount >= 3` and `procedureCount >= 2` and `repeatSuccessCount >= 1` |

`levelReasons` lists every gate that passed, plus an explicit honesty note when
`retrievalHitCount > 0` but `memoryUseDecisionCount == 0` (retrieval alone does
not reach L3).

## Payload

```json
{
  "version": 1,
  "agentId": "hermes",
  "updatedAt": "2026-06-10T00:00:00Z",
  "signals": {
    "episodeCount": 42, "longTermCount": 8, "procedureCount": 2,
    "artifactCount": 3, "repeatSuccessCount": 1,
    "memoryUseDecisionCount": 3, "retrievalHitCount": 9
  },
  "phase": {
    "encodingCount": 180, "retrievalCount": 9, "decisionCount": 3,
    "retrievalRatio": 0.0625
  },
  "taskFamilies": [
    {"family": "file_hub.upload:uploaded-deck", "attempts": 4, "successes": 3,
     "repeatSuccesses": 2, "lastAt": "2026-06-09T12:00:00Z"}
  ],
  "expertise": [
    {"category": "experience", "count": 5, "share": 0.625}
  ],
  "level": "L4 staff",
  "levelReasons": ["..."]
}
```

`taskFamilies` is the top 10 by attempts; `expertise` is the top 8 by count.

## Persistence

- SQLite: table `brain_theta_profile` in `$HERMES_HOME/brain/memory.db`,
  single row per `agent_id` (`agent_id` PRIMARY KEY, `profile_json`,
  `updated_at`; `INSERT OR REPLACE`).
- JSON mirror: `$HERMES_HOME/brain/theta-profile.json`.
- Both writes are fail-open like everything else in the provider: a
  persistence error never breaks the calling flow.
- Recompute happens after `_consolidate` and on the `status` / `profile` tool
  actions (full scan, same cost class as `_seniority_metrics`).

## Exposure surfaces

- `brain_memory` tool action `profile` returns the profile.
- `brain_memory` tool action `status` gains a `thetaProfile` key; ALL existing
  keys are kept.
- `brain_memory` tool action `record_decision` (params: a REQUIRED non-empty
  `description` of how the recalled memory changed the work; `memory_id` is
  optional metadata — when it is provided but absent from the long-term store,
  the episode metadata is annotated `recalledMemoryFound: false`) writes the
  `kind="memory.decision"` episode that makes L3+ honest. An id alone is not a
  decision.
- `scripts/brain_memory_event.py` gains a `profile` subcommand; its `status`
  output includes `thetaProfile` automatically.
- `_seniority_metrics` (inside `status.seniority`) now computes its level from
  the honest ladder above and additionally reports `retrievalHitCount` and
  `repeatSuccessCount`.

## Backward compatibility

- `prefetch()` episode recording is unchanged (`memory.use`, same signals).
- `status` keeps every existing key; `thetaProfile`, `seniority.retrievalHitCount`
  and `seniority.repeatSuccessCount` are additive.
- INTENDED semantic change: `seniority.memoryUseDecisionCount` now counts only
  explicit `memory.decision` episodes, so existing agents drop from L3 to their
  honest level until they record real decisions. This is the Phase 2 fix, not
  a regression.
- New SQLite table is `CREATE TABLE IF NOT EXISTS`; existing `memory.db` files
  upgrade in place.

## Related (same release, separate flags)

- `BRAIN_STRICT_PROMOTION=1` applies the Brain library's staged promotion
  thresholds (`importance >= 0.60`, `stability >= 0.55`,
  `promotionScore >= 0.65` — `~/zep/brain/docs/consolidation-promotion-policy.md`)
  to consolidation candidates. Implemented as Python threshold gates because
  the library's `planConsolidationPromotions()` pipeline requires parked
  short-term-generation records and identity-bearing memory graphs that the
  episode->candidate shape does not have. When a signal family is absent on a
  candidate, the fallback for that family is the mean of the candidate's
  non-ephemeral signals that belong to neither family; the ephemeral `recency`
  signal never counts, and an empty fallback set is a conservative `0.0` (so a
  plain conversation turn carrying only `taskRelevance` + `recency` is gated
  out). Default OFF: live behavior is promote-all (advisory-gated optionally).
- `BRAIN_GRAPH_SEARCH=1` expands `_search_long_term` results with 1-hop
  neighbors from the consolidation-time graph mirror (`brain_graph_edges`
  table), scored `parent_score * edge_weight * 0.3`, additive-only and capped.
  Edges are persisted on every consolidation from the Brain experiment result
  (`graph.edges`), regardless of the search flag. Default OFF.
