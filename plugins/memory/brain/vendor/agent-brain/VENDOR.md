# Vendored agent-brain provenance

- Source repo: `~/zep/brain` (local path `/Users/jaegyu.lee/zep/brain`)
- Source HEAD at vendor verification: `a99c6eaca331ae1d98558e844450114e2577416c`
- Vendored files (all byte-identical to `src/` in the source repo at that HEAD;
  verified with `cmp`):
  - `src/agent-api.js`
  - `src/hippocampus-consolidation.js`
  - `src/hippocampus-secret-policy.js`
  - `src/pagerank.js`
  - `src/runtime-phase.js`
- `package.json` is local (`@hermes/agent-brain-vendor`, ESM marker only), not
  copied from the source repo.
- Local patches: NONE. The graph edges consumed by the provider's
  `brain_graph_edges` SQLite mirror already ship in the
  `runAgentBrainExperiment()` result (`result.graph.edges` with
  `from`/`to`/`weight`/`relation`/`evidenceId`), so no JS change was needed.

## Strict promotion note (BRAIN_STRICT_PROMOTION)

The Brain library's staged promotion pipeline
(`offline-consolidation-plan-builder.js`, `batch-plan.js`,
`planConsolidationPromotions()` — see
`~/zep/brain/docs/consolidation-promotion-policy.md`) was intentionally NOT
vendored. Its candidate contract requires parked short-term-generation records
(`inactiveForRetrieval: true`), explicit young-generation importance/stability
signal captures, and an identity-bearing `createMemoryGraph()` graph — none of
which exist in this provider's episode->candidate shape. The documented
threshold gates (`importance >= 0.60`, `stability >= 0.55`,
`promotionScore >= 0.65`) are instead implemented in Python in
`plugins/memory/brain/__init__.py` (`_strict_promotion_gate`), citing that
policy doc. Revisit vendoring the JS pipeline if/when the provider adopts the
full Brain storage adapter.
