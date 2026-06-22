# Hermes Brain Seniority Memory

Hermes agents need memory that grows with work, not just a larger context
window. The target architecture is:

```text
Slack / Zeude / CLI / sandbox tools
  -> Hermes episodic life-log
  -> Brain hippocampus consolidation
  -> Hermes long-term memory
  -> retrieval + memory-use decisions in later tasks
```

This mirrors the contracts in `~/zep/brain` and the operational pattern in
`ouroboros-family`:

- runtime owns execution and phase;
- Brain owns consolidation and memory identity;
- a canonical local store owns raw life-log evidence;
- graph/search mirrors are derived and may lag.

## Memory Layers

### 1. Episodic Life-Log

Hermes records every meaningful agent experience as an episode:

- Slack request and response metadata;
- Zeude sandbox command and result;
- file-hub upload result and artifact URL;
- skill sync events from Zeude;
- tool calls, delegated subagent tasks, built-in memory writes;
- session start/end and context-compression boundaries.

The first implementation is the `brain` memory provider under
`plugins/memory/brain`. It writes JSONL to:

```text
$HERMES_HOME/brain/episodes.jsonl
```

It also writes the same records to:

```text
$HERMES_HOME/brain/memory.db
```

SQLite is the operational durable store. JSONL stays as an append-only audit and
compatibility trail. Reads prefer SQLite when it exists.

Each episode has stable source fields:

- `id`
- `kind`
- `content`
- `summary`
- `references`
- `signals`
- `metadata.agentId`
- `metadata.sessionId`
- `metadata.observedAt`

This is the equivalent of `ouroboros-family`'s SQL review brain capture tables:
raw evidence is canonical, graph/search views are derived.

### 2. Hippocampus

Consolidation is offline and idle-gated. Hermes should not promote memory while
actively responding to a user. The provider calls `~/zep/brain/src/agent-api.js`
with:

```json
{
  "runtime": { "phase": "idle", "authority": "caller" },
  "iterations": 90,
  "hippocampus": { "enabled": true }
}
```

Brain then:

- builds an agent-scoped graph;
- creates session-continuity, shared-concept, and tool-reference edges;
- runs weighted PageRank;
- applies hippocampus secret filtering;
- returns top-k long-term candidates.

The rule is the same as `~/zep/brain/docs/memory-identity-contract.md`: caller
phase opens the offline window; heuristics do not authorize writes.

### 3. Long-Term Memory

Promoted records are written to:

```text
$HERMES_HOME/brain/long-term-memory.jsonl
$HERMES_HOME/brain/memory.db
```

The SQLite table uses `memory_id` as a primary key, so repeated consolidation
does not duplicate the same durable memory. This follows the Brain persistence
contract's stable identity rule even before Hermes adopts the full Brain
storage adapter.

These records are not immutable identity. They are experience:

- `episodic`: what happened in prior Slack/Zeude/sandbox sessions;
- `semantic`: durable project/user facts;
- `procedure`: learned playbooks from repeated tasks;
- `experience`: broad lessons that affect planning.

Learned traits stay long-term memories with provenance. They must not overwrite
agent identity, persona, or safety constraints.

## Seniority Model

An agent becomes "senior" when later tasks are measurably changed by prior
experience. Seniority is not a title; it is an evidence-backed retrieval loop.

Hermes should expose these signals:

- `episode_count`: raw life-log size;
- `long_term_count`: promoted memories;
- `procedure_count`: learned playbooks;
- `artifact_count`: file-hub/PR/report outputs;
- `repeat_success_count`: repeated successful task family;
- `memory_use_decision_count`: later plans changed by recalled memory.

Seniority levels can be computed from those counts:

```text
L0 fresh       no promoted memory
L1 onboarded   has episodic recall
L2 practiced   has repeated task-family patterns
L3 senior      uses prior procedures to change plans
L4 staff       memory affects delegation, verification, and risk calls
```

The key promotion from L2 to L3 is a recorded memory-use decision:

```text
Task N retrieved memory M.
M changed implementation plan / tool choice / verification plan.
The task completed with evidence.
```

This follows `~/zep/brain/docs/agent-life-log-memory-boundary.md`: retrieval is
not enough; Brain must explain how memory changed work.

These semantics are honest by construction: prefetch hits are recorded as
`memory.use` episodes and count only toward `retrievalHitCount`, while
`memory_use_decision_count` counts only explicit `memory.decision` episodes
written through the `record_decision` tool action. The full signal, phase, and
ladder spec lives in `docs/brain-theta-profile.md`, implemented by the
persisted theta profile (`brain_theta_profile` SQLite table plus
`$HERMES_HOME/brain/theta-profile.json`).

## Slack / Zeude / File Hub Integration

For the current AX flow:

1. Slack Socket Mode delivers a message locally without a public callback.
2. Zeude routes the Slack event to the sandbox over AX WebSocket.
3. The sandbox can access file-hub at `http://127.0.0.1:3100` or its Docker host
   equivalent.
4. Zeude can sync skills into the sandbox.
5. Hermes records all of those events as episodes.
6. At session end or idle, Brain consolidates the episodes into long-term
   project experience.

Example durable lesson:

```text
When Slack asks for an IR deck in AX local E2E, create HTML in sandbox, upload
to local file-hub 3100 with the configured access key, and return the 3100 view
URL in the Slack thread.
```

That lesson is procedural long-term memory. On the next similar request, Hermes
should retrieve it before choosing tools.

## Current Implementation

The MVP provider exists at:

```text
plugins/memory/brain/
```

Enable it via Hermes config:

```yaml
memory:
  provider: brain
```

Useful tool calls:

```json
{"action": "status"}
{"action": "search", "query": "Slack file-hub IR deck", "limit": 5}
{"action": "consolidate", "limit": 5}
{"action": "record_event", "kind": "file_hub.upload", "content": "Uploaded IR deck to http://127.0.0.1:3100/view/deck.html"}
{"action": "record_decision", "memory_id": "mem-abc123", "description": "Recalled 3100 upload procedure; chose file-hub upload over inline reply."}
{"action": "profile"}
```

The provider is local-first and safe to run without a Brain service. If
`~/zep/brain/src/agent-api.js` is available, it uses Brain's PageRank and
hippocampus path. If not, it keeps episodes and falls back to deterministic
signal-score promotion so no life-log is lost.

`status` returns a seniority summary (plus the full profile under a
`thetaProfile` key):

```json
{
  "level": "L3 senior",
  "episodeCount": 42,
  "longTermCount": 8,
  "procedureCount": 2,
  "artifactCount": 3,
  "repeatSuccessCount": 1,
  "memoryUseDecisionCount": 1,
  "retrievalHitCount": 9
}
```

`record_event` is the bridge for runtime events that do not naturally appear as
conversation turns. Zeude and sandbox adapters should call it for
`file_hub.upload`, `zeude.skill_sync`, `sandbox.command`, and
`slack.thread_reply` events until those surfaces get first-class provider hooks.

Headless runtimes can use the script form without starting an interactive
Hermes agent:

```bash
python scripts/brain_memory_event.py \
  --hermes-home "$HERMES_HOME" \
  --agent-id hermes \
  --session-id "$SANDBOX_ID" \
  --workspace ax \
  --platform zeude \
  record \
  --kind zeude.skill_sync \
  --content "Zeude synced the IR deck skill into the sandbox." \
  --consolidate
```

Sandbox file-hub upload example:

```bash
python scripts/brain_memory_event.py \
  --hermes-home "$HERMES_HOME" \
  --agent-id hermes \
  --session-id "$SANDBOX_ID" \
  --workspace ax \
  --platform sandbox \
  record \
  --kind file_hub.upload \
  --content "Uploaded IR deck to http://127.0.0.1:3100/view/ax-ir-deck.html" \
  --consolidate
```

Zeude Slack route already records sandbox events such as
`slack.message.received` and `slack.command.completed`. A bridge job can drain
those events into Hermes memory with the same script:

```bash
python scripts/brain_memory_event.py \
  --hermes-home "$HERMES_HOME" \
  --agent-id hermes \
  --session-id "$SANDBOX_ID" \
  --workspace ax \
  --platform zeude \
  record \
  --kind sandbox.command \
  --content "Slack command completed for #1_개발팀 and returned a 3100 file-hub URL." \
  --consolidate
```

For an automatic bridge, use the Zeude drain script. It reads
`GET /api/sandboxes/:id/events`, skips already-drained event IDs through a
checkpoint file, and records new events into Brain memory:

```bash
python scripts/brain_memory_drain_zeude.py \
  --zeude-url http://127.0.0.1:3102 \
  --sandbox-id "$SANDBOX_ID" \
  --hermes-home "$HERMES_HOME" \
  --agent-id hermes \
  --workspace ax \
  --consolidate
```

If Zeude is protected with `AX_CONTROL_PLANE_TOKEN`, pass it with
`--control-token`.

For continuous local operation:

```bash
python scripts/brain_memory_drain_zeude.py \
  --zeude-url http://127.0.0.1:3102 \
  --sandbox-id "$SANDBOX_ID" \
  --hermes-home "$HERMES_HOME" \
  --agent-id hermes \
  --workspace ax \
  --consolidate \
  --watch \
  --interval-seconds 30
```

This keeps the agent's episodic memory warm while Slack Socket Mode and Zeude
are running locally.

## Next Engineering Steps

1. Replace JSONL long-term storage with the strict Brain long-term persistence
   schema once the default SQLite adapter is ready. Strict staged promotion
   thresholds are already available behind `BRAIN_STRICT_PROMOTION=1`
   (Python port of `~/zep/brain/docs/consolidation-promotion-policy.md`;
   default off keeps promote-all).
2. DONE — explicit `memory.decision` writes exist via the `record_decision`
   tool action, and the theta profile (`docs/brain-theta-profile.md`) computes
   the honest ladder, phase balance, task families, and `repeatSuccessCount`.
3. DONE — consolidation mirrors Brain graph edges into the derived
   `brain_graph_edges` SQLite table; `BRAIN_GRAPH_SEARCH=1` adds additive
   1-hop neighbor expansion to search. SQL/JSONL remains canonical; graph
   state is never the authority.
4. Add sandbox event hooks for file-hub uploads and Zeude skill sync so those
   events become first-class episodes instead of inferred conversation text.
5. Add a seniority dashboard in Zeude using the metrics above.
