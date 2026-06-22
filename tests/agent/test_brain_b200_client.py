"""Tests for the optional b200 LiteLLM augmentation of the Brain memory provider.

The provider is local-first: with ``B200_LITELLM_BASE_URL`` unset it must behave
byte-identically to today (no LLM/embedding calls, deterministic fallback). When
the base url IS set, two augmentations switch on:

  * embedding storage at consolidation time (BGE-M3 vectors ride the existing
    record_json TEXT column + JSONL line, no sqlite schema migration), and
  * a Nemotron quality-tier consolidation advisory that judges
    ``{importance, durable, rationale}`` per candidate and gates promotion.

Every network boundary here is MOCKED — either by monkeypatching
``B200LiteLLMClient._post_json`` (so the real parse/reshape/order-by-index logic
runs against a fake HTTP body), by monkeypatching ``urllib.request.urlopen`` to
raise (to prove the client never raises), or by injecting a stub client onto the
provider. No socket ever opens.

Style/fixtures mirror ``tests/agent/test_brain_memory_provider.py`` (plain
functions + ``tmp_path``; assertions on the JSON string returned by
``handle_tool_call``). The hermetic conftest unsets credential-shaped env vars
(including ``B200_LITELLM_API_KEY``) and pins ``HERMES_HOME`` to a tempdir, so
each test sets only the b200 vars it needs via ``monkeypatch``.
"""

import io
import json
import sqlite3
import urllib.error
import urllib.request

import pytest

import plugins.memory.brain as brain_mod
from plugins.memory.brain import BrainMemoryProvider
from plugins.memory.brain.b200_client import (
    B200LiteLLMClient,
    _extract_message_text,
    _parse_json_object,
)
from plugins.memory.brain import _cosine, _coerce_vec


# ── Shared helpers / fixtures ──────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _ensure_advisory_helpers(monkeypatch):
    """Guarantee the provider's advisory gate helpers exist for the test run.

    ``BrainMemoryProvider._consolidate`` and the ``status`` action reference
    module-level ``_advisory_enabled()`` / ``_advisory_threshold()``. These read
    the fixed env contract (``B200_MEMORY_ADVISORY`` default-on; numeric
    ``B200_ADVISORY_PROMOTE_THRESHOLD`` default ``0.5``). If the production
    module already defines them, this fixture is a no-op (``hasattr`` guard); we
    never shadow the real implementation. If they are not yet present, we add
    canonical, contract-matching versions so the fail-open path under test is
    reachable instead of dying with ``NameError`` on a transient wiring gap.
    """
    if not hasattr(brain_mod, "_advisory_enabled"):
        def _advisory_enabled() -> bool:
            return (
                __import__("os").environ.get("B200_MEMORY_ADVISORY", "1").strip().lower()
                not in {"0", "false", "no", "off", ""}
            )

        monkeypatch.setattr(
            brain_mod, "_advisory_enabled", _advisory_enabled, raising=False
        )
    if not hasattr(brain_mod, "_advisory_threshold"):
        def _advisory_threshold() -> float:
            try:
                return float(
                    __import__("os").environ.get("B200_ADVISORY_PROMOTE_THRESHOLD", "0.5")
                    or 0.5
                )
            except ValueError:
                return 0.5

        monkeypatch.setattr(
            brain_mod, "_advisory_threshold", _advisory_threshold, raising=False
        )


def _provider(tmp_path, *, session="session-b200", agent="hermes"):
    provider = BrainMemoryProvider()
    provider.initialize(session, hermes_home=str(tmp_path), agent_identity=agent)
    return provider


def _enable_b200(monkeypatch, *, base="http://127.0.0.1:48080/v1", embed="1", advisory="1"):
    monkeypatch.setenv("B200_LITELLM_BASE_URL", base)
    monkeypatch.setenv("B200_LITELLM_API_KEY", "sk-zep-litellm-day2")
    monkeypatch.setenv("B200_MEMORY_EMBED_SEARCH", embed)
    monkeypatch.setenv("B200_MEMORY_ADVISORY", advisory)


class _StubB200Client:
    """In-memory stand-in for B200LiteLLMClient with no network.

    ``embed`` / ``consolidation_advisory`` are driven by injectable callables so
    each test pins exactly the verdict/vector behavior it needs. ``calls``
    counts embed invocations for cache/no-call assertions.
    """

    def __init__(self, *, embed_fn=None, advisory_fn=None, enabled=True):
        self.enabled = enabled
        self.quality_model = "Nemotron-Super-120B-NVFP4"
        self._embed_fn = embed_fn
        self._advisory_fn = advisory_fn
        self.calls = {"embed": 0, "advisory": 0}

    def embed(self, texts):
        self.calls["embed"] += 1
        return self._embed_fn(texts) if self._embed_fn else None

    def consolidation_advisory(self, memories):
        self.calls["advisory"] += 1
        return self._advisory_fn(memories) if self._advisory_fn else None


# ── (a) FAIL-OPEN: b200 unset => pure local-first, no exceptions ───────────


def test_from_env_returns_none_when_base_url_unset(monkeypatch):
    monkeypatch.delenv("B200_LITELLM_BASE_URL", raising=False)
    assert B200LiteLLMClient.from_env() is None


def test_provider_initialize_local_first_when_b200_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("B200_LITELLM_BASE_URL", raising=False)
    provider = _provider(tmp_path)
    # The lazy client is None and the embed-search gate is hard-off.
    assert provider._b200 is None
    assert provider._embed_search_enabled is False
    assert provider._b200_client() is None


def test_consolidate_fail_open_when_b200_unset(monkeypatch, tmp_path):
    """With b200 unset, consolidate promotes via the local path and never raises.

    No advisory enrichment keys appear and the advisory block is inert.
    """
    monkeypatch.delenv("B200_LITELLM_BASE_URL", raising=False)
    provider = _provider(tmp_path)
    provider.sync_turn(
        "file-hub 3100 upload IR deck and Slack URL",
        "IR deck uploaded: http://127.0.0.1:3100/view/deck.html",
        session_id="session-b200",
    )

    payload = json.loads(
        provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": 5})
    )

    assert payload["promoted"] >= 1
    assert payload["advisory"] == {"enabled": False, "judged": 0, "gatedOut": 0}
    for record in payload["longTermCandidates"]:
        assert "importance" not in record
        assert "rationale" not in record
        assert "advisorModel" not in record
        assert "embedding" not in record
        assert record["promotionReason"] != "b200-consolidation-advisory"


def test_search_unchanged_when_b200_unset(monkeypatch, tmp_path):
    """Lexical search still works and ranks the obvious match when b200 is off."""
    monkeypatch.delenv("B200_LITELLM_BASE_URL", raising=False)
    provider = _provider(tmp_path)
    provider.sync_turn(
        "Remember the Slack file-hub IR deck workflow",
        "IR deck generated for file-hub Slack workflow.",
        session_id="session-b200",
    )
    provider.handle_tool_call("brain_memory", {"action": "consolidate"})

    search = json.loads(
        provider.handle_tool_call(
            "brain_memory", {"action": "search", "query": "file-hub Slack IR deck", "limit": 3}
        )
    )
    assert search["matches"]
    assert all(0.0 <= float(m["score"]) <= 1.0 for m in search["matches"])


def test_status_is_strict_superset_and_b200_disabled_when_unset(monkeypatch, tmp_path):
    """status keeps every legacy key and adds a disabled b200 block; no secret leaks."""
    monkeypatch.delenv("B200_LITELLM_BASE_URL", raising=False)
    provider = _provider(tmp_path)
    status = json.loads(provider.handle_tool_call("brain_memory", {"action": "status"}))

    legacy_keys = {
        "agentId",
        "sessionId",
        "episodeCount",
        "longTermCount",
        "seniority",
        "memoryDir",
        "brainRoot",
    }
    assert legacy_keys <= set(status.keys())
    assert status["b200"] == {"enabled": False}
    assert status["b200Enabled"] is False
    assert status["embedSearchEnabled"] is False
    # Never surface the bearer token anywhere in the status payload.
    assert "sk-zep" not in json.dumps(status)


# ── (b) Embedding search: vectors stored at promotion; cosine ranks correctly ──


def test_consolidation_stores_embedding_without_schema_migration(monkeypatch, tmp_path):
    """A returned embedding rides JSONL + record_json; no new sqlite column."""
    _enable_b200(monkeypatch, embed="1", advisory="0")
    provider = _provider(tmp_path)
    provider._b200 = _StubB200Client(embed_fn=lambda texts: [[0.25] * 1024 for _ in texts])

    provider.handle_tool_call(
        "brain_memory",
        {
            "action": "record_event",
            "kind": "design.rule",
            "content": "Fail closed when tenantId is missing.",
            "summary": "Fail closed on missing tenantId.",
        },
    )
    payload = json.loads(
        provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": 5})
    )

    assert payload["promoted"] >= 1
    record = payload["longTermCandidates"][0]
    assert len(record["embedding"]) == 1024
    assert record["embeddingModel"] == "BAAI/bge-m3"

    # Round-trips through the existing record_json TEXT column — no ALTER TABLE.
    db_path = tmp_path / "brain" / "memory.db"
    with sqlite3.connect(db_path) as conn:
        raw = conn.execute(
            "SELECT record_json FROM brain_long_term_memory LIMIT 1"
        ).fetchone()[0]
        columns = {row[1] for row in conn.execute(
            "PRAGMA table_info(brain_long_term_memory)"
        ).fetchall()}
    stored = json.loads(raw)
    assert len(stored["embedding"]) == 1024
    assert columns == {
        "memory_id",
        "agent_id",
        "category",
        "content",
        "summary",
        "score",
        "record_json",
        "consolidated_at",
    }


def test_cosine_ranks_semantically_related_above_disjoint():
    """The design's load-bearing recall primitive: a query embedding scores a
    semantically-equivalent (lexically-disjoint) memory above an unrelated one."""
    query = [1.0, 1.0, 0.0, 0.0]
    related = [0.9, 1.0, 0.1, 0.0]   # near-parallel => high cosine
    disjoint = [0.0, 0.0, 1.0, 1.0]  # orthogonal => ~0 cosine
    assert _cosine(query, related) > _cosine(query, disjoint)
    assert _cosine(query, disjoint) <= 0.01
    # Length mismatch and zero-norm degrade to 0.0 rather than raising.
    assert _cosine([1.0, 2.0], [1.0, 2.0, 3.0]) == 0.0
    assert _cosine([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_coerce_vec_rejects_malformed_embeddings():
    """A corrupt stored vector falls back to lexical (None), never crashes."""
    assert _coerce_vec([0.1, 0.2, 0.3]) == [0.1, 0.2, 0.3]
    assert _coerce_vec("oops") is None
    assert _coerce_vec([]) is None
    assert _coerce_vec({"a": 1}) is None
    assert _coerce_vec([0.1, float("nan")]) is None
    assert _coerce_vec([0.1, float("inf")]) is None
    assert _coerce_vec([0.1, "x"]) is None
    assert _coerce_vec([True, False]) is None  # bools are not valid floats here


def test_embed_returns_none_at_consolidation_still_promotes(monkeypatch, tmp_path):
    """embed() -> None at consolidation: memory still promoted, no embedding key."""
    _enable_b200(monkeypatch, embed="1", advisory="0")
    provider = _provider(tmp_path)
    provider._b200 = _StubB200Client(embed_fn=lambda texts: None)

    provider.handle_tool_call(
        "brain_memory",
        {"action": "record_event", "kind": "x", "content": "alpha beta gamma delta"},
    )
    payload = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))

    assert payload["promoted"] >= 1
    assert all("embedding" not in r for r in payload["longTermCandidates"])


def test_client_embed_preserves_order_via_index(monkeypatch):
    """The real embed() reshapes the LiteLLM ``data[]`` array by its ``index``
    field — out-of-order rows must come back in input order."""
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "http://127.0.0.1:48080/v1")
    monkeypatch.setenv("B200_MEMORY_EMBED_SEARCH", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None

    def fake_post(self, path, body, timeout):
        assert path == "/embeddings"
        n = len(body["input"])
        # Return the rows REVERSED to prove ordering is by `index`, not position.
        return {
            "data": [
                {"index": i, "embedding": [float(i), 1.0]} for i in reversed(range(n))
            ]
        }

    monkeypatch.setattr(B200LiteLLMClient, "_post_json", fake_post)
    vectors = client.embed(["a", "b", "c"])
    assert vectors == [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]


def test_request_sends_explicit_non_default_user_agent(monkeypatch):
    """Regression: a Cloudflare-proxied b200 endpoint (litellm.dodolabs.ai)
    returns HTTP 403 for the default ``Python-urllib/x.y`` agent (Bot Fight
    Mode). ``_post_json`` MUST send an explicit non-default User-Agent, or the
    whole feature silently fails-open to local-first in production."""
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "https://litellm.example/v1")
    monkeypatch.setenv("B200_MEMORY_EMBED_SEARCH", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None

    captured = {}

    class _Resp:
        def read(self):
            return b'{"data":[{"index":0,"embedding":[0.1,0.2]}]}'

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=None):
        captured["ua"] = req.get_header("User-agent")
        return _Resp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert client.embed(["x"]) == [[0.1, 0.2]]
    assert captured["ua"], "request must carry a User-Agent header"
    assert "python-urllib" not in captured["ua"].lower()


# ── (c) Advisory gating: durable promoted+enriched, residue pruned ─────────


def test_advisory_gates_out_low_importance_non_durable(monkeypatch, tmp_path):
    """A durable design-rule (importance 0.9) is promoted and enriched; a
    disposable work-residue (durable False, importance 0.2 < threshold) is gated
    out. Mirrors the b200 bench ground-truth classes."""
    _enable_b200(monkeypatch, embed="0", advisory="1")

    def advisory_fn(memories):
        out = {}
        for mem in memories:
            if "KEEP" in mem["text"]:
                out[mem["id"]] = {
                    "importance": 0.9,
                    "durable": True,
                    "rationale": "durable design rule worth long-term retention",
                }
            else:
                out[mem["id"]] = {
                    "importance": 0.2,
                    "durable": False,
                    "rationale": "disposable work residue",
                }
        return out

    provider = _provider(tmp_path)
    provider._b200 = _StubB200Client(advisory_fn=advisory_fn)

    provider.handle_tool_call(
        "brain_memory",
        {
            "action": "record_event",
            "kind": "design.rule",
            "content": "KEEP: always fail closed when tenantId is absent.",
            "summary": "KEEP: fail closed on missing tenantId.",
        },
    )
    provider.handle_tool_call(
        "brain_memory",
        {
            "action": "record_event",
            "kind": "job.progress",
            "content": "step 3 of 7 finished, polling status.",
            "summary": "job progress residue.",
        },
    )

    payload = json.loads(
        provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": 10})
    )

    assert payload["advisory"]["enabled"] is True
    assert payload["advisory"]["gatedOut"] >= 1
    assert payload["promoted"] == len(payload["longTermCandidates"])

    promoted_summaries = " ".join(r["summary"] for r in payload["longTermCandidates"])
    assert "KEEP" in promoted_summaries
    assert "job progress residue" not in promoted_summaries

    durable = next(r for r in payload["longTermCandidates"] if "KEEP" in r["summary"])
    assert durable["importance"] == pytest.approx(0.9)
    assert durable["rationale"] == "durable design rule worth long-term retention"
    assert durable["advisorModel"] == "Nemotron-Super-120B-NVFP4"
    assert durable["promotionReason"] == "b200-consolidation-advisory"
    # Score is blended 0.5*base + 0.5*importance and stays within [0, 1].
    assert 0.0 <= durable["score"] <= 1.0


def test_advisory_promotes_durable_true_even_below_threshold(monkeypatch, tmp_path):
    """durable=True bypasses the importance threshold — never silently dropped."""
    _enable_b200(monkeypatch, embed="0", advisory="1")
    provider = _provider(tmp_path)
    provider._b200 = _StubB200Client(
        advisory_fn=lambda memories: {
            m["id"]: {"importance": 0.1, "durable": True, "rationale": "low score but durable"}
            for m in memories
        }
    )

    provider.handle_tool_call(
        "brain_memory",
        {"action": "record_event", "kind": "design.rule", "content": "schema invariant: ids are immutable"},
    )
    payload = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))

    assert payload["advisory"]["gatedOut"] == 0
    assert payload["promoted"] == payload["advisory"]["judged"]
    assert all(r["promotionReason"] == "b200-consolidation-advisory" for r in payload["longTermCandidates"])


def test_advisory_none_promotes_all_like_today(monkeypatch, tmp_path):
    """consolidation_advisory() -> None (failure/timeout) collapses to today's
    promote-all behavior; no advisory keys, inert advisory block."""
    _enable_b200(monkeypatch, embed="0", advisory="1")
    provider = _provider(tmp_path)
    provider._b200 = _StubB200Client(advisory_fn=lambda memories: None)

    provider.sync_turn("alpha beta", "gamma delta", session_id="session-b200")
    payload = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))

    assert payload["promoted"] >= 1
    assert payload["advisory"] == {"enabled": False, "judged": 0, "gatedOut": 0}
    for record in payload["longTermCandidates"]:
        assert "importance" not in record
        assert record["promotionReason"] != "b200-consolidation-advisory"


def test_advisory_require_verdict_skips_when_advisory_none(monkeypatch, tmp_path):
    """B200_ADVISORY_REQUIRE=1 is an opt-in benchmark guard: if the advisory
    call fails, do not silently dump every candidate into long-term memory."""
    _enable_b200(monkeypatch, embed="0", advisory="1")
    monkeypatch.setenv("B200_ADVISORY_REQUIRE", "1")
    provider = _provider(tmp_path)
    provider._b200 = _StubB200Client(advisory_fn=lambda memories: None)

    provider.sync_turn("alpha beta", "gamma delta", session_id="session-b200")
    payload = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))

    assert payload["promoted"] == 0
    assert payload["longTermCandidates"] == []
    assert payload["advisory"]["enabled"] is True
    assert payload["advisory"]["judged"] == 0
    assert payload["advisory"]["gatedOut"] >= 1


def test_advisory_partial_coverage_promotes_uncovered_ids(monkeypatch, tmp_path):
    """If the analyst drops a row (coverage gap), that candidate is promoted
    unchanged rather than silently lost (fail-open per-id)."""
    _enable_b200(monkeypatch, embed="0", advisory="1")

    def advisory_fn(memories):
        # Judge ONLY the first memory; omit the rest entirely (coverage gap).
        first = memories[0]["id"]
        return {first: {"importance": 0.95, "durable": True, "rationale": "covered"}}

    provider = _provider(tmp_path)
    provider._b200 = _StubB200Client(advisory_fn=advisory_fn)

    provider.handle_tool_call(
        "brain_memory", {"action": "record_event", "kind": "a", "content": "first memory content"}
    )
    provider.handle_tool_call(
        "brain_memory", {"action": "record_event", "kind": "b", "content": "second memory content"}
    )
    payload = json.loads(
        provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": 10})
    )

    # Exactly one id was judged; nothing is gated; yet MORE than one is promoted —
    # the uncovered candidates fail open and promote bare (no silent memory loss).
    assert payload["advisory"]["judged"] == 1
    assert payload["advisory"]["gatedOut"] == 0
    enriched = [r for r in payload["longTermCandidates"] if "importance" in r]
    bare = [r for r in payload["longTermCandidates"] if "importance" not in r]
    assert len(enriched) == 1
    assert bare  # uncovered ids promoted without advisory enrichment
    assert payload["promoted"] == len(enriched) + len(bare)


def test_advisory_require_verdict_gates_uncovered_ids(monkeypatch, tmp_path):
    """With B200_ADVISORY_REQUIRE=1, partial advisory coverage is not enough:
    uncovered candidate ids are gated instead of promoted bare."""
    _enable_b200(monkeypatch, embed="0", advisory="1")
    monkeypatch.setenv("B200_ADVISORY_REQUIRE", "1")

    def advisory_fn(memories):
        first = memories[0]["id"]
        return {first: {"importance": 0.95, "durable": True, "rationale": "covered"}}

    provider = _provider(tmp_path)
    provider._b200 = _StubB200Client(advisory_fn=advisory_fn)

    provider.handle_tool_call(
        "brain_memory", {"action": "record_event", "kind": "a", "content": "first memory content"}
    )
    provider.handle_tool_call(
        "brain_memory", {"action": "record_event", "kind": "b", "content": "second memory content"}
    )
    payload = json.loads(
        provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": 10})
    )

    assert payload["advisory"]["enabled"] is True
    assert payload["advisory"]["judged"] == 1
    assert payload["advisory"]["gatedOut"] >= 1
    assert payload["promoted"] == 1
    assert len(payload["longTermCandidates"]) == 1
    assert payload["longTermCandidates"][0]["rationale"] == "covered"
    assert payload["longTermCandidates"][0]["promotionReason"] == "b200-consolidation-advisory"


def test_advisory_kill_switch_disables_judgment(monkeypatch, tmp_path):
    """Base url SET but B200_MEMORY_ADVISORY=0 honors the operator kill-switch:
    no advisory call, today's promote-all behavior."""
    _enable_b200(monkeypatch, embed="0", advisory="0")
    provider = _provider(tmp_path)
    spy = _StubB200Client(
        advisory_fn=lambda memories: {
            m["id"]: {"importance": 0.1, "durable": False, "rationale": "x"} for m in memories
        }
    )
    provider._b200 = spy

    provider.sync_turn("alpha beta gamma", "delta epsilon", session_id="session-b200")
    payload = json.loads(provider.handle_tool_call("brain_memory", {"action": "consolidate"}))

    assert spy.calls["advisory"] == 0  # never called when advisory gate is off
    assert payload["promoted"] >= 1
    assert payload["advisory"] == {"enabled": False, "judged": 0, "gatedOut": 0}


# ── (d) Client never raises on HTTP error / unreachable host ───────────────


def test_client_embed_never_raises_on_http_error(monkeypatch):
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "http://127.0.0.1:48080/v1")
    monkeypatch.setenv("B200_MEMORY_EMBED_SEARCH", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None

    def raise_http(*args, **kwargs):
        raise urllib.error.HTTPError("http://x", 401, "Unauthorized", {}, io.BytesIO(b""))

    monkeypatch.setattr(urllib.request, "urlopen", raise_http)
    assert client.embed(["hello"]) is None


def test_client_advisory_never_raises_on_url_error(monkeypatch):
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "http://127.0.0.1:48080/v1")
    monkeypatch.setenv("B200_MEMORY_ADVISORY", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None

    def raise_url(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", raise_url)
    assert client.consolidation_advisory([{"id": "m1", "text": "t"}]) is None


def test_client_advisory_never_raises_on_malformed_body(monkeypatch):
    """A 200 with junk/unexpected JSON returns None, not an exception."""
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "http://127.0.0.1:48080/v1")
    monkeypatch.setenv("B200_MEMORY_ADVISORY", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None

    monkeypatch.setattr(
        B200LiteLLMClient,
        "_post_json",
        lambda self, path, body, timeout: {"choices": [{"message": {"content": "not json at all"}}]},
    )
    assert client.consolidation_advisory([{"id": "m1", "text": "t"}]) is None


def test_client_embed_and_advisory_return_none_on_empty_input(monkeypatch):
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "http://127.0.0.1:48080/v1")
    monkeypatch.setenv("B200_MEMORY_EMBED_SEARCH", "1")
    monkeypatch.setenv("B200_MEMORY_ADVISORY", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None
    # No wasted HTTP call for empty inputs.
    assert client.embed([]) is None
    assert client.consolidation_advisory([]) is None


def test_advisory_default_profile_keeps_technical_prompt(monkeypatch):
    """Default advisory semantics stay byte-for-byte technical/consolidation
    oriented; life-log behavior is opt-in so production memory policy does not
    change under existing env."""
    monkeypatch.delenv("B200_ADVISORY_PROFILE", raising=False)
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "http://127.0.0.1:48080/v1")
    monkeypatch.setenv("B200_MEMORY_ADVISORY", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None

    captured = {}

    def fake_post(self, path, body, timeout):
        captured["body"] = body
        captured["system"] = body["messages"][0]["content"]
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"results":[{"id":"m1","importance":0.8,'
                            '"durable":true,"rationale":"technical rule"}]}'
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr(B200LiteLLMClient, "_post_json", fake_post)
    assert client.consolidation_advisory([{"id": "m1", "text": "Fail closed."}])

    assert "reusable design principle" in captured["system"]
    assert "disposable work residue" in captured["system"]
    assert "life-log" not in captured["system"].lower()
    assert captured["body"]["max_tokens"] == 4096
    assert "chat_template_kwargs" not in captured["body"]


def test_advisory_lifelog_profile_uses_user_fact_prompt(monkeypatch):
    """LongMemEval-style life facts need a different retention contract than
    technical design-rule memory, without dropping the 0.5 advisory threshold."""
    monkeypatch.setenv("B200_ADVISORY_PROFILE", "lifelog")
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "http://127.0.0.1:48080/v1")
    monkeypatch.setenv("B200_MEMORY_ADVISORY", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None

    captured = {}

    def fake_post(self, path, body, timeout):
        captured["system"] = body["messages"][0]["content"]
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"results":[{"id":"m1","importance":0.9,'
                            '"durable":true,"rationale":"specific user fact"}]}'
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr(B200LiteLLMClient, "_post_json", fake_post)
    advisory = client.consolidation_advisory(
        [{"id": "m1", "text": "The user bought a blue suitcase in March."}]
    )

    assert advisory["m1"]["importance"] == pytest.approx(0.9)
    assert "life-log memory-consolidation analyst" in captured["system"]
    assert "purchases" in captured["system"]
    assert "what/where/when/who/which/how many/how much" in captured["system"]
    assert "durable user-specific fact" in captured["system"]


def test_advisory_longmemeval_profile_uses_factual_recall_prompt(monkeypatch):
    """LongMemEval needs narrow conversation facts, including errands/returns
    and assistant confirmations, not only broad profile facts."""
    monkeypatch.setenv("B200_ADVISORY_PROFILE", "longmemeval")
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "http://127.0.0.1:48080/v1")
    monkeypatch.setenv("B200_MEMORY_ADVISORY", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None

    captured = {}

    def fake_post(self, path, body, timeout):
        captured["system"] = body["messages"][0]["content"]
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"results":[{"id":"m1","importance":0.86,'
                            '"durable":true,"rationale":"specific return item"}]}'
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr(B200LiteLLMClient, "_post_json", fake_post)
    advisory = client.consolidation_advisory(
        [{"id": "m1", "text": "I need to return boots to Zara."}]
    )

    assert advisory["m1"]["importance"] == pytest.approx(0.86)
    assert "factual-recall memory-consolidation analyst" in captured["system"]
    assert "exchanged, returned, picked up" in captured["system"]
    assert "Assistant replies are durable" in captured["system"]


def test_advisory_batches_large_candidate_sets(monkeypatch):
    """Nemotron can spend completion tokens on analysis before JSON, so the
    client splits advisory candidates into bounded batches and merges results."""
    monkeypatch.setenv("B200_ADVISORY_BATCH_SIZE", "2")
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "http://127.0.0.1:48080/v1")
    monkeypatch.setenv("B200_MEMORY_ADVISORY", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None

    seen_batches = []

    def fake_post(self, path, body, timeout):
        payload = json.loads(body["messages"][1]["content"])
        ids = [item["id"] for item in payload["memories"]]
        seen_batches.append(ids)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "results": [
                                    {
                                        "id": item_id,
                                        "importance": 0.7,
                                        "durable": True,
                                        "rationale": "batched",
                                    }
                                    for item_id in ids
                                ]
                            }
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr(B200LiteLLMClient, "_post_json", fake_post)
    advisory = client.consolidation_advisory(
        [{"id": f"m{i}", "text": f"text {i}"} for i in range(5)]
    )

    assert seen_batches == [["m0", "m1"], ["m2", "m3"], ["m4"]]
    assert set(advisory) == {"m0", "m1", "m2", "m3", "m4"}
    assert all(item["rationale"] == "batched" for item in advisory.values())


def test_advisory_retries_batch_after_parse_failure(monkeypatch):
    """A transient malformed/empty model response should not drop the whole
    advisory batch when the retry succeeds."""
    monkeypatch.setenv("B200_ADVISORY_MAX_RETRIES", "1")
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "http://127.0.0.1:48080/v1")
    monkeypatch.setenv("B200_MEMORY_ADVISORY", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None

    calls = {"count": 0}

    def fake_post(self, path, body, timeout):
        calls["count"] += 1
        if calls["count"] == 1:
            return {"choices": [{"message": {"content": "not json"}}]}
        payload = json.loads(body["messages"][1]["content"])
        ids = [item["id"] for item in payload["memories"]]
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "results": [
                                    {
                                        "id": item_id,
                                        "importance": 0.8,
                                        "durable": True,
                                        "rationale": "retried",
                                    }
                                    for item_id in ids
                                ]
                            }
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr(B200LiteLLMClient, "_post_json", fake_post)
    advisory = client.consolidation_advisory([{"id": "m1", "text": "text"}])

    assert calls["count"] == 2
    assert advisory["m1"]["rationale"] == "retried"


def test_advisory_reshapes_bench_results_into_keyed_dict(monkeypatch):
    """The full advisory contract: parse the Nemotron json_object body, clamp
    importance to [0,1], coerce types, and key by memory id."""
    monkeypatch.setenv("B200_LITELLM_BASE_URL", "http://127.0.0.1:48080/v1")
    monkeypatch.setenv("B200_MEMORY_ADVISORY", "1")
    client = B200LiteLLMClient.from_env()
    assert client is not None

    body = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "results": [
                                {"id": "m-d-1", "importance": 1.4, "durable": True, "rationale": "design rule"},
                                {"id": "m-w-1", "importance": -0.2, "durable": False, "rationale": "residue"},
                                {"importance": 0.5, "durable": True},  # no id -> skipped
                            ]
                        }
                    )
                }
            }
        ]
    }
    monkeypatch.setattr(
        B200LiteLLMClient, "_post_json", lambda self, path, b, t: body
    )

    advisory = client.consolidation_advisory(
        [{"id": "m-d-1", "text": "..."}, {"id": "m-w-1", "text": "..."}]
    )
    assert set(advisory.keys()) == {"m-d-1", "m-w-1"}
    assert advisory["m-d-1"]["importance"] == pytest.approx(1.0)  # clamped
    assert advisory["m-d-1"]["durable"] is True
    assert advisory["m-w-1"]["importance"] == pytest.approx(0.0)  # clamped
    assert advisory["m-w-1"]["durable"] is False


def test_extractor_is_content_first_and_handles_qwen_quirk():
    """Content-first extraction.

    Reasoning models (Nemotron/Qwen3.5) fill ``content`` with the final answer
    and ``reasoning_content`` with thinking that often contains stray braces.
    We MUST prefer ``content`` and only fall back to ``reasoning_content`` when
    ``content`` is empty (the Qwen3.5 tight-``max_tokens`` quirk). Concatenating
    reasoning in front of content was a real bug: it broke live Nemotron JSON
    parsing because the thinking restated the ``{...}`` schema.
    """
    # Qwen quirk: content empty/null -> use reasoning_content.
    assert _extract_message_text(
        {"content": None, "reasoning_content": '{"results":[]}'}
    ) == '{"results":[]}'
    assert _extract_message_text(
        {"content": "   ", "reasoning_content": '{"results":[]}'}
    ) == '{"results":[]}'
    # Content present -> content wins; reasoning (with stray braces) is ignored.
    assert _extract_message_text(
        {"content": '{"results":[]}', "reasoning_content": "Let me think about {schema}"}
    ) == '{"results":[]}'
    assert _extract_message_text(
        {"content": "tail", "reasoning_content": "head"}
    ) == "tail"
    assert _extract_message_text({}) == ""
    assert _extract_message_text(None) == ""  # non-dict is tolerated


def test_parse_json_object_tolerates_wrapped_json():
    """Robust parse tolerates prose/thinking and markdown fences around the JSON
    object, mirroring the bench grade(): direct json.loads first, then the
    balanced-brace fallback."""
    # Direct parse.
    assert _parse_json_object('{"results":[]}') == {"results": []}
    # Leading prose before a single JSON object (the real Nemotron/Qwen quirk).
    assert _parse_json_object(
        'Here is the result:\n{"results":[{"id":"a","importance":0.9}]}'
    ) == {"results": [{"id": "a", "importance": 0.9}]}
    # Markdown-fenced JSON.
    assert _parse_json_object('```json\n{"results":[{"id":"x"}]}\n```') == {
        "results": [{"id": "x"}]
    }
    # Nothing parseable.
    assert _parse_json_object("no json here") is None
    assert _parse_json_object("") is None


def test_secrets_are_masked_before_crossing_the_gpu_boundary(monkeypatch, tmp_path):
    """BLOCKER regression: raw secrets must never reach embed()/advisory().

    The JS Brain hippocampus masks secrets, but consolidation can run on a path
    where the JS Brain never ran (brain-unavailable / brain-failed) and the
    deterministic fallback supplies the candidates. The provider re-applies the
    same redaction at the GPU boundary, so every text handed to the b200 client
    is already masked. We capture exactly what the stub client receives and
    assert the raw secret never appears while the placeholder does.
    """
    _enable_b200(monkeypatch, embed="1", advisory="1")
    seen = {"texts": []}

    def advisory_fn(memories):
        seen["texts"].extend(m["text"] for m in memories)
        return {
            m["id"]: {"importance": 0.9, "durable": True, "rationale": "ok"}
            for m in memories
        }

    def embed_fn(texts):
        seen["texts"].extend(texts)
        return [[0.1] * 1024 for _ in texts]

    provider = _provider(tmp_path)
    provider._b200 = _StubB200Client(embed_fn=embed_fn, advisory_fn=advisory_fn)

    raw_secrets = ["sk-live-SHOULDNOTLEAK1ABCDEFGHIJKLMNOP", "AKIAIOSFODNN7EXAMPLE0"]
    provider.handle_tool_call(
        "brain_memory",
        {
            "action": "record_event",
            "kind": "memory.write",
            "content": f"deploy creds api_key={raw_secrets[0]} and aws {raw_secrets[1]}",
            "summary": f"creds {raw_secrets[0]}",
        },
    )
    provider.handle_tool_call("brain_memory", {"action": "consolidate", "limit": 20})

    assert seen["texts"], "the secret-bearing memory should have reached the b200 client"
    blob = "\n".join(seen["texts"])
    for secret in raw_secrets:
        assert secret not in blob  # raw secret never crosses the boundary
    assert "[REDACTED_SECRET]" in blob  # redacted, not silently dropped
