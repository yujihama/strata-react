"""Invariance and unit tests for Pillars II & III (`abi.py` and `epochs.py`)."""

from __future__ import annotations

import hashlib
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
import pytest
import tiktoken

from strata_react.abi import (
    KernelABI,
    TodoTracker,
    serialize_dynamic_tools_for_comparison,
)
from strata_react.epochs import (
    DEFAULT_KERNEL_CONSTITUTION,
    LEAF_SUBAGENT_TIER1_5_CONTRACT,
    MAX_CACHE_BREAKPOINTS,
    NO_FOLD_DEFAULT_MODEL_PREFIXES,
    StratifiedContextManager,
    count_tokens,
    extract_model_name,
    resolve_epoch_folding_policy,
    strip_bound_reasoning_blocks,
)
from strata_react.types import EpochCheckpoint, HandleDigest


def _make_domain_tools(count: int) -> dict[str, StructuredTool]:
    """Generate `count` realistic synthetic domain/MCP StructuredTools."""

    def _make_schema(idx: int) -> type[BaseModel]:
        return type(
            f"Tool{idx}Args",
            (BaseModel,),
            {
                "__annotations__": {
                    "service": str,
                    "environment": str,
                    "limit": int,
                    "include_trace": bool,
                },
                "service": Field(..., description=f"Target service identifier for tool {idx}."),
                "environment": Field(
                    default="prod",
                    description="Deployment environment (dev, staging, prod).",
                ),
                "limit": Field(
                    default=100,
                    description="Maximum number of records to return from query.",
                ),
                "include_trace": Field(
                    default=False,
                    description="Whether to include verbose distributed trace spans.",
                ),
            },
        )

    def _stub(**kwargs: object) -> str:
        return json.dumps(kwargs)

    tools: dict[str, StructuredTool] = {}
    for i in range(count):
        name = f"domain_op_{i:02d}"
        tools[name] = StructuredTool(
            name=name,
            description=(
                f"Execute domain diagnostic operation {i} against telemetry, "
                f"deployments, or configuration stores with structured filtering."
            ),
            args_schema=_make_schema(i),
            func=_stub,
        )
    return tools


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_abi_schema_byte_invariant_across_5_20_50_tools() -> None:
    abi_empty = KernelABI()
    baseline = abi_empty.serialized_tools_json()
    baseline_hash = abi_empty.serialized_tools_sha256()

    assert len(abi_empty.tools) == 3
    assert isinstance(abi_empty.tools, tuple)
    assert [t.name for t in abi_empty.tools] == [
        "execute_eag",
        "inspect_handle",
        "delegate_wave",
    ]

    for count in (5, 20, 50):
        abi = KernelABI(tools=_make_domain_tools(count))
        assert abi.serialized_tools_json() == baseline
        assert abi.serialized_tools_sha256() == baseline_hash
        # Also verify incremental registration preserves exact bytes
        abi_empty.register_tools(_make_domain_tools(count), replace=True)
        assert abi_empty.serialized_tools_json() == baseline
        assert abi_empty.serialized_tools_sha256() == baseline_hash


def test_static_signature_directory_massively_compresses_50_tools() -> None:
    tools = _make_domain_tools(50)
    abi = KernelABI(tools=tools)

    sig_dir = abi.compile_static_signature_directory(max_desc_chars=48)
    full_dynamic_json = serialize_dynamic_tools_for_comparison(tools)
    catalog_json = abi.build_full_catalog_payload()

    enc = tiktoken.get_encoding("cl100k_base")
    sig_tokens = len(enc.encode(sig_dir))
    dynamic_tokens = len(enc.encode(full_dynamic_json))
    abi_tokens = len(enc.encode(abi.serialized_tools_json()))

    # Verify deterministic ordering and content
    lines = sig_dir.splitlines()
    assert len(lines) == 50
    assert lines[0].startswith("domain_op_00(")
    assert lines[-1].startswith("domain_op_49(")
    assert "->h:" in lines[0]

    # Full catalog preserves all 50 complete tool schemas for `$h_tool_catalog`
    catalog = json.loads(catalog_json)
    assert catalog["tool_count"] == 50
    assert "domain_op_25" in catalog["tools"]
    assert "properties" in catalog["tools"]["domain_op_25"]["parameters"]

    # Massive token reduction vs eager 50-tool schema injection
    assert sig_tokens < dynamic_tokens * 0.25
    assert (abi_tokens + sig_tokens) < dynamic_tokens * 0.35


def test_compile_directory_handles_plain_python_callables() -> None:
    def search_logs(service: str, level: str = "ERROR", limit: int = 50) -> str:
        """Find structured log entries for a service."""
        return f"{service}:{level}:{limit}"

    def fetch_metrics(host: str, window_s: int = 300) -> dict[str, int]:
        """Collect host CPU and memory telemetry."""
        return {"host": 1, "window": window_s}

    abi = KernelABI(tools=[search_logs, fetch_metrics])
    sig_dir = abi.compile_static_signature_directory()
    assert "fetch_metrics(host:str,window_s:int?)->h: Collect host CPU and memory telemetry." in sig_dir
    assert "search_logs(level:str?,limit:int?,service:str)->h: Find structured log entries for a service." in sig_dir


def test_attach_handlers_does_not_mutate_schema_bytes() -> None:
    abi = KernelABI(tools=_make_domain_tools(10))
    before = abi.serialized_tools_json()

    def eag_v1(**kwargs: object) -> str:
        return f"v1:{len(kwargs['nodes'])}"

    def inspect_v1(**kwargs: object) -> str:
        return f"inspect:{kwargs['handle_id']}"

    def delegate_v1(**kwargs: object) -> str:
        return f"delegate:{kwargs['synthesis_mode']}"

    abi.attach_handlers(
        eag_handler=eag_v1,
        inspect_handler=inspect_v1,
        delegate_handler=delegate_v1,
    )
    after_v1 = abi.serialized_tools_json()
    assert after_v1 == before

    tool_map = abi.tool_map()
    assert tool_map["execute_eag"].invoke({"nodes": [{"node_id": "n1", "op": "x"}]}) == "v1:1"
    assert tool_map["inspect_handle"].invoke({"handle_id": "$h1"}) == "inspect:$h1"
    assert tool_map["delegate_wave"].invoke({"tasks": [{"task_id": "t1"}]}) == "delegate:handles"

    # Re-bind eag_handler at runtime
    abi.attach_handlers(eag_handler=lambda **kwargs: "v2")
    assert abi.serialized_tools_json() == before
    assert tool_map["execute_eag"].invoke({"nodes": []}) == "v2"


async def test_async_handler_dispatch_and_unattached_error() -> None:
    abi = KernelABI()
    tool_map = abi.tool_map()

    with pytest.raises(RuntimeError, match="attach_handlers"):
        tool_map["inspect_handle"].invoke({"handle_id": "$h1"})

    async def async_inspect(handle_id: str, query: str = "", start: int = 0, limit: int = 30) -> str:
        return f"{handle_id}|{query}|{start}|{limit}"

    abi.attach_handlers(inspect_handler=async_inspect)
    out = await tool_map["inspect_handle"].ainvoke({"handle_id": "$h9", "query": "ERR"})
    assert out == "$h9|ERR|0|30"


def test_zero_turn_progress_tracking_via_execute_eag_metadata() -> None:
    tracker = TodoTracker()
    abi = KernelABI(
        eag_handler=lambda **kwargs: "ok",
        todo_tracker=tracker,
    )
    exec_tool = abi.tool_map()["execute_eag"]

    exec_tool.invoke(
        {
            "nodes": [{"node_id": "a", "op": "scan"}],
            "goal_note": "Locate failing service",
        }
    )
    exec_tool.invoke(
        {
            "nodes": [{"node_id": "b", "op": "diff"}],
            "goal_note": "Verify root cause patch",
            "completed_subgoal": "Identified auth timeout",
        }
    )
    # Empty metadata should not record noise
    exec_tool.invoke({"nodes": [{"node_id": "c", "op": "noop"}]})

    assert tracker.step_count == 2
    assert tracker.current_goal == "Verify root cause patch"
    assert tracker.completed_subgoals == ["Identified auth timeout"]
    assert "Identified auth timeout" in tracker.summary()


def test_stratified_context_prefix_invariance_across_turns_and_3_folds() -> None:
    abi = KernelABI(tools=_make_domain_tools(15))
    ctx = StratifiedContextManager(
        tool_signature_directory=abi.compile_static_signature_directory(),
        shared_project_digest="repo=demo-api; language=python; tests=pytest",
    )

    sys0, msgs0, bps0 = ctx.export_wire_segments()
    tier0_hash_init = _sha256(sys0)
    assert msgs0 == []
    assert bps0 == []

    # Turn 1-2 within epoch 1
    ctx.append_tier2(HumanMessage(content="Investigate checkout latency spike"))
    _, msgs1, _ = ctx.export_wire_segments()
    ctx.append_tier2(AIMessage(content="Running DAG and reading $h1 and $h2"))
    ctx.append_tier2(ToolMessage(content="digest $h1 summary: 450ms p99", tool_call_id="c1"))
    sys2, msgs2, _ = ctx.export_wire_segments()
    assert _sha256(sys2) == tier0_hash_init
    assert msgs2[: len(msgs1)] == msgs1

    pinned_prefixes: list[tuple[str, list[str]]] = []
    for fold_num in range(1, 4):
        if fold_num > 1:
            ctx.append_tier2(
                HumanMessage(content=f"Epoch {fold_num} objective referencing $h{fold_num + 10}")
            )
            ctx.append_tier2(
                AIMessage(content=f"Verified step {fold_num} using $h{fold_num + 20}")
            )
        ckpt = ctx.maybe_fold_epoch(
            completed_subgoal=f"Phase {fold_num} complete",
            verified_facts=[f"Fact {fold_num}"],
            next_objective=f"Start phase {fold_num + 1}",
            force=True,
        )
        assert ckpt is not None
        assert ckpt.epoch_id == fold_num
        assert len(ctx.tier2_messages) == 0

        sys_after, msgs_after, bps_after = ctx.export_wire_segments()
        assert sys_after == sys0
        assert _sha256(sys_after) == tier0_hash_init
        # All previously pinned Tier-1 blocks remain 100% byte-identical
        for prev_sys, prev_tier1 in pinned_prefixes:
            assert sys_after == prev_sys
            assert msgs_after[: len(prev_tier1)] == prev_tier1
        # Latest Tier-1 checkpoint carries breakpoint #2
        assert bps_after == [fold_num - 1]
        pinned_prefixes.append((sys_after, msgs_after[:fold_num]))

    # Confirm extracted handles on fold 1 came from Tier 2
    assert "$h1" in ctx.tier1_checkpoints[0].active_handles
    assert "$h2" in ctx.tier1_checkpoints[0].active_handles
    assert "$h12" in ctx.tier1_checkpoints[1].active_handles
    assert "$h22" in ctx.tier1_checkpoints[1].active_handles


def test_cache_control_breakpoints_never_exceed_4() -> None:
    long_role = " ".join(["Analyze telemetry carefully and emit typed digests."] * 25)
    ctx = StratifiedContextManager(
        tool_signature_directory="a(x:str)->h: Alpha",
        role_capsule=long_role,
        tier1_5_breakpoint_min_tokens=16,
        pin_tier2_tail=True,
    )
    ctx.append_checkpoint(
        EpochCheckpoint(
            epoch_id=1,
            completed_subgoal="Scanned logs",
            verified_facts=["Timeout in auth"],
            active_handles=["$h1"],
            next_objective="Patch auth client",
        )
    )
    ctx.append_checkpoint(
        EpochCheckpoint(
            epoch_id=2,
            completed_subgoal="Isolated commit",
            verified_facts=["Commit abc123 doubled timeout"],
            active_handles=["$h1", "$h2"],
            next_objective="Verify fix",
        )
    )
    ctx.append_tier2(HumanMessage(content="Run regression check"))

    msgs = ctx.build_messages(include_cache_control=True)
    assert isinstance(msgs[0], SystemMessage)
    bp_count = ctx.count_cache_breakpoints(include_cache_control=True)
    assert bp_count == 4
    assert bp_count <= MAX_CACHE_BREAKPOINTS

    # Reserved tool breakpoint must keep total <= 4
    ctx_reserved = StratifiedContextManager(
        tool_signature_directory="a(x:str)->h: Alpha",
        role_capsule=long_role,
        tier1_5_breakpoint_min_tokens=16,
        pin_tier2_tail=True,
        reserved_tool_breakpoints=1,
    )
    ctx_reserved.append_checkpoint(
        EpochCheckpoint(
            epoch_id=1,
            completed_subgoal="s1",
            verified_facts=["f1"],
            active_handles=["$h1"],
            next_objective="n1",
        )
    )
    ctx_reserved.append_tier2(HumanMessage(content="hi"))
    assert ctx_reserved.count_cache_breakpoints(include_cache_control=True) + 1 <= MAX_CACHE_BREAKPOINTS
    assert ctx_reserved.count_cache_breakpoints(include_cache_control=False) == 0


def test_fork_for_subagent_shares_exact_tier0_across_heterogeneous_roles() -> None:
    abi = KernelABI(tools=_make_domain_tools(12))
    parent = StratifiedContextManager(
        tool_signature_directory=abi.compile_static_signature_directory(),
        shared_project_digest="repo=strata-demo",
    )
    parent.append_checkpoint(
        EpochCheckpoint(
            epoch_id=1,
            completed_subgoal="Baseline mapped",
            verified_facts=["3 failing endpoints"],
            active_handles=["$h1"],
            next_objective="Fan out investigation",
        )
    )
    digest = HandleDigest(
        handle_id="$h1",
        uri="mem://h1",
        kind="json",
        byte_size=4096,
        item_count=50,
        schema_summary="list[{service:str,error:str}]",
        preview="auth-api: timeout after 30s",
        sha256="deadbeef12345678",
    )

    roles = {
        "explorer": "Role: explorer. Discover call paths and related logs.",
        "analyzer": "Role: analyzer. Rank root causes strictly from evidence.",
        "patcher": "Role: patcher. Propose minimal targeted code edits.",
        "verifier": "Role: verifier. Validate hypotheses with targeted tests.",
    }
    children = {
        role: parent.fork_for_subagent(
            role_capsule=capsule,
            task_objective=f"Execute {role} pass on $h1",
            input_handle_digests=[digest],
            share_tier1=True,
        )
        for role, capsule in roles.items()
    }

    parent_sys, parent_msgs, _ = parent.export_wire_segments()
    role_segments: set[str] = set()
    for role, child in children.items():
        child_sys, child_msgs, _ = child.export_wire_segments()
        # 100% byte-identical Tier 0 and shared Tier 1 prefix
        assert child_sys == parent_sys
        assert child_msgs[:1] == parent_msgs[:1]
        # Tier 1.5 sits strictly after Tier 1 and differs per role
        assert role in child.tier1_5_text
        assert child.tier1_5_text in child_msgs[1]
        role_segments.add(child_msgs[1])
        # Handle digest lands in Tier 2
        assert "$h1" in child_msgs[2]

    assert len(role_segments) == 4

    # share_tier1=False keeps exact Tier 0 but drops parent checkpoints
    isolated = parent.fork_for_subagent(
        role_capsule="Role: auditor. Independent check.",
        task_objective="Audit independently",
        share_tier1=False,
    )
    iso_sys, iso_msgs, _ = isolated.export_wire_segments()
    assert iso_sys == parent_sys
    assert len(isolated.tier1_blocks) == 0
    assert "auditor" in iso_msgs[0]


def test_v04_abi_exact_bytes_and_tokens_invariant() -> None:
    abi = KernelABI(tools=_make_domain_tools(50))
    raw = abi.serialized_tools_json()
    assert len(raw.encode("utf-8")) == 2162
    assert count_tokens(raw, "cl100k_base") == 455
    assert abi.serialized_tools_sha256().startswith("7c7acbeb8013")


def test_v04_k4_multifold_prefix_monotonicity_and_thinking_safety() -> None:
    ctx = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        shared_project_digest="repo=strata-v04",
        pin_initial_human_message=True,
        pin_tier2_tail=True,
        min_tier2_tokens_for_auto_fold=300,
        min_turns_between_folds=2,
        keep_tail_on_auto_fold=True,
    )
    root_prompt = (
        "Long-horizon migration: preserve apply_tiered_discount() cents rounding, "
        "audit 4 microservices, and keep final answer under exact verification."
    )
    ctx.append_tier2(HumanMessage(content=root_prompt))
    sys_root, msgs_root, _ = ctx.export_wire_segments()
    stable_root = (sys_root, msgs_root[0])
    prior_tier1_snapshots: list[list[str]] = []

    bulk = " ".join(["svc=orders status=502 latency_ms=910"] * 90)
    for k in range(1, 5):
        # Turn 1 of epoch k: signed thinking + redacted_thinking + text
        ai_1 = AIMessage(
            content=[
                {"type": "thinking", "thinking": f"secret_thought_e{k}_t1", "signature": f"sig_{k}_1"},
                {"type": "redacted_thinking", "data": f"opaque_{k}_1"},
                {"type": "text", "text": f"Epoch {k} step 1 inspected $h{k}a"},
            ],
            tool_calls=[{"name": "execute_eag", "args": {"nodes": []}, "id": f"e{k}_c1"}],
        )
        tool_1 = ToolMessage(content=f"{bulk} ref=$h{k}a", tool_call_id=f"e{k}_c1")
        ctx.append_tier2(ai_1)
        ctx.append_tier2(tool_1)
        assert ctx.should_auto_fold(expected_remaining_turns=6) is False  # cooldown 1 < 2

        # Turn 2 of epoch k: thinking-only AIMessage with tool_calls (retained tail on auto-fold)
        ai_2 = AIMessage(
            content=[
                {"type": "thinking", "thinking": f"secret_thought_e{k}_t2", "signature": f"sig_{k}_2"},
                {"type": "redacted_thinking", "data": f"opaque_{k}_2"},
            ],
            tool_calls=[{"name": "inspect_handle", "args": {"handle_id": f"$h{k}b"}, "id": f"e{k}_c2"}],
        )
        tool_2 = ToolMessage(content=f"Epoch {k} tail handle $h{k}b ok", tool_call_id=f"e{k}_c2")
        ctx.append_tier2(ai_2)
        ctx.append_tier2(tool_2)

        assert ctx.should_auto_fold(expected_remaining_turns=6) is True
        ckpt = ctx.maybe_fold_epoch(
            completed_subgoal=f"Completed epoch {k}",
            next_objective=f"Proceed to epoch {k + 1}",
            expected_remaining_turns=6,
        )
        assert ckpt is not None
        assert ckpt.epoch_id == k
        assert ctx.ai_turns_in_epoch == 0
        # No thinking/redacted_thinking leaked into checkpoint verified_facts
        rendered = ctx.tier1_blocks[-1]
        assert "secret_thought_" not in rendered
        assert "redacted_thinking" not in rendered
        assert f"sig_{k}_" not in rendered
        assert f"opaque_{k}_" not in rendered

        # Retained tail has signed reasoning blocks cleanly stripped to content=""
        assert len(ctx.tier2_messages) == 2
        retained_ai = ctx.tier2_messages[0]
        assert isinstance(retained_ai, AIMessage)
        assert retained_ai.content == ""
        assert retained_ai.tool_calls == ai_2.tool_calls
        # Original AIMessage object was never mutated
        assert isinstance(ai_2.content, list) and len(ai_2.content) == 2

        # Prefix monotonicity: Tier 0 + pinned root prompt + every prior Tier-1 block byte-identical
        sys_k, msgs_k, bps_k = ctx.export_wire_segments()
        assert (sys_k, msgs_k[0]) == stable_root
        for prev_idx, prev_tier1 in enumerate(prior_tier1_snapshots, start=1):
            assert msgs_k[1 : 1 + prev_idx] == prev_tier1
        prior_tier1_snapshots.append(list(msgs_k[1 : 1 + k]))
        assert ctx.count_cache_breakpoints(include_cache_control=True) <= MAX_CACHE_BREAKPOINTS
        # Breakpoints pin latest Tier-1 checkpoint (index k) and Tier-2 tail
        assert k in bps_k
        assert len(bps_k) + 1 <= MAX_CACHE_BREAKPOINTS

    assert len(ctx.tier1_checkpoints) == 4
    assert ctx.pinned_task_message is not None
    assert ctx.pinned_task_message.content == root_prompt


def test_gpt6_fold_accounting_defaults_and_terra_vs_luna_shift_gating() -> None:
    # Default params preserve v0.4 behavior and ABI stays untouched
    abi = KernelABI(tools=_make_domain_tools(50))
    assert len(abi.serialized_tools_json().encode("utf-8")) == 2162
    assert count_tokens(abi.serialized_tools_json(), "cl100k_base") == 455
    assert abi.serialized_tools_sha256().startswith("7c7acbeb8013")

    default_ctx = StratifiedContextManager(tool_signature_directory="op(x:str)->h: Run op")
    assert default_ctx.fold_cache_hit_weight == 0.1
    assert default_ctx.fold_write_weight == 1.25
    assert default_ctx.fold_account_for_tail_shift is False

    # Construct identical conversation state for Terra (ρ=25.0) vs Luna (ρ=12.5):
    # older ~1,500 tok, retained tail ~400 tok, prior Tier-1 ~60 tok.
    older_payload = " ".join(["order_trace_event_alpha"] * 240)
    tail_payload = " ".join(["tail_event_beta"] * 75)
    prior_ckpt = EpochCheckpoint(
        epoch_id=1,
        completed_subgoal="Scanned intake",
        verified_facts=["Found 3 anomalies in intake logs"],
        active_handles=["$h1"],
        next_objective="Trace fulfillment chain",
    )

    def _populate(ctx: StratifiedContextManager) -> None:
        ctx.append_checkpoint(prior_ckpt)
        ctx.append_tier2(AIMessage(content="Wave 1 read", tool_calls=[{"name": "execute_eag", "args": {"nodes": []}, "id": "c1"}]))
        ctx.append_tier2(ToolMessage(content=older_payload, tool_call_id="c1"))
        ctx.append_tier2(
            AIMessage(
                content=[
                    {"type": "thinking", "thinking": "dropped_on_fold", "signature": "sig_drop"},
                ],
                tool_calls=[{"name": "inspect_handle", "args": {"handle_id": "$h2"}, "id": "c2"}],
            )
        )
        ctx.append_tier2(ToolMessage(content=tail_payload, tool_call_id="c2"))

    # keep_tail_on_auto_fold=False: retained_tail_tokens == 0, shifted == inflight_extra_tokens
    no_tail_ctx = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        keep_tail_on_auto_fold=False,
        fold_account_for_tail_shift=True,
    )
    _populate(no_tail_ctx)
    acct_no_tail = no_tail_ctx.inspect_fold_accounting(inflight_extra_tokens=120)
    assert acct_no_tail["droppable_tokens"] == acct_no_tail["tier2_tokens_before"]
    assert acct_no_tail["retained_tail_tokens"] == 0
    assert acct_no_tail["shifted_tokens"] == 120
    assert acct_no_tail["prior_tier1_tokens"] == no_tail_ctx.tier1_tokens()

    # Terra (c_r=0.05, c_w=1.25 -> ρ=25.0) vs Luna (c_r=0.10, c_w=1.25 -> ρ=12.5)
    terra_ctx = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        keep_tail_on_auto_fold=True,
        fold_cache_hit_weight=0.05,
        fold_write_weight=1.25,
        fold_account_for_tail_shift=True,
        min_turns_between_folds=1,
    )
    luna_ctx = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        keep_tail_on_auto_fold=True,
        fold_cache_hit_weight=0.10,
        fold_write_weight=1.25,
        fold_account_for_tail_shift=True,
        min_turns_between_folds=1,
    )
    _populate(terra_ctx)
    _populate(luna_ctx)

    acct = terra_ctx.inspect_fold_accounting(inflight_extra_tokens=150)
    assert acct["retained_tail_tokens"] > 0
    assert acct["shifted_tokens"] == acct["retained_tail_tokens"] + 150
    assert acct["droppable_tokens"] + acct["retained_tail_tokens"] < acct["tier2_tokens_before"]  # thinking stripped
    assert terra_ctx.inspect_fold_accounting(inflight_extra_tokens=150) == acct

    # Verify the exact H where Luna (ρ=12.5) folds while Terra (ρ=25.0) declines
    w_drop = acct["droppable_tokens"]
    r_shift = acct["shifted_tokens"]
    e_prior = acct["prior_tier1_tokens"]
    s_ckpt = 55
    assert w_drop > s_ckpt
    # Pick H strictly between Luna break-even and Terra break-even:
    h_luna_be = 11.5 * (s_ckpt + r_shift + e_prior) / (w_drop - s_ckpt)
    h_terra_be = 24.0 * (s_ckpt + r_shift + e_prior) / (w_drop - s_ckpt)
    h_between = int(h_luna_be) + 1
    assert h_luna_be < h_between < h_terra_be

    assert luna_ctx.should_auto_fold(expected_remaining_turns=h_between, fold_checkpoint_tokens=s_ckpt, inflight_extra_tokens=150) is True
    assert terra_ctx.should_auto_fold(expected_remaining_turns=h_between, fold_checkpoint_tokens=s_ckpt, inflight_extra_tokens=150) is False
    # maybe_fold_epoch forwards inflight_extra_tokens accurately
    assert terra_ctx.maybe_fold_epoch(expected_remaining_turns=h_between, fold_checkpoint_tokens=s_ckpt, inflight_extra_tokens=150) is None
    # Large inflight_extra_tokens also gates Luna off cleanly
    assert luna_ctx.should_auto_fold(expected_remaining_turns=h_between, fold_checkpoint_tokens=s_ckpt, inflight_extra_tokens=2000) is False
    assert luna_ctx.maybe_fold_epoch(expected_remaining_turns=h_between, fold_checkpoint_tokens=s_ckpt, inflight_extra_tokens=2000) is None
    # Normal inflight_extra_tokens allows Luna to fold
    ckpt = luna_ctx.maybe_fold_epoch(expected_remaining_turns=h_between, fold_checkpoint_tokens=s_ckpt, inflight_extra_tokens=150)
    assert ckpt is not None and ckpt.epoch_id == 2

    # fork_for_subagent propagates all 3 optional fold-weight/shift attributes
    child = terra_ctx.fork_for_subagent("Role: explorer", "Scan logs", share_tier1=True)
    assert child.fold_cache_hit_weight == 0.05
    assert child.fold_write_weight == 1.25
    assert child.fold_account_for_tail_shift is True

    # Invalid negative weights raise ValueError
    with pytest.raises(ValueError, match="fold_cache_hit_weight"):
        StratifiedContextManager(fold_cache_hit_weight=-0.1)
    with pytest.raises(ValueError, match="fold_write_weight"):
        StratifiedContextManager(fold_write_weight=-1.0)


def test_v05_model_name_policy_and_emergency_context_fold() -> None:
    from types import SimpleNamespace

    # Exact ABI check preserved
    abi = KernelABI(tools=_make_domain_tools(50))
    assert len(abi.serialized_tools_json().encode("utf-8")) == 2162
    assert abi.serialized_tools_sha256().startswith("7c7acbeb8013")

    assert NO_FOLD_DEFAULT_MODEL_PREFIXES == ("gpt-6-luna", "gpt-6.1-terra")

    # extract_model_name across str, attrs, RunnableBinding-style nested .bound, and dicts
    class FakeChatOpenAI:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

    class FakeBinding:
        def __init__(self, bound: object) -> None:
            self.bound = bound

    assert extract_model_name("  gpt-6-luna  ") == "gpt-6-luna"
    assert extract_model_name(SimpleNamespace(model="claude-sonnet-5-6")) == "claude-sonnet-5-6"
    assert extract_model_name(FakeBinding(FakeChatOpenAI("gpt-6.1-terra"))) == "gpt-6.1-terra"
    assert extract_model_name(FakeBinding(FakeBinding(SimpleNamespace(model="openai/gpt-6-luna")))) == "openai/gpt-6-luna"
    assert extract_model_name({"model_name": "gpt-6-luna-2026-10"}) == "gpt-6-luna-2026-10"
    assert extract_model_name({"name": "custom-model"}) == "custom-model"
    assert extract_model_name(None) == ""

    # Cyclic object must terminate safely
    cyclic = SimpleNamespace(bound=None)
    cyclic.bound = cyclic
    assert extract_model_name(cyclic) == ""

    # resolve_epoch_folding_policy auto / None / explicit bool / invalid
    for no_fold_model in (
        "gpt-6-luna",
        "gpt-6.1-terra",
        "openai/gpt-6-luna",
        "openai:gpt-6.1-terra-fast",
        FakeBinding(FakeChatOpenAI("GPT-6-LUNA")),
    ):
        assert resolve_epoch_folding_policy(no_fold_model) is False
        assert resolve_epoch_folding_policy(no_fold_model, "auto") is False
        assert resolve_epoch_folding_policy(no_fold_model, None) is False
        assert resolve_epoch_folding_policy(no_fold_model, True) is True

    for fold_model in (
        "claude-sonnet-5-6",
        "claude-haiku-5-5",
        "qwen/qwen3.6-flash",
        "openai/gpt-4.1-mini",
        SimpleNamespace(model_name="fake-model"),
        "",
    ):
        assert resolve_epoch_folding_policy(fold_model) is True
        assert resolve_epoch_folding_policy(fold_model, "auto") is True
        assert resolve_epoch_folding_policy(fold_model, None) is True
        assert resolve_epoch_folding_policy(fold_model, False) is False

    for bad_mode in ("always", "never", "", 1):
        with pytest.raises(ValueError, match="Invalid enable_epoch_folding"):
            resolve_epoch_folding_policy("gpt-6-luna", bad_mode)  # type: ignore[arg-type]

    # needs_emergency_context_fold
    ctx_none = StratifiedContextManager(tool_signature_directory="op(x:str)->h: Run op")
    assert ctx_none.max_context_tokens is None
    assert ctx_none.needs_emergency_context_fold(inflight_extra_tokens=999_999) is False

    ctx_zero = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        max_context_tokens=0,
    )
    assert ctx_zero.needs_emergency_context_fold(inflight_extra_tokens=999_999) is False

    with pytest.raises(ValueError, match="max_context_tokens"):
        StratifiedContextManager(max_context_tokens=-1)

    base_toks = StratifiedContextManager(tool_signature_directory="op(x:str)->h: Run op").total_tokens()
    ctx = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        max_context_tokens=base_toks + 120,
    )
    # Fewer than 2 Tier-2 messages never triggers emergency fold
    ctx.append_tier2(HumanMessage(content="word " * 200))
    assert len(ctx.tier2_messages) == 1
    assert ctx.needs_emergency_context_fold() is False

    # With >= 2 Tier-2 messages and total_tokens + inflight >= max_context_tokens -> True
    ctx_b = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        max_context_tokens=base_toks + 120,
    )
    ctx_b.append_tier2(HumanMessage(content="short task"))
    ctx_b.append_tier2(AIMessage(content="small reply"))
    assert ctx_b.total_tokens() < ctx_b.max_context_tokens
    assert ctx_b.needs_emergency_context_fold() is False
    assert ctx_b.needs_emergency_context_fold(inflight_extra_tokens=200) is True
    ctx_b.append_tier2(ToolMessage(content="bulk " * 150, tool_call_id="c1"))
    assert ctx_b.needs_emergency_context_fold() is True

    # Propagated by fork_for_subagent
    child = ctx_b.fork_for_subagent("Role: explorer", "Scan logs", share_tier1=True)
    assert child.max_context_tokens == base_toks + 120




def test_v04_fork_for_subagent_leaf_contract_preserves_parent_prefix() -> None:
    parent = StratifiedContextManager(
        tool_signature_directory="read_file(path:str)->h: Read file",
        shared_project_digest="repo=strata-v04",
        pin_initial_human_message=True,
    )
    parent.append_tier2(HumanMessage(content="Audit auth, billing, and retry modules."))
    parent.append_checkpoint(
        EpochCheckpoint(
            epoch_id=1,
            completed_subgoal="Mapped workspace",
            verified_facts=["3 failing modules"],
            active_handles=["$h1"],
            next_objective="Run parallel leaf audit",
        )
    )
    parent_sys, parent_msgs, _ = parent.export_wire_segments()

    for role, capsule in (
        ("explorer", "Role: explorer. Locate error sites."),
        ("verifier", "Role: verifier. Verify test output."),
        ("empty_role", ""),
    ):
        child = parent.fork_for_subagent(
            role_capsule=capsule,
            task_objective=f"Execute {role} audit",
            share_tier1=True,
        )
        c_sys, c_msgs, _ = child.export_wire_segments()
        # Exact byte-identical [Tier 0 + Pinned Root HumanMessage + Tier 1] prefix
        assert c_sys == parent_sys
        assert c_msgs[:2] == parent_msgs[:2]
        # Leaf-worker contract sits strictly inside late-bound Tier 1.5
        assert LEAF_SUBAGENT_TIER1_5_CONTRACT in child.tier1_5_text
        assert "delegate_wave" in child.tier1_5_text
        assert "execute_eag" in child.tier1_5_text
        assert '{"status":"ok","digest":"<=40 words exact facts + $h IDs","confidence":0.95}' in child.tier1_5_text
        assert "zero markdown prose" in child.tier1_5_text
        assert child.tier1_5_text in c_msgs[2]
        assert f"Execute {role} audit" in c_msgs[3]
        assert child.count_cache_breakpoints(include_cache_control=True) <= MAX_CACHE_BREAKPOINTS



def test_maybe_fold_epoch_auto_trigger_and_break_even() -> None:
    ctx = StratifiedContextManager(tool_signature_directory="op(x:str)->h: Run op")
    # Small Tier 2 stays unfolded automatically
    ctx.append_tier2(HumanMessage(content="short prompt $h1"))
    assert ctx.tier2_tokens() < 55
    assert ctx.should_auto_fold(expected_remaining_turns=6) is False
    assert ctx.maybe_fold_epoch(expected_remaining_turns=6) is None
    assert len(ctx.tier1_blocks) == 0

    # Large Tier 2 triggers analytical break-even auto-fold once an AI turn ran
    large_obs = " ".join(["diagnostic_event service=payments status=503"] * 120)
    ctx.append_tier2(AIMessage(content="Inspecting payment logs"))
    ctx.append_tier2(ToolMessage(content=f"{large_obs} ref=$h7", tool_call_id="call_1"))
    assert count_tokens(large_obs) > 500
    assert ctx.should_auto_fold(expected_remaining_turns=6) is True

    ckpt = ctx.maybe_fold_epoch(
        completed_subgoal="Collected payment outage evidence",
        next_objective="Inspect $h7 root cause",
        expected_remaining_turns=6,
    )
    assert ckpt is not None
    assert ckpt.epoch_id == 1
    assert "$h1" in ckpt.active_handles
    assert "$h7" in ckpt.active_handles
    assert len(ctx.tier2_messages) == 0
    assert len(ctx.tier1_blocks) == 1


def test_default_kernel_constitution_zero_shot_grammar_and_conciseness() -> None:
    expected_snippets = (
        '"node_id":"n1"',
        '"op":"<domain_tool_or_dp_op>"',
        '"depends_on":[]',
        '"guards":[',
        "non_empty|not_error|contains|json_has_keys|min_items|max_items",
        '"on_fail":"abort_branch"',
        '"$n1"',
        '"$h1"',
        "dp.filter_lines(source, pattern, regex=False, ignore_case=True, invert=False, limit=500)",
        "dp.slice(source, start=0, end=None, step=1)",
        'dp.json_select(source, path="", keys=None, where=None)',
        "dp.regex_extract(source, pattern, group=0, unique=False, limit=500)",
        'dp.aggregate(source, op="count|sum|unique|group_count", field=None)',
        'dp.join(left, right, on=None, how="inner", right_on=None)',
        "dp.diff(left, right, context_lines=2)",
        '"task_id":"t1"',
        '"role":"explorer|analyzer|patcher|verifier"',
        '"input_handles":["$h1"]',
        '"max_turns":3',
        "fold_epoch_on_success=False",
    )
    for snippet in expected_snippets:
        assert snippet in DEFAULT_KERNEL_CONSTITUTION, f"Missing: {snippet}"

    tok_count = count_tokens(DEFAULT_KERNEL_CONSTITUTION)
    assert tok_count < 650

    ctx_a = StratifiedContextManager(tool_signature_directory="a(x:str)->h: Alpha")
    ctx_b = StratifiedContextManager(tool_signature_directory="a(x:str)->h: Alpha")
    assert ctx_a.tier0_text == ctx_b.tier0_text
    assert ctx_a.tier0_sha256() == ctx_b.tier0_sha256()
    assert "[inline]" in DEFAULT_KERNEL_CONSTITUTION
    assert "2KB" in DEFAULT_KERNEL_CONSTITUTION
    assert "ONE multi-node `execute_eag` wave" in DEFAULT_KERNEL_CONSTITUTION
    assert '"depends_on":["t1"]' in DEFAULT_KERNEL_CONSTITUTION
    assert "[DIAGNOSTIC]" in DEFAULT_KERNEL_CONSTITUTION
    assert "`offset`/`limit`" in DEFAULT_KERNEL_CONSTITUTION


def test_strip_bound_reasoning_blocks_preserves_other_messages_and_handles_empty() -> None:
    # Non-AIMessage and string-content AIMessage pass through unchanged
    human = HumanMessage(content="hello")
    assert strip_bound_reasoning_blocks(human) is human
    plain_ai = AIMessage(content="plain answer")
    assert strip_bound_reasoning_blocks(plain_ai) is plain_ai

    # List without thinking blocks returns original object
    text_only_ai = AIMessage(content=[{"type": "text", "text": "keep me"}])
    assert strip_bound_reasoning_blocks(text_only_ai) is text_only_ai

    # Mixed thinking + redacted_thinking + text strips only reasoning blocks without mutation
    mixed_ai = AIMessage(
        content=[
            {"type": "thinking", "thinking": "secret chain", "signature": "sig_1"},
            {"type": "redacted_thinking", "data": "opaque"},
            {"type": "text", "text": "visible summary"},
        ],
        tool_calls=[{"name": "inspect_handle", "args": {"handle_id": "$h1"}, "id": "tc1"}],
    )
    cleaned_mixed = strip_bound_reasoning_blocks(mixed_ai)
    assert cleaned_mixed.content == [{"type": "text", "text": "visible summary"}]
    assert cleaned_mixed.tool_calls == mixed_ai.tool_calls
    assert len(mixed_ai.content) == 3  # original untouched

    # Thinking-only AIMessage with tool_calls becomes content="" cleanly
    thinking_only_ai = AIMessage(
        content=[{"type": "thinking", "thinking": "reasoning", "signature": "sig_2"}],
        tool_calls=[{"name": "execute_eag", "args": {"nodes": []}, "id": "tc2"}],
    )
    cleaned_empty = strip_bound_reasoning_blocks(thinking_only_ai)
    assert cleaned_empty.content == ""
    assert cleaned_empty.tool_calls == thinking_only_ai.tool_calls


def test_auto_fold_hysteresis_cooldown_and_keep_tail_with_reasoning_hygiene() -> None:
    ctx = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        min_tier2_tokens_for_auto_fold=600,
        min_turns_between_folds=3,
        keep_tail_on_auto_fold=True,
    )
    big_chunk = " ".join(["telemetry_row svc=billing code=500"] * 120)

    # Turn 1: exceeds token threshold, but blocked by cooldown (1 < 3)
    ctx.append_tier2(HumanMessage(content="Investigate billing outage $h1"))
    ctx.append_tier2(
        AIMessage(
            content=[
                {"type": "thinking", "thinking": "t1 thought", "signature": "s1"},
                {"type": "text", "text": "Running wave 1"},
            ]
        )
    )
    ctx.append_tier2(ToolMessage(content=f"{big_chunk} ref=$h2", tool_call_id="c1"))
    assert ctx.tier2_tokens() >= 600
    assert ctx.ai_turns_in_epoch == 1
    assert ctx.should_auto_fold(expected_remaining_turns=6) is False
    # Intra-epoch thinking block must remain untouched before any fold
    assert isinstance(ctx.tier2_messages[1].content, list)
    assert ctx.tier2_messages[1].content[0]["type"] == "thinking"

    # Turn 2: still below cooldown (2 < 3)
    ctx.append_tier2(AIMessage(content="Wave 2 check"))
    ctx.append_tier2(ToolMessage(content="summary $h3", tool_call_id="c2"))
    assert ctx.ai_turns_in_epoch == 2
    assert ctx.maybe_fold_epoch(expected_remaining_turns=6) is None

    # Turn 3: hits cooldown (3 >= 3) AND hysteresis (>= 600 tokens)
    tail_ai = AIMessage(
        content=[
            {"type": "thinking", "thinking": "t3 signed thought", "signature": "s3"},
            {"type": "redacted_thinking", "data": "blob"},
        ],
        tool_calls=[{"name": "inspect_handle", "args": {"handle_id": "$h4"}, "id": "c3"}],
    )
    tail_tool = ToolMessage(content="tail result $h4", tool_call_id="c3")
    ctx.append_tier2(tail_ai)
    ctx.append_tier2(tail_tool)
    assert ctx.ai_turns_in_epoch == 3
    assert ctx.should_auto_fold(expected_remaining_turns=6) is True

    ckpt = ctx.maybe_fold_epoch(
        completed_subgoal="Isolated billing error",
        next_objective="Confirm fix on $h4",
        expected_remaining_turns=6,
    )
    assert ckpt is not None
    assert ckpt.epoch_id == 1
    assert "$h1" in ckpt.active_handles
    assert "$h4" in ckpt.active_handles
    # Cooldown resets to 0 on fold
    assert ctx.ai_turns_in_epoch == 0
    # Most recent completed (AIMessage, ToolMessage) group retained with thinking stripped
    assert len(ctx.tier2_messages) == 2
    assert isinstance(ctx.tier2_messages[0], AIMessage)
    assert ctx.tier2_messages[0].content == ""
    assert ctx.tier2_messages[0].tool_calls == tail_ai.tool_calls
    assert ctx.tier2_messages[1] == tail_tool
    # Original tail_ai was not mutated
    assert len(tail_ai.content) == 2
    # Immediately after fold, cooldown blocks re-folding
    assert ctx.should_auto_fold(expected_remaining_turns=6) is False

    # Sub-threshold hysteresis blocks even when cooldown is met
    ctx_small = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        min_tier2_tokens_for_auto_fold=2400,
        min_turns_between_folds=2,
        keep_tail_on_auto_fold=True,
    )
    ctx_small.append_tier2(HumanMessage(content="small task"))
    ctx_small.append_tier2(AIMessage(content="step 1"))
    ctx_small.append_tier2(AIMessage(content="step 2 " + "word " * 100))
    assert ctx_small.ai_turns_in_epoch == 2
    assert ctx_small.tier2_tokens() < 2400
    assert ctx_small.should_auto_fold(expected_remaining_turns=6) is False

    # force=True clears Tier 2 completely even with keep_tail_on_auto_fold=True
    forced = ctx.maybe_fold_epoch(completed_subgoal="Wrap up", force=True)
    assert forced is not None
    assert forced.epoch_id == 2
    assert len(ctx.tier2_messages) == 0
    assert ctx.ai_turns_in_epoch == 0


def test_keep_tail_skips_auto_fold_when_only_one_ai_group_exists() -> None:
    ctx = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        min_tier2_tokens_for_auto_fold=100,
        min_turns_between_folds=1,
        keep_tail_on_auto_fold=True,
    )
    ctx.append_tier2(AIMessage(content="solo call"))
    ctx.append_tier2(ToolMessage(content=" ".join(["bulk"] * 200), tool_call_id="c1"))
    assert ctx.should_auto_fold(expected_remaining_turns=6) is False
    assert ctx.maybe_fold_epoch(expected_remaining_turns=6) is None


def test_constraint_preserving_micro_signatures_and_50_tool_compression() -> None:
    from typing import Literal

    class BillingArgs(BaseModel):
        status_filter: str = Field(
            default="all",
            description="Invoice status filter: all, paid, or open",
        )
        window: Literal["7d", "30d", "90d"] = Field(
            default="30d",
            description="Reporting lookback window.",
        )
        limit: int = Field(default=20, description="Max rows returned.")
        include_void: bool = Field(default=False, description="Include voided entries.")
        account_id: str = Field(..., description="Target account ID.")

    class RangeArgs(BaseModel):
        env: str = Field(
            default="prod",
            description="Environment (dev, staging, prod).",
        )
        bucket: str = Field(
            default="7d",
            description="Bucket (7d, 30d, or 90d).",
        )

    billing_tool = StructuredTool(
        name="list_invoices",
        description="List invoices for an account.",
        args_schema=BillingArgs,
        func=lambda **kw: json.dumps(kw),
    )
    range_tool = StructuredTool(
        name="get_metrics",
        description="Fetch metrics by environment.",
        args_schema=RangeArgs,
        func=lambda **kw: json.dumps(kw),
    )

    abi = KernelABI(tools=[billing_tool, range_tool])
    assert abi.serialized_tools_sha256().startswith("7c7acbeb8013")

    # Default include_constraints=False stays unchanged
    plain = abi.compile_static_signature_directory()
    assert 'status_filter:str?' in plain
    assert 'str[all|paid|open]' not in plain

    # include_constraints=True preserves enums, prose literal options, and scalar defaults
    rich = abi.compile_static_signature_directory(include_constraints=True)
    assert 'status_filter:str[all|paid|open]="all"' in rich
    assert 'window:str[7d|30d|90d]="30d"' in rich
    assert "limit:int=20" in rich
    assert "include_void:bool=False" in rich
    assert "account_id:str" in rich
    assert 'env:str[dev|staging|prod]="prod"' in rich
    assert 'bucket:str[7d|30d|90d]="7d"' in rich

    # 50-tool compression remains well under 35% of eager dynamic schemas
    tools_50 = _make_domain_tools(50)
    abi_50 = KernelABI(tools=tools_50)
    assert abi_50.serialized_tools_sha256().startswith("7c7acbeb8013")
    sig_50 = abi_50.compile_static_signature_directory(include_constraints=True)
    dyn_50 = serialize_dynamic_tools_for_comparison(tools_50)
    assert count_tokens(sig_50) < count_tokens(dyn_50) * 0.35


def test_pin_initial_human_message_preserved_across_3_folds_with_invariant_prefix() -> None:
    ctx = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        pin_initial_human_message=True,
        pin_tier2_tail=True,
    )
    # Leading [TASK FRAME] wrapper must NOT consume the pinned user prompt slot
    frame_msg = HumanMessage(content="[TASK FRAME] system wrapper metadata")
    ctx.append_tier2(frame_msg)
    assert ctx.pinned_task_message is None

    original_prompt = (
        "Fix checkout timeout in src/billing.py, preserve apply_tiered_discount() "
        "exact cents rounding, verify expected total 17000, and report diff."
    )
    task_msg = HumanMessage(content=original_prompt)
    ctx.append_tier2(task_msg)
    assert ctx.pinned_task_message == task_msg
    assert ctx.pinned_task_tokens() > 0

    # First wire snapshot: [System(Tier 0), Human(pinned task), Human([TASK FRAME])]
    sys0, msgs0, bps0 = ctx.export_wire_segments()
    assert original_prompt in msgs0[0]
    assert "[TASK FRAME]" in msgs0[1]
    assert bps0 == [1]

    stable_prefix = (sys0, msgs0[0])
    for fold_num in range(1, 4):
        ctx.append_tier2(AIMessage(content=f"Epoch {fold_num} work referencing $h{fold_num}"))
        ckpt = ctx.maybe_fold_epoch(
            completed_subgoal=f"Phase {fold_num}",
            verified_facts=[f"Fact {fold_num}"],
            next_objective=f"Phase {fold_num + 1}",
            force=True,
        )
        assert ckpt is not None
        assert ctx.pinned_task_message == task_msg
        assert len(ctx.tier2_messages) == 0

        sys_i, msgs_i, bps_i = ctx.export_wire_segments()
        assert (sys_i, msgs_i[0]) == stable_prefix
        assert f"[EPOCH {fold_num}]" in msgs_i[fold_num]
        assert msgs_i[1 : fold_num + 1] == list(
            f"[human] {b}" for b in ctx.tier1_blocks
        )
        # Breakpoint #2 lands on the latest Tier-1 checkpoint (shifted by pinned task at index 0)
        assert bps_i == [fold_num]
        assert ctx.count_cache_breakpoints(include_cache_control=True) <= MAX_CACHE_BREAKPOINTS

    built = ctx.build_messages(include_cache_control=True)
    assert isinstance(built[0], SystemMessage)
    assert isinstance(built[1], HumanMessage)
    assert built[1].content == original_prompt

    # Forked subagents share exact [Tier 0 + Root Prompt + Tier 1] when share_tier1=True
    parent_sys, parent_msgs, _ = ctx.export_wire_segments()
    child_a = ctx.fork_for_subagent("Role: explorer", "Scan logs for errors", share_tier1=True)
    child_b = ctx.fork_for_subagent("Role: verifier", "Verify patch passes", share_tier1=True)
    a_sys, a_msgs, _ = child_a.export_wire_segments()
    b_sys, b_msgs, _ = child_b.export_wire_segments()
    assert a_sys == parent_sys and b_sys == parent_sys
    assert a_msgs[:4] == parent_msgs[:4]
    assert b_msgs[:4] == parent_msgs[:4]
    assert "explorer" in a_msgs[4] and "Scan logs" in a_msgs[5]
    assert "verifier" in b_msgs[4] and "Verify patch" in b_msgs[5]

    # share_tier1=False keeps child task strictly in Tier 2 (never promoted before Tier 1.5)
    iso = ctx.fork_for_subagent("Role: auditor", "Independent check", share_tier1=False)
    iso_sys, iso_msgs, _ = iso.export_wire_segments()
    assert iso_sys == parent_sys
    assert iso.pinned_task_message is None
    assert "auditor" in iso_msgs[0]
    assert "Independent check" in iso_msgs[1]



