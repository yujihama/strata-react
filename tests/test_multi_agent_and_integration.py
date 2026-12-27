"""Tests for Pillar IV (PrefixCoherentSubagentPool) and full LangGraph integration."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.state import StateBackend
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.graph.state import CompiledStateGraph
import pytest

from strata_react import (
    DEFAULT_ROLE_CAPSULES,
    EAGExecutor,
    HandleStore,
    KernelABI,
    PrefixCoherentSubagentPool,
    StrataMiddleware,
    StratifiedContextManager,
    __version__,
    count_tokens,
    create_strata_agent,
    make_backend_tools,
    make_handle_store_for_backend,
    physics,
    strip_bound_reasoning_blocks,
    types,
)
from strata_react.abi import serialize_dynamic_tools_for_comparison
from strata_react.physics import WireInvocation, simulate_wire_trace
from strata_react.swarm_runtime import truncate_to_tokens
from strata_react.types import EpochCheckpoint, SubagentTaskSpec


def _msg_text(msg: BaseMessage) -> str:
    if isinstance(msg.content, str):
        return msg.content
    if isinstance(msg.content, list):
        parts: list[str] = []
        for b in msg.content:
            if isinstance(b, str):
                parts.append(b)
            elif isinstance(b, dict) and "text" in b:
                parts.append(str(b["text"]))
        return "\n".join(parts)
    return str(msg.content)


def _serialize_msg_list(msgs: list[BaseMessage]) -> tuple[str, list[str]]:
    sys_prompt = ""
    rest: list[str] = []
    for m in msgs:
        if isinstance(m, SystemMessage) and not sys_prompt:
            sys_prompt = _msg_text(m)
            continue
        role = getattr(m, "type", m.__class__.__name__.lower())
        parts = [f"[{role}]"]
        if isinstance(m, ToolMessage) and (m.name or m.tool_call_id):
            parts.append(f"(name={m.name},id={m.tool_call_id})")
        text = _msg_text(m)
        if text:
            parts.append(text)
        if isinstance(m, AIMessage) and m.tool_calls:
            parts.append(
                "tool_calls="
                + json.dumps(m.tool_calls, sort_keys=True, separators=(",", ":"))
            )
        rest.append(" ".join(parts))
    return sys_prompt, rest


class RecordingFakeChatModel(BaseChatModel):
    """Deterministic async/sync fake BaseChatModel that records exact wire calls."""

    responder: Any = None
    calls: list[dict[str, Any]] = []
    bound_tools_log: list[list[str]] = []

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "recording-fake-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> RecordingFakeChatModel:
        names = [getattr(t, "name", str(t)) for t in tools]
        self.bound_tools_log.append(names)
        return self

    def _record(
        self,
        messages: list[BaseMessage],
        output_msg: AIMessage,
        config: dict[str, Any] | None = None,
    ) -> None:
        sys_prompt, ser_msgs = _serialize_msg_list(messages)
        cfg = (config or {}).get("configurable", {})
        self.calls.append(
            {
                "messages": list(messages),
                "system_prompt": sys_prompt,
                "serialized_messages": ser_msgs,
                "output": output_msg,
                "output_text": _msg_text(output_msg),
                "configurable": dict(cfg),
                "callbacks": (config or {}).get("callbacks"),
                "metadata": dict((config or {}).get("metadata") or {}),
                "tags": list((config or {}).get("tags") or []),
            }
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        out = self.responder(messages, {})
        if not isinstance(out, AIMessage):
            out = AIMessage(content=str(out))
        self._record(messages, out, None)
        return ChatResult(generations=[ChatGeneration(message=out)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        out = self.responder(messages, {})
        if asyncio.iscoroutine(out):
            out = await out
        if not isinstance(out, AIMessage):
            out = AIMessage(content=str(out))
        self._record(messages, out, None)
        return ChatResult(generations=[ChatGeneration(message=out)])

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        msgs = list(input)
        out = self.responder(msgs, (config or {}).get("configurable", {}))
        if not isinstance(out, AIMessage):
            out = AIMessage(content=str(out))
        self._record(msgs, out, config)
        return out

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        msgs = list(input)
        out = self.responder(msgs, (config or {}).get("configurable", {}))
        if asyncio.iscoroutine(out):
            out = await out
        if not isinstance(out, AIMessage):
            out = AIMessage(content=str(out))
        self._record(msgs, out, config)
        return out


def _large_project_digest() -> str:
    # Ensure > 1,200 tokens so Anthropic min_cache_tokens=1024 triggers cleanly.
    lines = [
        f"module_{i:02d}: handles pipeline stage {i} with schema validation, "
        f"retry backoff, telemetry counters, and deterministic artifact checksums."
        for i in range(70)
    ]
    return "\n".join(lines)


def _build_pool_fixture(
    responder: Any,
    *,
    enable_prefix_subagents: bool = True,
    max_digest_tokens: int = 120,
    role_capsules: dict[str, str] | None = None,
    extra_tools: dict[str, Any] | None = None,
) -> tuple[
    PrefixCoherentSubagentPool,
    RecordingFakeChatModel,
    HandleStore,
    StratifiedContextManager,
    KernelABI,
]:
    model = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
    store = HandleStore()
    tools = extra_tools or {}
    abi = KernelABI(tools=tools)
    eag = EAGExecutor(tools=tools, handle_store=store)
    parent_ctx = StratifiedContextManager(
        tool_signature_directory=abi.compile_static_signature_directory(),
        shared_project_digest=_large_project_digest(),
    )
    parent_ctx.append_checkpoint(
        EpochCheckpoint(
            epoch_id=1,
            completed_subgoal="Mapped workspace architecture",
            verified_facts=["auth.py checks JWT expiry", "db pool size is 16"],
            active_handles=["$h1"],
            next_objective="Run parallel audit wave",
        )
    )
    pool = PrefixCoherentSubagentPool(
        model=model,
        kernel_abi=abi,
        handle_store=store,
        parent_context=parent_ctx,
        eag_executor=eag,
        role_capsules=role_capsules,
        enable_prefix_subagents=enable_prefix_subagents,
        max_digest_tokens=max_digest_tokens,
    )
    return pool, model, store, parent_ctx, abi


def test_public_exports() -> None:
    assert types.HandleDigest is not None
    assert physics.CachePhysicsEngine is not None
    assert callable(create_strata_agent)
    assert callable(make_backend_tools)
    assert callable(make_handle_store_for_backend)
    assert callable(strip_bound_reasoning_blocks)
    assert StrataMiddleware is not None
    assert __version__ == "0.5.0"
    import strata_react as sr

    for sym in (
        "EvidenceLedger",
        "EvidenceRecord",
        "FutureHandle",
        "HandleSelector",
        "SlotExtractor",
        "PartialExpr",
        "OutputContract",
        "IdempotentWriteGuard",
        "EscalationPolicy",
        "WorkspaceSnapshotter",
        "create_escalating_strata_agent",
        "resolve_epoch_folding_policy",
        "extract_model_name",
    ):
        assert hasattr(sr, sym), f"Missing export: {sym}"
    assert PrefixCoherentSubagentPool is not None
    assert set(("explorer", "analyzer", "patcher", "verifier")).issubset(
        DEFAULT_ROLE_CAPSULES.keys()
    )


def test_heterogeneous_subagents_prefix_kv_cache_vs_ablation() -> None:
    async def _run() -> None:
        tasks = [
            SubagentTaskSpec(task_id="exp_1", role="explorer", objective="Find auth files"),
            SubagentTaskSpec(task_id="ana_1", role="analyzer", objective="Analyze error paths"),
            SubagentTaskSpec(task_id="pat_1", role="patcher", objective="Draft minimal patch"),
            SubagentTaskSpec(task_id="ver_1", role="verifier", objective="Verify test invariants"),
            SubagentTaskSpec(task_id="cust_1", role="auditor", objective="Audit license headers"),
        ]

        def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            return AIMessage(
                content=json.dumps(
                    {
                        "status": "ok",
                        "confidence": 0.92,
                        "digest": f"{cfg.get('strata_role')} completed {cfg.get('strata_agent_id')}.",
                    }
                )
            )

        # Prefix-coherent mode (Pillar IV enabled)
        pool_on, model_on, store_on, parent_on, abi_on = _build_pool_fixture(
            responder,
            enable_prefix_subagents=True,
            role_capsules={"auditor": "Role: auditor. Check SPDX headers concisely."},
        )
        # Warm parent with a massive noisy Tier-2 message that subagents must DROP.
        parent_on.append_tier2(HumanMessage(content="NOISY_TIER2 " * 400))
        parent_sys, parent_msgs, _ = parent_on.export_wire_segments(include_cache_control=True)
        parent_bps = parent_on.export_physics_breakpoints(include_cache_control=True)

        wire_records: list[dict[str, Any]] = []
        envelopes_on = await pool_on.run_wave(tasks, wire_recorder=wire_records.append)
        assert len(envelopes_on) == 5
        assert all(e.status == "ok" for e in envelopes_on)
        assert len(wire_records) == 5

        # Every subagent shares byte-identical Tier 0 + Tier 1 and drops Tier-2 noise.
        parent_t1_block = parent_on.tier1_blocks[0]
        for rec in wire_records:
            assert rec["system_prompt"] == parent_sys
            assert parent_t1_block in rec["serialized_messages_list"][0]
            joined = "\n".join(rec["serialized_messages_list"])
            assert "NOISY_TIER2" not in joined
            assert rec["parallel_wave_id"] == "wave_1_t1"

        tools_json = abi_on.serialized_tools_json()
        trace_on = [
            WireInvocation(
                serialized_tools_json=tools_json,
                system_prompt=parent_sys,
                serialized_messages_list=parent_msgs,
                output_text="Dispatching subagent wave.",
                parallel_wave_id="root_t1",
                agent_id="root",
                cache_breakpoints=parent_bps,
                pinned_prefix_tokens=parent_on.tier0_tokens() + parent_on.tier1_tokens(),
            ),
            *[
                WireInvocation(
                    serialized_tools_json=rec["serialized_tools_json"],
                    system_prompt=rec["system_prompt"],
                    serialized_messages_list=rec["serialized_messages_list"],
                    output_text=rec["output_text"],
                    parallel_wave_id=rec["parallel_wave_id"],
                    agent_id=rec["agent_id"],
                    cache_breakpoints=rec["cache_breakpoints"],
                    pinned_prefix_tokens=rec["pinned_prefix_tokens"],
                )
                for rec in wire_records
            ],
        ]

        anthropic_on = simulate_wire_trace(trace_on, provider="anthropic_sonnet")
        radix_on = simulate_wire_trace(trace_on, provider="vllm_sglang_radix")
        # All 5 heterogeneous subagents hit the warm Tier-0 + Tier-1 prefix on Turn 1!
        for idx in range(1, 6):
            assert anthropic_on.calls[idx].cache_hit_rate > 0.80
            assert radix_on.calls[idx].cache_hit_rate > 0.80

        # Cold-cache ablation (enable_prefix_subagents=False)
        pool_off, _model_off, _store_off, parent_off, abi_off = _build_pool_fixture(
            responder, enable_prefix_subagents=False
        )
        parent_off_sys, parent_off_msgs, _ = parent_off.export_wire_segments(
            include_cache_control=True
        )
        parent_off_bps = parent_off.export_physics_breakpoints(include_cache_control=True)
        wire_off: list[dict[str, Any]] = []
        await pool_off.run_wave(tasks, wire_recorder=wire_off.append)

        # Every subagent's system prompt diverges at byte 0 from parent and siblings.
        sys_prompts_off = {rec["system_prompt"] for rec in wire_off}
        assert len(sys_prompts_off) == 5
        assert parent_off_sys not in sys_prompts_off

        trace_off = [
            WireInvocation(
                serialized_tools_json=abi_off.serialized_tools_json(),
                system_prompt=parent_off_sys,
                serialized_messages_list=parent_off_msgs,
                output_text="Cold dispatch.",
                parallel_wave_id="root_t1",
                agent_id="root",
                cache_breakpoints=parent_off_bps,
            ),
            *[
                WireInvocation(
                    serialized_tools_json=rec["serialized_tools_json"],
                    system_prompt=rec["system_prompt"],
                    serialized_messages_list=rec["serialized_messages_list"],
                    output_text=rec["output_text"],
                    parallel_wave_id=rec["parallel_wave_id"],
                    agent_id=rec["agent_id"],
                    cache_breakpoints=rec["cache_breakpoints"],
                )
                for rec in wire_off
            ],
        ]
        anthropic_off = simulate_wire_trace(trace_off, provider="anthropic_sonnet")
        radix_off = simulate_wire_trace(trace_off, provider="vllm_sglang_radix")
        # In Anthropic (min_cache_tokens=1024), divergent role-first system prompts get 0% hit.
        # In vLLM/SGLang Radix (min_cache_tokens=16, block_size=16), only the shared byte-0
        # 3-tool ABI header + wire section delimiter (1 block slack for "You are the ") matches.
        tools_only_aligned = (count_tokens(abi_off.serialized_tools_json()) // 16) * 16
        for idx in range(1, 6):
            assert anthropic_off.calls[idx].cache_hit_rate == 0.0
            assert radix_off.calls[idx].cache_hit_tokens <= tools_only_aligned + 16
            assert radix_off.calls[idx].cache_hit_rate < 0.25
            assert radix_on.calls[idx].cache_hit_rate > 0.80

        # Parallel wave critical path collapses 5 subagent calls to max(call).
        assert anthropic_on.critical_path_ms < anthropic_on.summed_latency_ms
        # Also verify bound_tools used constant 3-tool ABI.
        assert model_on.bound_tools_log[-1] == ["execute_eag", "inspect_handle", "delegate_wave"]
        assert store_on.raw_bytes_offloaded == 0

    asyncio.run(_run())


def test_hedge_group_cancels_slower_sibling_and_respects_confidence() -> None:
    async def _run() -> None:
        slow_cancelled = False
        low_conf_did_not_kill_winner = False

        async def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            nonlocal slow_cancelled, low_conf_did_not_kill_winner
            aid = cfg.get("strata_agent_id")
            if aid == "fast_win":
                await asyncio.sleep(0.02)
                return AIMessage(
                    content=json.dumps({"status": "ok", "confidence": 0.95, "digest": "winner"})
                )
            if aid == "slow_lose":
                try:
                    await asyncio.sleep(2.0)
                    return AIMessage(content="too late")
                except asyncio.CancelledError:
                    slow_cancelled = True
                    raise
            if aid == "fast_low_conf":
                await asyncio.sleep(0.01)
                return AIMessage(
                    content=json.dumps({"status": "ok", "confidence": 0.20, "digest": "weak"})
                )
            if aid == "strong_survivor":
                await asyncio.sleep(0.06)
                low_conf_did_not_kill_winner = True
                return AIMessage(
                    content=json.dumps({"status": "ok", "confidence": 0.91, "digest": "strong"})
                )
            return AIMessage(content="ok")

        pool, _m, _s, _c, _a = _build_pool_fixture(responder)
        t0 = time.perf_counter()
        envelopes = await pool.run_wave(
            [
                SubagentTaskSpec(
                    task_id="fast_win",
                    role="explorer",
                    objective="Hypothesis A",
                    hedge_group="g1",
                ),
                SubagentTaskSpec(
                    task_id="slow_lose",
                    role="analyzer",
                    objective="Hypothesis B",
                    hedge_group="g1",
                ),
                SubagentTaskSpec(
                    task_id="fast_low_conf",
                    role="explorer",
                    objective="Weak guess",
                    hedge_group="g2",
                ),
                SubagentTaskSpec(
                    task_id="strong_survivor",
                    role="verifier",
                    objective="Thorough check",
                    hedge_group="g2",
                ),
            ]
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 500.0  # did NOT wait 2.0s for slow_lose
        assert slow_cancelled is True
        assert low_conf_did_not_kill_winner is True

        by_id = {e.task_id: e for e in envelopes}
        assert [e.task_id for e in envelopes] == [
            "fast_win",
            "slow_lose",
            "fast_low_conf",
            "strong_survivor",
        ]
        assert by_id["fast_win"].status == "ok"
        assert by_id["slow_lose"].status == "failed"
        assert by_id["slow_lose"].digest == "cancelled_by_hedge_winner:fast_win"
        assert by_id["fast_low_conf"].status == "ok"
        assert by_id["strong_survivor"].status == "ok"
        assert by_id["strong_survivor"].confidence == 0.91

    asyncio.run(_run())


def test_zero_copy_handle_handoff_and_digest_token_cap() -> None:
    async def _run() -> None:
        huge_payload = "\n".join(
            f"row_{i:04d} status=ERROR service=billing latency_ms={i * 7} detail=timeout_retry"
            for i in range(600)
        )
        assert len(huge_payload.encode("utf-8")) > 35_000

        def make_responder(long_prose: str) -> Any:
            def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
                has_tool_msg = any(isinstance(m, ToolMessage) for m in msgs)
                if not has_tool_msg:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "sub_eag_1",
                                "name": "execute_eag",
                                "args": {
                                    "nodes": [
                                        {
                                            "node_id": "filtered",
                                            "op": "dp.filter_lines",
                                            "args": {"source": "$h1", "pattern": "row_001"},
                                        }
                                    ]
                                },
                            }
                        ],
                    )
                return AIMessage(content=long_prose)

            return responder

        long_answer = " ".join(f"finding_{i}_verified_with_extra_prose" for i in range(250))
        assert count_tokens(long_answer) > 300

        # Prefix-coherent mode: zero-copy handoff + <=120 token digest cap.
        pool_on, model_on, store_on, _c_on, _a_on = _build_pool_fixture(
            make_responder(long_answer), enable_prefix_subagents=True, max_digest_tokens=120
        )
        d_in = store_on.put(huge_payload, label="billing_logs")
        envs_on = await pool_on.run_wave(
            [
                SubagentTaskSpec(
                    task_id="ana_1",
                    role="analyzer",
                    objective="Filter billing errors",
                    input_handles=[f"${d_in.handle_id}"],
                )
            ],
            synthesis_mode="handles",
        )
        env = envs_on[0]
        assert env.status == "ok"
        assert count_tokens(env.digest) <= 120
        assert len(env.output_handles) == 1
        assert "row_0599" not in _msg_text(model_on.calls[0]["messages"][-1])
        assert d_in.handle_id in _msg_text(model_on.calls[0]["messages"][-1])

        # Cold-cache ablation mode: raw payload copied into child + verbose prose returned.
        pool_off, model_off, store_off, _c_off, _a_off = _build_pool_fixture(
            make_responder(long_answer), enable_prefix_subagents=False, max_digest_tokens=120
        )
        d_in_off = store_off.put(huge_payload, label="billing_logs")
        envs_off = await pool_off.run_wave(
            [
                SubagentTaskSpec(
                    task_id="ana_off",
                    role="analyzer",
                    objective="Filter billing errors",
                    input_handles=[f"${d_in_off.handle_id}"],
                )
            ],
            synthesis_mode="handles",
        )
        assert "row_0599" in _msg_text(model_off.calls[0]["messages"][-1])
        assert count_tokens(envs_off[0].digest) > 120
        assert "[RAW OUTPUT" in envs_off[0].digest

        # Direct token-cap helper check with dense punctuation.
        tricky = "a/b:c;d=e|f " * 400
        capped = truncate_to_tokens(tricky, 120)
        assert count_tokens(capped) <= 120

    asyncio.run(_run())


def test_agent_fast_path_and_frame_ablation() -> None:
    def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        return AIMessage(content="42")

    model_fast = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
    agent_fast = create_strata_agent(model=model_fast, enable_fast_path=True)
    assert isinstance(agent_fast, CompiledStateGraph)

    result_fast = agent_fast.invoke({"messages": [("user", "What is 6 * 7?")]})
    assert result_fast["messages"][-1].content == "42"
    assert len(model_fast.calls) == 1
    assert result_fast["trace_meta"]["fast_path_used"] is True
    assert result_fast["checkpoints"] == []
    assert "[TASK FRAME]" not in "\n".join(model_fast.calls[0]["serialized_messages"])
    cfg = model_fast.calls[0]["configurable"]
    assert cfg["strata_agent_id"] == "root"
    assert cfg["strata_wave_id"] == "root_t1"
    assert "system" in cfg["strata_cache_breakpoints"]
    assert cfg["strata_tier_tag"] == "root_epoch_0"

    # Re-invoking the same compiled graph isolates runs cleanly.
    result_second = agent_fast.invoke({"messages": [("user", "Second question?")]})
    assert result_second["trace_meta"]["turns_executed"] == 1
    assert len(result_second["messages"]) == 2

    # enable_fast_path=False adds framing overhead.
    model_slow = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
    agent_slow = create_strata_agent(model=model_slow, enable_fast_path=False)
    result_slow = agent_slow.invoke({"messages": [("user", "What is 6 * 7?")]})
    assert result_slow["trace_meta"]["fast_path_used"] is False
    assert "[TASK FRAME]" in "\n".join(model_slow.calls[0]["serialized_messages"])


def test_agent_eag_catalog_epoch_folding_and_delegate_wave() -> None:
    async def _run() -> None:
        big_logs = "\n".join(
            f"2026-12-26T00:00:{i % 60:02d}Z level={'ERROR' if i % 25 == 0 else 'INFO'} "
            f"msg=event_payload_{i:04d}_padding_for_size"
            for i in range(300)
        )

        def fetch_logs(service: str) -> str:
            """Fetch structured logs for a backend service."""
            return f"# service={service}\n{big_logs}"

        def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            aid = cfg.get("strata_agent_id", "root")
            turn = int(cfg.get("strata_turn", 1))
            if aid != "root":
                return AIMessage(
                    content=json.dumps(
                        {
                            "status": "ok",
                            "confidence": 0.9,
                            "digest": f"{aid} verified $h1",
                        }
                    )
                )
            if turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_eag_1",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": "raw_logs",
                                        "op": "fetch_logs",
                                        "args": {"service": "auth"},
                                    },
                                    {
                                        "node_id": "errors",
                                        "op": "dp.filter_lines",
                                        "args": {"source": "$raw_logs", "pattern": "ERROR"},
                                    },
                                ],
                                "goal_note": "Inspect tool catalog and delegate audit",
                                "completed_subgoal": "Fetched and filtered auth errors",
                                "fold_epoch_on_success": True,
                            },
                        }
                    ],
                )
            if turn == 2:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_insp_cat",
                            "name": "inspect_handle",
                            "args": {"handle_id": "$h_tool_catalog", "query": "tools.fetch_logs"},
                        },
                        {
                            "id": "call_wave_1",
                            "name": "delegate_wave",
                            "args": {
                                "synthesis_mode": "hybrid",
                                "tasks": [
                                    {
                                        "task_id": "sub_ana",
                                        "role": "analyzer",
                                        "objective": "Summarize error distribution",
                                        "input_handles": ["$h1"],
                                    },
                                    {
                                        "task_id": "sub_ver",
                                        "role": "verifier",
                                        "objective": "Check auth error invariants",
                                        "input_handles": ["$h1"],
                                    },
                                ],
                            },
                        },
                    ],
                )
            return AIMessage(content="Audit complete: 12 ERROR lines identified and verified.")

        model = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
        agent = create_strata_agent(
            model=model,
            tools=[fetch_logs],
            project_digest=_large_project_digest(),
            enable_handles=True,
            enable_eag=True,
            enable_constant_abi=True,
            enable_epoch_folding=True,
            enable_prefix_subagents=True,
        )

        result = await agent.ainvoke({"messages": [("user", "Audit auth errors")]})
        assert "Audit complete" in result["messages"][-1].content
        assert result["trace_meta"]["eag_calls"] == 1
        assert result["trace_meta"]["inspect_calls"] == 1
        assert result["trace_meta"]["delegation_waves"] == 1
        assert result["trace_meta"]["folds_performed"] >= 1
        assert len(result["checkpoints"]) >= 1
        assert result["checkpoints"][0].completed_subgoal == "Fetched and filtered auth errors"
        assert "Fetched and filtered auth errors" in result["progress"]

        # Confirm $h_tool_catalog resolved cleanly.
        tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        cat_msg = next(m for m in tool_msgs if m.name == "inspect_handle")
        assert "fetch_logs" in _msg_text(cat_msg)
        wave_msg = next(m for m in tool_msgs if m.name == "delegate_wave")
        assert "sub_ana status=ok" in _msg_text(wave_msg)
        assert "sub_ver status=ok" in _msg_text(wave_msg)

        # Confirm subagents ran with shared root Tier-0 + Tier-1 prefix!
        sub_calls = [c for c in model.calls if c["configurable"]["strata_agent_id"] != "root"]
        root_t2 = next(
            c
            for c in model.calls
            if c["configurable"]["strata_agent_id"] == "root"
            and c["configurable"]["strata_turn"] == 2
        )
        assert len(sub_calls) == 2
        for sc in sub_calls:
            assert sc["system_prompt"] == root_t2["system_prompt"]
            # Subagents inherit root's exact [Tier 0 + Pinned Root Prompt + Tier 1] prefix.
            assert sc["serialized_messages"][:2] == root_t2["serialized_messages"][:2]
            assert "Audit auth errors" in sc["serialized_messages"][0]
            assert "[EPOCH 1]" in sc["serialized_messages"][1]

        # Confirm wire config keys present on root calls.
        assert root_t2["configurable"]["strata_wave_id"] == "root_t2"
        assert "msg:1" in root_t2["configurable"]["strata_cache_breakpoints"]
        assert root_t2["configurable"]["strata_tier_tag"] == "root_epoch_1"

    asyncio.run(_run())


def test_deepagents_filesystem_and_state_backends(tmp_path: Any) -> None:
    async def _run() -> None:
        fs_backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
        store = make_handle_store_for_backend(fs_backend)
        digest = store.put({"hello": "strata", "count": 3}, label="sample")
        # Confirm real persistence on disk via upload_files / download_files.
        persisted = tmp_path / ".strata_handles" / f"{digest.handle_id}.json"
        assert persisted.exists()
        # Evict in-memory cache to verify backend reload works!
        store._raw.clear()
        assert store.get_raw(digest.handle_id) == {"hello": "strata", "count": 3}

        def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            turn = int(cfg.get("strata_turn", 1))
            if turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "fs_1",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": "w1",
                                        "op": "write",
                                        "args": {
                                            "file_path": "/note.txt",
                                            "content": "alpha\nbeta\ngamma\n",
                                        },
                                    },
                                    {
                                        "node_id": "e1",
                                        "op": "edit",
                                        "depends_on": ["w1"],
                                        "args": {
                                            "file_path": "/note.txt",
                                            "old_string": "beta",
                                            "new_string": "BETA",
                                        },
                                    },
                                    {
                                        "node_id": "r1",
                                        "op": "read",
                                        "depends_on": ["e1"],
                                        "args": {"file_path": "/note.txt"},
                                    },
                                    {
                                        "node_id": "g1",
                                        "op": "grep",
                                        "depends_on": ["e1"],
                                        "args": {"pattern": "BETA", "path": "/"},
                                    },
                                    {
                                        "node_id": "gl1",
                                        "op": "glob",
                                        "depends_on": ["e1"],
                                        "args": {"pattern": "*.txt", "path": "/"},
                                    },
                                    {
                                        "node_id": "l1",
                                        "op": "ls",
                                        "depends_on": ["e1"],
                                        "args": {"path": "/"},
                                    },
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content="Filesystem operations succeeded.")

        model = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
        agent = create_strata_agent(model=model, backend=fs_backend)
        result = await agent.ainvoke({"messages": [("user", "Write and verify note.txt")]})
        assert "succeeded" in result["messages"][-1].content
        assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "alpha\nBETA\ngamma\n"
        # Check handle store captured the read output.
        contents = [
            agent.strata_handle_store.get_raw(h.handle_id) for h in result["handles"]
        ]
        assert any(isinstance(c, str) and "BETA" in c for c in contents)

        # StateBackend outside create_deep_agent runtime fails gracefully.
        sb = StateBackend()
        sb_store = make_handle_store_for_backend(sb)
        d_sb = sb_store.put("in-memory-safe", label="sb")
        assert sb_store.get_raw(d_sb.handle_id) == "in-memory-safe"
        sb_tools = {t.name: t for t in make_backend_tools(sb)}
        assert "ERROR:" in str(await sb_tools["read"].ainvoke({"file_path": "/missing.txt"}))

    asyncio.run(_run())


def test_single_pillar_ablation_flags() -> None:
    async def _run() -> None:
        big_text = "ROW_DATA_" + ("payload_chunk_" * 800) + "_END_MARKER"

        async def slow_tool(tag: str) -> str:
            """Return a large tagged payload after a short delay."""
            await asyncio.sleep(0.08)
            return f"[{tag}] {big_text}"

        def make_eag_responder(node_list: list[dict[str, Any]], fold: bool = False) -> Any:
            def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
                if int(cfg.get("strata_turn", 1)) == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "eag_ab",
                                "name": "execute_eag",
                                "args": {
                                    "nodes": node_list,
                                    "fold_epoch_on_success": fold,
                                    "completed_subgoal": "phase 1",
                                },
                            }
                        ],
                    )
                return AIMessage(content="done")

            return responder

        # 1. enable_handles=False genuinely inlines raw multi-KB text on Turn 2.
        m_hon = RecordingFakeChatModel(
            responder=make_eag_responder(
                [{"node_id": "n1", "op": "slow_tool", "args": {"tag": "A"}}]
            ),
            calls=[],
            bound_tools_log=[],
        )
        m_hoff = RecordingFakeChatModel(
            responder=make_eag_responder(
                [{"node_id": "n1", "op": "slow_tool", "args": {"tag": "A"}}]
            ),
            calls=[],
            bound_tools_log=[],
        )
        a_hon = create_strata_agent(model=m_hon, tools=[slow_tool], enable_handles=True)
        a_hoff = create_strata_agent(model=m_hoff, tools=[slow_tool], enable_handles=False)
        await a_hon.ainvoke({"messages": [("user", "fetch")]})
        await a_hoff.ainvoke({"messages": [("user", "fetch")]})
        t2_hon = "\n".join(m_hon.calls[1]["serialized_messages"])
        t2_hoff = "\n".join(m_hoff.calls[1]["serialized_messages"])
        assert "_END_MARKER" not in t2_hon
        assert "_END_MARKER" in t2_hoff
        assert count_tokens(t2_hoff) > count_tokens(t2_hon) * 3

        # 2. enable_eag=False serializes parallel nodes & disables guard abort.
        parallel_nodes = [
            {
                "node_id": "p1",
                "op": "slow_tool",
                "args": {"tag": "1"},
                "guards": [{"kind": "contains", "params": {"text": "IMPOSSIBLE_NEEDLE"}}],
            },
            {"node_id": "p2", "op": "slow_tool", "args": {"tag": "2"}},
        ]
        m_eon = RecordingFakeChatModel(
            responder=make_eag_responder(parallel_nodes), calls=[], bound_tools_log=[]
        )
        m_eoff = RecordingFakeChatModel(
            responder=make_eag_responder(parallel_nodes), calls=[], bound_tools_log=[]
        )
        a_eon = create_strata_agent(model=m_eon, tools=[slow_tool], enable_eag=True)
        a_eoff = create_strata_agent(model=m_eoff, tools=[slow_tool], enable_eag=False)
        t0 = time.perf_counter()
        res_eon = await a_eon.ainvoke({"messages": [("user", "run")]})
        dur_on = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        res_eoff = await a_eoff.ainvoke({"messages": [("user", "run")]})
        dur_off = (time.perf_counter() - t1) * 1000.0

        assert dur_off > dur_on * 1.3 or dur_off >= 145.0
        obs_eon = _msg_text(next(m for m in res_eon["messages"] if isinstance(m, ToolMessage)))
        obs_eoff = _msg_text(next(m for m in res_eoff["messages"] if isinstance(m, ToolMessage)))
        assert "GUARD_TRIPPED" in obs_eon
        assert "GUARD_TRIPPED" not in obs_eoff

        # 3. enable_constant_abi=False binds raw domain tools directly.
        def extra_a(x: str) -> str:
            """Tool A."""
            return f"A:{x}"

        def extra_b(y: int) -> str:
            """Tool B."""
            return f"B:{y}"

        def direct_responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            if int(cfg.get("strata_turn", 1)) == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "d1", "name": "extra_a", "args": {"x": "hi"}}],
                )
            return AIMessage(content="direct done")

        m_dyn = RecordingFakeChatModel(
            responder=direct_responder, calls=[], bound_tools_log=[]
        )
        a_dyn = create_strata_agent(
            model=m_dyn,
            tools=[extra_a, extra_b],
            enable_constant_abi=False,
            enable_handles=False,
        )
        res_dyn = await a_dyn.ainvoke({"messages": [("user", "call extra_a")]})
        assert m_dyn.bound_tools_log[-1] == ["extra_a", "extra_b"]
        assert res_dyn["trace_meta"]["direct_tool_calls"] == 1
        t2_dyn = "\n".join(m_dyn.calls[1]["serialized_messages"])
        assert "A:hi" in t2_dyn
        # Sanity check schema comparison helper works with direct tools too.
        dyn_json = serialize_dynamic_tools_for_comparison([extra_a, extra_b])
        assert "extra_a" in dyn_json and "extra_b" in dyn_json

        # 4. enable_epoch_folding=False prevents folding even when requested.
        m_fold_off = RecordingFakeChatModel(
            responder=make_eag_responder(
                [{"node_id": "f1", "op": "extra_a", "args": {"x": "ok"}}],
                fold=True,
            ),
            calls=[],
            bound_tools_log=[],
        )
        a_fold_off = create_strata_agent(
            model=m_fold_off,
            tools=[extra_a],
            enable_epoch_folding=False,
        )
        res_fold_off = await a_fold_off.ainvoke({"messages": [("user", "no fold")]})
        assert res_fold_off["checkpoints"] == []
        assert res_fold_off["trace_meta"]["folds_performed"] == 0

        # 5. StructuredTool interop works inside create_strata_agent.
        st_tool = StructuredTool.from_function(
            func=lambda name: f"hello {name}",
            name="greet",
            description="Greet someone.",
        )
        m_st = RecordingFakeChatModel(
            responder=make_eag_responder(
                [{"node_id": "gr", "op": "greet", "args": {"name": "STRATA"}}]
            ),
            calls=[],
            bound_tools_log=[],
        )
        a_st = create_strata_agent(model=m_st, tools=[st_tool])
        res_st = await a_st.ainvoke({"messages": [("user", "greet")]})
        assert res_st["messages"][-1].content == "done"
        assert a_st.strata_handle_store.get_raw(res_st["handles"][0].handle_id) == "hello STRATA"

        # 6. Auto-fold triggers on Turn 2->3 stale bloated Tier 2 while keeping
        #    in-flight AIMessage(tool_calls) paired with its ToolMessage.
        def two_step_responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            turn = int(cfg.get("strata_turn", 1))
            if turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "af_1",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [{"node_id": "n1", "op": "slow_tool", "args": {"tag": "X"}}]
                            },
                        }
                    ],
                )
            if turn == 2:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "af_2",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [{"node_id": "n2", "op": "greet", "args": {"name": "ok"}}]
                            },
                        }
                    ],
                )
            return AIMessage(content="auto-fold ok")

        m_af = RecordingFakeChatModel(responder=two_step_responder, calls=[], bound_tools_log=[])
        a_af = create_strata_agent(
            model=m_af,
            tools=[slow_tool, st_tool],
            enable_handles=False,
            enable_epoch_folding=True,
            min_tier2_tokens_for_auto_fold=0,
            min_turns_between_folds=1,
            keep_tail_on_auto_fold=False,
        )
        res_af = await a_af.ainvoke({"messages": [("user", "two step")]})
        assert res_af["trace_meta"]["folds_performed"] == 1
        # Turn 2 sees the fresh raw output before folding.
        assert "_END_MARKER" in "\n".join(m_af.calls[1]["serialized_messages"])
        # Turn 3 has folded Turn-1 bloat and keeps af_2 AIMessage paired with ToolMessage.
        t3_msgs = m_af.calls[2]["messages"]
        assert any(isinstance(m, AIMessage) and m.tool_calls and m.tool_calls[0]["id"] == "af_2" for m in t3_msgs)
        assert any(isinstance(m, ToolMessage) and m.tool_call_id == "af_2" for m in t3_msgs)
        assert "_END_MARKER" not in "\n".join(m_af.calls[2]["serialized_messages"])

    asyncio.run(_run())


def test_live_llm_aliases_guard_shorthand_callback_forwarding_and_fold_breadcrumbs() -> None:
    from strata_react.swarm_runtime import parse_eag_plan, parse_subagent_tasks

    # 1. Alias parsing & guard shorthand in parse_eag_plan
    plan = parse_eag_plan(
        {
            "nodes": [
                {
                    "id": "n1",
                    "tool": "fetch_data",
                    "args": {"q": "auth"},
                    "guards": [
                        "non_empty",
                        {"kind": "contains", "text": "PASS"},
                        {"kind": "max_items", "params": {"max": 5}, "max": 99},
                    ],
                },
                {
                    "node_id": "n2",
                    "action": "dp.slice",
                    "args": json.dumps({"source": "$n1", "start": 0, "end": 5}),
                },
            ]
        }
    )
    assert [n.node_id for n in plan.nodes] == ["n1", "n2"]
    assert [n.op for n in plan.nodes] == ["fetch_data", "dp.slice"]
    assert plan.nodes[0].guards[0].kind == "non_empty"
    assert plan.nodes[0].guards[1].kind == "contains"
    assert plan.nodes[0].guards[1].params == {"text": "PASS"}
    # Explicit nested params take precedence over duplicate top-level keys.
    assert plan.nodes[0].guards[2].params == {"max": 5}
    assert plan.nodes[1].args == {"source": "$n1", "start": 0, "end": 5}

    # 2. Alias parsing in parse_subagent_tasks
    specs = parse_subagent_tasks(
        [
            {"id": "t_a", "role": "explorer", "task": "Find config", "input_handles": "$h1"},
            {"role": "verifier", "prompt": "Check output"},
        ]
    )
    assert specs[0].task_id == "t_a"
    assert specs[0].objective == "Find config"
    assert specs[0].input_handles == ["$h1"]
    assert specs[1].task_id == "verifier_2"
    assert specs[1].objective == "Check output"

    # 3. Callbacks/metadata/tags forwarded into subagents + fold breadcrumbs
    async def _run() -> None:
        from langchain_core.callbacks import BaseCallbackHandler

        class _SpyCallback(BaseCallbackHandler):
            pass

        sentinel_cb = _SpyCallback()

        def fetch_report() -> str:
            """Fetch status report."""
            return "STATUS=PASS detail=all_checks_green " + ("x" * 100)

        def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            aid = cfg.get("strata_agent_id", "root")
            turn = int(cfg.get("strata_turn", 1))
            if aid != "root":
                return AIMessage(content=f"{aid} ok")
            if turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "live_1",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "id": "r1",
                                        "tool": "fetch_report",
                                        "guards": [
                                            "non_empty",
                                            {"kind": "contains", "text": "PASS"},
                                        ],
                                    }
                                ],
                                "completed_subgoal": "Verified status report",
                                "fold_epoch_on_success": True,
                            },
                        }
                    ],
                )
            if turn == 2:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "live_2",
                            "name": "delegate_wave",
                            "args": {
                                "tasks": [
                                    {
                                        "id": "sub_cb_1",
                                        "role": "verifier",
                                        "task": "Double check $h1",
                                        "input_handles": "$h1",
                                    }
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content="all green")

        model = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
        agent = create_strata_agent(model=model, tools=[fetch_report])
        goal_text = "Verify production auth status and confirm all checks are green"
        res = await agent.ainvoke(
            {"messages": [("user", goal_text)]},
            config={
                "callbacks": [sentinel_cb],
                "metadata": {"exp_id": "phase1_live"},
                "tags": ["strata", "live-hardening"],
            },
        )
        assert res["messages"][-1].content == "all green"

        # Verify callbacks, metadata, and tags reached BOTH root and subagent calls.
        sub_call = next(c for c in model.calls if c["configurable"]["strata_agent_id"] == "sub_cb_1")
        root_call = next(c for c in model.calls if c["configurable"]["strata_agent_id"] == "root")
        for call in (root_call, sub_call):
            assert call["metadata"].get("exp_id") == "phase1_live"
            assert "strata" in call["tags"] and "live-hardening" in call["tags"]
            cbs = call["callbacks"]
            assert cbs is not None
            handlers = getattr(cbs, "handlers", cbs if isinstance(cbs, list) else [])
            assert sentinel_cb in handlers

        # Verify fold breadcrumbs contain user goal headline (<=140 chars) + handle digest.
        assert len(res["checkpoints"]) == 1
        facts = res["checkpoints"][0].verified_facts
        assert any(f.startswith("goal: ") and "Verify production auth status" in f for f in facts)
        assert all(len(f) <= 140 for f in facts if f.startswith("goal: "))
        assert any(f.startswith("$h1: ") and "STATUS=PASS" in f for f in facts)

    asyncio.run(_run())


def test_v02_signed_thinking_stripped_on_fold_only() -> None:
    async def _run() -> None:
        big_text = "ROW " + ("padding_block_" * 700) + " END"

        def big_tool(tag: str) -> str:
            """Return a large payload."""
            return f"[{tag}] {big_text}"

        def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            turn = int(cfg.get("strata_turn", 1))
            if turn in (1, 2, 3):
                return AIMessage(
                    content=[
                        {
                            "type": "thinking",
                            "thinking": f"internal reasoning turn {turn}",
                            "signature": f"sig_{turn}",
                        },
                        {
                            "type": "redacted_thinking",
                            "data": f"redacted_{turn}",
                        },
                        {"type": "text", "text": f"Calling turn {turn}"},
                    ],
                    tool_calls=[
                        {
                            "id": f"th_{turn}",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": f"n{turn}",
                                        "op": "big_tool",
                                        "args": {"tag": f"T{turn}"},
                                    }
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content="done")

        model = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
        agent = create_strata_agent(
            model=model,
            tools=[big_tool],
            enable_handles=False,
            enable_epoch_folding=True,
            min_tier2_tokens_for_auto_fold=2400,
            min_turns_between_folds=3,
            keep_tail_on_auto_fold=True,
            pin_tier2_tail=True,
        )
        res = await agent.ainvoke({"messages": [("user", "check thinking hygiene")]})
        assert res["messages"][-1].content == "done"

        # Before fold (Turn 2): intra-epoch Turn-1 signed thinking block stays untouched.
        t2_ai = next(
            m
            for m in model.calls[1]["messages"]
            if isinstance(m, AIMessage) and m.tool_calls and m.tool_calls[0]["id"] == "th_1"
        )
        assert isinstance(t2_ai.content, list)
        assert any(isinstance(b, dict) and b.get("type") == "thinking" for b in t2_ai.content)

        # Turn 3 triggers auto-fold (tier2 >= 2400 tok AND _ai_turns_in_epoch >= 3).
        assert res["trace_meta"]["folds_performed"] >= 1
        t4_msgs = model.calls[3]["messages"]
        for m in t4_msgs:
            if isinstance(m, AIMessage) and isinstance(m.content, list):
                assert not any(
                    isinstance(b, dict)
                    and b.get("type") in ("thinking", "redacted_thinking")
                    for b in m.content
                ), f"Found unstripped signed thinking block after fold: {m.content}"

    asyncio.run(_run())


def test_v02_hysteresis_cooldown_and_pin_tier2_tail() -> None:
    async def _run() -> None:
        # 1. Default hysteresis prevents premature auto-fold on a short 3-turn W3-like trace.
        def small_tool(step: str) -> str:
            """Return small text."""
            return f"step={step} status=ok"

        def w3_responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            turn = int(cfg.get("strata_turn", 1))
            if turn in (1, 2):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"w3_{turn}",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": f"s{turn}",
                                        "op": "small_tool",
                                        "args": {"step": str(turn)},
                                    }
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content="w3 complete")

        m_w3 = RecordingFakeChatModel(responder=w3_responder, calls=[], bound_tools_log=[])
        a_w3 = create_strata_agent(model=m_w3, tools=[small_tool])
        res_w3 = await a_w3.ainvoke({"messages": [("user", "short W3 trace")]})
        assert res_w3["trace_meta"]["folds_performed"] == 0
        assert res_w3["checkpoints"] == []

        # 2. Past 2,400 tokens and 3 AI turns, auto-fold fires with keep_tail_on_auto_fold=True
        #    and pin_tier2_tail=True keeps explicit cache_control breakpoints <= 4.
        huge = "LOG_" + ("token_fill_" * 900)

        def large_tool(k: str) -> str:
            """Return large text."""
            return f"[{k}] {huge}"

        def long_responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            turn = int(cfg.get("strata_turn", 1))
            if turn in (1, 2, 3, 4):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"lg_{turn}",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": f"l{turn}",
                                        "op": "large_tool",
                                        "args": {"k": str(turn)},
                                    }
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content="long done")

        m_long = RecordingFakeChatModel(responder=long_responder, calls=[], bound_tools_log=[])
        a_long = create_strata_agent(
            model=m_long,
            tools=[large_tool],
            enable_handles=False,
            pin_tier2_tail=True,
            min_tier2_tokens_for_auto_fold=2400,
            min_turns_between_folds=3,
            keep_tail_on_auto_fold=True,
        )
        res_long = await a_long.ainvoke({"messages": [("user", "long trace")]})
        assert res_long["trace_meta"]["folds_performed"] == 1
        for call in m_long.calls:
            bps = call["configurable"]["strata_cache_breakpoints"]
            assert len(bps) <= 4
        # After Turn 3 fold, Turn 4 retains the prior completed (lg_2) pair in tail + in-flight lg_3.
        t4_msgs = m_long.calls[3]["messages"]
        assert any(
            isinstance(m, ToolMessage) and m.tool_call_id == "lg_2" for m in t4_msgs
        )
        assert any(
            isinstance(m, ToolMessage) and m.tool_call_id == "lg_3" for m in t4_msgs
        )
        # Earliest turn (lg_1) was folded into [EPOCH 1].
        assert not any(
            isinstance(m, ToolMessage) and m.tool_call_id == "lg_1" for m in t4_msgs
        )
        assert any("[EPOCH 1]" in _msg_text(m) for m in t4_msgs)
        # pin_tier2_tail placed breakpoint on tail message.
        assert a_long.strata_context.count_cache_breakpoints(include_cache_control=True) <= 4

    asyncio.run(_run())


def test_v02_sink_inline_vs_intermediate_offload() -> None:
    async def _run() -> None:
        huge_log = "\n".join(
            f"line_{i:04d} level={'ERROR' if i == 42 else 'INFO'} service=api detail=chunk_{i:04d}_pad"
            for i in range(1200)
        )
        assert len(huge_log.encode("utf-8")) > 50_000

        def read_huge_log() -> str:
            """Read 50KB telemetry log."""
            return huge_log

        def read_small_cfg() -> str:
            """Read small config file."""
            return json.dumps({"availability_pct": 99.94, "env": "prod"})

        def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            aid = cfg.get("strata_agent_id", "root")
            turn = int(cfg.get("strata_turn", 1))
            if aid != "root":
                if turn == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "sub_sm",
                                "name": "execute_eag",
                                "args": {
                                    "nodes": [{"node_id": "sc", "op": "read_small_cfg"}]
                                },
                            }
                        ],
                    )
                tm_text = _msg_text(next(m for m in msgs if isinstance(m, ToolMessage)))
                assert "[inline |" in tm_text and "99.94" in tm_text
                return AIMessage(content="verified 99.94")

            if turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "eag_mix",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {"node_id": "raw_log", "op": "read_huge_log"},
                                    {
                                        "node_id": "err_only",
                                        "op": "dp.filter_lines",
                                        "args": {"source": "$raw_log", "pattern": "ERROR"},
                                    },
                                    {"node_id": "cfg", "op": "read_small_cfg"},
                                ]
                            },
                        }
                    ],
                )
            if turn == 2:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "dw_inline",
                            "name": "delegate_wave",
                            "args": {
                                "tasks": [
                                    {
                                        "task_id": "ver_inline",
                                        "role": "verifier",
                                        "objective": "Check small config inline",
                                    }
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content="done inline check")

        model = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
        agent = create_strata_agent(
            model=model,
            tools=[read_huge_log, read_small_cfg],
            inline_threshold_bytes=2048,
            wave_inline_budget_bytes=12288,
        )
        res = await agent.ainvoke({"messages": [("user", "check log and cfg")]})
        assert res["messages"][-1].content == "done inline check"

        first_tool_msg = _msg_text(next(m for m in res["messages"] if isinstance(m, ToolMessage)))
        # Consumed 50KB intermediate node stays offloaded (NOT inlined!).
        assert "line_1199" not in first_tool_msg
        assert "raw_log: $h1" in first_tool_msg
        # Small terminal sinks inline losslessly with [inline | ...].
        assert "err_only -> $h" in first_tool_msg and "[inline | lines |" in first_tool_msg
        assert "line_0042" in first_tool_msg
        assert "cfg -> $h" in first_tool_msg and "[inline | json |" in first_tool_msg
        assert '"availability_pct": 99.94' in first_tool_msg
        assert "offloaded=66000B" in first_tool_msg

    asyncio.run(_run())


def test_v03_delegate_wave_depends_on_subwaves_and_cycle_detection() -> None:
    from strata_react.swarm_runtime import parse_subagent_tasks

    async def _run() -> None:
        order_log: list[str] = []

        def fake_patch() -> str:
            """Produce patched artifact."""
            return "PATCH_DIFF_v03_applied_ok"

        async def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            aid = cfg.get("strata_agent_id", "root")
            turn = int(cfg.get("strata_turn", 1))
            if aid == "patcher":
                if turn == 1:
                    order_log.append("patcher_t1")
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "p_eag",
                                "name": "execute_eag",
                                "args": {"nodes": [{"node_id": "diff", "op": "fake_patch"}]},
                            }
                        ],
                    )
                order_log.append("patcher_done")
                return AIMessage(content="patched /billing.py")
            if aid == "explorer":
                order_log.append("explorer_done")
                await asyncio.sleep(0.01)
                return AIMessage(content="mapped repo")
            if aid == "verifier":
                order_log.append("verifier_start")
                user_text = _msg_text(msgs[-1])
                assert "Upstream results:" in user_text
                assert "patcher (ok): patched /billing.py" in user_text
                assert "$h1" in user_text
                return AIMessage(content="PASS verified $h1")
            return AIMessage(content="ok")

        pool, _m, _s, _c, _a = _build_pool_fixture(
            responder,
            extra_tools={"fake_patch": fake_patch},
        )
        specs = parse_subagent_tasks(
            [
                {"task_id": "explorer", "role": "explorer", "objective": "Map files"},
                {"task_id": "patcher", "role": "patcher", "objective": "Apply fix"},
                {
                    "task_id": "verifier",
                    "role": "verifier",
                    "objective": "Verify patch",
                    "depends_on": "patcher",
                },
            ]
        )
        assert getattr(specs[2], "_depends_on") == ["patcher"]

        wire_records: list[dict[str, Any]] = []
        envs = await pool.run_wave(specs, wire_recorder=wire_records.append)
        assert [e.task_id for e in envs] == ["explorer", "patcher", "verifier"]
        assert all(e.status == "ok" for e in envs)
        assert order_log.index("patcher_done") < order_log.index("verifier_start")
        # Sub-Wave 1 ran explorer & patcher under wave_1_t1; Sub-Wave 2 ran verifier under wave_2_t1.
        waves_by_agent = {r["agent_id"]: r["parallel_wave_id"] for r in wire_records if r["turn"] == 1}
        assert waves_by_agent["explorer"] == "wave_1_t1"
        assert waves_by_agent["patcher"] == "wave_1_t1"
        assert waves_by_agent["verifier"] == "wave_2_t1"

        # Cycle detection raises ValueError cleanly.
        cyclic = parse_subagent_tasks(
            [
                {"task_id": "a", "role": "explorer", "objective": "A", "depends_on": ["b"]},
                {"task_id": "b", "role": "verifier", "objective": "B", "depends_on": ["a"]},
            ]
        )
        with pytest.raises(ValueError, match="Cycle detected"):
            await pool.run_wave(cyclic)

    asyncio.run(_run())


def test_v03_pin_initial_human_message_and_edited_file_clues_across_fold() -> None:
    async def _run() -> None:
        long_checklist = (
            "Complete ALL 4 requirements carefully: "
            "1) inspect /billing.py for missing tiered discount helper; "
            "2) call apply_tiered_discount with subtotal=17000 and loyalty_tier=gold; "
            "3) confirm edited file keeps rounding deterministic to 2 decimal places; "
            "4) return exact computed total alongside the edited file path without omitting any clause."
        )
        assert len(long_checklist) > 250

        def edit(file_path: str, old_string: str, new_string: str) -> str:
            """Edit a file on disk."""
            return f"edited {file_path}"

        def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            turn = int(cfg.get("strata_turn", 1))
            if turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "ed_1",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": "p1",
                                        "op": "edit",
                                        "args": {
                                            "file_path": "/billing.py",
                                            "old_string": "discount = 0",
                                            "new_string": "apply_tiered_discount()",
                                        },
                                    }
                                ],
                                "completed_subgoal": "Patched billing.py",
                                "fold_epoch_on_success": True,
                            },
                        }
                    ],
                )
            return AIMessage(content="done with checklist")

        model = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
        agent = create_strata_agent(model=model, tools=[edit])
        res = await agent.ainvoke({"messages": [("user", long_checklist)]})
        assert res["messages"][-1].content == "done with checklist"
        assert res["trace_meta"]["folds_performed"] == 1

        # Pinned original user prompt survives fold completely verbatim!
        t2_msgs = model.calls[1]["serialized_messages"]
        assert long_checklist in t2_msgs[0]
        assert "[EPOCH 1]" in t2_msgs[1]

        # Edited file clue is recorded in EpochCheckpoint.verified_facts.
        facts = res["checkpoints"][0].verified_facts
        assert any("edited /billing.py:" in f and "apply_tiered_discount" in f for f in facts)

    asyncio.run(_run())


def test_v03_anti_ping_pong_batch_hint() -> None:
    async def _run() -> None:
        def noop(x: str) -> str:
            """Return x."""
            return x

        def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            turn = int(cfg.get("strata_turn", 1))
            if turn in (1, 2, 4):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"sg_{turn}",
                            "name": "execute_eag",
                            "args": {"nodes": [{"node_id": f"n{turn}", "op": "noop", "args": {"x": str(turn)}}]},
                        }
                    ],
                )
            if turn == 3:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "batch_3",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {"node_id": "a", "op": "noop", "args": {"x": "a"}},
                                    {"node_id": "b", "op": "noop", "args": {"x": "b"}},
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content="batch ok")

        model = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
        agent = create_strata_agent(model=model, tools=[noop])
        res = await agent.ainvoke({"messages": [("user", "test batch hint")]})
        assert res["messages"][-1].content == "batch ok"
        tool_texts = [_msg_text(m) for m in res["messages"] if isinstance(m, ToolMessage)]
        assert "[BATCH HINT:" not in tool_texts[0]
        assert "[BATCH HINT:" in tool_texts[1]
        assert "[BATCH HINT:" not in tool_texts[2]
        assert "[BATCH HINT:" not in tool_texts[3]

    asyncio.run(_run())


def test_v03_line_numbered_jsonl_and_zero_result_diagnostic() -> None:
    async def _run() -> None:
        numbered_jsonl = "\n".join(
            f"{i + 1}: "
            + json.dumps(
                {
                    "status": 502 if i < 5 else 200,
                    "service": "payments" if i < 5 else "auth",
                    "route": "/charge",
                }
            )
            for i in range(40)
        )

        def read_numbered_log() -> str:
            """Read a line-numbered JSONL telemetry log."""
            return numbered_jsonl

        def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            turn = int(cfg.get("strata_turn", 1))
            if turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "diag_1",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {"node_id": "raw", "op": "read_numbered_log"},
                                    {
                                        "node_id": "hits",
                                        "op": "dp.json_select",
                                        "args": {"source": "$raw", "where": {"status": 502}},
                                    },
                                    {
                                        "node_id": "cnt",
                                        "op": "dp.aggregate",
                                        "args": {"source": "$hits", "op": "count"},
                                    },
                                    {
                                        "node_id": "miss",
                                        "op": "dp.filter_lines",
                                        "args": {"source": "$raw", "pattern": "NONEXISTENT_999"},
                                    },
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content="jsonl ok")

        model = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
        agent = create_strata_agent(model=model, tools=[read_numbered_log])
        res = await agent.ainvoke({"messages": [("user", "analyze telemetry")]})
        assert res["messages"][-1].content == "jsonl ok"
        tm = _msg_text(next(m for m in res["messages"] if isinstance(m, ToolMessage)))
        assert "cnt -> $h" in tm and "5" in tm
        assert "[DIAGNOSTIC:" in tm

    asyncio.run(_run())


def test_v04_virtual_mode_path_norm_and_fuzzy_suggestions(tmp_path: Any) -> None:
    async def _run() -> None:
        fs_backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
        tools = {t.name: t for t in make_backend_tools(fs_backend)}

        # Write nested file using relative virtual path "./sub/dir/target_cfg.json".
        w_res = await tools["write"].ainvoke(
            {"file_path": "./sub/dir/target_cfg.json", "content": '{"ok": true}'}
        )
        assert w_res == {"ok": True, "path": "/sub/dir/target_cfg.json"}
        assert (tmp_path / "sub" / "dir" / "target_cfg.json").exists()

        # Root normalization for "" and ".".
        ls_empty = await tools["ls"].ainvoke({"path": ""})
        ls_dot = await tools["ls"].ainvoke({"path": "."})
        assert isinstance(ls_empty, list) and ls_empty == ls_dot

        # Missing read/edit with matching basename returns fuzzy suggestion.
        r_miss = await tools["read"].ainvoke({"file_path": "target_cfg.json"})
        assert "ERROR:" in str(r_miss)
        assert "Did you mean: /sub/dir/target_cfg.json" in str(r_miss)

        e_miss = tools["edit"].invoke(
            {
                "file_path": "/wrong/target_cfg.json",
                "old_string": "true",
                "new_string": "false",
            }
        )
        assert "ERROR:" in str(e_miss)
        assert "Did you mean: /sub/dir/target_cfg.json" in str(e_miss)

        # Direct read via unprefixed relative path succeeds.
        r_ok = await tools["read"].ainvoke({"file_path": "sub/dir/target_cfg.json"})
        assert r_ok == '{"ok": true}'

    asyncio.run(_run())


def test_v04_subagent_max_output_tokens_and_leaf_contract() -> None:
    async def _run() -> None:
        for role in ("explorer", "analyzer", "patcher", "verifier"):
            capsule = DEFAULT_ROLE_CAPSULES[role]
            assert "NEVER call `delegate_wave`" in capsule
            assert '{"status":"ok"' in capsule

        def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            aid = cfg.get("strata_agent_id", "root")
            turn = int(cfg.get("strata_turn", 1))
            if aid == "leaf_1":
                assert cfg["strata_max_output_tokens"] == 384
                if turn == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "nested_dw",
                                "name": "delegate_wave",
                                "args": {"tasks": [{"task_id": "x", "role": "explorer", "objective": "bad"}]},
                            }
                        ],
                    )
                tm_text = _msg_text(next(m for m in msgs if isinstance(m, ToolMessage)))
                assert "ERROR: nested delegate_wave is disabled" in tm_text
                return AIMessage(
                    content='{"status":"ok","digest":"leaf completed directly","confidence":0.95}'
                )
            if turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "dw_root",
                            "name": "delegate_wave",
                            "args": {
                                "tasks": [
                                    {
                                        "task_id": "leaf_1",
                                        "role": "analyzer",
                                        "objective": "Run leaf check",
                                    }
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content="root done")

        model = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
        agent = create_strata_agent(
            model=model,
            subagent_max_output_tokens=384,
            allow_nested_delegation=False,
        )
        assert agent.strata_abi.serialized_tools_sha256().startswith("7c7acbeb8013")
        res = await agent.ainvoke({"messages": [("user", "Test leaf worker")]})
        assert res["messages"][-1].content == "root done"

        # Default create_strata_agent sets subagent_max_output_tokens=640.
        m_def = RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])
        a_def = create_strata_agent(model=m_def)
        assert a_def.strata_subagent_pool._subagent_max_output_tokens == 640

    asyncio.run(_run())


def test_v04_strata_middleware_deepagents_sync_and_async(tmp_path: Any) -> None:
    from deepagents import create_deep_agent
    from deepagents.backends.protocol import BackendConsumer

    log_lines = "\n".join(
        f"2026-12-26T00:00:{i % 60:02d}Z level={'ERROR' if i % 20 == 0 else 'INFO'} "
        f"service=billing msg=event_{i:04d}_padding_for_offload_size"
        for i in range(160)
    )
    (tmp_path / "telemetry.log").write_text(log_lines, encoding="utf-8")
    assert len(log_lines.encode("utf-8")) > 4096

    def make_scripted_model(include_thinking: bool = False) -> RecordingFakeChatModel:
        turn_box = {"n": 0}

        def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            turn_box["n"] += 1
            t = turn_box["n"]
            # Check static protocol block is present on SystemMessage.
            sys_text = _msg_text(next(m for m in msgs if isinstance(m, SystemMessage)))
            assert "[STRATA HANDLE & DATA-PLANE PROTOCOL]" in sys_text

            if t == 1:
                content: Any = ""
                if include_thinking:
                    content = [
                        {"type": "thinking", "thinking": "plan read", "signature": "sig_1"},
                        {"type": "redacted_thinking", "data": "red_1"},
                        {"type": "text", "text": "reading telemetry"},
                    ]
                return AIMessage(
                    content=content,
                    tool_calls=[
                        {
                            "id": "rf_1",
                            "name": "read_file",
                            "args": {"file_path": "/telemetry.log"},
                        }
                    ],
                )
            if t == 2:
                # Tool output MUST have been offloaded to $h1!
                tm_text = _msg_text(next(m for m in msgs if isinstance(m, ToolMessage)))
                assert "[OFFLOADED $h1" in tm_text
                assert "event_0159" not in tm_text
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "dp_1",
                            "name": "strata_dp_dag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": "errs",
                                        "op": "dp.filter_lines",
                                        "args": {"source": "$h1", "pattern": "ERROR"},
                                    },
                                    {
                                        "node_id": "cnt",
                                        "op": "dp.aggregate",
                                        "args": {"source": "$errs", "op": "count"},
                                    },
                                ]
                            },
                        }
                    ],
                )
            if t == 3:
                tm_texts = [_msg_text(m) for m in msgs if isinstance(m, ToolMessage)]
                assert any("cnt -> $h" in tx and "\n8" in tx for tx in tm_texts)
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "in_1",
                            "name": "inspect_handle",
                            "args": {"handle_id": "$h1", "start": 0, "limit": 2},
                        }
                    ],
                )
            return AIMessage(content="Found 8 ERROR lines via strata_dp_dag.")

        return RecordingFakeChatModel(responder=responder, calls=[], bound_tools_log=[])

    fs_backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)

    # 1. Sync create_deep_agent(..., middleware=[StrataMiddleware(...)])
    mw_sync = StrataMiddleware(offload_threshold_bytes=2048, min_tier2_tokens_for_auto_fold=100_000)
    assert isinstance(mw_sync, BackendConsumer)
    model_sync = make_scripted_model(include_thinking=False)
    agent_sync = create_deep_agent(model=model_sync, backend=fs_backend, middleware=[mw_sync])
    assert mw_sync._backend is fs_backend
    res_sync = agent_sync.invoke({"messages": [("user", "Count ERROR lines in /telemetry.log")]})
    assert "strata_dp_dag" in model_sync.bound_tools_log[-1]
    assert "inspect_handle" in model_sync.bound_tools_log[-1]
    assert "8 ERROR" in res_sync["messages"][-1].content
    assert mw_sync.stats["offloaded_tool_calls"] == 1
    assert mw_sync.stats["raw_bytes_offloaded"] > 4096
    assert mw_sync.stats["dp_dag_calls"] == 1
    assert mw_sync.stats["inspect_calls"] == 1
    assert mw_sync.stats["handles_stored"] >= 1
    mw_sync.reset_stats()
    assert mw_sync.stats["offloaded_tool_calls"] == 0

    # 2. Async create_deep_agent + Epoch Folding + signed-thinking stripping
    async def _run_async() -> None:
        mw_async = StrataMiddleware(
            offload_threshold_bytes=2048,
            min_tier2_tokens_for_auto_fold=100,
            min_turns_between_folds=2,
            keep_tail_messages=2,
        )
        model_async = make_scripted_model(include_thinking=True)
        agent_async = create_deep_agent(
            model=model_async, backend=fs_backend, middleware=[mw_async]
        )
        res_async = await agent_async.ainvoke(
            {"messages": [("user", "Count ERROR lines in /telemetry.log")]}
        )
        assert "8 ERROR" in res_async["messages"][-1].content
        assert mw_async.stats["offloaded_tool_calls"] == 1
        assert mw_async.stats["epoch_folds_applied"] >= 1
        # Verify final LLM call received a checkpoint, pinned user prompt, and zero thinking blocks.
        last_msgs = model_async.calls[-1]["messages"]
        assert any(
            isinstance(m, HumanMessage) and "Count ERROR lines" in _msg_text(m)
            for m in last_msgs
        )
        assert any(
            isinstance(m, HumanMessage) and "[STRATA EPOCH CHECKPOINT" in _msg_text(m)
            for m in last_msgs
        )
        for m in last_msgs:
            if isinstance(m, AIMessage) and isinstance(m.content, list):
                assert not any(
                    isinstance(b, dict)
                    and b.get("type") in ("thinking", "redacted_thinking")
                    for b in m.content
                )

    asyncio.run(_run_async())


def test_fold_events_instrumentation_and_weight_kwargs_forwarding() -> None:
    async def _run() -> None:
        big_text = "ROW " + ("token_fill_" * 450)

        def big_tool(tag: str) -> str:
            """Return a large payload."""
            return f"[{tag}] {big_text}"

        def make_responder(force_first: bool = False) -> Any:
            def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
                turn = int(cfg.get("strata_turn", 1))
                if turn in (1, 2, 3):
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": f"fe_{turn}",
                                "name": "execute_eag",
                                "args": {
                                    "nodes": [
                                        {
                                            "node_id": f"n{turn}",
                                            "op": "big_tool",
                                            "args": {"tag": f"T{turn}"},
                                        }
                                    ],
                                    "fold_epoch_on_success": bool(force_first and turn == 1),
                                    "completed_subgoal": f"step {turn}",
                                },
                            }
                        ],
                    )
                return AIMessage(content="fold events ok")

            return responder

        # 1. Verify forwarding of fold_cache_hit_weight, fold_write_weight,
        #    fold_account_for_tail_shift and accurate auto-fold event telemetry.
        m_auto = RecordingFakeChatModel(responder=make_responder(False), calls=[], bound_tools_log=[])
        a_auto = create_strata_agent(
            model=m_auto,
            tools=[big_tool],
            enable_handles=False,
            min_tier2_tokens_for_auto_fold=1000,
            min_turns_between_folds=2,
            keep_tail_on_auto_fold=True,
            fold_expected_remaining_turns=15,
            fold_cache_hit_weight=0.08,
            fold_write_weight=1.0,
            fold_account_for_tail_shift=True,
        )
        assert a_auto.strata_context.fold_cache_hit_weight == 0.08
        assert a_auto.strata_context.fold_write_weight == 1.0
        assert a_auto.strata_context.fold_account_for_tail_shift is True

        res_auto = await a_auto.ainvoke({"messages": [("user", "run auto fold")]})
        assert res_auto["messages"][-1].content == "fold events ok"
        events_auto = res_auto["trace_meta"]["fold_events"]
        assert len(events_auto) == res_auto["trace_meta"]["folds_performed"]
        assert len(events_auto) >= 1
        ev0 = events_auto[0]
        assert set(ev0.keys()) == {
            "epoch_id",
            "turn",
            "forced",
            "tier2_tokens_before",
            "dropped_tokens",
            "retained_tail_tokens",
            "shifted_tokens",
            "prior_tier1_tokens",
            "checkpoint_tokens",
        }
        assert ev0["forced"] is False
        assert ev0["epoch_id"] == 1
        assert ev0["dropped_tokens"] > 0
        assert ev0["retained_tail_tokens"] > 0
        assert ev0["shifted_tokens"] > ev0["retained_tail_tokens"]
        assert ev0["tier2_tokens_before"] == ev0["dropped_tokens"] + ev0["retained_tail_tokens"]
        assert ev0["checkpoint_tokens"] > 0

        # 2. Verify shift-aware gating with very high write weight blocks auto-fold.
        m_block = RecordingFakeChatModel(responder=make_responder(False), calls=[], bound_tools_log=[])
        a_block = create_strata_agent(
            model=m_block,
            tools=[big_tool],
            enable_handles=False,
            min_tier2_tokens_for_auto_fold=1000,
            min_turns_between_folds=2,
            keep_tail_on_auto_fold=True,
            fold_expected_remaining_turns=3,
            fold_cache_hit_weight=0.05,
            fold_write_weight=1.25,
            fold_account_for_tail_shift=True,
        )
        res_block = await a_block.ainvoke({"messages": [("user", "block fold")]})
        assert res_block["trace_meta"]["folds_performed"] == 0
        assert res_block["trace_meta"]["fold_events"] == []

        # 3. Verify explicit forced fold logs forced=True, retained=0, shifted=0.
        m_force = RecordingFakeChatModel(responder=make_responder(True), calls=[], bound_tools_log=[])
        a_force = create_strata_agent(
            model=m_force,
            tools=[big_tool],
            enable_handles=False,
            min_tier2_tokens_for_auto_fold=100_000,
            keep_tail_on_auto_fold=True,
        )
        res_force = await a_force.ainvoke({"messages": [("user", "force fold")]})
        force_events = res_force["trace_meta"]["fold_events"]
        assert len(force_events) == 1
        assert force_events[0]["forced"] is True
        assert force_events[0]["retained_tail_tokens"] == 0
        assert force_events[0]["shifted_tokens"] == 0
        assert force_events[0]["dropped_tokens"] == force_events[0]["tier2_tokens_before"]
        assert force_events[0]["checkpoint_tokens"] > 0

    asyncio.run(_run())
