from __future__ import annotations

import math

import pytest

from strata_react.physics import (
    CALIBRATED_PROVIDER_PROFILES,
    PROVIDER_PROFILES,
    CachePhysicsEngine,
    MetricStats,
    WireInvocation,
    count_tokens,
    epoch_fold_breakeven_tokens,
    epoch_fold_savings,
    get_provider_profile,
    idealized_fold_breakeven_calls,
    make_calibrated_profile,
    optimal_eag_horizon,
    should_fold_epoch,
    simulate_wire_trace,
    speculative_critical_path_utility,
    staged_escalation_expected_cost,
    summarize_repeated_trials,
    wire_fold_breakeven_calls,
    wire_fold_breakeven_dropped_tokens,
    wire_fold_net_savings_usd,
)
from strata_react.types import (
    EAGExecutionReport,
    EAGNode,
    EAGPlan,
    EpistemicGuard,
    EpochCheckpoint,
    HandleDigest,
    SubagentContractEnvelope,
    SubagentTaskSpec,
)


def _make_large_tools_json(count: int = 32, salt: str = "v1") -> str:
    entries = [
        (
            f'{{"name":"tool_{i}_{salt}","description":"Execute deterministic domain query '
            f'operation number {i} against indexed warehouse shards with strict schema '
            f'validation and audit logging.","parameters":{{"type":"object","properties":'
            f'{{"query":{{"type":"string"}},"limit":{{"type":"integer"}}}}}}}}'
        )
        for i in range(count)
    ]
    return "[" + ",".join(entries) + "]"


def _make_long_system_prompt(prefix_tag: str = "STRATA-TIER0") -> str:
    body = " ".join(
        f"Invariant policy rule {i}: verify handles before citing metrics, preserve deterministic ordering."
        for i in range(95)
    )
    return f"{prefix_tag}\n{body}"


@pytest.mark.parametrize("provider_name", sorted(PROVIDER_PROFILES.keys()))
def test_byte0_tools_json_mutation_causes_zero_cache_hit(provider_name: str) -> None:
    tools_a = _make_large_tools_json(count=28, salt="a")
    # Mutate strictly at byte 0 (leading whitespace changes token 0 / byte 0).
    tools_b = " " + tools_a
    sys_prompt = _make_long_system_prompt()
    msgs = ["User task: analyze Q4 latency logs."]

    trace = simulate_wire_trace(
        [
            WireInvocation(
                serialized_tools_json=tools_a,
                system_prompt=sys_prompt,
                serialized_messages_list=msgs,
                output_text="Calling tool_0_a.",
                call_timestamp_ms=0.0,
            ),
            WireInvocation(
                serialized_tools_json=tools_b,
                system_prompt=sys_prompt,
                serialized_messages_list=msgs,
                output_text="Re-evaluating.",
                call_timestamp_ms=1_000.0,
            ),
        ],
        provider=provider_name,
    )

    assert trace.calls[0].total_input_tokens > 1024
    assert trace.calls[1].cache_hit_tokens == 0
    assert trace.calls[1].cache_hit_rate == 0.0


def test_sawtooth_summarization_cliff_vs_append_only_tier1_checkpoint() -> None:
    tools = '{"tools":["exec_eag","peek","delegate"]}'
    sys_prompt = _make_long_system_prompt()

    turn0 = "user: Investigate elevated tail latency in EU-WEST cluster."
    turn1 = "assistant: Dispatching EAG plan over logs.\n" + ("log_line=ok latency=12ms;" * 45)
    turn2 = "assistant: Found anomaly on shard-7.\n" + ("trace_frame=rpc_retry shard=7;" * 45)
    turn3_query = "user: Summarize root cause and propose mitigation."

    # Sawtooth: early/middle messages are rewritten by a summarizer at turn 3 while keeping a fresh tail.
    sawtooth_tail = "assistant: Recent uncompacted tail.\n" + ("tail_metric=retry_spike;" * 50)
    sawtooth_trace = simulate_wire_trace(
        [
            WireInvocation(tools, sys_prompt, [turn0], "ack0", call_timestamp_ms=0.0),
            WireInvocation(tools, sys_prompt, [turn0, turn1], "ack1", call_timestamp_ms=1_000.0),
            WireInvocation(tools, sys_prompt, [turn0, turn1, turn2], "ack2", call_timestamp_ms=2_000.0),
            WireInvocation(
                tools,
                sys_prompt,
                ["summary: EU-WEST shard-7 retry spike.", sawtooth_tail, turn3_query],
                "final",
                call_timestamp_ms=3_000.0,
            ),
        ],
        provider="anthropic_sonnet",
    )

    cp1 = EpochCheckpoint(
        epoch_id=1,
        completed_subgoal="Scanned EU-WEST logs",
        verified_facts=["shard-7 retry spike", "p99 rose 4x"],
        active_handles=["$h1", "$h2"],
        next_objective="Confirm root cause",
    ).render_immutable_block()
    cp2 = EpochCheckpoint(
        epoch_id=2,
        completed_subgoal="Isolated rpc_retry loop",
        verified_facts=["timeout=50ms caused storm"],
        active_handles=["$h1", "$h2", "$h3"],
        next_objective="Propose mitigation",
    ).render_immutable_block()

    # Append-only Tier-1: never mutates tools, system, or prior Tier-1 blocks.
    append_trace = simulate_wire_trace(
        [
            WireInvocation(tools, sys_prompt, [turn0], "ack0", call_timestamp_ms=0.0),
            WireInvocation(tools, sys_prompt, [turn0, cp1], "ack1", call_timestamp_ms=1_000.0),
            WireInvocation(tools, sys_prompt, [turn0, cp1, cp2], "ack2", call_timestamp_ms=2_000.0),
            WireInvocation(
                tools,
                sys_prompt,
                [turn0, cp1, cp2, turn3_query],
                "final",
                call_timestamp_ms=3_000.0,
            ),
        ],
        provider="anthropic_sonnet",
    )

    # Sawtooth loses the entire message history cache on turn 3 (cliff drop).
    assert sawtooth_trace.calls[3].cache_hit_rate < sawtooth_trace.calls[2].cache_hit_rate
    # Append-only preserves 100% of turn 2's cached prefix on turn 3.
    assert append_trace.calls[3].cache_hit_tokens == append_trace.calls[2].total_input_tokens
    assert append_trace.calls[3].cache_hit_rate > sawtooth_trace.calls[3].cache_hit_rate
    assert append_trace.total_cost_usd < sawtooth_trace.total_cost_usd


@pytest.mark.parametrize("provider_name", sorted(PROVIDER_PROFILES.keys()))
def test_shared_prefix_subagent_radix_hits_vs_divergent_token0(provider_name: str) -> None:
    tools = ""
    tier0_sys = _make_long_system_prompt("SHARED-TIER0")
    divergent_sys = _make_long_system_prompt("CHILD-ROLE-OVERRIDE-AT-TOKEN-0")

    trace = simulate_wire_trace(
        [
            WireInvocation(
                serialized_tools_json=tools,
                system_prompt=tier0_sys,
                serialized_messages_list=["root: decompose incident report"],
                output_text="spawning subagents",
                call_timestamp_ms=0.0,
                agent_id="root",
            ),
            # Shared Tier-0 + late-bound Tier-1.5 role capsule inside messages.
            WireInvocation(
                serialized_tools_json=tools,
                system_prompt=tier0_sys,
                serialized_messages_list=[
                    "[ROLE CAPSULE: log-forensics] Inspect $h1 for retry storms."
                ],
                output_text='{"status":"ok"}',
                call_timestamp_ms=500.0,
                parallel_wave_id="fanout_1",
                agent_id="child_shared",
            ),
            # Divergent token-0 system prompt (cold subagent fork).
            WireInvocation(
                serialized_tools_json=tools,
                system_prompt=divergent_sys,
                serialized_messages_list=["Inspect $h1 for retry storms."],
                output_text='{"status":"ok"}',
                call_timestamp_ms=500.0,
                parallel_wave_id="fanout_1",
                agent_id="child_cold",
            ),
        ],
        provider=provider_name,
    )

    shared_call = trace.calls[1]
    cold_call = trace.calls[2]
    assert shared_call.cache_hit_tokens > 1000
    assert shared_call.cache_hit_rate > 0.80
    assert cold_call.cache_hit_tokens == 0
    assert cold_call.cache_hit_rate == 0.0


def test_vllm_sglang_radix_16tok_blocks_and_tool_wait_ttl_eviction() -> None:
    profile = get_provider_profile(
        "vllm_sglang_radix",
        gpu_cache_ttl_ms=30_000.0,
        hbm_capacity_blocks=4096,
    )
    sys_prompt = _make_long_system_prompt("RADIX")
    msg_a = "step 1: query metadata"
    msg_b = "step 2: fetch shard stats"

    trace = simulate_wire_trace(
        [
            WireInvocation("", sys_prompt, [msg_a], "ok", call_timestamp_ms=0.0, agent_id="main"),
            # Short wait (10s <= 30s TTL): hits cache on 16-token aligned blocks.
            WireInvocation(
                "",
                sys_prompt,
                [msg_a, msg_b],
                "ok",
                call_timestamp_ms=10_000.0,
                tool_wait_ms=10_000.0,
                agent_id="main",
            ),
            # Long sequential tool wait (45s > 30s TTL): evicts unpinned blocks -> re-prefill!
            WireInvocation(
                "",
                sys_prompt,
                [msg_a, msg_b, "step 3: finalize"],
                "ok",
                call_timestamp_ms=55_000.0,
                tool_wait_ms=45_000.0,
                agent_id="main",
            ),
        ],
        provider=profile,
    )

    assert trace.calls[0].cache_write_tokens % 16 == 0
    assert trace.calls[1].cache_hit_tokens > 0
    assert trace.calls[1].cache_hit_tokens % 16 == 0
    assert trace.calls[2].ttl_expired_blocks_this_call > 0
    assert trace.calls[2].cache_hit_tokens == 0

    # Also verify tool_wait_ms alone triggers eviction when timestamps are unadvanced.
    trace_wait_only = simulate_wire_trace(
        [
            WireInvocation("", sys_prompt, [msg_a], "ok", call_timestamp_ms=0.0, agent_id="main"),
            WireInvocation(
                "",
                sys_prompt,
                [msg_a, msg_b],
                "ok",
                call_timestamp_ms=1_000.0,
                tool_wait_ms=45_000.0,
                agent_id="main",
            ),
        ],
        provider=profile,
    )
    assert trace_wait_only.calls[1].ttl_expired_blocks_this_call > 0
    assert trace_wait_only.calls[1].cache_hit_tokens == 0


def test_vllm_sglang_radix_hbm_capacity_eviction_and_pinning() -> None:
    small_cap = get_provider_profile(
        "vllm_sglang_radix",
        hbm_capacity_blocks=100,
        gpu_cache_ttl_ms=60_000.0,
    )
    engine = CachePhysicsEngine(small_cap)
    # 100 blocks = 1600 tokens; insert > 1600 tokens without pinning -> LRU eviction.
    big_sys = _make_long_system_prompt("CAP-TEST")
    extra_msg = "x_token " * 1400
    m0 = engine.record_call(
        WireInvocation("", big_sys, [extra_msg], "ok", call_timestamp_ms=0.0),
        call_index=0,
    )
    assert m0.total_input_tokens > 1600
    assert m0.evicted_blocks_this_call > 0

    # With pinned prefix covering Tier 0, unpinned tail blocks evict while Tier 0 survives.
    engine.reset()
    pin_tokens = 256
    engine.record_call(
        WireInvocation(
            "",
            big_sys,
            ["tail_a " * 600],
            "ok",
            call_timestamp_ms=0.0,
            pinned_prefix_tokens=pin_tokens,
        ),
        call_index=0,
    )
    m_after = engine.record_call(
        WireInvocation(
            "",
            big_sys,
            ["tail_b " * 1500],
            "ok",
            call_timestamp_ms=1_000.0,
            pinned_prefix_tokens=pin_tokens,
        ),
        call_index=1,
    )
    assert m_after.evicted_blocks_this_call > 0
    assert m_after.cache_hit_tokens >= pin_tokens


def test_anthropic_sonnet_min_1024_and_max_4_breakpoints() -> None:
    # Sub-1024-token prompt must never cache-write or cache-hit.
    short_sys = "You are a concise assistant."
    short_trace = simulate_wire_trace(
        [
            WireInvocation("", short_sys, ["hello"], "hi", call_timestamp_ms=0.0),
            WireInvocation("", short_sys, ["hello"], "hi again", call_timestamp_ms=1_000.0),
        ],
        provider="anthropic_sonnet",
    )
    assert short_trace.calls[0].total_input_tokens < 1024
    assert short_trace.calls[0].cache_write_tokens == 0
    assert short_trace.calls[0].cache_hit_tokens == 0
    assert short_trace.calls[0].uncached_input_tokens == short_trace.calls[0].total_input_tokens
    assert short_trace.calls[1].cache_hit_tokens == 0

    # >=1024 tokens with 4 explicit breakpoints succeeds and honors exact pricing + TTFT.
    long_tools = _make_large_tools_json(count=18)
    long_sys = _make_long_system_prompt()
    msgs = ["m0 " * 20, "m1 " * 20, "m2 " * 20]
    ok_trace = simulate_wire_trace(
        [
            WireInvocation(
                long_tools,
                long_sys,
                msgs,
                "response text",
                call_timestamp_ms=0.0,
                cache_breakpoints=["tools", "system", "msg:0", "msg:2"],
            ),
            WireInvocation(
                long_tools,
                long_sys,
                msgs + ["m3 follow-up"],
                "second",
                call_timestamp_ms=2_000.0,
                cache_breakpoints=["tools", "system", "msg:0", "msg:3"],
            ),
        ],
        provider="anthropic_sonnet",
    )
    c0, c1 = ok_trace.calls
    assert len(c0.active_breakpoints) == 4
    assert c0.breakpoint_overflow == 0
    expected_c0_cost = (
        c0.uncached_input_tokens * 3.00
        + c0.cache_write_tokens * 3.75
        + c0.cache_hit_tokens * 0.30
        + c0.output_tokens * 15.00
    ) / 1_000_000.0
    assert math.isclose(c0.cost_usd, expected_c0_cost, rel_tol=1e-9)
    expected_c0_ttft = 180.0 + ((c0.uncached_input_tokens + c0.cache_write_tokens) / 1000.0) * 45.0
    assert math.isclose(c0.ttft_ms, expected_c0_ttft, rel_tol=1e-9)
    assert math.isclose(c0.decode_ms, c0.output_tokens * 14.0, rel_tol=1e-9)
    assert c1.cache_hit_tokens == c0.total_input_tokens
    expected_c1_ttft = (
        120.0
        + (c1.cache_hit_tokens / 1000.0) * 6.0
        + ((c1.uncached_input_tokens + c1.cache_write_tokens) / 1000.0) * 45.0
    )
    assert math.isclose(c1.ttft_ms, expected_c1_ttft, rel_tol=1e-9)

    # 5 breakpoints raises ValueError when strict_breakpoints=True.
    with pytest.raises(ValueError, match="at most 4 cache breakpoints"):
        simulate_wire_trace(
            [
                WireInvocation(
                    long_tools,
                    long_sys,
                    msgs,
                    "x",
                    cache_breakpoints=["tools", "system", "msg:0", "msg:1", "msg:2"],
                )
            ],
            provider="anthropic_sonnet",
            strict_breakpoints=True,
        )

    # When strict_breakpoints=False, caps to 4 and records overflow=1.
    capped = simulate_wire_trace(
        [
            WireInvocation(
                long_tools,
                long_sys,
                msgs,
                "x",
                cache_breakpoints=["tools", "system", "msg:0", "msg:1", "msg:2"],
            )
        ],
        provider="anthropic_sonnet",
        strict_breakpoints=False,
    )
    assert len(capped.calls[0].active_breakpoints) == 4
    assert capped.calls[0].breakpoint_overflow == 1


def test_should_fold_epoch_breakeven_math() -> None:
    # Anthropic Sonnet defaults: S=55, c_hit=0.1, c_write=1.25.
    expected = {
        1: 55.0 * 12.5,  # 687.5
        3: 55.0 * (1.0 + 1.15 / 0.3),  # 265.8333...
        5: 55.0 * (1.0 + 1.15 / 0.5),  # 181.5
        10: 55.0 * (1.0 + 1.15 / 1.0),  # 118.25
    }
    for horizon, threshold in expected.items():
        be = epoch_fold_breakeven_tokens(horizon)
        assert math.isclose(be, threshold, rel_tol=1e-9)
        low = math.floor(threshold)
        high = low + 1
        assert should_fold_epoch(low, horizon) is False
        assert should_fold_epoch(high, horizon) is True
        assert epoch_fold_savings(low, horizon) <= 0.0
        assert epoch_fold_savings(high, horizon) > 0.0

    assert should_fold_epoch(1000, 0) is False
    assert should_fold_epoch(0, 10) is False
    assert should_fold_epoch(1000, 10, cache_hit_weight=0.0) is False

    # Epistemic Horizon Principle boundaries and monotonicity.
    assert optimal_eag_horizon(surprise_prob=0.0, turn_overhead=1.5, abort_cost=1.0, max_k=12) == 12
    assert optimal_eag_horizon(surprise_prob=1.0, turn_overhead=1.5, abort_cost=1.0, max_k=12) == 1
    horizons = [
        optimal_eag_horizon(surprise_prob=p, turn_overhead=1.5, abort_cost=1.0, max_k=12)
        for p in (0.0, 0.05, 0.15, 0.30, 0.60, 0.95, 1.0)
    ]
    assert all(a >= b for a, b in zip(horizons, horizons[1:]))


def test_critical_path_latency_parallel_waves() -> None:
    sys_prompt = _make_long_system_prompt()
    trace = simulate_wire_trace(
        [
            WireInvocation("", sys_prompt, ["root start"], "dispatch", call_timestamp_ms=0.0),
            WireInvocation(
                "",
                sys_prompt,
                ["child A"],
                "short",
                call_timestamp_ms=500.0,
                parallel_wave_id="wave_1",
                agent_id="a",
                tool_wait_ms=100.0,
            ),
            WireInvocation(
                "",
                sys_prompt,
                ["child B"],
                "longest output " * 30,
                call_timestamp_ms=500.0,
                parallel_wave_id="wave_1",
                agent_id="b",
                tool_wait_ms=800.0,
            ),
            WireInvocation(
                "",
                sys_prompt,
                ["child C"],
                "medium",
                call_timestamp_ms=500.0,
                parallel_wave_id="wave_1",
                agent_id="c",
                tool_wait_ms=250.0,
            ),
            WireInvocation("", sys_prompt, ["join"], "final answer", call_timestamp_ms=2_500.0),
        ],
        provider="anthropic_sonnet",
    )

    c_root, c_a, c_b, c_c, c_join = trace.calls
    expected_crit = (
        c_root.total_call_latency_ms
        + max(c_a.total_call_latency_ms, c_b.total_call_latency_ms, c_c.total_call_latency_ms)
        + c_join.total_call_latency_ms
    )
    assert math.isclose(trace.critical_path_ms, expected_crit, rel_tol=1e-9)
    assert trace.critical_path_ms < trace.summed_latency_ms
    assert math.isclose(
        trace.summed_latency_ms - trace.critical_path_ms,
        c_a.total_call_latency_ms + c_c.total_call_latency_ms,
        rel_tol=1e-9,
    )


def test_real_tiktoken_encodings_loaded() -> None:
    for enc in ("cl100k_base", "o200k_base"):
        n = count_tokens("STRATA-ReAct KV-cache physics verification.", encoding_name=enc)
        assert n > 0
    for name in ("anthropic_sonnet", "openai_gpt4o_class", "gemini_pro_class", "vllm_sglang_radix"):
        summary = simulate_wire_trace(
            [WireInvocation("", "system", ["hello"], "world")],
            provider=name,
        )
        assert summary.used_fallback_tokenizer is False


def test_shared_types_contract() -> None:
    hd = HandleDigest(
        handle_id="h1",
        uri="mem://handles/h1",
        kind="json",
        byte_size=12400,
        item_count=120,
        schema_summary="list[{service, p99_ms, error_rate}]",
        preview='[{"service":"auth","p99_ms":412,"error_rate":0.08}]',
        sha256="abcd1234ef567890",
    )
    compact = hd.to_compact_prompt()
    assert compact.startswith("$h1 [json | 12400B | 120 items | sha:abcd1234]")
    assert count_tokens(compact, "cl100k_base") <= 75

    guard = EpistemicGuard(kind="non_empty", params={}, on_fail="abort_branch")
    node = EAGNode(node_id="n1", op="read_logs", args={"handle": "$h1"}, guards=[guard])
    plan = EAGPlan(nodes=[node], goal_note="inspect auth", fold_epoch_on_success=True, completed_subgoal="auth scan")
    assert plan.nodes[0].guards[0].on_fail == "abort_branch"

    report = EAGExecutionReport(
        completed_nodes={"n1": hd},
        tripped_guard={"node_id": "n2", "kind": "min_items", "reason": "got 0 < 5"},
        skipped_nodes=["n3"],
        wall_time_ms=120.5,
        critical_path_ms=80.0,
        raw_bytes_offloaded=12400,
    )
    obs = report.to_control_plane_observation()
    assert "GUARD_TRIPPED" in obs
    assert "$h1" in obs
    assert "n3" in obs

    cp = EpochCheckpoint(
        epoch_id=1,
        completed_subgoal="Auth latency triage",
        verified_facts=["p99=412ms", "error_rate=0.08"],
        active_handles=["h1", "$h2"],
        next_objective="Compare with billing",
    )
    block1 = cp.render_immutable_block()
    block2 = cp.render_immutable_block()
    assert block1 == block2
    assert "[EPOCH 1]" in block1
    assert "$h1,$h2" in block1
    assert count_tokens(block1, "cl100k_base") <= 80

    spec = SubagentTaskSpec(
        task_id="t1",
        role="forensics",
        objective="Check retries",
        input_handles=["$h1"],
        max_turns=3,
        hedge_group="hg1",
    )
    env = SubagentContractEnvelope(
        task_id=spec.task_id,
        status="ok",
        digest="Retry spike isolated to shard-7",
        output_handles=[hd],
        confidence=0.92,
        wall_time_ms=340.0,
    )
    assert env.status == "ok"
    assert env.confidence == pytest.approx(0.92)


@pytest.mark.parametrize("provider_name", sorted(PROVIDER_PROFILES.keys()))
def test_wave_causal_cross_sibling_isolation_and_next_wave_visibility(provider_name: str) -> None:
    """Concurrent cold siblings in wave_1 must not see each other's writes until wave_2."""
    tools = _make_large_tools_json(count=18, salt="wave")
    sys_prompt = _make_long_system_prompt("WAVE-CAUSAL")
    shared_msg = "task: analyze shard metrics."

    trace = simulate_wire_trace(
        [
            WireInvocation(
                tools, sys_prompt, [shared_msg], "ack-a",
                call_timestamp_ms=0.0, parallel_wave_id="wave_1", agent_id="sub_a",
            ),
            WireInvocation(
                tools, sys_prompt, [shared_msg], "ack-b",
                call_timestamp_ms=0.0, parallel_wave_id="wave_1", agent_id="sub_b",
            ),
            WireInvocation(
                tools, sys_prompt, [shared_msg], "ack-c",
                call_timestamp_ms=0.0, parallel_wave_id="wave_1", agent_id="sub_c",
            ),
            WireInvocation(
                tools, sys_prompt, [shared_msg, "turn2-a"], "done-a",
                call_timestamp_ms=1_500.0, parallel_wave_id="wave_2", agent_id="sub_a",
            ),
            WireInvocation(
                tools, sys_prompt, [shared_msg, "turn2-b"], "done-b",
                call_timestamp_ms=1_500.0, parallel_wave_id="wave_2", agent_id="sub_b",
            ),
            WireInvocation(
                tools, sys_prompt, [shared_msg, "turn2-c"], "done-c",
                call_timestamp_ms=1_500.0, parallel_wave_id="wave_2", agent_id="sub_c",
            ),
        ],
        provider=provider_name,
    )

    for w1_call in trace.calls[:3]:
        assert w1_call.cache_hit_tokens == 0
        assert w1_call.cache_hit_rate == 0.0
    for w2_call in trace.calls[3:]:
        assert w2_call.cache_hit_rate > 0.90


def test_wave_causal_siblings_do_not_expose_new_tail_blocks_intrawave() -> None:
    """Even after root warms Tier 0, wave_1 siblings see Tier 0 only, not sibling tails."""
    sys_prompt = _make_long_system_prompt("SHARED-ROOT")
    tail = "new_sibling_tail " * 120
    trace = simulate_wire_trace(
        [
            WireInvocation("", sys_prompt, ["root"], "ok", call_timestamp_ms=0.0, agent_id="root"),
            WireInvocation(
                "", sys_prompt, [tail], "ok-1",
                call_timestamp_ms=500.0, parallel_wave_id="wave_1", agent_id="s1",
            ),
            WireInvocation(
                "", sys_prompt, [tail], "ok-2",
                call_timestamp_ms=500.0, parallel_wave_id="wave_1", agent_id="s2",
            ),
            WireInvocation(
                "", sys_prompt, [tail, "follow-up"], "ok-3",
                call_timestamp_ms=1_500.0, parallel_wave_id="wave_2", agent_id="s1",
            ),
        ],
        provider="anthropic_sonnet",
    )
    _, c_s1, c_s2, c_w2 = trace.calls
    assert c_s1.cache_hit_tokens == c_s2.cache_hit_tokens
    assert c_s2.cache_hit_tokens < c_s1.total_input_tokens
    assert c_w2.cache_hit_tokens == c_s1.total_input_tokens


def test_token_density_multiplier_and_calibrated_profile() -> None:
    for p in PROVIDER_PROFILES.values():
        assert p.token_density_multiplier == 1.0

    cal = get_provider_profile("anthropic_sonnet_5_6_calibrated")
    assert cal in CALIBRATED_PROVIDER_PROFILES.values()
    assert math.isclose(cal.token_density_multiplier, 1.5991, rel_tol=1e-9)

    with pytest.raises(ValueError, match="token_density_multiplier"):
        make_calibrated_profile("anthropic_sonnet", 0.0)

    tools = _make_large_tools_json(count=18)
    sys_prompt = _make_long_system_prompt("DENSITY")
    invs = [
        WireInvocation(tools, sys_prompt, ["q0"], "ans0", call_timestamp_ms=0.0),
        WireInvocation(tools, sys_prompt, ["q0", "q1"], "ans1", call_timestamp_ms=1_000.0),
    ]
    base_trace = simulate_wire_trace(invs, provider="anthropic_sonnet")
    cal_trace = simulate_wire_trace(invs, provider=cal)

    assert len(PROVIDER_PROFILES) == 4
    for b_call, c_call in zip(base_trace.calls, cal_trace.calls):
        assert c_call.cache_hit_tokens + c_call.cache_write_tokens + c_call.uncached_input_tokens == c_call.total_input_tokens
        assert abs(c_call.total_input_tokens / b_call.total_input_tokens - 1.5991) < 0.01
        assert abs(c_call.output_tokens - round(b_call.output_tokens * 1.5991)) <= 1


def test_metric_stats_and_summarize_repeated_trials() -> None:
    assert summarize_repeated_trials([]) == {}

    trials = [
        {"cost_usd": 0.010, "wall_ms": 100.0, "ok": True, "label": "a", "extra": None},
        {"cost_usd": 0.020, "wall_ms": 120.0, "ok": False, "label": "b", "extra": float("nan")},
        {"cost_usd": 0.030, "wall_ms": 140.0, "ok": True, "label": "c", "extra": "skip"},
    ]
    # Auto-discovery skips strings, None, and NaN while coercing bool -> 0.0/1.0.
    auto = summarize_repeated_trials(trials)
    assert set(auto.keys()) == {"cost_usd", "wall_ms", "ok"}

    cost_stats = auto["cost_usd"]
    assert isinstance(cost_stats, MetricStats)
    assert cost_stats.n == 3
    assert math.isclose(cost_stats.mean, 0.020, rel_tol=1e-9)
    assert math.isclose(cost_stats.median, 0.020, rel_tol=1e-9)
    assert math.isclose(cost_stats.min, 0.010, rel_tol=1e-9)
    assert math.isclose(cost_stats.max, 0.030, rel_tol=1e-9)
    assert math.isclose(cost_stats.std, 0.010, rel_tol=1e-9)
    # Student-t critical value for df=2, two-sided 95%: 4.302652729911275
    expected_ci95 = 4.302652729911275 * 0.010 / math.sqrt(3.0)
    assert math.isclose(cost_stats.ci95_half_width, expected_ci95, rel_tol=1e-9)
    assert cost_stats.to_dict()["n"] == 3

    assert math.isclose(auto["ok"].mean, 2.0 / 3.0, rel_tol=1e-9)

    # Explicit keys include zeroed n=0 entry when no finite numeric samples exist.
    explicit = summarize_repeated_trials(trials, keys=["wall_ms", "missing_key", "extra"])
    assert set(explicit.keys()) == {"wall_ms", "missing_key", "extra"}
    assert explicit["missing_key"].n == 0
    assert explicit["missing_key"].ci95_half_width == 0.0
    assert explicit["extra"].n == 0

    # Single-trial case yields zero std and zero CI half-width.
    single = summarize_repeated_trials([{"cost_usd": 0.042}], keys=["cost_usd"])["cost_usd"]
    assert single.n == 1
    assert single.std == 0.0
    assert single.ci95_half_width == 0.0
    assert math.isclose(single.mean, 0.042, rel_tol=1e-9)

    # Large n (>30) uses normal z_0.975 fallback cleanly.
    many = [{"x": float(i)} for i in range(40)]
    many_stats = summarize_repeated_trials(many, keys=["x"])["x"]
    assert many_stats.n == 40
    expected_z_ci = 1.959963984540054 * many_stats.std / math.sqrt(40.0)
    assert math.isclose(many_stats.ci95_half_width, expected_z_ci, rel_tol=1e-9)


def test_gpt6_idealized_and_wire_fold_breakeven_math() -> None:
    # Idealized H*_ideal = alpha * (rho - 1) / (1 - alpha)
    assert math.isclose(idealized_fold_breakeven_calls(0.2, 25.0), 6.0, rel_tol=1e-9)
    assert math.isclose(idealized_fold_breakeven_calls(0.2, 12.5), 2.875, rel_tol=1e-9)
    assert idealized_fold_breakeven_calls(1.0, 25.0) == math.inf
    assert idealized_fold_breakeven_calls(0.0, 25.0) == 0.0
    assert idealized_fold_breakeven_calls(0.2, 1.0) == 0.0
    with pytest.raises(ValueError, match="compression_ratio"):
        idealized_fold_breakeven_calls(-0.1, 25.0)

    # Wire-level Terra (c_r=0.05, c_w=1.25 -> rho=25.0) with tail shift + prior epoch penalty.
    s, r_shift, e_prior = 55.0, 770.0, 110.0
    h_val = 6
    w_star = wire_fold_breakeven_dropped_tokens(
        remaining_calls=h_val,
        checkpoint_tokens=s,
        shifted_tail_tokens=r_shift,
        prior_epoch_tokens=e_prior,
        cache_read_price_per_m=0.05,
        cache_write_price_per_m=1.25,
    )
    assert math.isclose(w_star, 55.0 + (24.0 / 6.0) * (55.0 + 770.0 + 110.0), rel_tol=1e-9)
    assert math.isclose(
        wire_fold_net_savings_usd(
            dropped_tokens=w_star,
            remaining_calls=h_val,
            checkpoint_tokens=s,
            shifted_tail_tokens=r_shift,
            prior_epoch_tokens=e_prior,
            cache_read_price_per_m=0.05,
            cache_write_price_per_m=1.25,
        ),
        0.0,
        abs_tol=1e-12,
    )
    assert wire_fold_net_savings_usd(w_star - 10.0, h_val, s, r_shift, e_prior, 0.05, 1.25) < 0.0
    assert wire_fold_net_savings_usd(w_star + 10.0, h_val, s, r_shift, e_prior, 0.05, 1.25) > 0.0

    # Exact inverse consistency with wire_fold_breakeven_calls.
    h_star = wire_fold_breakeven_calls(
        dropped_tokens=w_star,
        checkpoint_tokens=s,
        shifted_tail_tokens=r_shift,
        prior_epoch_tokens=e_prior,
        cache_read_price_per_m=0.05,
        cache_write_price_per_m=1.25,
    )
    assert math.isclose(h_star, float(h_val), rel_tol=1e-9)

    # Luna (c_r=0.01, c_w=0.125 -> rho=12.5) breaks even at much lower dropped tokens than Terra.
    w_star_luna = wire_fold_breakeven_dropped_tokens(
        remaining_calls=h_val,
        checkpoint_tokens=s,
        shifted_tail_tokens=r_shift,
        prior_epoch_tokens=e_prior,
        cache_read_price_per_m=0.01,
        cache_write_price_per_m=0.125,
    )
    assert w_star_luna < w_star
    assert math.isclose(w_star_luna, 55.0 + (11.5 / 6.0) * (55.0 + 770.0 + 110.0), rel_tol=1e-9)

    # Edge cases.
    assert wire_fold_breakeven_calls(55.0, checkpoint_tokens=55.0) == math.inf
    assert wire_fold_breakeven_dropped_tokens(0, checkpoint_tokens=55.0) == math.inf
    assert wire_fold_net_savings_usd(1000.0, 0, 55.0, 500.0, 0.0, 0.05, 1.25) < 0.0
    assert wire_fold_breakeven_calls(1000.0, 55.0, 0.0, 0.0, 0.0, 1.25) == math.inf
    assert wire_fold_breakeven_calls(1000.0, 55.0, 0.0, 0.0, 1.0, 1.0) == 0.0
    assert wire_fold_breakeven_dropped_tokens(5, 55.0, 200.0, 100.0, 1.0, 1.0) == 55.0
    with pytest.raises(ValueError, match="remaining_calls"):
        wire_fold_net_savings_usd(1000.0, -1)


def test_speculative_critical_path_utility_and_staged_escalation() -> None:
    # W5 non-critical verifier topology: parallel sibling (7.0s) masks upstream+target (1.5+4.0=5.5s).
    w5 = speculative_critical_path_utility(
        hit_prob=0.95,
        upstream_rem_s=1.5,
        target_dur_s=4.0,
        other_parallel_rem_s=7.0,
        recover_overhead_s=0.5,
        extra_cost_usd=0.0005,
        cost_per_sec_tradeoff_usd=0.002,
    )
    assert math.isclose(float(w5["baseline_wave_rem_s"]), 7.0, rel_tol=1e-9)
    assert math.isclose(float(w5["spec_hit_wave_rem_s"]), 7.0, rel_tol=1e-9)
    assert math.isclose(float(w5["critical_path_saved_s"]), 0.0, abs_tol=1e-12)
    assert w5["should_speculate"] is False

    # Critical-verifier topology: upstream (4.5s) + target (4.5s) = 9.0s >> other parallel (1.0s).
    crit = speculative_critical_path_utility(
        hit_prob=0.90,
        upstream_rem_s=4.5,
        target_dur_s=4.5,
        other_parallel_rem_s=1.0,
        recover_overhead_s=0.5,
        extra_cost_usd=0.0005,
        cost_per_sec_tradeoff_usd=0.002,
    )
    assert math.isclose(float(crit["baseline_wave_rem_s"]), 9.0, rel_tol=1e-9)
    assert math.isclose(float(crit["spec_hit_wave_rem_s"]), 4.5, rel_tol=1e-9)
    assert math.isclose(float(crit["critical_path_saved_s"]), 4.5, rel_tol=1e-9)
    expected_saved = 0.90 * 4.5 - 0.10 * 0.5
    assert math.isclose(float(crit["expected_time_saved_s"]), expected_saved, rel_tol=1e-9)
    assert math.isclose(float(crit["net_utility"]), expected_saved * 0.002 - 0.0005, rel_tol=1e-9)
    assert crit["should_speculate"] is True

    # Low hit probability flips utility negative even when critical_path_saved_s > 0.
    miss = speculative_critical_path_utility(
        hit_prob=0.10,
        upstream_rem_s=4.5,
        target_dur_s=4.5,
        other_parallel_rem_s=1.0,
        recover_overhead_s=2.0,
        extra_cost_usd=0.001,
        cost_per_sec_tradeoff_usd=0.002,
    )
    assert float(miss["critical_path_saved_s"]) > 0.0
    assert float(miss["net_utility"]) < 0.0
    assert miss["should_speculate"] is False

    with pytest.raises(ValueError, match="hit_prob"):
        speculative_critical_path_utility(
            hit_prob=1.2,
            upstream_rem_s=1.0,
            target_dur_s=1.0,
            other_parallel_rem_s=0.0,
            recover_overhead_s=0.1,
            extra_cost_usd=0.0,
        )

    # Staged escalation math (Luna-first -> Terra on failure).
    perfect = staged_escalation_expected_cost(
        luna_cost_usd=0.002,
        terra_cost_usd=0.011,
        luna_pass_rate=1.0,
    )
    assert math.isclose(perfect["escalation_prob"], 0.0, abs_tol=1e-12)
    assert math.isclose(perfect["expected_cost_usd"], 0.002, rel_tol=1e-9)

    zero = staged_escalation_expected_cost(
        luna_cost_usd=0.002,
        terra_cost_usd=0.011,
        luna_pass_rate=0.0,
    )
    assert math.isclose(zero["escalation_prob"], 1.0, rel_tol=1e-9)
    assert math.isclose(zero["expected_cost_usd"], 0.013, rel_tol=1e-9)

    mix = staged_escalation_expected_cost(
        luna_cost_usd=0.002,
        terra_cost_usd=0.011,
        luna_pass_rate=0.90,
        false_pass_rate=0.02,
        unnecessary_escalation_rate=0.05,
    )
    expected_esc = 0.10 * 0.98 + 0.90 * 0.05
    expected_cost = 0.002 + expected_esc * 0.011
    assert math.isclose(mix["escalation_prob"], expected_esc, rel_tol=1e-9)
    assert math.isclose(mix["expected_cost_usd"], expected_cost, rel_tol=1e-9)
    assert math.isclose(mix["false_pass_prob"], 0.10 * 0.02, rel_tol=1e-9)
    assert math.isclose(mix["effective_pass_rate"], 0.90 + 0.10 * 0.98, rel_tol=1e-9)
    assert mix["savings_vs_terra_usd"] > 0.0

    with pytest.raises(ValueError, match="luna_pass_rate"):
        staged_escalation_expected_cost(
            luna_cost_usd=0.002,
            terra_cost_usd=0.011,
            luna_pass_rate=-0.1,
        )

