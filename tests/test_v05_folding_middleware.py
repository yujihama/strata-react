"""Phase 2A production tests for v0.5 folding physics, structured checkpoints & middleware."""

from __future__ import annotations

import math

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest

from strata_react.abi import KernelABI
from strata_react.epochs import (
    DEFAULT_KERNEL_CONSTITUTION,
    DEFAULT_MAX_CHECKPOINT_TOKENS,
    MAX_CACHE_BREAKPOINTS,
    StratifiedContextManager,
    build_structured_checkpoint,
    count_tokens,
    extract_handle_schemas,
    extract_inline_scalars,
    extract_pinned_ids,
)
from strata_react.handles import HandleStore
from strata_react.middleware import StrataMiddleware
from strata_react.physics import (
    OnlineHorizonEstimator,
    PROVIDER_ECONOMICS,
    infer_observable_phase,
    resolve_provider_economics,
    should_fold_epoch_adaptive,
    wire_fold_breakeven_calls,
    wire_fold_breakeven_dropped_tokens,
    wire_fold_net_savings_usd,
)


def test_provider_economics_and_wire_shift_parity() -> None:
    assert math.isclose(resolve_provider_economics("claude-sonnet-5-6").rho, 12.5, rel_tol=1e-9)
    assert math.isclose(resolve_provider_economics("claude-haiku-5-5").rho, 12.5, rel_tol=1e-9)
    assert math.isclose(resolve_provider_economics("gpt-6.1-terra").rho, 25.0, rel_tol=1e-9)
    assert math.isclose(resolve_provider_economics("gpt-6-luna").rho, 12.5, rel_tol=1e-9)
    assert math.isclose(resolve_provider_economics("qwen/qwen3.6-flash").rho, 1.0, rel_tol=1e-9)

    for econ in (
        PROVIDER_ECONOMICS["anthropic_sonnet"],
        PROVIDER_ECONOMICS["openai_gpt6_1_terra"],
        PROVIDER_ECONOMICS["uncached"],
    ):
        dec = should_fold_epoch_adaptive(
            droppable_tokens=4500,
            shifted_tokens=600,
            prior_tier1_tokens=160,
            checkpoint_tokens=85,
            expected_remaining_turns=6,
            economics=econ,
            safety_margin_ratio=0.15,
            breakpoint_pinned_tier1=False,
            enable_adaptive_horizon=False,
        )
        assert dec.h_hat == 6
        exp_usd = wire_fold_net_savings_usd(
            4500.0, 6, 85.0, 600.0, 160.0, econ.cache_read_price_per_m, econ.cache_write_price_per_m
        )
        exp_be_drop = wire_fold_breakeven_dropped_tokens(
            6, 85.0, 600.0, 160.0, econ.cache_read_price_per_m, econ.cache_write_price_per_m
        )
        exp_be_calls = wire_fold_breakeven_calls(
            4500.0, 85.0, 600.0, 160.0, econ.cache_read_price_per_m, econ.cache_write_price_per_m
        )
        assert math.isclose(dec.delta_c_usd, exp_usd, abs_tol=1e-12)
        assert math.isclose(dec.breakeven_dropped_tokens, exp_be_drop, rel_tol=1e-9)
        assert math.isclose(dec.breakeven_calls, exp_be_calls, rel_tol=1e-9)

    # Static H=6 default vs opt-in adaptive horizon.
    est = OnlineHorizonEstimator(max_turns=24)
    short_h = est.estimate(turn=2, prompt_text="Analyze telemetry.jsonl.", phase="explore")
    long_h = est.estimate(
        turn=6,
        completed_subgoals=2,
        prompt_text="\n".join(f"{i}. Audit step {i} and patch." for i in range(1, 10)),
        phase="explore",
    )
    verify_h = est.estimate(turn=8, completed_subgoals=8, prompt_text="1. a\n2. b\n3. c\n4. d\n5. e\n6. f", phase="verify_pass")
    assert short_h.h_hat < long_h.h_hat
    assert verify_h.h_hat == 1
    assert infer_observable_phase(["read_file", "edit_file", "run_tests"], ["", "ok", "TEST_STATUS=PASS"]) == "verify_pass"
    dec_opt_in = should_fold_epoch_adaptive(
        droppable_tokens=1800,
        shifted_tokens=900,
        checkpoint_tokens=85,
        economics="claude-sonnet-5-6",
        enable_adaptive_horizon=True,
        turn=2,
        prompt_text="Analyze telemetry.jsonl.",
        phase="explore",
    )
    assert dec_opt_in.h_hat < 6
    assert dec_opt_in.should_fold is False


def test_structured_checkpoint_fixes_all_track3_live_bugs() -> None:
    # 1. _PINNED_ID_RE rejects header words like MULTI-PHASE and ranks digit-bearing IDs first.
    text_goal = (
        "MULTI-PHASE INCIDENT FOLLOW-UP END-TO-END: preserve DLQ_ENABLED, "
        "PIN-ALPHA-7391, GRANT-V2-8843, PIN-BRAVO-4826."
    )
    ids = extract_pinned_ids([text_goal])
    assert "MULTI-PHASE" not in ids
    assert "FOLLOW-UP" not in ids
    assert "END-TO-END" not in ids
    assert ids[:3] == ["PIN-ALPHA-7391", "GRANT-V2-8843", "PIN-BRAVO-4826"]
    assert "DLQ_ENABLED" in ids

    # 2. _SCALAR_KV_RE preserves full hyphenated alphanumeric IDs (no truncation of GRANT-V2-8843).
    drift_msgs = [
        ToolMessage(
            content="STATUS=OK MIGRATION_GRANT=GRANT-V2-8843 SCHEMA_REV=rev-2026-q4 REQUIRED_BACKOFF_BASE=3",
            name="fetch_v2_schema_token",
            tool_call_id="g1",
        )
    ]
    scalars = extract_inline_scalars(drift_msgs, limit=6)
    assert "MIGRATION_GRANT=GRANT-V2-8843" in scalars
    assert "SCHEMA_REV=rev-2026-q4" in scalars
    assert "REQUIRED_BACKOFF_BASE=3" in scalars
    assert "MIGRATION_GRANT=GRANT" not in scalars

    # 3. Stale pre-patch scalar invalidation: backoff_base=0 superseded by edit to backoff_base=3.
    patch_msgs = [
        ToolMessage(content="backoff_base=0 dlq_enabled=false count=412", name="inspect_handle", tool_call_id="p1"),
        AIMessage(
            content="Patching retry.py",
            tool_calls=[
                {
                    "id": "p2",
                    "name": "edit_file",
                    "args": {
                        "file_path": "/queue_svc/retry.py",
                        "old_string": "backoff_base = 0\nDLQ_ENABLED = False",
                        "new_string": "backoff_base = 3\nDLQ_ENABLED = True",
                    },
                }
            ],
        ),
        ToolMessage(content="edited /queue_svc/retry.py", name="edit_file", tool_call_id="p2"),
    ]
    patched_scalars = extract_inline_scalars(patch_msgs, carry_forward_scalars=["backoff_base=0"], limit=6)
    assert "backoff_base=0" not in patched_scalars
    assert "backoff_base=3" in patched_scalars
    assert "DLQ_ENABLED=True" in patched_scalars
    assert "count=412" in patched_scalars

    # Also test invalidation without a parsed replacement assignment.
    drop_only_msgs = [
        AIMessage(
            content="Deleting obsolete setting",
            tool_calls=[
                {
                    "id": "d1",
                    "name": "edit_file",
                    "args": {
                        "file_path": "/queue_svc/retry.py",
                        "old_string": "backoff_base = 0",
                        "new_string": "# delegated to policy",
                    },
                }
            ],
        )
    ]
    dropped_scalars = extract_inline_scalars(drop_only_msgs, carry_forward_scalars=["backoff_base=0"])
    assert not any(s.startswith("backoff_base=") for s in dropped_scalars)

    # 4. Recency-ordered handles: Epoch 2 surfaces $h5/$h6 rather than freezing on $h1..$h4.
    store = HandleStore()
    for i in range(1, 7):
        store.put([{"ts": "t", "val": i, "svc": f"s{i}"}], label=f"log_{i}")
    recent = extract_handle_schemas(["$h1", "$h2", "$h3", "$h4"], store, fallback_texts=["now inspecting $h5 and $h6"], max_handles=4, prefer_recent=True)
    assert any(s.startswith("$h5:") for s in recent)
    assert any(s.startswith("$h6:") for s in recent)
    assert not any(s.startswith("$h1:") for s in recent)

    # 5. Strict <= 90 token cap on both cl100k_base and o200k_base.
    for enc in ("cl100k_base", "o200k_base"):
        cp = build_structured_checkpoint(
            epoch_id=2,
            folded_messages=[*drift_msgs, *patch_msgs, ToolMessage(content="see $h5 and $h6", tool_call_id="x")],
            handle_store=store,
            original_goal=text_goal,
            carry_forward_ids=["PIN-ALPHA-7391", "PIN-CHARLIE-9514"],
            carry_forward_handles=["$h1", "$h2", "$h3", "$h4"],
            carry_forward_scalars=["backoff_base=0"],
            header_prefix="[STRATA EPOCH CHECKPOINT {epoch_id}]",
            max_tokens=DEFAULT_MAX_CHECKPOINT_TOKENS,
            encoding_name=enc,
        )
        assert cp.token_count <= 90
        assert count_tokens(cp.text, enc) <= 90
        assert "MULTI-PHASE" not in cp.text
        assert "backoff_base=0" not in cp.text
        assert "GRANT-V2-8843" in cp.text or "PIN-ALPHA-7391" in cp.text


def test_default_kernel_constitution_v2_note_under_650_tokens() -> None:
    toks = count_tokens(DEFAULT_KERNEL_CONSTITUTION, "cl100k_base")
    assert toks < 650, f"DEFAULT_KERNEL_CONSTITUTION exceeded 650 tokens: {toks}"
    assert "dp.top_k" in DEFAULT_KERNEL_CONSTITUTION
    assert "dp.compute" in DEFAULT_KERNEL_CONSTITUTION
    assert "dp.render_template" in DEFAULT_KERNEL_CONSTITUTION
    assert "group_by->compute" in DEFAULT_KERNEL_CONSTITUTION
    assert KernelABI().serialized_tools_json().encode("utf-8").__len__() == 2162
    assert KernelABI().serialized_tools_sha256() == "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"


def test_context_manager_opt_in_adaptive_and_structured_checkpoints() -> None:
    store = HandleStore()
    store.put([{"svc": "auth", "status": 401} for _ in range(20)], label="auth")
    ctx = StratifiedContextManager(
        tool_signature_directory="op(x:str)->h: Run op",
        handle_store=store,
        pin_initial_human_message=True,
        pin_tier2_tail=True,
        keep_tail_on_auto_fold=True,
        min_turns_between_folds=2,
        fold_cache_hit_weight=0.05,
        fold_write_weight=1.25,
        fold_account_for_tail_shift=True,
        enable_adaptive_horizon=True,
        use_structured_checkpoints=True,
        max_turns=25,
    )
    assert ctx.enable_adaptive_horizon is True
    assert ctx.use_structured_checkpoints is True
    ctx.append_tier2(HumanMessage(content="Preserve PIN-9901.\n" + "\n".join(f"{i}. Audit step {i} and patch." for i in range(1, 9))))
    for i in range(1, 6):
        ctx.append_tier2(AIMessage(content=f"step {i}", tool_calls=[{"id": f"c{i}", "name": "execute_eag", "args": {}}]))
        ctx.append_tier2(ToolMessage(content="$h1 [inline] count=20 " + ("row " * 600), tool_call_id=f"c{i}"))
    ckpt = ctx.maybe_fold_epoch(completed_subgoal="audit done")
    assert ckpt is not None
    rendered = ctx.tier1_blocks[-1]
    assert count_tokens(rendered, ctx.encoding_name) <= 90
    assert "PIN-9901" in rendered
    assert "$h1:" in rendered
    assert ctx.count_cache_breakpoints(include_cache_control=True) <= MAX_CACHE_BREAKPOINTS

    child = ctx.fork_for_subagent("Role: explorer", "check auth")
    assert child.enable_adaptive_horizon is True
    assert child.use_structured_checkpoints is True
    assert child.handle_store is store


def test_middleware_persistent_tape_no_refold_thrash_and_defaults() -> None:
    store = HandleStore()
    store.put([{"svc": "payments", "status": 502} for _ in range(30)], label="err")
    mw = StrataMiddleware(handle_store=store, provider_or_model="claude-sonnet-5-6")
    # Default v0.5 settings: keep_tail_messages=2, static H=6, adaptive opt-in False.
    assert mw.keep_tail_messages == 2
    assert mw.expected_remaining_turns == 6
    assert mw.enable_adaptive_horizon is False

    # W2 short trace with big surviving tail -> MUST abstain (no premature fold).
    mw_w2 = StrataMiddleware(handle_store=store, provider_or_model="claude-sonnet-5-6", keep_tail_messages=6)
    w2_msgs = [
        HumanMessage(content="Analyze telemetry.jsonl. Report top 3 endpoints."),
        AIMessage(content="t1", tool_calls=[{"id": "1", "name": "grep", "args": {}}]),
        ToolMessage(content="[OFFLOADED $h1] count=87", tool_call_id="1"),
        AIMessage(content="t2", tool_calls=[{"id": "2", "name": "strata_dp_dag", "args": {}}]),
        ToolMessage(content="x " * 1800, tool_call_id="2"),
        AIMessage(content="t3", tool_calls=[{"id": "3", "name": "inspect_handle", "args": {}}]),
        ToolMessage(content="x " * 1800, tool_call_id="3"),
        AIMessage(content="t4", tool_calls=[{"id": "4", "name": "inspect_handle", "args": {}}]),
        ToolMessage(content="x " * 1800, tool_call_id="4"),
    ]
    assert mw_w2._maybe_fold_messages(w2_msgs) is None
    assert mw_w2.stats["epoch_folds_applied"] == 0

    # Long trace: fold commits once, stays byte-identical on next turn, never cascades!
    msgs = [HumanMessage(content="MULTI-PHASE: preserve PIN-ALPHA-7391.\n1. Audit\n2. Patch")]
    for i in range(1, 6):
        msgs.append(AIMessage(content=f"step {i}", tool_calls=[{"id": f"c{i}", "name": "read_file", "args": {}}]))
        msgs.append(ToolMessage(content=f"data_{i} " + ("detail " * 420), tool_call_id=f"c{i}"))
    folded1 = mw._maybe_fold_messages(msgs)
    assert folded1 is not None and mw.stats["epoch_folds_applied"] == 1
    cp1_text = folded1[1].content
    assert "[STRATA EPOCH CHECKPOINT 1]" in cp1_text
    assert "MULTI-PHASE" not in cp1_text
    assert "PIN-ALPHA-7391" in cp1_text
    assert count_tokens(cp1_text, "cl100k_base") <= 90

    # Append turn 6 -> committed checkpoint MUST remain byte-identical, no back-to-back fold.
    msgs.append(AIMessage(content="step 6", tool_calls=[{"id": "c6", "name": "read_file", "args": {}}]))
    msgs.append(ToolMessage(content="small obs", tool_call_id="c6"))
    folded2 = mw._maybe_fold_messages(msgs)
    assert folded2 is not None
    assert mw.stats["epoch_folds_applied"] == 1
    assert folded2[1].content == cp1_text

    # Reset clears committed tape cleanly.
    mw.reset_stats()
    assert mw.stats["epoch_folds_applied"] == 0
    assert mw._epochs == []
