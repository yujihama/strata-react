"""Unit tests for Track 3 adaptive wire-shift folding & structured <=90-token checkpoints."""

from __future__ import annotations

import math
from pathlib import Path
import sys

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACK_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(TRACK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adaptive_folding import (
    AdaptiveStrataMiddleware,
    OnlineHorizonEstimator,
    PROVIDER_ECONOMICS,
    StructuredStratifiedContextManager,
    build_structured_checkpoint,
    evaluate_wire_shift_fold,
    infer_observable_phase,
    resolve_provider_economics,
)
from strata_react.epochs import MAX_CACHE_BREAKPOINTS, count_tokens
from strata_react.handles import HandleStore
from strata_react.physics import (
    wire_fold_breakeven_calls,
    wire_fold_breakeven_dropped_tokens,
    wire_fold_net_savings_usd,
)


def test_provider_rho_and_physics_parity() -> None:
    anth = resolve_provider_economics("claude-sonnet-5-6")
    terra = resolve_provider_economics("gpt-6.1-terra")
    luna = resolve_provider_economics("gpt-6-luna")
    unc = resolve_provider_economics("qwen/qwen3.6-flash")
    assert math.isclose(anth.rho, 12.5, rel_tol=1e-9)
    assert math.isclose(terra.rho, 25.0, rel_tol=1e-9)
    assert math.isclose(luna.rho, 12.5, rel_tol=1e-9)
    assert math.isclose(unc.rho, 1.0, rel_tol=1e-9)

    for econ in (anth, terra, unc):
        dec = evaluate_wire_shift_fold(
            droppable_tokens=4200,
            shifted_tokens=900,
            prior_tier1_tokens=180,
            checkpoint_tokens=80,
            h_hat=8,
            economics=econ,
            safety_margin_ratio=0.15,
            breakpoint_pinned_tier1=False,
        )
        expected_usd = wire_fold_net_savings_usd(
            dropped_tokens=4200,
            remaining_calls=8,
            checkpoint_tokens=80,
            shifted_tail_tokens=900,
            prior_epoch_tokens=180,
            cache_read_price_per_m=econ.cache_read_price_per_m,
            cache_write_price_per_m=econ.cache_write_price_per_m,
        )
        expected_be_drop = wire_fold_breakeven_dropped_tokens(
            remaining_calls=8,
            checkpoint_tokens=80,
            shifted_tail_tokens=900,
            prior_epoch_tokens=180,
            cache_read_price_per_m=econ.cache_read_price_per_m,
            cache_write_price_per_m=econ.cache_write_price_per_m,
        )
        expected_be_calls = wire_fold_breakeven_calls(
            dropped_tokens=4200,
            checkpoint_tokens=80,
            shifted_tail_tokens=900,
            prior_epoch_tokens=180,
            cache_read_price_per_m=econ.cache_read_price_per_m,
            cache_write_price_per_m=econ.cache_write_price_per_m,
        )
        assert math.isclose(dec.delta_c_usd, expected_usd, abs_tol=1e-12)
        assert math.isclose(dec.breakeven_dropped_tokens, expected_be_drop, rel_tol=1e-9)
        assert math.isclose(dec.breakeven_calls, expected_be_calls, rel_tol=1e-9)


def test_horizon_estimator_non_oracle_properties() -> None:
    est = OnlineHorizonEstimator(max_turns=24)
    # Short triage prompt at turn 2 -> conservative low H_hat.
    short_early = est.estimate(
        turn=2,
        completed_subgoals=0,
        prompt_text="Analyze telemetry.jsonl and report top 3 failing endpoints.",
        phase="explore",
    )
    # Long 9-step audit+patch marathon at turn 5 -> higher H_hat.
    long_mid = est.estimate(
        turn=5,
        completed_subgoals=2,
        prompt_text="\n".join(f"{i}. Do audit step {i} and patch code." for i in range(1, 10)),
        phase="explore",
    )
    assert short_early.h_hat < long_mid.h_hat
    # Phase transition: explore > patch > verify_pass.
    p_exp = est.estimate(turn=6, completed_subgoals=2, prompt_text="Fix repo.\n1. a\n2. b\n3. c\n4. d\n5. e\n6. f", phase="explore")
    p_pat = est.estimate(turn=6, completed_subgoals=4, prompt_text="Fix repo.\n1. a\n2. b\n3. c\n4. d\n5. e\n6. f", phase="patch")
    p_ver = est.estimate(turn=6, completed_subgoals=6, prompt_text="Fix repo.\n1. a\n2. b\n3. c\n4. d\n5. e\n6. f", phase="verify_pass")
    assert p_exp.h_hat >= p_pat.h_hat >= p_ver.h_hat
    assert p_ver.h_hat == 1
    # Budget clamping.
    end = est.estimate(turn=23, completed_subgoals=1, prompt_text="1. a\n2. b\n3. c\n4. d\n5. e\n6. f", phase="explore")
    assert end.h_hat <= 1
    assert infer_observable_phase(["read_file", "edit_file", "run_tests"], ["", "ok", "TEST_STATUS=PASS"]) == "verify_pass"
    assert infer_observable_phase(["read_file", "edit_file", "run_tests"], ["", "ok", "TEST_STATUS=FAIL"]) == "verify_fail"


def test_structured_checkpoint_token_cap_and_recall() -> None:
    store = HandleStore()
    store.put(
        [{"ts": "2026-12-26T00:00:00Z", "svc": "auth_svc", "status": 401, "route": "/v1/login"} for _ in range(50)],
        label="auth_errors",
    )
    store.put(
        [{"ts": "2026-12-26T00:01:00Z", "svc": "billing_svc", "p99_ms": 845, "endpoint": "/v2/charge"} for _ in range(40)],
        label="billing_latency",
    )
    goal = (
        "Preserve CHECKLIST-ALPHA-9142, CHECKLIST-BRAVO-5827, CHECKLIST-CHARLIE-3306, "
        "INC-8842, MIGRATION-V2-OK, SLA-TIER-1, REGION-US-EAST, TRACE-9988."
    )
    msgs = [
        AIMessage(
            content="Checking logs and editing discounts.",
            tool_calls=[{"id": "c1", "name": "edit_file", "args": {"file_path": "/billing_svc/discounts.py", "old_string": "a", "new_string": "b"}}],
        ),
        ToolMessage(content="Offloaded $h1 and $h2 [inline] count=412 p99_ms=845 TEST_STATUS=PASS", name="strata_dp_dag", tool_call_id="c1"),
    ]
    for enc in ("cl100k_base", "o200k_base"):
        res = build_structured_checkpoint(
            epoch_id=1,
            folded_messages=msgs,
            handle_store=store,
            original_goal=goal,
            edited_files=["edit:/queue_svc/retry.py", "edit:/billing_svc/discounts.py", "write:/auth_svc/fix.py", "write:/extra/f.py"],
            completed_subgoal="Completed phase 1 audit",
            max_tokens=90,
            encoding_name=enc,
        )
        assert res.token_count <= 90, f"Exceeded 90 tok on {enc}: {res.token_count} -> {res.text}"
        assert count_tokens(res.text, enc) <= 90
        assert "CHECKLIST-ALPHA-9142" in res.text
        assert "CHECKLIST-BRAVO-5827" in res.text
        assert "discounts.py" in res.text or "retry.py" in res.text
        assert "$h1:" in res.text and "$h2:" in res.text
        assert "TEST=PASS" in res.text or "412" in res.text


def test_middleware_prevents_w2_regression_and_cascading_refolds() -> None:
    store = HandleStore()
    store.put([{"svc": "payments-svc", "status": 502, "endpoint": "/v2/payments/charge"} for _ in range(42)], label="errors")
    mw = AdaptiveStrataMiddleware(
        provider_or_model="claude-sonnet-5-6",
        handle_store=store,
        min_turns_between_folds=4,
        keep_tail_messages=6,
        min_droppable_tokens=800,
    )
    # Replicate W2 claude-sonnet-5-6 short triage: 4 turns, ~4.2K tail, tiny droppable slice!
    big_tail = "x " * 2000
    w2_msgs = [
        HumanMessage(content="Analyze telemetry.jsonl (~206KB). Report exact 5xx ERROR count and top 3 endpoints."),
        AIMessage(content="grep", tool_calls=[{"id": "t1", "name": "grep_telemetry_errors", "args": {}}]),
        ToolMessage(content="[OFFLOADED $h1] errors=87", name="grep_telemetry_errors", tool_call_id="t1"),
        AIMessage(content="dag", tool_calls=[{"id": "t2", "name": "strata_dp_dag", "args": {}}]),
        ToolMessage(content="[inline] count=87", name="strata_dp_dag", tool_call_id="t2"),
        AIMessage(content="inspect1", tool_calls=[{"id": "t3", "name": "inspect_handle", "args": {}}]),
        ToolMessage(content=big_tail, name="inspect_handle", tool_call_id="t3"),
        AIMessage(content="inspect2", tool_calls=[{"id": "t4", "name": "inspect_handle", "args": {}}]),
        ToolMessage(content=big_tail, name="inspect_handle", tool_call_id="t4"),
    ]
    assert mw._maybe_fold_messages(w2_msgs) is None
    assert mw.stats["epoch_folds_applied"] == 0

    # Now simulate a genuine long marathon where droppable >> shifted AND verify append-only immutability!
    mw2 = AdaptiveStrataMiddleware(
        provider_or_model="claude-sonnet-5-6",
        handle_store=store,
        min_turns_between_folds=4,
        keep_tail_messages=2,
        min_droppable_tokens=800,
    )
    marathon_prompt = "Preserve CHECKLIST-ALPHA-9142.\n" + "\n".join(f"{i}. Audit service {i}." for i in range(1, 10))
    msgs = [HumanMessage(content=marathon_prompt)]
    for i in range(1, 6):
        msgs.append(AIMessage(content=f"step {i}", tool_calls=[{"id": f"c{i}", "name": "read_file", "args": {}}]))
        msgs.append(ToolMessage(content=f"log_{i} " + ("detail " * 450), name="read_file", tool_call_id=f"c{i}"))
    folded1 = mw2._maybe_fold_messages(msgs)
    assert folded1 is not None and mw2.stats["epoch_folds_applied"] == 1
    cp1_text = folded1[1].content
    assert "CHECKLIST-ALPHA-9142" in cp1_text
    assert count_tokens(cp1_text, "cl100k_base") <= 90

    # Next turn immediately after fold: MUST NOT re-fold, and MUST keep cp1_text byte-identical!
    msgs.append(AIMessage(content="next step", tool_calls=[{"id": "c6", "name": "read_file", "args": {}}]))
    msgs.append(ToolMessage(content="small observation", name="read_file", tool_call_id="c6"))
    folded2 = mw2._maybe_fold_messages(msgs)
    assert folded2 is not None
    assert mw2.stats["epoch_folds_applied"] == 1, "Cascading back-to-back fold occurred!"
    assert folded2[1].content == cp1_text, "Committed Tier-1 checkpoint mutated!"


def test_structured_context_manager_integration() -> None:
    store = HandleStore()
    store.put([{"id": i, "status": 500} for i in range(30)], label="errs")
    ctx = StructuredStratifiedContextManager(
        tool_signature_directory="read_file(path)",
        provider_or_model="openai_gpt6_1_terra",
        handle_store=store,
        max_turns=25,
        pin_initial_human_message=True,
        pin_tier2_tail=True,
        keep_tail_on_auto_fold=True,
        min_turns_between_folds=3,
        min_droppable_tokens=800,
        breakpoint_pinned_tier1=True,
    )
    ctx.append_tier2(HumanMessage(content="Preserve INC-4421.\n" + "\n".join(f"{i}. Audit step {i} and patch." for i in range(1, 9))))
    for i in range(1, 6):
        ctx.append_tier2(AIMessage(content=f"turn {i}", tool_calls=[{"id": f"c{i}", "name": "execute_eag", "args": {}}]))
        ctx.append_tier2(ToolMessage(content=f"$h1 [inline] count=30 " + ("row " * 600), name="execute_eag", tool_call_id=f"c{i}"))
    scp = ctx.maybe_fold_structured(completed_subgoal="audited logs", completed_subgoals_count=2)
    assert scp is not None
    assert count_tokens(scp.render_immutable_block(), ctx.encoding_name) <= 90
    assert "INC-4421" in scp.render_immutable_block()
    assert "$h1:" in scp.render_immutable_block()
    assert ctx.count_cache_breakpoints(include_cache_control=True) <= MAX_CACHE_BREAKPOINTS
    child = ctx.fork_for_subagent("Role: explorer", "Check auth")
    assert child.tier0_sha256() == ctx.tier0_sha256()


if __name__ == "__main__":
    test_provider_rho_and_physics_parity()
    test_horizon_estimator_non_oracle_properties()
    test_structured_checkpoint_token_cap_and_recall()
    test_middleware_prevents_w2_regression_and_cascading_refolds()
    test_structured_context_manager_integration()
    print("ALL TRACK 3 UNIT TESTS PASSED")
