"""Unit tests for STRATA-ReAct v0.5 futures, safety classification, ledger & write guard."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from strata_react.eag import EAGExecutor
from strata_react.futures import (
    BinOp,
    Const,
    EvidenceLedger,
    FormatExpr,
    FutureHandle,
    FutureRef,
    HandleSelector,
    IdempotentWriteGuard,
    OutputContract,
    SlotExtractor,
    UnboundFutureError,
    UnaryOp,
    classify_tool_safety,
    infer_prompt_output_contract,
    sha256_file,
    sha256_text,
)
from strata_react.handles import HandleStore
from strata_react.types import EAGNode, EAGPlan, HandleDigest, SubagentContractEnvelope


# ---------------------------------------------------------------------------
# Tool safety classification
# ---------------------------------------------------------------------------


def test_classify_tool_safety_classes_and_explicit_override() -> None:
    assert classify_tool_safety("dp.filter_lines") == "read_only"
    assert classify_tool_safety("read_text_file") == "read_only"
    assert classify_tool_safety("inspect_handle") == "read_only"
    assert classify_tool_safety("ls") == "read_only"
    assert classify_tool_safety("grep") == "read_only"
    assert classify_tool_safety("glob") == "read_only"
    assert classify_tool_safety("list_invoices") == "read_only"
    assert classify_tool_safety("search_logs") == "read_only"
    assert classify_tool_safety("query_slo") == "read_only"
    assert classify_tool_safety("get_customer") == "read_only"

    assert classify_tool_safety("verify_fix") == "sandbox_verify"
    assert classify_tool_safety("run_python_tests") == "sandbox_verify"
    assert classify_tool_safety("check_policy") == "sandbox_verify"
    assert classify_tool_safety("lint_module") == "sandbox_verify"
    assert classify_tool_safety("validate_schema") == "sandbox_verify"

    assert classify_tool_safety("write_file") == "mutating"
    assert classify_tool_safety("edit_file") == "mutating"
    assert classify_tool_safety("patch_retry") == "mutating"
    assert classify_tool_safety("update_config") == "mutating"

    assert classify_tool_safety("delete_file") == "irreversible"
    assert classify_tool_safety("deploy_prod") == "irreversible"
    assert classify_tool_safety("send_email") == "irreversible"
    assert classify_tool_safety("publish_release") == "irreversible"
    assert classify_tool_safety("http_post") == "irreversible"
    assert classify_tool_safety("mystery_side_effect_op") == "irreversible"

    class _TaggedTool:
        strata_safety = "read_only"

    assert classify_tool_safety("mystery_side_effect_op", _TaggedTool()) == "read_only"


# ---------------------------------------------------------------------------
# PartialExpr partial_eval & eval_strict
# ---------------------------------------------------------------------------


def test_partial_expr_folding_and_strict_unbound_error() -> None:
    expr = BinOp(
        "add",
        BinOp("mul", Const(10), Const(2)),
        FutureRef("delta"),
    )
    partial = expr.partial_eval({})
    assert isinstance(partial, BinOp)
    assert isinstance(partial.left, Const) and partial.left.value == 20
    assert partial.unbound_slots() == {"delta"}

    with pytest.raises(UnboundFutureError, match="delta"):
        expr.eval_strict({})

    assert expr.eval_strict({"delta": 7}) == 27

    neg = UnaryOp("neg", FutureRef("x"))
    assert neg.partial_eval({"x": 5}) == Const(-5)
    assert UnaryOp("not", Const(False)).eval_strict({}) is True

    fmt = FormatExpr(
        template="total={total}, status={status}",
        parts={"total": expr, "status": FutureRef("status")},
    )
    still_open = fmt.partial_eval({"delta": 15})
    assert isinstance(still_open, FormatExpr)
    assert still_open.parts["total"] == Const(35)
    assert still_open.unbound_slots() == {"status"}
    assert fmt.eval_strict({"delta": 15, "status": "PASS"}) == "total=35, status=PASS"


# ---------------------------------------------------------------------------
# EvidenceLedger round-trip, post-write verification & speculative promotion
# ---------------------------------------------------------------------------


def test_evidence_ledger_verification_stale_timestamp_and_sha_mismatch() -> None:
    ledger = EvidenceLedger()
    # Stale verification BEFORE write must fail
    ledger.record(
        tool_name="run_python_tests",
        safety_class="sandbox_verify",
        passed_verification=True,
        verified_target_sha256s={"svc/app.py": "sha_new"},
        start_ns=100,
        end_ns=120,
    )
    ledger.record(
        tool_name="edit_file",
        safety_class="mutating",
        target_key="/svc/app.py",
        content_sha256="sha_new",
        start_ns=200,
        end_ns=250,
    )
    ok, reason = ledger.has_valid_post_write_verification()
    assert ok is False
    assert "svc/app.py" in reason

    # Post-write verify with MISMATCHED SHA-256 must also fail
    ledger.record(
        tool_name="run_python_tests",
        safety_class="sandbox_verify",
        passed_verification=True,
        verified_target_sha256s={"svc/app.py": "sha_old"},
        start_ns=300,
        end_ns=320,
    )
    ok, _ = ledger.has_valid_post_write_verification()
    assert ok is False

    # Fresh post-write verify with MATCHING SHA-256 passes
    ledger.record(
        tool_name="run_python_tests",
        safety_class="sandbox_verify",
        passed_verification=True,
        verified_target_sha256s={"svc/app.py": "sha_new"},
        start_ns=400,
        end_ns=420,
    )
    ok, reason = ledger.has_valid_post_write_verification()
    assert ok is True and reason == "ok"

    # JSON round-trip preserves records, counters, and verification state
    ledger.duplicate_writes_prevented = 2
    ledger.conflicting_writes_count = 0
    restored = EvidenceLedger.from_dict(json.loads(json.dumps(ledger.to_dict())))
    assert restored.duplicate_writes_prevented == 2
    assert len(restored.records) == len(ledger.records)
    assert restored.has_valid_post_write_verification() == (True, "ok")
    summary = restored.export_summary()
    assert summary["mutated_targets"] == ["svc/app.py"]
    assert summary["passed_verifications"] == 3

    # Speculative promotion rejects stale hash mismatch & mutating records atomically
    spec_ok = ledger.record(
        tool_name="read_file",
        safety_class="read_only",
        target_key="svc/app.py",
        content_sha256="sha_new",
        scope="speculative",
    )
    spec_stale = ledger.record(
        tool_name="read_file",
        safety_class="read_only",
        target_key="svc/cfg.py",
        content_sha256="sha_wrong",
        scope="speculative",
    )
    assert ledger.promote_speculative_records([spec_ok, spec_stale], {"svc/app.py": "sha_new", "svc/cfg.py": "sha_real"}) == []
    promoted = ledger.promote_speculative_records([spec_ok], {"svc/app.py": "sha_new"})
    assert len(promoted) == 1 and promoted[0].scope == "main"


# ---------------------------------------------------------------------------
# IdempotentWriteGuard & EAGExecutor speculative safety / ledger integration
# ---------------------------------------------------------------------------


async def test_idempotent_write_guard_and_conflict_rejection(tmp_path: Path) -> None:
    target = tmp_path / "cfg.py"
    target.write_text("FLAG = False\n", encoding="utf-8")

    write_calls = 0

    def edit_file(file_path: str, old_string: str, new_string: str) -> str:
        nonlocal write_calls
        write_calls += 1
        p = tmp_path / file_path
        p.write_text(p.read_text(encoding="utf-8").replace(old_string, new_string, 1), encoding="utf-8")
        return f"Edited {file_path}"

    def write_file(file_path: str, content: str) -> str:
        nonlocal write_calls
        write_calls += 1
        (tmp_path / file_path).write_text(content, encoding="utf-8")
        return f"Wrote {file_path}"

    ledger = EvidenceLedger()
    guard = IdempotentWriteGuard(ledger, reject_conflicting_writes=True)
    store = HandleStore()
    executor = EAGExecutor(
        {"edit_file": edit_file, "write_file": write_file},
        store,
        evidence_ledger=ledger,
        write_guard=guard,
        root_dir=tmp_path,
    )

    # First write succeeds and records real post-write SHA-256
    r1 = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="w1",
                    op="write_file",
                    args={"file_path": "cfg.py", "content": "FLAG = True\n"},
                )
            ]
        )
    )
    assert r1.tripped_guard is None
    assert write_calls == 1
    assert ledger.latest_write_for("cfg.py") is not None
    assert ledger.latest_write_for("cfg.py").content_sha256 == sha256_file(target)

    # Duplicate write with identical content is suppressed without touching disk
    r2 = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="w2",
                    op="write_file",
                    args={"file_path": "cfg.py", "content": "FLAG = True\n"},
                )
            ]
        )
    )
    assert r2.tripped_guard is None
    assert write_calls == 1
    assert ledger.duplicate_writes_prevented == 1

    # Conflicting write with different content increments conflict count & is rejected
    r3 = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="w3",
                    op="write_file",
                    args={"file_path": "cfg.py", "content": "FLAG = 999\n"},
                )
            ]
        )
    )
    assert r3.tripped_guard is not None
    assert "Conflicting write rejected" in r3.tripped_guard["reason"]
    assert write_calls == 1
    assert ledger.conflicting_writes_count == 1
    assert target.read_text(encoding="utf-8") == "FLAG = True\n"


async def test_speculative_executor_blocks_mutating_and_irreversible_ops() -> None:
    called: list[str] = []
    ledger = EvidenceLedger()
    store = HandleStore()
    executor = EAGExecutor(
        {
            "read_info": lambda: "safe data",
            "write_file": lambda file_path, content: called.append("write"),
            "deploy_prod": lambda service: called.append("deploy"),
            "opaque_op": lambda: called.append("opaque"),
        },
        store,
        evidence_ledger=ledger,
        execution_scope="speculative",
    )

    r_safe = await executor.execute(EAGPlan(nodes=[EAGNode(node_id="r", op="read_info")]))
    assert r_safe.tripped_guard is None

    for op_name, args in (
        ("write_file", {"file_path": "a.py", "content": "x"}),
        ("deploy_prod", {"service": "api"}),
        ("opaque_op", {}),
    ):
        rep = await executor.execute(EAGPlan(nodes=[EAGNode(node_id="bad", op=op_name, args=args)]))
        assert rep.tripped_guard is not None
        assert "PermissionError" in rep.tripped_guard["reason"]
        assert "Speculative execution forbids" in rep.tripped_guard["reason"]

    assert called == []
    # Direct _invoke_tool also enforces PermissionError
    with pytest.raises(PermissionError):
        await executor._invoke_tool("write_file", {"file_path": "a.py", "content": "x"})


# ---------------------------------------------------------------------------
# OutputContract: speculative rejection, prose fallback, provenance & commit
# ---------------------------------------------------------------------------


def test_output_contract_binding_rejection_and_prose_fallback(tmp_path: Path) -> None:
    target = tmp_path / "svc" / "retry.py"
    target.parent.mkdir(parents=True)
    target.write_text("RETRY_LIMIT = 4\n", encoding="utf-8")
    file_sha = sha256_file(target) or ""

    store = HandleStore()
    d_metrics = store.put({"errors": 42, "service": "api"}, label="metrics")
    d_spec = store.put({"errors": 99}, label="spec_metrics")

    ledger = EvidenceLedger()
    ledger.record(
        tool_name="query_metrics",
        safety_class="read_only",
        target_key="api",
        content_sha256=d_metrics.sha256,
        handle_id=d_metrics.handle_id,
        ok=True,
        scope="main",
    )
    ledger.record(
        tool_name="query_spec_only",
        safety_class="read_only",
        target_key="spec",
        content_sha256=d_spec.sha256,
        handle_id=d_spec.handle_id,
        ok=True,
        scope="speculative",
    )
    ledger.record(
        tool_name="edit_file",
        safety_class="mutating",
        target_key="svc/retry.py",
        content_sha256=file_sha,
        handle_id=None,
        ok=True,
        start_ns=10,
        end_ns=20,
        scope="main",
    )

    contract = OutputContract(
        template="errors={errs}, retry={retry}, status={status}",
        futures=(
            FutureHandle(
                slot="errs",
                selector=HandleSelector(tool_name="query_metrics"),
                extractor=SlotExtractor(kind="json_path", pattern_or_path="errors", value_type="int"),
            ),
            FutureHandle(
                slot="retry",
                selector=HandleSelector(path_suffix="retry.py"),
                extractor=SlotExtractor(kind="post_write_file_regex", pattern_or_path=r"RETRY_LIMIT\s*=\s*(\d+)", value_type="int"),
            ),
            FutureHandle(
                slot="status",
                selector=HandleSelector(tool_name="run_python_tests"),
                extractor=SlotExtractor(kind="status_token", pattern_or_path=r"VERIFY=(PASS|FAIL)"),
            ),
        ),
        root_dir=tmp_path,
    )

    # Fails without post-write verification
    res_no_ver = contract.try_bind_and_render(store, ledger)
    assert res_no_ver.committed is False
    assert "missing_valid_post_write_verification" in res_no_ver.fallback_reason

    # Add passing post-write verification matching file SHA-256
    d_ver = store.put("VERIFY=PASS\nRan 2 tests OK", label="ver")
    ledger.record(
        tool_name="run_python_tests",
        safety_class="sandbox_verify",
        content_sha256=d_ver.sha256,
        handle_id=d_ver.handle_id,
        ok=True,
        passed_verification=True,
        verified_target_sha256s={"svc/retry.py": file_sha},
        start_ns=50,
        end_ns=60,
        scope="main",
    )

    # Free-form narrative / trade-off prompt must fall back to root LLM
    res_prose = contract.try_bind_and_render(
        store,
        ledger,
        user_prompt="Write an architectural postmortem memo explaining the trade-offs.",
    )
    assert res_prose.committed is False
    assert res_prose.fallback_reason == "narrative_prompt_requires_root_llm"

    # Non-ok subagent envelope blocks commit (cancelled hedge loser is ignored)
    bad_env = SubagentContractEnvelope(
        task_id="t1", status="surprise", digest="unexpected", output_handles=[], confidence=0.2
    )
    res_env = contract.try_bind_and_render(store, ledger, envelopes=[bad_env])
    assert res_env.committed is False
    assert "subagent_not_ok" in res_env.fallback_reason

    loser_env = SubagentContractEnvelope(
        task_id="t_slow",
        status="failed",
        digest="cancelled_by_hedge_winner:t_fast",
        output_handles=[],
        confidence=0.0,
    )
    ok_env = SubagentContractEnvelope(
        task_id="t_fast", status="ok", digest="ok", output_handles=[d_metrics], confidence=0.95
    )

    # Speculative-only handle selector must be rejected
    spec_contract = OutputContract(
        template="x={x}",
        futures=(
            FutureHandle(
                slot="x",
                selector=HandleSelector(tool_name="query_spec_only"),
                extractor=SlotExtractor(kind="json_path", pattern_or_path="errors", value_type="int"),
            ),
        ),
    )
    res_spec = spec_contract.try_bind_and_render(store, ledger)
    assert res_spec.committed is False
    assert res_spec.fallback_reason == "speculative_only_future:x"

    # Valid mainline commit with provenance
    res_ok = contract.try_bind_and_render(store, ledger, envelopes=[ok_env, loser_env])
    assert res_ok.committed is True
    assert res_ok.rendered_text == "errors=42, retry=4, status=PASS"
    assert res_ok.bound_values == {"errs": 42, "retry": 4, "status": "PASS"}
    assert res_ok.provenance["errs"]["handle_id"] == d_metrics.handle_id
    assert res_ok.provenance["status"]["handle_id"] == d_ver.handle_id


def test_infer_prompt_output_contract() -> None:
    assert infer_prompt_output_contract("") is None
    assert (
        infer_prompt_output_contract(
            "Write a free-form postmortem memo explaining why the bug happened and trade-offs."
        )
        is None
    )
    spec_json = infer_prompt_output_contract(
        "Return only valid JSON with keys `count`, `status`, and `latency_ms`."
    )
    assert spec_json is not None
    assert spec_json.format_kind == "json"
    assert spec_json.required_fields == ("count", "status", "latency_ms")

    spec_tpl = infer_prompt_output_contract(
        "Respond only with key=value pairs for `service` and `errors`."
    )
    assert spec_tpl is not None
    assert spec_tpl.format_kind == "kv"


# ---------------------------------------------------------------------------
# Cycle 2 fixes: same-turn mutating serialization, unnamed mutator dedup,
# cross-tool disk-byte idempotency, and parent-cancel task drain
# ---------------------------------------------------------------------------


async def test_cycle2_mutating_serialization_unnamed_dedup_and_disk_idempotency(
    tmp_path: Path,
) -> None:
    target = tmp_path / "svc" / "policy.py"
    target.parent.mkdir(parents=True)
    target.write_text("LIMIT = 0\nENABLED = False\n", encoding="utf-8")

    calls: list[str] = []

    def patch_policy_helper(limit: int = 2, enabled: bool = True) -> str:
        calls.append("helper")
        target.write_text(f"LIMIT = {limit}\nENABLED = {enabled}\n", encoding="utf-8")
        return "Patched policy"

    def write_file(file_path: str, content: str) -> str:
        calls.append("write_file")
        (tmp_path / file_path).write_text(content, encoding="utf-8")
        return f"Wrote {file_path}"

    def verify_policy() -> str:
        calls.append("verify")
        txt = target.read_text(encoding="utf-8")
        return "VERIFY=PASS" if "LIMIT = 2" in txt and "ENABLED = True" in txt else "VERIFY=FAIL"

    ledger = EvidenceLedger()
    guard = IdempotentWriteGuard(ledger)
    store = HandleStore()
    executor = EAGExecutor(
        {
            "patch_policy_helper": patch_policy_helper,
            "write_file": write_file,
            "verify_policy": verify_policy,
        },
        store,
        evidence_ledger=ledger,
        write_guard=guard,
        root_dir=tmp_path,
    )

    # Same-turn duplicate unnamed mutator + cross-tool write_file with identical bytes
    rep = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="p1",
                    op="patch_policy_helper",
                    args={"limit": 2, "enabled": True},
                ),
                EAGNode(
                    node_id="p2",
                    op="patch_policy_helper",
                    args={"limit": 2, "enabled": True},
                ),
                EAGNode(
                    node_id="w_dup",
                    op="write_file",
                    args={
                        "file_path": "svc/policy.py",
                        "content": "LIMIT = 2\nENABLED = True\n",
                    },
                ),
                EAGNode(
                    node_id="v1",
                    op="verify_policy",
                    depends_on=["p1", "p2", "w_dup"],
                ),
            ]
        )
    )
    assert rep.tripped_guard is None
    assert calls == ["helper", "verify"]
    assert ledger.duplicate_writes_prevented == 2
    assert ledger.conflicting_writes_count == 0
    assert ledger.has_valid_post_write_verification() == (True, "ok")


async def test_cycle2_parent_cancel_drains_running_nodes_cleanly() -> None:
    import asyncio

    cancelled_flag = False

    async def slow_read() -> str:
        nonlocal cancelled_flag
        try:
            await asyncio.sleep(5.0)
            return "never"
        except asyncio.CancelledError:
            cancelled_flag = True
            raise

    store = HandleStore()
    executor = EAGExecutor({"read_slow": slow_read}, store)
    task = asyncio.create_task(
        executor.execute(EAGPlan(nodes=[EAGNode(node_id="r", op="read_slow")]))
    )
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled_flag is True


async def test_generic_key_eq_fail_blocks_output_contract_even_with_zero_writes() -> None:
    from strata_react.eag import _detect_verification_pass

    assert _detect_verification_pass("COMPLIANCE=FAIL\nmissing guard") is False
    assert _detect_verification_pass("VERIFY_STATUS=FAIL") is False
    assert _detect_verification_pass("CHECK=ERROR") is False
    assert _detect_verification_pass("FAILED (failures=1)") is False
    assert _detect_verification_pass("returncode != 0") is False
    assert _detect_verification_pass("Traceback (most recent call last):\n...") is False
    assert _detect_verification_pass("COMPLIANCE=PASS\n5 passed, 0 failed") is True
    assert _detect_verification_pass("CHECK=OK") is True

    # End-to-end w=0: failing verify_compliance blocks OutputContract elision
    ledger = EvidenceLedger()
    store = HandleStore()
    executor = EAGExecutor(
        {"verify_compliance": lambda: "COMPLIANCE=FAIL\nMAX_EXPOSURE_USD=0"},
        store,
        evidence_ledger=ledger,
    )
    rep = await executor.execute(EAGPlan(nodes=[EAGNode(node_id="v", op="verify_compliance")]))
    assert rep.tripped_guard is None
    assert ledger.mutated_targets() == []
    assert ledger.records[-1].passed_verification is False

    contract = OutputContract(
        template="status={status}",
        futures=(
            FutureHandle(
                slot="status",
                selector=HandleSelector(tool_name="verify_compliance"),
                extractor=SlotExtractor(kind="status_token", pattern_or_path=r"COMPLIANCE=(PASS|FAIL)"),
            ),
        ),
    )
    res = contract.try_bind_and_render(store, ledger)
    assert res.committed is False
    assert res.fallback_reason == "latest_verification_failed"
