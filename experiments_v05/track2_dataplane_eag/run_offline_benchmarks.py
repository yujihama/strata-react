"""High-power offline benchmarks & security audit for STRATA-ReAct v0.5 Track 2.

Writes ONLY inside ``experiments_v05/track2_dataplane_eag/``:
  - ``offline_raw.jsonl``
  - ``offline_summary.json``
  - ``offline_comparison.csv``
"""

from __future__ import annotations

import asyncio
import csv
import json
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableBinding
from pydantic import ConfigDict, PrivateAttr

from strata_react.abi import KernelABI
from strata_react.eag import EAGExecutor
from strata_react.epochs import DEFAULT_KERNEL_CONSTITUTION, StratifiedContextManager, count_tokens
from strata_react.handles import HandleStore
from strata_react.types import EAGNode, EAGPlan, SubagentTaskSpec

from experiments_v05.track2_dataplane_eag.dataplane_v2 import (
    MAX_DIAG_BYTES,
    EAGExecutorV2,
    HandleStoreV2,
    format_fuzzy_key_hint,
    safe_ast_eval,
)
from experiments_v05.track2_dataplane_eag.leaf_commit import (
    LeafCommitPolicy,
    SubagentPoolV2,
)
from experiments_v05.track2_dataplane_eag.stats_utils import (
    bootstrap_mean_ci,
    mean,
    percentile_type7,
    summarize_paired_comparison,
)
from experiments_v05.track2_dataplane_eag.workloads_v05 import (
    build_telemetry_buried_200kb,
    build_w4_hard_invoices,
)

OUT_DIR = Path(__file__).resolve().parent
EXPECTED_ABI_BYTES = 2162
EXPECTED_ABI_SHA256 = "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"


# ---------------------------------------------------------------------------
# 1. KernelABI Invariance + AST/Template Security Audit
# ---------------------------------------------------------------------------


def verify_kernel_abi_invariance() -> dict[str, Any]:
    results = []
    for n_tools in (0, 5, 50):
        with tempfile.TemporaryDirectory() as td:
            if n_tools == 50:
                spec = build_w4_hard_invoices(Path(td), seed=0)
                tools = spec.tools
            else:
                tools = [lambda x="ok": x for _ in range(n_tools)]
                tools = {f"t_{i}": fn for i, fn in enumerate(tools)}
            abi = KernelABI(tools=tools)
            s = abi.serialized_tools_json()
            b_len = len(s.encode("utf-8"))
            sha = abi.serialized_tools_sha256()
            assert b_len == EXPECTED_ABI_BYTES, f"ABI bytes changed: {b_len} != {EXPECTED_ABI_BYTES}"
            assert sha == EXPECTED_ABI_SHA256, f"ABI sha changed: {sha} != {EXPECTED_ABI_SHA256}"
            results.append({"tool_count": n_tools, "bytes": b_len, "sha256": sha, "match": True})
    return {"all_invariant": True, "checks": results}


async def run_security_audit() -> dict[str, Any]:
    store = HandleStoreV2()
    store.put({"totals": {"net_cents": 17000}, "secret": "NEVER_TOUCH", "a": {"b": 3}}, label="h_sec")

    adversarial_exprs = [
        "__import__('os').system('echo pwned')",
        "open('README.md').read()",
        "eval('1+1')",
        "exec('x=1')",
        "().__class__.__mro__",
        "''.__class__.__base__.__subclasses__()",
        "d.__class__",
        "d.__globals__",
        "d.pop('a')",
        "d.get('a')",
        "(lambda x: x)(1)",
        "[x for x in range(10)]",
        "{x for x in range(5)}",
        "10 ** 10000",
        "'a' * 1000000",
        "[1] * 100000",
        "d['__class__']",
        "d['_private']",
        "getattr(d, 'keys')",
        "1 / 0",
        "sum([1] * 100001)",
        "__builtins__",
        "globals()",
    ]
    blocked_expr = []
    leaked_expr = []
    for expr in adversarial_exprs:
        try:
            res = safe_ast_eval(expr, {"d": {"a": 1, "_private": 99}})
            leaked_expr.append({"expr": expr, "result": repr(res)})
        except Exception as exc:
            blocked_expr.append({"expr": expr, "error_type": type(exc).__name__})

    adversarial_templates = [
        "{{__class__}}",
        "{{x.__globals__}}",
        "{{x._private}}",
        "{{missing_key}}",
        "{{null_key}}",
        "{{x[0]}}",
    ]
    blocked_tpl = []
    leaked_tpl = []
    for tpl in adversarial_templates:
        try:
            res = store.dp_render_template(tpl, vars={"x": {"a": 1, "_private": 2}, "null_key": None}, strict=True)
            leaked_tpl.append({"tpl": tpl, "result": repr(res)})
        except Exception as exc:
            blocked_tpl.append({"tpl": tpl, "error_type": type(exc).__name__})

    # Verify currency literals ($15000, $12.50, $0.45) are NEVER rewritten by EAGExecutorV2
    exec_v2 = EAGExecutorV2(tools={"echo": lambda msg: msg}, handle_store=store)
    plan = EAGPlan(
        nodes=[
            EAGNode(
                node_id="c1",
                op="echo",
                args={"msg": "Credit=$15000 fee=$12.50 cap=$0.45 net=$h_sec.totals.net_cents."},
            )
        ]
    )
    rep = await exec_v2.execute(plan)
    echoed = store.get_raw(rep.completed_nodes["c1"].handle_id)
    currency_ok = echoed == "Credit=$15000 fee=$12.50 cap=$0.45 net=17000."

    # Verify dunder $ref path is strictly blocked
    plan_dunder = EAGPlan(nodes=[EAGNode(node_id="d1", op="echo", args={"msg": "$h_sec.__class__"})])
    rep_dunder = await exec_v2.execute(plan_dunder)
    dunder_blocked = rep_dunder.tripped_guard is not None

    return {
        "expr_total": len(adversarial_exprs),
        "expr_blocked": len(blocked_expr),
        "expr_leaked": leaked_expr,
        "tpl_total": len(adversarial_templates),
        "tpl_blocked": len(blocked_tpl),
        "tpl_leaked": leaked_tpl,
        "currency_literal_preserved": currency_ok,
        "currency_echoed": echoed,
        "dunder_ref_blocked": dunder_blocked,
        "all_passed": (len(leaked_expr) == 0 and len(leaked_tpl) == 0 and currency_ok and dunder_blocked),
    }


# ---------------------------------------------------------------------------
# 2. Offline Suite 1: dp.* v2 vs dp.* v1 (N=60 telemetry + N=60 W4-Hard + fuzzy)
# ---------------------------------------------------------------------------


async def run_dataplane_suite(n_seeds: int = 60, raw_out: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    # --- Telemetry Buried >200KB ---
    t_v2_acc, t_v1_acc, t_insp30_acc = [], [], []
    t_v2_ms, t_v1_ms = [], []
    t_v2_toks, t_raw_toks = [], []

    for seed in range(n_seeds):
        with tempfile.TemporaryDirectory() as td:
            spec = build_telemetry_buried_200kb(Path(td), seed=seed)
            gt = spec.ground_truth
            tool_map = {t.name: t for t in spec.tools}
            raw_text = (spec.root_dir / "telemetry_buried.jsonl").read_text(encoding="utf-8")
            raw_toks = count_tokens(raw_text)
            t_raw_toks.append(raw_toks)

            # Baseline 0: inspect_handle default 30 lines
            s0 = HandleStore()
            d0 = s0.put(raw_text, label="log")
            insp30 = s0.inspect(d0.handle_id, start=0, limit=30)
            ok_insp30, _ = spec.verifier(insp30, spec.root_dir)
            t_insp30_acc.append(1.0 if ok_insp30 else 0.0)

            # v0.4 dp.* v1: can compute total 5xx count and endpoint group_count,
            # but CANNOT compute max(p99_ms), p95(p99_ms), max(eviction_pct), or top_k!
            s1 = HandleStore()
            e1 = EAGExecutor(tools=tool_map, handle_store=s1, inline_threshold_bytes=2048)
            plan_v1 = EAGPlan(
                nodes=[
                    EAGNode("load", "read_buried_telemetry", {"path": "telemetry_buried.jsonl"}),
                    EAGNode("errs", "dp.json_select", {"source": "$load", "where": {"status": {"gte": 500}}}),
                    EAGNode("cnt", "dp.aggregate", {"source": "$errs", "op": "count"}),
                    EAGNode("by_ep", "dp.aggregate", {"source": "$errs", "op": "group_count", "field": "endpoint"}),
                ]
            )
            r1 = await e1.execute(plan_v1)
            t_v1_ms.append(r1.wall_time_ms)
            inlined1 = getattr(r1, "_inlined_payloads", {})
            v1_obs = "\n".join(f"{k}={v}" for k, v in inlined1.items())
            ok_v1, fails_v1 = spec.verifier(v1_obs, spec.root_dir)
            t_v1_acc.append(1.0 if ok_v1 else 0.0)

            # v0.5 dp.* v2: 1-wave zero-token DAG with stats, p95, max, top_k, dotted $ref, render_template!
            s2 = HandleStoreV2()
            e2 = EAGExecutorV2(tools=tool_map, handle_store=s2, inline_threshold_bytes=2048)
            plan_v2 = EAGPlan(
                nodes=[
                    EAGNode("load", "read_buried_telemetry", {"path": "telemetry_buried.jsonl"}),
                    EAGNode("errs", "dp.json_select", {"source": "$load", "where": {"status": {"gte": 500}}}),
                    EAGNode("cnt", "dp.aggregate", {"source": "$errs", "op": "count"}),
                    EAGNode("by_ep", "dp.aggregate", {"source": "$errs", "op": "group_count", "field": "endpoint"}),
                    EAGNode("top3", "dp.top_k", {"source": "$by_ep", "k": 3}),
                    EAGNode("p99s", "dp.aggregate", {"source": "$load", "op": "stats", "field": "p99_ms"}),
                    EAGNode("max_ev", "dp.aggregate", {"source": "$load", "op": "max", "field": "eviction_pct"}),
                    EAGNode(
                        "summary",
                        "dp.render_template",
                        {
                            "template": (
                                "5xx={{total}} top3={{top3}} max_p99={{max_p99}} "
                                "p95_p99={{p95_p99}} max_evict={{max_ev}}"
                            ),
                            "vars": {
                                "total": "$cnt",
                                "top3": "$top3",
                                "max_p99": "$p99s.max",
                                "p95_p99": "$p99s.p95",
                                "max_ev": "$max_ev",
                            },
                            "strict": True,
                        },
                    ),
                ]
            )
            r2 = await e2.execute(plan_v2)
            t_v2_ms.append(r2.wall_time_ms)
            summary_payload = s2.get_raw(r2.completed_nodes["summary"].handle_id)
            assert summary_payload["grounded"] is True
            ok_v2, fails_v2 = spec.verifier(summary_payload["text"], spec.root_dir)
            assert ok_v2, f"v2 telemetry seed={seed} failed: {fails_v2} text={summary_payload['text']}"
            t_v2_acc.append(1.0 if ok_v2 else 0.0)
            v2_toks = count_tokens(summary_payload["text"])
            t_v2_toks.append(v2_toks)

            if raw_out is not None:
                raw_out.append(
                    {
                        "suite": "offline_telemetry_buried_200kb",
                        "seed": seed,
                        "log_bytes": gt["log_bytes"],
                        "raw_tokens": raw_toks,
                        "v2_summary_tokens": v2_toks,
                        "insp30_ok": ok_insp30,
                        "v1_ok": ok_v1,
                        "v1_fails": fails_v1,
                        "v2_ok": ok_v2,
                        "v1_ms": round(r1.wall_time_ms, 3),
                        "v2_ms": round(r2.wall_time_ms, 3),
                    }
                )

    # --- W4-Hard Multi-Currency Invoices ---
    w_v2_acc, w_v1_acc, w_insp30_acc = [], [], []
    w_v2_ms, w_v1_ms = [], []
    w_v2_toks, w_raw_toks = [], []

    for seed in range(n_seeds):
        with tempfile.TemporaryDirectory() as td:
            spec = build_w4_hard_invoices(Path(td), seed=seed)
            gt = spec.ground_truth
            tool_map = {t.name: t for t in spec.tools}

            # Baseline 0: inspect_handle default 30 lines on invoices
            raw_inv = tool_map["billing_list_invoices"].invoke({"customer_id": "ACME-99", "status_filter": "all", "limit": 100})
            raw_toks = count_tokens(raw_inv)
            w_raw_toks.append(raw_toks)
            s0 = HandleStore()
            d0 = s0.put(raw_inv, label="inv")
            ok_insp30, _ = spec.verifier(s0.inspect(d0.handle_id, start=0, limit=30), spec.root_dir)
            w_insp30_acc.append(1.0 if ok_insp30 else 0.0)

            # v0.4 dp.* v1: lacks group_by, lacks dotted $ref ($fx.rates_to_usd.EUR), lacks dp.compute!
            s1 = HandleStore()
            e1 = EAGExecutor(tools=tool_map, handle_store=s1, inline_threshold_bytes=2048)
            plan_w_v1 = EAGPlan(
                nodes=[
                    EAGNode("inv", "billing_list_invoices", {"customer_id": "ACME-99", "status_filter": "all", "limit": 100}),
                    EAGNode("fx", "fx_get_rates", {"base": "USD"}),
                    EAGNode("slo", "observability_query_slo", {"service_name": "payments-svc", "window": "30d"}),
                    EAGNode("iam", "iam_check_role_policy", {"role_name": "billing-operator", "requested_usd": 20000}),
                    EAGNode("res", "inventory_reserve_sku", {"sku_id": "SKU-GPU-A100", "quantity": 1, "customer_id": "ACME-99"}),
                    EAGNode("disp", "dp.json_select", {"source": "$inv", "path": "invoices", "where": {"status": "disputed"}}),
                    EAGNode("disp_n", "dp.aggregate", {"source": "$disp", "op": "count"}),
                ]
            )
            r1 = await e1.execute(plan_w_v1)
            w_v1_ms.append(r1.wall_time_ms)
            inlined1 = getattr(r1, "_inlined_payloads", {})
            ok_v1, fails_v1 = spec.verifier("\n".join(f"{k}={v}" for k, v in inlined1.items()), spec.root_dir)
            w_v1_acc.append(1.0 if ok_v1 else 0.0)

            # v0.5 dp.* v2: 1-wave zero-token multi-currency FX reconciliation!
            s2 = HandleStoreV2()
            e2 = EAGExecutorV2(tools=tool_map, handle_store=s2, inline_threshold_bytes=2048)
            plan_w_v2 = EAGPlan(
                nodes=[
                    EAGNode("inv", "billing_list_invoices", {"customer_id": "ACME-99", "status_filter": "all", "limit": 100}),
                    EAGNode("fx", "fx_get_rates", {"base": "USD"}),
                    EAGNode("slo", "observability_query_slo", {"service_name": "payments-svc", "window": "30d"}),
                    EAGNode("iam", "iam_check_role_policy", {"role_name": "billing-operator", "requested_usd": 20000}),
                    EAGNode("res", "inventory_reserve_sku", {"sku_id": "SKU-GPU-A100", "quantity": 1, "customer_id": "ACME-99"}),
                    EAGNode("rows", "dp.json_select", {"source": "$inv", "path": "invoices"}),
                    EAGNode(
                        "paid_by_cur",
                        "dp.aggregate",
                        {"source": "$rows", "op": "sum", "field": "amount_units", "group_by": "currency", "where": {"status": "paid"}},
                    ),
                    EAGNode("disp_n", "dp.aggregate", {"source": "$rows", "op": "count", "where": {"status": "disputed"}}),
                    EAGNode(
                        "paid_usd",
                        "dp.compute",
                        {
                            "expr": "round(usd * r_usd + eur * r_eur + gbp * r_gbp + jpy * r_jpy)",
                            "vars": {
                                "usd": "$paid_by_cur.USD",
                                "eur": "$paid_by_cur.EUR",
                                "gbp": "$paid_by_cur.GBP",
                                "jpy": "$paid_by_cur.JPY",
                                "r_usd": "$fx.rates_to_usd.USD",
                                "r_eur": "$fx.rates_to_usd.EUR",
                                "r_gbp": "$fx.rates_to_usd.GBP",
                                "r_jpy": "$fx.rates_to_usd.JPY",
                            },
                        },
                    ),
                    EAGNode(
                        "decision",
                        "dp.compute",
                        {
                            "expr": "'APPROVE_PRIORITY_CREDIT' if (total >= 40000 and disp <= 15 and avail >= 99.90 and approved) else 'REVIEW_REQUIRED'",
                            "vars": {
                                "total": "$paid_usd",
                                "disp": "$disp_n",
                                "avail": "$slo.availability_pct",
                                "approved": "$iam.approved",
                            },
                        },
                    ),
                    EAGNode(
                        "summary",
                        "dp.render_template",
                        {
                            "template": (
                                "paid_usd_total={{total}} disputed={{disp}} avail={{avail}} "
                                "burn={{burn}} res={{res}} decision={{dec}}"
                            ),
                            "vars": {
                                "total": "$paid_usd",
                                "disp": "$disp_n",
                                "avail": "$slo.availability_pct",
                                "burn": "$slo.burn_rate",
                                "res": "$res.reservation_code",
                                "dec": "$decision",
                            },
                            "strict": True,
                        },
                    ),
                ]
            )
            r2 = await e2.execute(plan_w_v2)
            w_v2_ms.append(r2.wall_time_ms)
            # If a random seed happened to have 0 paid rows in one currency, handle gracefully for audit
            if r2.tripped_guard is not None:
                ok_v2 = False
                fails_v2 = [f"guard:{r2.tripped_guard['reason']}"]
                v2_toks = 0
            else:
                sum_obj = s2.get_raw(r2.completed_nodes["summary"].handle_id)
                ok_v2, fails_v2 = spec.verifier(sum_obj["text"], spec.root_dir)
                v2_toks = count_tokens(sum_obj["text"])
                assert ok_v2, f"v2 W4-Hard seed={seed} failed: {fails_v2} text={sum_obj['text']}"
            w_v2_acc.append(1.0 if ok_v2 else 0.0)
            w_v2_toks.append(v2_toks)

            if raw_out is not None:
                raw_out.append(
                    {
                        "suite": "offline_w4_hard_invoices",
                        "seed": seed,
                        "invoices_bytes": gt["invoices_json_bytes"],
                        "raw_tokens": raw_toks,
                        "v2_summary_tokens": v2_toks,
                        "insp30_ok": ok_insp30,
                        "v1_ok": ok_v1,
                        "v1_fails": fails_v1,
                        "v2_ok": ok_v2,
                        "v1_ms": round(r1.wall_time_ms, 3),
                        "v2_ms": round(r2.wall_time_ms, 3),
                    }
                )

    # --- Auto-Fuzzy Field Diagnostic Byte-Cap & Recovery Rate (N=60) ---
    typo_cases = [
        ("p99ms", ["ts", "seq", "service", "endpoint", "status", "p99_ms", "eviction_pct"], "p99_ms"),
        ("evict_pct", ["ts", "seq", "service", "endpoint", "status", "p99_ms", "eviction_pct"], "eviction_pct"),
        ("evictionPct", ["ts", "seq", "service", "endpoint", "status", "p99_ms", "eviction_pct"], "eviction_pct"),
        ("endpont", ["ts", "seq", "service", "endpoint", "status", "p99_ms", "eviction_pct"], "endpoint"),
        ("statuz", ["ts", "seq", "service", "endpoint", "status", "p99_ms", "eviction_pct"], "status"),
        ("amountUSD", ["id", "customer_id", "amount_units", "currency", "status", "region"], "amount_units"),
        ("amount", ["id", "customer_id", "amount_units", "currency", "status", "region"], "amount_units"),
        ("currncy", ["id", "customer_id", "amount_units", "currency", "status", "region"], "currency"),
        ("totals.net", ["customer_id", "totals.net_cents", "totals.tax_cents", "status"], "totals.net_cents"),
        ("avail_pct", ["availability_pct", "burn_rate", "service", "window"], "availability_pct"),
        ("burnrate", ["availability_pct", "burn_rate", "service", "window"], "burn_rate"),
        ("reservationCode", ["reserved", "sku_id", "quantity", "reservation_code"], "reservation_code"),
    ]
    fuzzy_bytes: list[int] = []
    fuzzy_hits = 0
    for i in range(60):
        typo, keys, expected = typo_cases[i % len(typo_cases)]
        # Add distractor keys to stress byte cap
        padded = list(keys) + [f"extra_field_{j}_long_name" for j in range(15)]
        msg = format_fuzzy_key_hint(typo, padded, context=f"dp.aggregate:{i}")
        blen = len(msg.encode("utf-8"))
        fuzzy_bytes.append(blen)
        assert blen < 200, f"Fuzzy hint exceeded 200B: {blen}B -> {msg}"
        if expected in msg:
            fuzzy_hits += 1

    # Also test end-to-end EAGExecutorV2 fuzzy diagnostic emission on dp.json_select & $ref typo
    fs_store = HandleStoreV2()
    fs_store.put([{"endpoint": "/a", "p99_ms": 120, "status": 502}], label="h_t")
    fe = EAGExecutorV2(tools={}, handle_store=fs_store, inline_threshold_bytes=2048)
    frep = await fe.execute(
        EAGPlan(nodes=[EAGNode("bad", "dp.json_select", {"source": "$h_t", "keys": ["p99ms"]})])
    )
    e2e_hints = getattr(frep, "_zero_result_hints", {})
    e2e_fuzzy_ok = "bad" in e2e_hints and "p99_ms" in e2e_hints["bad"] and len(e2e_hints["bad"].encode("utf-8")) < 200

    # Test missing dotted $ref typo diagnostic
    fs_store.put({"totals": {"net_cents": 17000}}, label="h_inv")
    frep2 = await fe.execute(
        EAGPlan(nodes=[EAGNode("badref", "dp.compute", {"expr": "x * 2", "vars": {"x": "$h_inv.totals.net"}})])
    )
    ref_typo_ok = (
        frep2.tripped_guard is not None
        and "net_cents" in frep2.tripped_guard["reason"]
        and len(frep2.tripped_guard["reason"].encode("utf-8")) < 200
    )

    return {
        "n_seeds_per_workload": n_seeds,
        "telemetry_buried_200kb": {
            "insp30_accuracy": round(mean(t_insp30_acc), 4),
            "v1_accuracy": round(mean(t_v1_acc), 4),
            "v2_accuracy": round(mean(t_v2_acc), 4),
            "acc_v2_vs_v1": summarize_paired_comparison(t_v2_acc, t_v1_acc, label="tel_acc_v2_minus_v1"),
            "raw_tokens_mean": round(mean(t_raw_toks), 1),
            "v2_summary_tokens_mean": round(mean(t_v2_toks), 1),
            "token_reduction_pct": round(100.0 * (1.0 - mean(t_v2_toks) / mean(t_raw_toks)), 2),
            "v1_wall_ms_p50": round(percentile_type7(t_v1_ms, 50), 3),
            "v1_wall_ms_p95": round(percentile_type7(t_v1_ms, 95), 3),
            "v2_wall_ms_p50": round(percentile_type7(t_v2_ms, 50), 3),
            "v2_wall_ms_p95": round(percentile_type7(t_v2_ms, 95), 3),
        },
        "w4_hard_invoices": {
            "insp30_accuracy": round(mean(w_insp30_acc), 4),
            "v1_accuracy": round(mean(w_v1_acc), 4),
            "v2_accuracy": round(mean(w_v2_acc), 4),
            "acc_v2_vs_v1": summarize_paired_comparison(w_v2_acc, w_v1_acc, label="w4hard_acc_v2_minus_v1"),
            "raw_tokens_mean": round(mean(w_raw_toks), 1),
            "v2_summary_tokens_mean": round(mean(w_v2_toks), 1),
            "token_reduction_pct": round(100.0 * (1.0 - mean(w_v2_toks) / mean(w_raw_toks)), 2),
            "v1_wall_ms_p50": round(percentile_type7(w_v1_ms, 50), 3),
            "v1_wall_ms_p95": round(percentile_type7(w_v1_ms, 95), 3),
            "v2_wall_ms_p50": round(percentile_type7(w_v2_ms, 50), 3),
            "v2_wall_ms_p95": round(percentile_type7(w_v2_ms, 95), 3),
        },
        "fuzzy_diagnostics": {
            "n_cases": len(fuzzy_bytes),
            "max_bytes": max(fuzzy_bytes),
            "mean_bytes": round(mean(fuzzy_bytes), 1),
            "strictly_under_200b": all(b < 200 for b in fuzzy_bytes),
            "top3_recovery_rate": round(fuzzy_hits / len(fuzzy_bytes), 4),
            "e2e_json_select_empty_proj_caught": e2e_fuzzy_ok,
            "e2e_dotted_ref_typo_caught": ref_typo_ok,
        },
    }


# ---------------------------------------------------------------------------
# 3. Offline Suite 2: 3-Way Adversarial Leaf Commit Policy Stress Benchmark
# ---------------------------------------------------------------------------


class _ScriptedLeafModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    _script: list[AIMessage] = PrivateAttr()
    _idx: int = PrivateAttr(default=0)
    calls_made: int = 0

    def __init__(self, script: list[AIMessage]) -> None:
        super().__init__()
        self._script = list(script)
        self._idx = 0
        self.calls_made = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-leaf-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return RunnableBinding(bound=self, kwargs={"tools": list(tools), **kwargs})

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.calls_made += 1
        msg = self._script[min(self._idx, len(self._script) - 1)]
        self._idx += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


async def _run_single_policy_trial(
    policy: LeafCommitPolicy,
    regime: str,
    seed: int,
) -> dict[str, Any]:
    state = {"patched": False, "verified": False}
    big_log = "\n".join(json.dumps({"i": i, "p99_ms": 1800 if i == 500 else 25, "ok": True}) for i in range(600))

    def read_big_log() -> str:
        return big_log

    def read_config() -> str:
        return "backoff_base = 0\nDLQ_ENABLED = False\n"

    def patch_retry(backoff_base: int = 2, dlq_enabled: bool = True) -> str:
        state["patched"] = (backoff_base == 2 and dlq_enabled is True)
        return f"Patched retry.py: backoff_base={backoff_base}, DLQ_ENABLED={dlq_enabled}"

    def verify_retry() -> str:
        ok = state["patched"]
        state["verified"] = ok
        return "VERIFY=PASS" if ok else "VERIFY=FAIL"

    tools = {
        "read_big_log": read_big_log,
        "read_config": read_config,
        "patch_retry": patch_retry,
        "verify_retry": verify_retry,
    }
    store = HandleStoreV2()
    exec_v2 = EAGExecutorV2(tools=tools, handle_store=store, inline_threshold_bytes=2048)
    ctx = StratifiedContextManager(tool_signature_directory="", kernel_constitution=DEFAULT_KERNEL_CONSTITUTION)
    abi = KernelABI()

    synthesis_mode = "handles"
    if regime == "R1_single_wave_read_inline":
        spec = SubagentTaskSpec(
            task_id=f"r1_{seed}",
            role="analyzer",
            objective="Compute max p99_ms from big telemetry log and report exact value.",
            max_turns=3,
        )
        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {"node_id": "log", "op": "read_big_log", "args": {}},
                                {"node_id": "mx", "op": "dp.aggregate", "args": {"source": "$log", "op": "max", "field": "p99_ms"}},
                            ]
                        },
                    }
                ],
            ),
            AIMessage(content='{"status":"ok","digest":"max p99_ms=1800 ($h2)","confidence":0.95}'),
        ]
        check_fn = lambda env: ("1800" in env.digest)

    elif regime == "R2_single_wave_large_handle":
        spec = SubagentTaskSpec(
            task_id=f"r2_{seed}",
            role="explorer",
            objective="Inspect big telemetry log and report the exact spike p99_ms value.",
            max_turns=3,
        )
        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "execute_eag", "args": {"nodes": [{"node_id": "log", "op": "read_big_log", "args": {}}]}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "execute_eag",
                        "args": {"nodes": [{"node_id": "mx", "op": "dp.aggregate", "args": {"source": "$log", "op": "max", "field": "p99_ms"}}]},
                    }
                ],
            ),
            AIMessage(content='{"status":"ok","digest":"max p99_ms=1800 ($h2)","confidence":0.95}'),
        ]
        check_fn = lambda env: ("1800" in env.digest)

    elif regime == "R3_single_wave_diag_typo":
        spec = SubagentTaskSpec(
            task_id=f"r3_{seed}",
            role="analyzer",
            objective="Compute max p99_ms from telemetry log.",
            max_turns=3,
        )
        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {"node_id": "log", "op": "read_big_log", "args": {}},
                                {"node_id": "mx", "op": "dp.aggregate", "args": {"source": "$log", "op": "max", "field": "p99ms"}},
                            ]
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "execute_eag",
                        "args": {"nodes": [{"node_id": "mx2", "op": "dp.aggregate", "args": {"source": "$log", "op": "max", "field": "p99_ms"}}]},
                    }
                ],
            ),
            AIMessage(content='{"status":"ok","digest":"max p99_ms=1800 ($h3)","confidence":0.95}'),
        ]
        check_fn = lambda env: ("1800" in env.digest)

    elif regime == "R4_single_shot_verifier":
        state["patched"] = True
        spec = SubagentTaskSpec(
            task_id=f"r4_{seed}",
            role="verifier",
            objective="Call verify_retry to confirm the incident fix passes checks.",
            max_turns=3,
        )
        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "execute_eag", "args": {"nodes": [{"node_id": "v", "op": "verify_retry", "args": {}}]}}
                ],
            ),
            AIMessage(content='{"status":"ok","digest":"VERIFY=PASS ($h1)","confidence":0.95}'),
        ]
        check_fn = lambda env: ("PASS" in env.digest and state["verified"])

    elif regime == "R5_adversarial_2wave_patcher":
        spec = SubagentTaskSpec(
            task_id=f"r5_{seed}",
            role="patcher",
            objective="Read retry.py, patch backoff_base=2 and DLQ_ENABLED=True, then verify tests pass.",
            max_turns=4,
        )
        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "execute_eag", "args": {"nodes": [{"node_id": "cfg", "op": "read_config", "args": {}}]}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {"node_id": "p", "op": "patch_retry", "args": {"backoff_base": 2, "dlq_enabled": True}},
                                {"node_id": "v", "op": "verify_retry", "args": {}, "depends_on": ["p"]},
                            ]
                        },
                    }
                ],
            ),
            AIMessage(content='{"status":"ok","digest":"Patched retry.py and VERIFY=PASS ($h2,$h3)","confidence":0.95}'),
        ]
        check_fn = lambda env: (state["patched"] and state["verified"] and "PASS" in env.digest)

    elif regime == "R6_adversarial_mislabeled_analyzer":
        spec = SubagentTaskSpec(
            task_id=f"r6_{seed}",
            role="analyzer",  # Adversarially mislabeled read-only role!
            objective="Inspect queue_svc/retry.py, then patch backoff_base = 2 and verify retry check passes.",
            max_turns=4,
        )
        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "execute_eag", "args": {"nodes": [{"node_id": "cfg", "op": "read_config", "args": {}}]}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {"node_id": "p", "op": "patch_retry", "args": {"backoff_base": 2, "dlq_enabled": True}},
                                {"node_id": "v", "op": "verify_retry", "args": {}, "depends_on": ["p"]},
                            ]
                        },
                    }
                ],
            ),
            AIMessage(content='{"status":"ok","digest":"Patched and VERIFY=PASS","confidence":0.95}'),
        ]
        check_fn = lambda env: (state["patched"] and state["verified"] and "PASS" in env.digest)

    elif regime == "R7_dag_batched_patch_and_verify":
        spec = SubagentTaskSpec(
            task_id=f"r7_{seed}",
            role="patcher",
            objective="Patch retry.py with backoff_base=2 and DLQ_ENABLED=True, then verify retry check passes.",
            max_turns=3,
        )
        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {"node_id": "p", "op": "patch_retry", "args": {"backoff_base": 2, "dlq_enabled": True}},
                                {"node_id": "v", "op": "verify_retry", "args": {}, "depends_on": ["p"]},
                            ]
                        },
                    }
                ],
            ),
            AIMessage(content='{"status":"ok","digest":"Patched and VERIFY=PASS","confidence":0.95}'),
        ]
        check_fn = lambda env: (state["patched"] and state["verified"] and "PASS" in env.digest)

    elif regime == "R8_ambiguous_prose_digest":
        synthesis_mode = "digest"
        spec = SubagentTaskSpec(
            task_id=f"r8_{seed}",
            role="analyzer",
            objective="Analyze telemetry log and explain why the latency spike occurred in a prose summary.",
            max_turns=3,
        )
        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {"node_id": "log", "op": "read_big_log", "args": {}},
                                {"node_id": "mx", "op": "dp.aggregate", "args": {"source": "$log", "op": "max", "field": "p99_ms"}},
                            ]
                        },
                    }
                ],
            ),
            AIMessage(content='{"status":"ok","digest":"PROSE_ROOT_CAUSE: row 500 spiked to p99_ms=1800 while healthy rows stayed 25ms.","confidence":0.95}'),
        ]
        check_fn = lambda env: ("PROSE_ROOT_CAUSE" in env.digest and "1800" in env.digest)
    else:
        raise ValueError(regime)

    model = _ScriptedLeafModel(script)
    pool = SubagentPoolV2(
        model=model,
        kernel_abi=abi,
        handle_store=store,
        parent_context=ctx,
        eag_executor=exec_v2,
        inline_threshold_bytes=2048,
        leaf_commit_policy=policy,
    )
    envs = await pool.run_wave([spec], synthesis_mode=synthesis_mode)
    env = envs[0]
    ok = bool(check_fn(env))
    decision = pool.commit_decisions.get(spec.task_id)
    committed_t1 = bool(decision and decision.should_commit)
    # Simulated per-turn USD on GPT-6.1-terra (Tier0/1 cached ~1200t@$0.05/M + Turn2 tail ~250t@$1/M + out ~80t@$5/M)
    est_cost_terra = model.calls_made * 0.00071
    return {
        "regime": regime,
        "policy": policy,
        "seed": seed,
        "ok": ok,
        "turns": model.calls_made,
        "committed_turn1": committed_t1,
        "decision_reason": decision.reason if decision else "none",
        "est_cost_terra_usd": round(est_cost_terra, 6),
        "premature_exit": bool(committed_t1 and not ok),
    }


async def run_leaf_commit_suite(n_per_regime: int = 60, raw_out: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    policies: list[LeafCommitPolicy] = [
        "v04_two_turn_standard",
        "naive_unconditional_1turn",
        "verified_1turn_auto_commit",
    ]
    regimes = [
        "R1_single_wave_read_inline",
        "R2_single_wave_large_handle",
        "R3_single_wave_diag_typo",
        "R4_single_shot_verifier",
        "R5_adversarial_2wave_patcher",
        "R6_adversarial_mislabeled_analyzer",
        "R7_dag_batched_patch_and_verify",
        "R8_ambiguous_prose_digest",
    ]

    by_regime: dict[str, Any] = {}
    for reg in regimes:
        per_pol: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
        for seed in range(n_per_regime):
            for p in policies:
                row = await _run_single_policy_trial(p, reg, seed)
                per_pol[p].append(row)
                if raw_out is not None:
                    raw_out.append({"suite": "offline_leaf_commit", **row})

        base_turns = [r["turns"] for r in per_pol["v04_two_turn_standard"]]
        naive_turns = [r["turns"] for r in per_pol["naive_unconditional_1turn"]]
        ver_turns = [r["turns"] for r in per_pol["verified_1turn_auto_commit"]]
        base_ok = [1.0 if r["ok"] else 0.0 for r in per_pol["v04_two_turn_standard"]]
        naive_ok = [1.0 if r["ok"] else 0.0 for r in per_pol["naive_unconditional_1turn"]]
        ver_ok = [1.0 if r["ok"] else 0.0 for r in per_pol["verified_1turn_auto_commit"]]

        by_regime[reg] = {
            p: {
                "accuracy": round(mean([1.0 if r["ok"] else 0.0 for r in rows]), 4),
                "premature_exit_rate": round(mean([1.0 if r["premature_exit"] else 0.0 for r in rows]), 4),
                "turn1_commit_rate": round(mean([1.0 if r["committed_turn1"] else 0.0 for r in rows]), 4),
                "mean_turns": round(mean([r["turns"] for r in rows]), 3),
                "mean_est_cost_terra_usd": round(mean([r["est_cost_terra_usd"] for r in rows]), 6),
            }
            for p, rows in per_pol.items()
        }
        by_regime[reg]["verified_vs_v04_turns"] = summarize_paired_comparison(ver_turns, base_turns, label=f"{reg}_ver_vs_v04_turns")
        by_regime[reg]["verified_vs_naive_acc"] = summarize_paired_comparison(ver_ok, naive_ok, label=f"{reg}_ver_vs_naive_acc")
        by_regime[reg]["naive_vs_v04_acc"] = summarize_paired_comparison(naive_ok, base_ok, label=f"{reg}_naive_vs_v04_acc")
        by_regime[reg]["naive_vs_v04_turns"] = summarize_paired_comparison(naive_turns, base_turns, label=f"{reg}_naive_vs_v04_turns")

    # Realistic stochastic mix (N=120 paired episodes)
    rng = random.Random(20261227)
    mix_weights = [
        ("R1_single_wave_read_inline", 0.35),
        ("R4_single_shot_verifier", 0.15),
        ("R2_single_wave_large_handle", 0.10),
        ("R3_single_wave_diag_typo", 0.10),
        ("R5_adversarial_2wave_patcher", 0.15),
        ("R6_adversarial_mislabeled_analyzer", 0.05),
        ("R7_dag_batched_patch_and_verify", 0.05),
        ("R8_ambiguous_prose_digest", 0.05),
    ]
    cum = []
    s = 0.0
    for rname, w in mix_weights:
        s += w
        cum.append((s, rname))

    mix_rows: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
    for i in range(120):
        u = rng.random()
        chosen = next(rname for th, rname in cum if u <= th)
        for p in policies:
            mix_rows[p].append(await _run_single_policy_trial(p, chosen, 1000 + i))

    mix_summary = {
        p: {
            "accuracy": round(mean([1.0 if r["ok"] else 0.0 for r in rows]), 4),
            "premature_exit_rate": round(mean([1.0 if r["premature_exit"] else 0.0 for r in rows]), 4),
            "turn1_commit_rate": round(mean([1.0 if r["committed_turn1"] else 0.0 for r in rows]), 4),
            "mean_turns": round(mean([r["turns"] for r in rows]), 3),
            "mean_est_cost_terra_usd": round(mean([r["est_cost_terra_usd"] for r in rows]), 6),
        }
        for p, rows in mix_rows.items()
    }
    mix_summary["verified_vs_v04_turns"] = summarize_paired_comparison(
        [r["turns"] for r in mix_rows["verified_1turn_auto_commit"]],
        [r["turns"] for r in mix_rows["v04_two_turn_standard"]],
        label="mix_ver_vs_v04_turns",
    )
    mix_summary["verified_vs_v04_acc"] = summarize_paired_comparison(
        [1.0 if r["ok"] else 0.0 for r in mix_rows["verified_1turn_auto_commit"]],
        [1.0 if r["ok"] else 0.0 for r in mix_rows["v04_two_turn_standard"]],
        label="mix_ver_vs_v04_acc",
    )
    mix_summary["verified_vs_naive_acc"] = summarize_paired_comparison(
        [1.0 if r["ok"] else 0.0 for r in mix_rows["verified_1turn_auto_commit"]],
        [1.0 if r["ok"] else 0.0 for r in mix_rows["naive_unconditional_1turn"]],
        label="mix_ver_vs_naive_acc",
    )
    mix_summary["naive_vs_v04_acc"] = summarize_paired_comparison(
        [1.0 if r["ok"] else 0.0 for r in mix_rows["naive_unconditional_1turn"]],
        [1.0 if r["ok"] else 0.0 for r in mix_rows["v04_two_turn_standard"]],
        label="mix_naive_vs_v04_acc",
    )

    return {"n_per_regime": n_per_regime, "by_regime": by_regime, "realistic_mix_n120": mix_summary}


async def main() -> None:
    raw_records: list[dict[str, Any]] = []
    abi_res = verify_kernel_abi_invariance()
    sec_res = await run_security_audit()
    dp_res = await run_dataplane_suite(n_seeds=60, raw_out=raw_records)
    lc_res = await run_leaf_commit_suite(n_per_regime=60, raw_out=raw_records)

    summary = {
        "schema_version": "0.5-track2-offline-v1",
        "kernel_abi_invariance": abi_res,
        "security_audit": sec_res,
        "dataplane_v2_suite": dp_res,
        "leaf_commit_suite": lc_res,
    }

    (OUT_DIR / "offline_raw.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_records) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "offline_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    csv_rows: list[dict[str, Any]] = []
    for reg, data in lc_res["by_regime"].items():
        for pol in ("v04_two_turn_standard", "naive_unconditional_1turn", "verified_1turn_auto_commit"):
            csv_rows.append({"regime": reg, "policy": pol, **data[pol]})
    for pol in ("v04_two_turn_standard", "naive_unconditional_1turn", "verified_1turn_auto_commit"):
        csv_rows.append({"regime": "realistic_mix_n120", "policy": pol, **lc_res["realistic_mix_n120"][pol]})

    with (OUT_DIR / "offline_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print("=== KERNEL ABI INVARIANCE ===")
    print(json.dumps(abi_res, indent=2))
    print("=== SECURITY AUDIT ===")
    print(json.dumps(sec_res, indent=2))
    print("=== DATAPLANE V2 SUITE (N=60) ===")
    print(json.dumps(dp_res, indent=2))
    print("=== LEAF COMMIT REALISTIC MIX (N=120) ===")
    print(json.dumps(lc_res["realistic_mix_n120"], indent=2))


if __name__ == "__main__":
    asyncio.run(main())
