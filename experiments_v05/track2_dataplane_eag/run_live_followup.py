"""Targeted follow-up live experiments isolating 3 diagnostic questions from primary run.

Keeps primary ``live_raw.jsonl`` / ``live_summary.json`` 100% untouched.
Writes strictly to ``live_followup_raw.jsonl`` and ``live_followup_summary.json``.
Hard budget cap ensures ``primary_spend + followup_spend <= $0.40`` (well below $0.45).
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from benchmarks.live_models import (
    LiveDirectOpenAIChatModel,
    LiveOpenRouterChatModel,
    LiveTraceRecorder,
    _sanitize_error_text,
)
from benchmarks.run_live_experiments import _content_to_str
from strata_react.abi import KernelABI
from strata_react.eag import EAGExecutor
from strata_react.epochs import DEFAULT_KERNEL_CONSTITUTION, StratifiedContextManager
from strata_react.handles import HandleStore
from strata_react.swarm_runtime import parse_eag_plan, render_eag_observation
from strata_react.types import SubagentTaskSpec

from experiments_v05.track2_dataplane_eag.dataplane_v2 import EAGExecutorV2, HandleStoreV2
from experiments_v05.track2_dataplane_eag.leaf_commit import LeafCommitPolicy, SubagentPoolV2
from experiments_v05.track2_dataplane_eag.run_live_experiments import (
    CONSTITUTION_V2,
    EXPECTED_ABI_BYTES,
    EXPECTED_ABI_SHA256,
    _extract_final_text,
    _physics_profile,
)
from experiments_v05.track2_dataplane_eag.stats_utils import mean, summarize_paired_comparison
from experiments_v05.track2_dataplane_eag.workloads_v05 import (
    build_telemetry_buried_200kb,
    build_w4_hard_invoices,
)

warnings.filterwarnings("ignore", message=".*is in beta.*")

OUT_DIR = Path(__file__).resolve().parent
FOLLOWUP_RAW = OUT_DIR / "live_followup_raw.jsonl"
FOLLOWUP_SUMMARY = OUT_DIR / "live_followup_summary.json"


async def _run_b1_with_catalog(
    *,
    run_id: str,
    pair_id: str,
    provider: str,
    model_name: str,
    policy: LeafCommitPolicy,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        tel_spec = build_telemetry_buried_200kb(Path(td), seed=seed)
        gt = tel_spec.ground_truth
        tools = list(tel_spec.tools)
        abi = KernelABI(tools=tools)
        store = HandleStoreV2()
        cat = store.put(abi.build_full_catalog_payload(), kind="json", uri="catalog://tools", label="h_tool_catalog")
        store._register_label_alias("h_tool_catalog", cat.handle_id)
        executor = EAGExecutorV2(tools={t.name: t for t in tools}, handle_store=store, inline_threshold_bytes=2048)

        sig_dir = abi.compile_static_signature_directory(max_desc_chars=48, include_constraints=True)
        ctx = StratifiedContextManager(tool_signature_directory=sig_dir, kernel_constitution=CONSTITUTION_V2)

        spec = SubagentTaskSpec(
            task_id=f"c_b1_{run_id}",
            role="analyzer",
            objective=(
                "In ONE execute_eag wave, read `telemetry_buried.jsonl` via `read_buried_telemetry` (node n1), "
                "run `dp.aggregate(source='$n1', op='stats', field='p99_ms')` (node n2) and "
                "`dp.aggregate(source='$n1', op='max', field='eviction_pct')` (node n3), and report exact "
                "max p99_ms, p95 p99_ms, and max eviction_pct."
            ),
            max_turns=3,
        )
        check = lambda env: (
            str(gt["max_p99_ms"]) in env.digest.replace(",", "")
            and str(gt["max_eviction_pct"]) in env.digest.replace(",", "")
            and str(int(round(gt["p95_p99_ms"]))) in env.digest.replace(",", "")
        )

        recorder = LiveTraceRecorder(
            label=run_id,
            provider=provider,
            model_name=model_name,
            physics_profile_name=_physics_profile(provider, model_name),
        )
        model = LiveDirectOpenAIChatModel(
            model_name=model_name, recorder=recorder, max_completion_tokens=1024, reasoning_effort="none"
        )
        pool = SubagentPoolV2(
            model=model,
            kernel_abi=abi,
            handle_store=store,
            parent_context=ctx,
            eag_executor=executor,
            inline_threshold_bytes=2048,
            leaf_commit_policy=policy,
            max_digest_tokens=160,
        )
        err_msg = ""
        try:
            envs = await pool.run_wave([spec], synthesis_mode="handles")
            env = envs[0]
            ok = bool(check(env))
            dec = pool.commit_decisions.get(spec.task_id)
            t1 = bool(dec and dec.should_commit)
            rsn = dec.reason if dec else "none"
            excerpt = env.digest[:200].replace("\n", " ")
        except Exception as exc:
            err_msg = _sanitize_error_text(f"{type(exc).__name__}: {exc}")
            ok, t1, rsn, excerpt = False, False, "exception", ""

        agg = recorder.aggregate()
        return {
            "followup": "C1_b1_catalog_clean",
            "run_id": run_id,
            "pair_id": pair_id,
            "provider": provider,
            "model_name": model_name,
            "policy": policy,
            "seed": seed,
            "success": ok,
            "turns": agg["call_count"],
            "committed_turn1": t1,
            "premature_exit": bool(t1 and not ok),
            "decision_reason": rsn,
            "cost_usd": agg["cost_usd"],
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "http_400": "400" in err_msg,
            "error": err_msg,
            "excerpt": excerpt,
        }


async def _run_exp_a_followup(
    *,
    followup_kind: str,
    run_id: str,
    pair_id: str,
    provider: str,
    model_name: str,
    workload_kind: str,
    seed: int,
    arm: str,
    max_turns: int,
    max_out_tokens: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        spec = build_w4_hard_invoices(Path(td), seed=seed) if workload_kind == "w4_hard" else build_telemetry_buried_200kb(Path(td), seed=seed)
        abi = KernelABI(tools=spec.tools)
        assert len(abi.serialized_tools_json().encode("utf-8")) == EXPECTED_ABI_BYTES
        assert abi.serialized_tools_sha256() == EXPECTED_ABI_SHA256
        tool_map = {t.name: t for t in spec.tools}
        if arm == "v04_dp_v1":
            store: HandleStore = HandleStore()
            executor: EAGExecutor = EAGExecutor(tools=tool_map, handle_store=store, inline_threshold_bytes=2048)
            cons = DEFAULT_KERNEL_CONSTITUTION
        else:
            store = HandleStoreV2()
            executor = EAGExecutorV2(tools=tool_map, handle_store=store, inline_threshold_bytes=2048)
            cons = CONSTITUTION_V2
        cat = store.put(abi.build_full_catalog_payload(), kind="json", uri="catalog://tools", label="h_tool_catalog")
        store._register_label_alias("h_tool_catalog", cat.handle_id)

        sig_dir = abi.compile_static_signature_directory(max_desc_chars=48, include_constraints=True)
        ctx = StratifiedContextManager(tool_signature_directory=sig_dir, kernel_constitution=cons, shared_project_digest="(Full JSON schemas in $h_tool_catalog)")
        hist: list[Any] = [HumanMessage(content=spec.user_prompt)]
        ctx.append_tier2(hist[0])

        recorder = LiveTraceRecorder(
            label=run_id,
            provider=provider,
            model_name=model_name,
            physics_profile_name=_physics_profile(provider, model_name),
        )
        if provider == "openai_direct":
            model: Any = LiveDirectOpenAIChatModel(model_name=model_name, recorder=recorder, max_completion_tokens=max_out_tokens, reasoning_effort="none")
        else:
            model = LiveOpenRouterChatModel(model_name=model_name, recorder=recorder, max_tokens=max_out_tokens)
        bound = model.bind_tools(list(abi.tools))

        err_msg = ""
        try:
            for turn in range(1, max_turns + 1):
                msgs = ctx.build_messages(include_cache_control=False)
                resp = await bound.ainvoke(msgs, config={"configurable": {"strata_agent_id": "root", "strata_wave_id": f"t{turn}", "strata_turn": turn}})
                if not isinstance(resp, AIMessage):
                    resp = AIMessage(content=_content_to_str(resp))
                ctx.append_tier2(resp)
                hist.append(resp)
                tcs = list(getattr(resp, "tool_calls", None) or [])
                if not tcs:
                    break
                for tc_idx, tc in enumerate(tcs):
                    tc_id = str(tc.get("id") or f"call_{turn}_{tc_idx}")
                    tc_name = str(tc.get("name") or "")
                    tc_args = tc.get("args") or {}
                    if isinstance(tc_args, str):
                        try:
                            tc_args = json.loads(tc_args)
                        except json.JSONDecodeError:
                            tc_args = {}
                    if tc_name == "execute_eag":
                        try:
                            report = await executor.execute(parse_eag_plan(tc_args))
                            obs = render_eag_observation(report, enable_handles=True)
                        except Exception as exc:
                            obs = f"ERROR: execute_eag failed: {type(exc).__name__}: {exc}"
                    elif tc_name == "inspect_handle":
                        try:
                            obs = store.inspect(str(tc_args.get("handle_id", "")), query=tc_args.get("query") or None, start=int(tc_args.get("start", 0)), limit=int(tc_args.get("limit", 30)))
                        except Exception as exc:
                            obs = f"ERROR: inspect_handle failed: {type(exc).__name__}: {exc}"
                    else:
                        obs = f"ERROR: unknown tool {tc_name!r}"
                    tm = ToolMessage(content=obs, name=tc_name, tool_call_id=tc_id)
                    ctx.append_tier2(tm)
                    hist.append(tm)
            final_text = _extract_final_text(hist)
            ok, failures = spec.verifier(final_text, spec.root_dir)
        except Exception as exc:
            err_msg = _sanitize_error_text(f"{type(exc).__name__}: {exc}")
            ok, failures, final_text = False, [f"exception:{err_msg[:120]}"], ""

        agg = recorder.aggregate()
        return {
            "followup": followup_kind,
            "run_id": run_id,
            "pair_id": pair_id,
            "provider": provider,
            "model_name": model_name,
            "workload": workload_kind,
            "arm": arm,
            "seed": seed,
            "max_turns": max_turns,
            "max_out_tokens": max_out_tokens,
            "success": bool(ok),
            "failures": failures,
            "turns": agg["call_count"],
            "cost_usd": agg["cost_usd"],
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "http_400": "400" in err_msg,
            "error": err_msg,
            "excerpt": final_text[:220].replace("\n", " "),
        }


async def main() -> None:
    if FOLLOWUP_RAW.is_file():
        FOLLOWUP_RAW.unlink()

    primary_sum = json.loads((OUT_DIR / "live_summary.json").read_text(encoding="utf-8"))
    primary_cost = float(primary_sum["total_cost_usd"])
    hard_total_cap = 0.40
    remaining = max(0.0, hard_total_cap - primary_cost)
    print(f"Primary cost=${primary_cost:.4f}; remaining budget headroom to ${hard_total_cap:.2f}=${remaining:.4f}")

    records: list[dict[str, Any]] = []
    spent = 0.0

    def _log(rec: dict[str, Any]) -> None:
        nonlocal spent
        spent += rec["cost_usd"]
        records.append(rec)
        with FOLLOWUP_RAW.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"[{'PASS' if rec['success'] else 'FAIL'}] {rec['run_id']} | turns={rec['turns']} "
            f"cost=${rec['cost_usd']:.5f} (total=${primary_cost + spent:.4f}) wall={rec['wall_ms']:.0f}ms"
            + (f" t1={rec['committed_turn1']} rsn={rec['decision_reason']}" if "committed_turn1" in rec else f" fails={rec.get('failures')}")
        )

    # C1: Clean B1 read/analyze with $h_tool_catalog registered (AB/BA paired, terra x3 + luna x2)
    c1_jobs = []
    for i in range(3):
        order = ("v04_two_turn_standard", "verified_1turn_auto_commit") if i % 2 == 0 else ("verified_1turn_auto_commit", "v04_two_turn_standard")
        for pol in order:
            c1_jobs.append(("openai_direct", "gpt-6.1-terra", f"terra|p{i}|s{i}", pol, i))
    for i in range(2):
        order = ("verified_1turn_auto_commit", "v04_two_turn_standard") if i % 2 == 0 else ("v04_two_turn_standard", "verified_1turn_auto_commit")
        for pol in order:
            c1_jobs.append(("openai_direct", "gpt-6-luna", f"luna|p{i}|s{i}", pol, i))
    for prov, mn, pid, pol, seed in c1_jobs:
        if primary_cost + spent >= hard_total_cap:
            break
        _log(await _run_b1_with_catalog(run_id=f"C1|{pid}|{pol}", pair_id=pid, provider=prov, model_name=mn, policy=pol, seed=seed))

    # C2: gpt-6-luna w4_hard max_turns=12 (AB/BA, 2 pairs)
    for i, order in enumerate((("v04_dp_v1", "v05_dp_v2"), ("v05_dp_v2", "v04_dp_v1"))):
        for arm in order:
            if primary_cost + spent >= hard_total_cap:
                break
            _log(
                await _run_exp_a_followup(
                    followup_kind="C2_luna_w4hard_mt12",
                    run_id=f"C2|luna|w4_hard|p{i}|{arm}",
                    pair_id=f"luna|w4_hard|p{i}",
                    provider="openai_direct",
                    model_name="gpt-6-luna",
                    workload_kind="w4_hard",
                    seed=i,
                    arm=arm,
                    max_turns=12,
                    max_out_tokens=2048,
                )
            )

    # C3: qwen/qwen3.6-flash telemetry_buried with max_tokens=4096 (1 AB pair)
    for arm in ("v04_dp_v1", "v05_dp_v2"):
        if primary_cost + spent >= hard_total_cap:
            break
        _log(
            await _run_exp_a_followup(
                followup_kind="C3_qwen_tel_mt10_4096",
                run_id=f"C3|qwen|tel|p0|{arm}",
                pair_id="qwen|tel|p0",
                provider="openrouter",
                model_name="qwen/qwen3.6-flash",
                workload_kind="telemetry_buried",
                seed=0,
                arm=arm,
                max_turns=10,
                max_out_tokens=4096,
            )
        )

    # Summarize C1
    c1_rows = [r for r in records if r["followup"] == "C1_b1_catalog_clean"]
    c1_pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for r in c1_rows:
        c1_pairs.setdefault(r["pair_id"], {})[r["policy"]] = r
    comp_c1 = [p for p in c1_pairs.values() if "v04_two_turn_standard" in p and "verified_1turn_auto_commit" in p]
    c1_summary = {
        "n_pairs": len(comp_c1),
        "v04_acc": round(mean([1.0 if p["v04_two_turn_standard"]["success"] else 0.0 for p in comp_c1]), 4),
        "verified_acc": round(mean([1.0 if p["verified_1turn_auto_commit"]["success"] else 0.0 for p in comp_c1]), 4),
        "verified_t1_commit_rate": round(mean([1.0 if p["verified_1turn_auto_commit"]["committed_turn1"] else 0.0 for p in comp_c1]), 4),
        "verified_premature_exit_rate": round(mean([1.0 if p["verified_1turn_auto_commit"]["premature_exit"] else 0.0 for p in comp_c1]), 4),
        "turns_verified_vs_v04": summarize_paired_comparison(
            [p["verified_1turn_auto_commit"]["turns"] for p in comp_c1],
            [p["v04_two_turn_standard"]["turns"] for p in comp_c1],
            label="c1_turns_ver_vs_v04",
        ),
        "cost_verified_vs_v04": summarize_paired_comparison(
            [p["verified_1turn_auto_commit"]["cost_usd"] for p in comp_c1],
            [p["v04_two_turn_standard"]["cost_usd"] for p in comp_c1],
            label="c1_cost_ver_vs_v04",
        ),
        "wall_verified_vs_v04": summarize_paired_comparison(
            [p["verified_1turn_auto_commit"]["wall_ms"] for p in comp_c1],
            [p["v04_two_turn_standard"]["wall_ms"] for p in comp_c1],
            label="c1_wall_ver_vs_v04",
        ),
    }

    summary = {
        "primary_cost_usd": round(primary_cost, 6),
        "followup_cost_usd": round(spent, 6),
        "combined_total_cost_usd": round(primary_cost + spent, 6),
        "http_400_total": sum(1 for r in records if r["http_400"]),
        "c1_b1_catalog_clean": c1_summary,
        "c2_luna_w4hard_mt12": [r for r in records if r["followup"] == "C2_luna_w4hard_mt12"],
        "c3_qwen_tel_mt10_4096": [r for r in records if r["followup"] == "C3_qwen_tel_mt10_4096"],
    }
    FOLLOWUP_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== FOLLOWUP SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
