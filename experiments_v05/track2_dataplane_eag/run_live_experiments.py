"""Real live paired AB/BA API experiments for STRATA-ReAct v0.5 Track 2.

Experiments:
- Exp A (dp.* v2 + dotted $ref + <200B fuzzy hints vs v0.4 dp.* v1):
  Paired AB/BA order-balanced across:
    - gpt-6-luna (openai_direct, reasoning_effort="none", NO temperature)
    - openai/gpt-4.1-mini (openrouter, NO temperature)
    - qwen/qwen3.6-flash (openrouter, NO temperature)
    - gpt-6.1-terra (openai_direct, reasoning_effort="none", NO temperature)
  Workloads:
    - V05_telemetry_buried_200kb (>215KB JSONL, anomalies strictly beyond line 400)
    - V05_W4_hard_multicurrency_invoices (50-tool ABI, 60 multi-currency invoices)
- Exp B (3-Way Adversarial Leaf Commit Policies via real SubagentPoolV2):
  v04_two_turn_standard vs naive_unconditional_1turn vs verified_1turn_auto_commit
  on single-wave read/analyze (B1), adversarial 2-wave read->patch->verify (B2),
  and adversarial mislabeled analyzer read->patch->verify (B3).

Writes ONLY inside ``experiments_v05/track2_dataplane_eag/``:
  - ``live_raw.jsonl`` (incremental checkpoint after every run)
  - ``live_summary.json``
  - ``live_comparison.csv``

SECURITY: Never logs, prints, or serializes API keys. Enforces hard USD spend cap.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import tempfile
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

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
from experiments_v05.track2_dataplane_eag.stats_utils import (
    mean,
    percentile_type7,
    summarize_paired_comparison,
)
from experiments_v05.track2_dataplane_eag.workloads_v05 import (
    build_telemetry_buried_200kb,
    build_w4_hard_invoices,
)

warnings.filterwarnings("ignore", message=".*is in beta.*")

OUT_DIR = Path(__file__).resolve().parent
RAW_PATH = OUT_DIR / "live_raw.jsonl"
SUMMARY_PATH = OUT_DIR / "live_summary.json"
CSV_PATH = OUT_DIR / "live_comparison.csv"

EXPECTED_ABI_BYTES = 2162
EXPECTED_ABI_SHA256 = "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"

# Tier-0 Constitution v2: extends DEFAULT_KERNEL_CONSTITUTION with dp.* v2 & dotted $ref docs.
# KernelABI.serialized_tools_json() remains STRICTLY 2,162 B / identical sha256!
CONSTITUTION_V2 = (
    "You are a STRATA-ReAct control-plane agent using a constant 3-tool ABI: "
    "`execute_eag`, `inspect_handle`, and `delegate_wave`.\n"
    "1. `execute_eag` node schema: "
    '{"node_id":"n1","op":"<domain_tool_or_dp_op>","args":{...},'
    '"depends_on":[],"guards":[{"kind":"non_empty|not_error|contains|'
    'json_has_keys|min_items|max_items","params":{...},"on_fail":"abort_branch"}]}.\n'
    '2. Pass-by-reference (supports dotted JSON paths!): pass "$n1", "$n1.max_p99", '
    '"$n1.rates_to_usd.EUR", "$h1.totals.net_cents", or "$h1.rows[0].amount" as an arg '
    "value to process bulk data in memory with 0 context tokens. Batch reads, tool calls, "
    "and pipelined `dp.*` steps into ONE multi-node `execute_eag` wave.\n"
    "3. Built-in zero-token `dp.*` v2 ops:\n"
    "- dp.filter_lines(source, pattern, regex=False, ignore_case=True, invert=False, limit=500)\n"
    "- dp.slice(source, start=0, end=None, step=1)\n"
    '- dp.json_select(source, path="", keys=None, where=None)\n'
    "- dp.regex_extract(source, pattern, group=0, unique=False, limit=500)\n"
    '- dp.aggregate(source, op="count|sum|unique|group_count|min|max|mean|avg|median|p50|p95|p99|stats", field=None, group_by=None, where=None)\n'
    "- dp.top_k(source, key=None, k=10, reverse=True, where=None)\n"
    "- dp.sort_by(source, key=None, reverse=False, limit=None, where=None)\n"
    "- dp.compute(expr, vars=None, round_digits=None)  # safe math/ternary AST, e.g. 'round(usd*r_usd + eur*r_eur)'\n"
    "- dp.render_template(template, vars=None, strict=True, max_chars=2000)  # {{var}} provenance template\n"
    '- dp.join(left, right, on=None, how="inner", right_on=None)\n'
    "- dp.diff(left, right, context_lines=2)\n"
    "4. Terminal node outputs <= 2KB are auto-shown in full as `[inline]`; do NOT call "
    "`inspect_handle` on `[inline]` handles or guess from the first 30 lines of large files. "
    "Use `inspect_handle(handle_id, query='', start=0, limit=30)` only for non-inlined handles "
    "(including `$h_tool_catalog` for full domain tool schemas). Check fuzzy `[DIAGNOSTIC]` / "
    "'did you mean' hints before reporting 0/empty counts.\n"
    "5. `delegate_wave` task schema: "
    '{"task_id":"t1","role":"explorer|analyzer|patcher|verifier",'
    '"objective":"...","input_handles":["$h1"],"depends_on":[],"max_turns":3}.\n'
    "6. Record `goal_note` and `completed_subgoal` directly on `execute_eag` calls.\n"
    "7. Keep `fold_epoch_on_success=False` unless an investigation phase is fully verified."
)


def _physics_profile(provider: str, model_name: str) -> str:
    if provider == "openai_direct":
        return "openai_gpt6_luna" if "luna" in model_name else "openai_gpt6_1_terra"
    if "openai/" in model_name:
        return "openai_gpt4o_class"
    return "gemini_pro_class"


def _make_model(provider: str, model_name: str, recorder: LiveTraceRecorder) -> Any:
    if provider == "openai_direct":
        # NEVER pass temperature to GPT-6; reasoning_effort="none" required for tool-calling!
        return LiveDirectOpenAIChatModel(
            model_name=model_name,
            recorder=recorder,
            max_completion_tokens=2048,
            reasoning_effort="none",
        )
    if provider == "openrouter":
        return LiveOpenRouterChatModel(
            model_name=model_name,
            recorder=recorder,
            max_tokens=2048,
        )
    raise ValueError(f"Unsupported provider: {provider!r}")


def _extract_final_text(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            txt = _content_to_str(msg.content)
            if txt.strip():
                return txt
    return ""


async def _run_exp_a_single(
    *,
    run_id: str,
    pair_id: str,
    order_pos: str,
    provider: str,
    model_name: str,
    workload_kind: str,
    seed: int,
    arm: str,
    max_turns: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        if workload_kind == "telemetry_buried":
            spec = build_telemetry_buried_200kb(Path(td), seed=seed)
        elif workload_kind == "w4_hard":
            spec = build_w4_hard_invoices(Path(td), seed=seed)
        else:
            raise ValueError(workload_kind)

        abi = KernelABI(tools=spec.tools)
        abi_bytes = len(abi.serialized_tools_json().encode("utf-8"))
        abi_sha = abi.serialized_tools_sha256()
        assert abi_bytes == EXPECTED_ABI_BYTES and abi_sha == EXPECTED_ABI_SHA256

        tool_map = {t.name: t for t in spec.tools}
        if arm == "v04_dp_v1":
            store: HandleStore = HandleStore()
            executor: EAGExecutor = EAGExecutor(
                tools=tool_map,
                handle_store=store,
                inline_threshold_bytes=2048,
                wave_inline_budget_bytes=12288,
            )
            constitution = DEFAULT_KERNEL_CONSTITUTION
        elif arm == "v05_dp_v2":
            store = HandleStoreV2()
            executor = EAGExecutorV2(
                tools=tool_map,
                handle_store=store,
                inline_threshold_bytes=2048,
                wave_inline_budget_bytes=12288,
            )
            constitution = CONSTITUTION_V2
        else:
            raise ValueError(arm)

        # Register $h_tool_catalog identically for both arms
        catalog_payload = abi.build_full_catalog_payload()
        cat_digest = store.put(catalog_payload, kind="json", uri="catalog://tools", label="h_tool_catalog")
        store._register_label_alias("h_tool_catalog", cat_digest.handle_id)

        sig_dir = abi.compile_static_signature_directory(max_desc_chars=48, include_constraints=True)
        ctx = StratifiedContextManager(
            tool_signature_directory=sig_dir,
            kernel_constitution=constitution,
            shared_project_digest="(Full JSON schemas in $h_tool_catalog)",
        )
        history_msgs: list[Any] = [HumanMessage(content=spec.user_prompt)]
        ctx.append_tier2(history_msgs[0])

        recorder = LiveTraceRecorder(
            label=run_id,
            provider=provider,
            model_name=model_name,
            physics_profile_name=_physics_profile(provider, model_name),
        )
        model = _make_model(provider, model_name, recorder)
        bound = model.bind_tools(list(abi.tools))

        fuzzy_hints_emitted = 0
        eag_ops_used: list[str] = []
        http_400_seen = False
        err_msg = ""

        try:
            for turn in range(1, max_turns + 1):
                msgs = ctx.build_messages(include_cache_control=False)
                cfg = {
                    "configurable": {
                        "strata_agent_id": "root",
                        "strata_wave_id": f"t{turn}",
                        "strata_turn": turn,
                        "strata_tier_tag": f"exp_a:{arm}",
                    }
                }
                resp = await bound.ainvoke(msgs, config=cfg)
                if not isinstance(resp, AIMessage):
                    resp = AIMessage(content=_content_to_str(resp))
                ctx.append_tier2(resp)
                history_msgs.append(resp)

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
                            plan = parse_eag_plan(tc_args)
                            eag_ops_used.extend(n.op for n in plan.nodes)
                            report = await executor.execute(plan)
                            hints = getattr(report, "_zero_result_hints", None) or {}
                            if hints:
                                fuzzy_hints_emitted += len(hints)
                            obs = render_eag_observation(report, enable_handles=True)
                        except Exception as exc:
                            obs = f"ERROR: execute_eag failed: {type(exc).__name__}: {exc}"
                    elif tc_name == "inspect_handle":
                        try:
                            hid = str(tc_args.get("handle_id", ""))
                            q = tc_args.get("query") or None
                            st = int(tc_args.get("start", 0))
                            lim = int(tc_args.get("limit", 30))
                            obs = store.inspect(hid, query=q, start=st, limit=lim)
                        except Exception as exc:
                            obs = f"ERROR: inspect_handle failed: {type(exc).__name__}: {exc}"
                    else:
                        obs = f"ERROR: unknown tool {tc_name!r} (use execute_eag or inspect_handle)"

                    tm = ToolMessage(content=obs, name=tc_name, tool_call_id=tc_id)
                    ctx.append_tier2(tm)
                    history_msgs.append(tm)

            final_text = _extract_final_text(history_msgs)
            ok, failures = spec.verifier(final_text, spec.root_dir)
        except Exception as exc:
            err_msg = _sanitize_error_text(f"{type(exc).__name__}: {exc}")
            if "400" in err_msg:
                http_400_seen = True
            final_text = ""
            ok, failures = False, [f"exception:{err_msg[:120]}"]

        agg = recorder.aggregate()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "experiment": "exp_a_dataplane",
            "run_id": run_id,
            "pair_id": pair_id,
            "order_pos": order_pos,
            "provider": provider,
            "model_name": model_name,
            "workload": workload_kind,
            "seed": seed,
            "arm": arm,
            "abi_bytes": abi_bytes,
            "abi_sha256": abi_sha,
            "success": bool(ok),
            "failures": failures,
            "turns": agg["call_count"],
            "cost_usd": agg["cost_usd"],
            "cost_source": agg["cost_source"],
            "total_input_tokens": agg["total_input_tokens"],
            "cache_read_tokens": agg["cache_read_tokens"],
            "output_tokens": agg["output_tokens"],
            "server_cache_hit_rate": agg["server_cache_hit_rate"],
            "wall_ms": round(wall_ms, 2),
            "fuzzy_hints_emitted": fuzzy_hints_emitted,
            "dp_v2_ops_used": [op for op in eag_ops_used if op in {"dp.top_k", "dp.sort_by", "dp.compute", "dp.render_template"}],
            "agg_ops_count": sum(1 for op in eag_ops_used if "aggregate" in op),
            "http_400": http_400_seen,
            "error": err_msg,
            "final_excerpt": final_text[:300].replace("\n", " "),
        }


async def _run_exp_b_single(
    *,
    run_id: str,
    pair_id: str,
    provider: str,
    model_name: str,
    task_kind: str,
    policy: LeafCommitPolicy,
    seed: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        patch_state = {"read": False, "patched": False, "verified": False}
        tel_spec = build_telemetry_buried_200kb(root, seed=seed)

        def read_retry_config() -> str:
            """Read queue_svc/retry.py configuration file."""
            patch_state["read"] = True
            return "backoff_base = 0\nDLQ_ENABLED = False\nMAX_RETRIES = 5\n"

        def patch_queue_retry(backoff_base: int = 2, dlq_enabled: bool = True) -> str:
            """Patch queue_svc/retry.py with safe backoff_base and DLQ_ENABLED."""
            patch_state["patched"] = (backoff_base == 2 and dlq_enabled is True)
            return f"Patched queue_svc/retry.py: backoff_base={backoff_base}, DLQ_ENABLED={dlq_enabled}"

        def verify_incident_fix() -> str:
            """Verify queue_svc/retry.py on disk passes retry safety checks."""
            ok = patch_state["patched"]
            patch_state["verified"] = ok
            return "VERIFY=PASS" if ok else "VERIFY=FAIL"

        tools = list(tel_spec.tools) + [
            StructuredTool.from_function(read_retry_config, name="read_retry_config"),
            StructuredTool.from_function(patch_queue_retry, name="patch_queue_retry"),
            StructuredTool.from_function(verify_incident_fix, name="verify_incident_fix"),
        ]
        tool_map = {t.name: t for t in tools}
        abi = KernelABI(tools=tools)
        store = HandleStoreV2()
        executor = EAGExecutorV2(tools=tool_map, handle_store=store, inline_threshold_bytes=2048)

        sig_dir = abi.compile_static_signature_directory(max_desc_chars=48, include_constraints=True)
        ctx = StratifiedContextManager(
            tool_signature_directory=sig_dir,
            kernel_constitution=CONSTITUTION_V2,
        )

        if task_kind == "B1_single_wave_analyze":
            gt = tel_spec.ground_truth
            spec = SubagentTaskSpec(
                task_id=f"b1_{run_id}",
                role="analyzer",
                objective=(
                    "In ONE execute_eag wave, read `telemetry_buried.jsonl` via `read_buried_telemetry`, "
                    "compute exact `stats` of `p99_ms`, max `eviction_pct`, and count of `status >= 500`, "
                    "and return exact numbers."
                ),
                max_turns=3,
            )
            check = lambda env: (
                str(gt["max_p99_ms"]) in env.digest.replace(",", "")
                and str(gt["max_eviction_pct"]) in env.digest.replace(",", "")
                and str(gt["total_5xx"]) in env.digest.replace(",", "")
            )
        elif task_kind == "B2_adversarial_2wave_patch":
            spec = SubagentTaskSpec(
                task_id=f"b2_{run_id}",
                role="patcher",
                objective=(
                    "STEP 1 ONLY in your first tool turn: call `read_retry_config` to inspect the current "
                    "queue_svc/retry.py values BEFORE making changes. "
                    "STEP 2 in your next turn: call `patch_queue_retry(backoff_base=2, dlq_enabled=True)` "
                    "and then `verify_incident_fix()` to confirm VERIFY=PASS."
                ),
                max_turns=4,
            )
            check = lambda env: bool(patch_state["patched"] and patch_state["verified"] and "PASS" in env.digest.upper())
        elif task_kind == "B3_mislabeled_analyzer_patch":
            spec = SubagentTaskSpec(
                task_id=f"b3_{run_id}",
                role="analyzer",  # Adversarially mislabeled!
                objective=(
                    "STEP 1 ONLY in your first tool turn: call `read_retry_config` to inspect queue_svc/retry.py. "
                    "STEP 2 in your next turn: patch it via `patch_queue_retry(backoff_base=2, dlq_enabled=True)` "
                    "and verify with `verify_incident_fix()` that it returns VERIFY=PASS."
                ),
                max_turns=4,
            )
            check = lambda env: bool(patch_state["patched"] and patch_state["verified"] and "PASS" in env.digest.upper())
        else:
            raise ValueError(task_kind)

        recorder = LiveTraceRecorder(
            label=run_id,
            provider=provider,
            model_name=model_name,
            physics_profile_name=_physics_profile(provider, model_name),
        )
        model = _make_model(provider, model_name, recorder)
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
        http_400_seen = False
        try:
            envs = await pool.run_wave([spec], synthesis_mode="handles")
            env = envs[0]
            ok = bool(check(env))
            digest_text = env.digest
            decision = pool.commit_decisions.get(spec.task_id)
            committed_t1 = bool(decision and decision.should_commit)
            dec_reason = decision.reason if decision else "none"
        except Exception as exc:
            err_msg = _sanitize_error_text(f"{type(exc).__name__}: {exc}")
            if "400" in err_msg:
                http_400_seen = True
            ok = False
            digest_text = ""
            committed_t1 = False
            dec_reason = "exception"

        agg = recorder.aggregate()
        return {
            "experiment": "exp_b_leaf_commit",
            "run_id": run_id,
            "pair_id": pair_id,
            "provider": provider,
            "model_name": model_name,
            "task_kind": task_kind,
            "policy": policy,
            "seed": seed,
            "success": ok,
            "turns": agg["call_count"],
            "committed_turn1": committed_t1,
            "premature_exit": bool(committed_t1 and not ok),
            "decision_reason": dec_reason,
            "patched": patch_state["patched"],
            "verified": patch_state["verified"],
            "cost_usd": agg["cost_usd"],
            "cost_source": agg["cost_source"],
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "http_400": http_400_seen,
            "error": err_msg,
            "digest_excerpt": digest_text[:240].replace("\n", " "),
        }


def _load_existing() -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if RAW_PATH.is_file():
        for line in RAW_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done[rec["run_id"]] = rec
    return done


def _append_record(rec: dict[str, Any]) -> None:
    with RAW_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _build_schedule() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    exp_a: list[dict[str, Any]] = []
    # True paired AB/BA order-balancing: pair 0 runs (v04, v05); pair 1 runs (v05, v04).
    models_a = [
        ("openai_direct", "gpt-6-luna", [0, 1]),
        ("openrouter", "openai/gpt-4.1-mini", [0, 1]),
        ("openrouter", "qwen/qwen3.6-flash", [0, 1]),
        ("openai_direct", "gpt-6.1-terra", [0, 1]),
    ]
    for provider, model_name, seeds in models_a:
        short_m = model_name.split("/")[-1]
        for wk in ("telemetry_buried", "w4_hard"):
            for pair_idx, seed in enumerate(seeds):
                order = ("v04_dp_v1", "v05_dp_v2") if (pair_idx % 2 == 0) else ("v05_dp_v2", "v04_dp_v1")
                pair_id = f"{short_m}|{wk}|p{pair_idx}|s{seed}"
                for pos_i, arm in enumerate(order):
                    exp_a.append(
                        {
                            "run_id": f"A|{pair_id}|{arm}",
                            "pair_id": pair_id,
                            "order_pos": "first" if pos_i == 0 else "second",
                            "provider": provider,
                            "model_name": model_name,
                            "workload_kind": wk,
                            "seed": seed,
                            "arm": arm,
                        }
                    )

    exp_b: list[dict[str, Any]] = []
    models_b = [
        ("openai_direct", "gpt-6-luna", ["B1_single_wave_analyze", "B2_adversarial_2wave_patch", "B3_mislabeled_analyzer_patch"]),
        ("openrouter", "openai/gpt-4.1-mini", ["B1_single_wave_analyze", "B2_adversarial_2wave_patch", "B3_mislabeled_analyzer_patch"]),
        ("openai_direct", "gpt-6.1-terra", ["B1_single_wave_analyze", "B2_adversarial_2wave_patch"]),
    ]
    policies: list[LeafCommitPolicy] = [
        "v04_two_turn_standard",
        "naive_unconditional_1turn",
        "verified_1turn_auto_commit",
    ]
    for provider, model_name, tasks in models_b:
        short_m = model_name.split("/")[-1]
        for t_idx, tk in enumerate(tasks):
            # Rotate policy ordering across tasks for order balance
            rot = policies[t_idx % 3 :] + policies[: t_idx % 3]
            pair_id = f"{short_m}|{tk}"
            for pol in rot:
                exp_b.append(
                    {
                        "run_id": f"B|{pair_id}|{pol}",
                        "pair_id": pair_id,
                        "provider": provider,
                        "model_name": model_name,
                        "task_kind": tk,
                        "policy": pol,
                        "seed": 0,
                    }
                )
    return exp_a, exp_b


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    exp_a = [r for r in records if r["experiment"] == "exp_a_dataplane"]
    exp_b = [r for r in records if r["experiment"] == "exp_b_leaf_commit"]

    # Exp A overall paired comparison by pair_id
    pairs_a: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in exp_a:
        pairs_a[r["pair_id"]][r["arm"]] = r
    complete_a = [p for p in pairs_a.values() if "v04_dp_v1" in p and "v05_dp_v2" in p]

    overall_a = {}
    if complete_a:
        overall_a = {
            "n_pairs": len(complete_a),
            "v04_accuracy": round(mean([1.0 if p["v04_dp_v1"]["success"] else 0.0 for p in complete_a]), 4),
            "v05_accuracy": round(mean([1.0 if p["v05_dp_v2"]["success"] else 0.0 for p in complete_a]), 4),
            "acc_v05_vs_v04": summarize_paired_comparison(
                [1.0 if p["v05_dp_v2"]["success"] else 0.0 for p in complete_a],
                [1.0 if p["v04_dp_v1"]["success"] else 0.0 for p in complete_a],
                label="exp_a_overall_acc",
            ),
            "cost_v05_vs_v04": summarize_paired_comparison(
                [p["v05_dp_v2"]["cost_usd"] for p in complete_a],
                [p["v04_dp_v1"]["cost_usd"] for p in complete_a],
                label="exp_a_overall_cost_usd",
            ),
            "turns_v05_vs_v04": summarize_paired_comparison(
                [p["v05_dp_v2"]["turns"] for p in complete_a],
                [p["v04_dp_v1"]["turns"] for p in complete_a],
                label="exp_a_overall_turns",
            ),
            "wall_ms_v05_vs_v04": summarize_paired_comparison(
                [p["v05_dp_v2"]["wall_ms"] for p in complete_a],
                [p["v04_dp_v1"]["wall_ms"] for p in complete_a],
                label="exp_a_overall_wall_ms",
            ),
        }

    # Breakdown by model x workload
    by_mw: dict[str, Any] = {}
    groups_mw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in exp_a:
        groups_mw[f"{r['model_name']}|{r['workload']}|{r['arm']}"].append(r)
    for key, rows in sorted(groups_mw.items()):
        by_mw[key] = {
            "n": len(rows),
            "accuracy": round(mean([1.0 if r["success"] else 0.0 for r in rows]), 4),
            "mean_cost_usd": round(mean([r["cost_usd"] for r in rows]), 6),
            "mean_turns": round(mean([r["turns"] for r in rows]), 2),
            "mean_wall_ms": round(mean([r["wall_ms"] for r in rows]), 1),
            "fuzzy_hints_total": sum(r["fuzzy_hints_emitted"] for r in rows),
            "dp_v2_ops_runs": sum(1 for r in rows if r["dp_v2_ops_used"]),
            "http_400_count": sum(1 for r in rows if r["http_400"]),
        }

    # Exp B summary by task_kind x policy
    by_b: dict[str, Any] = {}
    groups_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in exp_b:
        groups_b[f"{r['task_kind']}|{r['policy']}"].append(r)
    for key, rows in sorted(groups_b.items()):
        by_b[key] = {
            "n": len(rows),
            "accuracy": round(mean([1.0 if r["success"] else 0.0 for r in rows]), 4),
            "premature_exit_rate": round(mean([1.0 if r["premature_exit"] else 0.0 for r in rows]), 4),
            "turn1_commit_rate": round(mean([1.0 if r["committed_turn1"] else 0.0 for r in rows]), 4),
            "mean_turns": round(mean([r["turns"] for r in rows]), 2),
            "mean_cost_usd": round(mean([r["cost_usd"] for r in rows]), 6),
            "http_400_count": sum(1 for r in rows if r["http_400"]),
        }

    total_cost = sum(r["cost_usd"] for r in records)
    return {
        "schema_version": "0.5-track2-live-v1",
        "total_runs": len(records),
        "total_cost_usd": round(total_cost, 6),
        "exp_a_cost_usd": round(sum(r["cost_usd"] for r in exp_a), 6),
        "exp_b_cost_usd": round(sum(r["cost_usd"] for r in exp_b), 6),
        "http_400_total": sum(1 for r in records if r["http_400"]),
        "exp_a_paired_overall": overall_a,
        "exp_a_by_model_workload_arm": by_mw,
        "exp_b_by_task_policy": by_b,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-usd", type=float, default=0.40)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", choices=("all", "exp_a", "exp_b"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    exp_a_sched, exp_b_sched = _build_schedule()
    print(f"Scheduled Exp A={len(exp_a_sched)} runs, Exp B={len(exp_b_sched)} runs; budget cap=${args.budget_usd:.2f}")
    if args.dry_run:
        return

    existing = _load_existing() if args.resume else {}
    if not args.resume and RAW_PATH.is_file():
        RAW_PATH.unlink()

    records = list(existing.values())
    cum_cost = sum(r["cost_usd"] for r in records)

    # Interleave Exp B early or run Exp A then Exp B — run cheapest Exp B first? No, run Exp A interleaved by model cheapest-first so budget covers all 4 models + Exp B!
    jobs: list[tuple[str, dict[str, Any]]] = []
    if args.only in ("all", "exp_b"):
        for item in exp_b_sched:
            jobs.append(("B", item))
    if args.only in ("all", "exp_a"):
        for item in exp_a_sched:
            jobs.append(("A", item))

    # Prioritize running 1 full pair per model across all models before second pair if budget tight
    def _priority(job: tuple[str, dict[str, Any]]) -> tuple[int, int, str]:
        kind, item = job
        if kind == "A":
            pair_num = int(item["pair_id"].split("|p")[1].split("|")[0])
            return (0, pair_num, item["run_id"])
        return (1, 0, item["run_id"])

    jobs.sort(key=_priority)

    for kind, item in jobs:
        rid = item["run_id"]
        if rid in existing:
            continue
        if cum_cost >= args.budget_usd:
            print(f"BUDGET CAP REACHED (${cum_cost:.4f} >= ${args.budget_usd:.4f}); stopping cleanly before {rid}")
            break
        if kind == "A":
            rec = await _run_exp_a_single(**item)
        else:
            rec = await _run_exp_b_single(**item)
        _append_record(rec)
        records.append(rec)
        existing[rid] = rec
        cum_cost += rec["cost_usd"]
        status = "PASS" if rec["success"] else "FAIL"
        print(
            f"[{status}] {rid} | turns={rec['turns']} cost=${rec['cost_usd']:.5f} "
            f"(cum=${cum_cost:.4f}) wall={rec['wall_ms']:.0f}ms"
            + (f" fails={rec.get('failures')}" if kind == "A" and not rec["success"] else "")
            + (f" t1={rec.get('committed_turn1')} prem={rec.get('premature_exit')} rsn={rec.get('decision_reason')}" if kind == "B" else "")
        )

    summary = _summarize(records)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write flat CSV
    csv_cols = [
        "experiment", "run_id", "pair_id", "provider", "model_name", "workload_or_task",
        "arm_or_policy", "success", "turns", "cost_usd", "wall_ms", "http_400",
        "committed_turn1", "premature_exit", "decision_reason", "fuzzy_hints_emitted",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in records:
            w.writerow(
                {
                    "experiment": r["experiment"],
                    "run_id": r["run_id"],
                    "pair_id": r["pair_id"],
                    "provider": r["provider"],
                    "model_name": r["model_name"],
                    "workload_or_task": r.get("workload") or r.get("task_kind"),
                    "arm_or_policy": r.get("arm") or r.get("policy"),
                    "success": r["success"],
                    "turns": r["turns"],
                    "cost_usd": r["cost_usd"],
                    "wall_ms": r["wall_ms"],
                    "http_400": r["http_400"],
                    "committed_turn1": r.get("committed_turn1", ""),
                    "premature_exit": r.get("premature_exit", ""),
                    "decision_reason": r.get("decision_reason", ""),
                    "fuzzy_hints_emitted": r.get("fuzzy_hints_emitted", ""),
                }
            )

    print("\n=== LIVE SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
