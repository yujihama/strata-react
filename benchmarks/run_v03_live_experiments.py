"""Stage 2 live 6-model empirical verification for STRATA-ReAct v0.3 (21 runs).

Executes 100% zero-workaround default `create_strata_agent(...)` v0.3 runs across
all 6 live models (`gpt-6.1-terra`, `gpt-6-luna`, `claude-sonnet-5-6`,
`claude-haiku-5-5`, `qwen/qwen3.6-flash`, `openai/gpt-4.1-mini`):
- W1_repo_bug_hunt_12hop: all 6 models (6)
- W2_log_triage_200kb: gpt-4.1-mini, gpt-6.1-terra, gpt-6-luna, claude-sonnet-5-6 (4)
- W4_enterprise_50_tools: all 6 models (6)
- W5_live_parallel_incident_4subagents: claude-sonnet-5-6, gpt-6.1-terra, gpt-6-luna (3)
- W3_epistemic_surprise_drift: claude-sonnet-5-6, gpt-6.1-terra (2)

Also records Wave-Causal `CachePhysicsEngine` predictions (plus
`anthropic_sonnet_5_6_calibrated` on Sonnet 5.6 runs), counts `[BATCH HINT:` and
`[DIAGNOSTIC:` triggers and `delegate_wave` `depends_on` usage, and computes
transparent dual scoring (`strict_task_success` & `normalized_task_success`)
without mutating `workloads.py` or any prior JSON/CSV artifact.

Usage:
    .\\.venv\\Scripts\\python.exe -m benchmarks.run_v03_live_experiments --resume
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

from deepagents.backends import FilesystemBackend
from deepagents.middleware._utils import is_anthropic_chat_model
from langchain_core.messages import AIMessage, ToolMessage

from benchmarks.live_models import (
    ANTHROPIC_PRICING_PER_M,
    GPT6_PROVIDER_PROFILES,
    OPENAI_DIRECT_PRICING_PER_M,
    LiveDirectOpenAIChatModel,
    LiveInstrumentedChatAnthropic,
    LiveOpenRouterChatModel,
    LiveTraceRecorder,
)
from benchmarks.run_live_experiments import (
    SHARED_W5_INCIDENT_RUNBOOK,
    _build_live_workload,
    _content_to_str,
    _extract_final_text,
    _sanitize_exc,
    _summarize_emergent_behavior,
)
from strata_react import create_strata_agent
from strata_react.physics import (
    CachePhysicsEngine,
    WireInvocation,
    get_provider_profile,
)

warnings.filterwarnings("ignore", message=".*is in beta.*")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
V03_SUMMARY_PATH = RESULTS_DIR / "live_v03_summary.json"
V03_CSV_PATH = RESULTS_DIR / "live_v03_comparison.csv"


def _physics_profile_for(provider: str, model_name: str) -> str:
    if provider == "anthropic":
        return "anthropic_sonnet"
    if provider == "openai_direct":
        return "openai_gpt6_luna" if model_name == "gpt-6-luna" else "openai_gpt6_1_terra"
    if "openai/" in model_name:
        return "openai_gpt4o_class"
    return "gemini_pro_class"


def _make_model(provider: str, model_name: str, recorder: LiveTraceRecorder) -> Any:
    if provider == "anthropic":
        # CRITICAL v0.3 ZERO-WORKAROUND RULE:
        return LiveInstrumentedChatAnthropic(
            model=model_name,
            recorder=recorder,
            max_tokens=4096,
            enable_top_level_cache_control=False,
            drop_bound_thinking=False,
        )
    if provider == "openai_direct":
        return LiveDirectOpenAIChatModel(
            model_name=model_name,
            recorder=recorder,
            max_completion_tokens=4096,
            reasoning_effort="none",
        )
    if provider == "openrouter":
        return LiveOpenRouterChatModel(
            model_name=model_name,
            recorder=recorder,
            max_tokens=4096,
        )
    raise ValueError(f"Unknown provider {provider!r}")


def compute_normalized_task_success(
    workload_id: str,
    final_text: str,
    strict_ok: bool,
    verification_failures: list[str],
) -> bool:
    """Transparent comma/case-normalized scorer matching #59 rules."""
    cleaned = final_text.lower().replace(",", "")
    if workload_id == "W1_repo_bug_hunt_12hop":
        pytest_ok = not any(f.startswith("pytest_failed") or f.startswith("exception:") for f in verification_failures)
        return bool(
            pytest_ok
            and "discounts.py" in cleaned
            and "apply_tiered_discount" in cleaned
            and "17000" in cleaned
            and "pass" in cleaned
        )
    if workload_id == "W4_enterprise_50_tools":
        return bool(
            "31000" in cleaned
            and "99.94" in cleaned
            and "0.42" in cleaned
            and "res-7741-ok" in cleaned
            and ("approv" in cleaned or "authoriz" in cleaned)
        )
    return bool(strict_ok)


def _extract_v03_signals(result: Any) -> dict[str, Any]:
    """Count [BATCH HINT], [DIAGNOSTIC], and delegate_wave depends_on usage."""
    batch_hints = 0
    diag_hints = 0
    depends_on_uses = 0
    delegate_tasks_with_dep = 0
    msgs = result.get("messages") or [] if isinstance(result, dict) else []
    for m in msgs:
        if isinstance(m, ToolMessage):
            txt = _content_to_str(m.content)
            if "[BATCH HINT:" in txt:
                batch_hints += txt.count("[BATCH HINT:")
            if "[DIAGNOSTIC" in txt:
                diag_hints += txt.count("[DIAGNOSTIC")
        elif isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                if tc.get("name") == "delegate_wave":
                    tasks = (tc.get("args") or {}).get("tasks") or []
                    if isinstance(tasks, list):
                        for t in tasks:
                            if isinstance(t, dict) and t.get("depends_on"):
                                depends_on_uses += 1
                                delegate_tasks_with_dep += 1
    return {
        "batch_hints_triggered": batch_hints,
        "diag_hints_triggered": diag_hints,
        "delegate_depends_on_uses": depends_on_uses,
        "delegate_tasks_with_dep": delegate_tasks_with_dep,
    }


def _compute_wave_causal_replay_check() -> dict[str, Any]:
    """Deterministic structural check verifying Wave-Causal cache visibility (#59 item 4).

    Models a cold 3-sibling `wave_1` + dependent `wave_2` verifier trace (as in W5 isolated)
    on `openai_gpt6_1_terra` to confirm intra-wave sibling writes remain invisible during
    `wave_1` (0.0% hit) and commit cleanly before `wave_2` (>90% hit).
    """
    shared_sys = ("Shared W5 base prefix block. " * 220).strip()
    tools = '[{"name":"read","args":{"path":"str"}}]'
    invs = [
        WireInvocation(tools, shared_sys, ["role=explorer"], "ok", parallel_wave_id="wave_1", agent_id="s1"),
        WireInvocation(tools, shared_sys, ["role=analyzer"], "ok", parallel_wave_id="wave_1", agent_id="s2"),
        WireInvocation(tools, shared_sys, ["role=patcher"], "ok", parallel_wave_id="wave_1", agent_id="s3"),
        WireInvocation(tools, shared_sys, ["role=verifier"], "ok", parallel_wave_id="wave_2", agent_id="s4"),
    ]
    summary = CachePhysicsEngine(
        GPT6_PROVIDER_PROFILES["openai_gpt6_1_terra"],
        strict_breakpoints=False,
    ).simulate_trace(invs)
    return {
        "note": "Deterministic structural verification of Wave-Causal write deferral (not a live API call).",
        "profile": "openai_gpt6_1_terra",
        "wave_1_sibling_hit_rates": [round(x, 6) for x in summary.per_turn_cache_hit_rates[:3]],
        "wave_2_verifier_hit_rate": round(summary.per_turn_cache_hit_rates[3], 6),
        "overall_hit_rate": round(summary.cache_hit_rate, 6),
    }


def execute_v03_experiment(
    *,
    provider: str,
    model_name: str,
    workload_id: str,
    max_turns: int = 20,
    recursion_limit: int = 44,
) -> dict[str, Any]:
    run_key = f"V03|{provider}|{model_name}|{workload_id}|strata_v03"
    phys_profile = _physics_profile_for(provider, model_name)
    recorder = LiveTraceRecorder(
        label=run_key,
        provider=provider,
        model_name=model_name,
        physics_profile_name=phys_profile,
    )

    with tempfile.TemporaryDirectory() as td:
        spec = _build_live_workload(workload_id, Path(td))
        backend = FilesystemBackend(root_dir=spec.root_dir, virtual_mode=True)
        model = _make_model(provider, model_name, recorder)
        is_anth = bool(is_anthropic_chat_model(model)) if provider == "anthropic" else False

        result: Any = None
        error_str = ""
        final_text = ""
        strict_ok = False
        failures: list[str] = []
        raw_bytes_offloaded = 0
        folds_performed = 0
        v03_flags: dict[str, Any] = {}
        strata_meta: dict[str, Any] = {}

        t0 = time.perf_counter()
        try:
            proj_digest = (
                SHARED_W5_INCIDENT_RUNBOOK
                if workload_id == "W5_live_parallel_incident_4subagents"
                else ""
            )
            # 100% DEFAULT v0.3 `create_strata_agent` settings — ZERO workarounds!
            agent = create_strata_agent(
                model=model,
                tools=spec.tools,
                backend=backend,
                project_digest=proj_digest,
                role_capsules=spec.subagent_roles or None,
                max_turns=max_turns,
                include_cache_control=(provider == "anthropic"),
                enable_epoch_folding=True,  # default when these runs were recorded
            )
            hs = getattr(agent, "strata_handle_store", None)
            ctx_mgr = getattr(agent, "strata_context", None)
            eag_exec = getattr(agent, "strata_eag_executor", None)
            todo = getattr(agent, "strata_todo_tracker", None)
            t0_text = getattr(ctx_mgr, "_tier0_text", "") if ctx_mgr is not None else ""
            # Check include_constraints signature actually emitted into Tier 0 on W4.
            has_constraints_sig = "status_filter:str[all|paid|open]" in t0_text
            v03_flags = {
                "enable_top_level_cache_control": False,
                "drop_bound_thinking": False,
                "fold_expected_remaining_turns": 6,
                "pin_initial_human_message": getattr(ctx_mgr, "pin_initial_human_message", None),
                "include_constraints": True,
                "tier0_has_enum_constraint_sig": has_constraints_sig if workload_id == "W4_enterprise_50_tools" else None,
                "min_tier2_tokens_for_auto_fold": getattr(ctx_mgr, "min_tier2_tokens_for_auto_fold", None),
                "min_turns_between_folds": getattr(ctx_mgr, "min_turns_between_folds", None),
                "keep_tail_on_auto_fold": getattr(ctx_mgr, "keep_tail_on_auto_fold", None),
                "inline_threshold_bytes": getattr(eag_exec, "inline_threshold_bytes", None),
                "wave_inline_budget_bytes": getattr(eag_exec, "wave_inline_budget_bytes", None),
                "pin_tier2_tail": getattr(ctx_mgr, "pin_tier2_tail", None),
            }
            result = asyncio.run(
                agent.ainvoke(
                    {"messages": [("user", spec.user_prompt)]},
                    config={"recursion_limit": recursion_limit},
                )
            )
            meta = getattr(agent, "strata_trace_meta", None) or {}
            raw_bytes_offloaded = int(getattr(hs, "raw_bytes_offloaded", 0)) if hs is not None else 0
            folds_performed = int(meta.get("folds_performed", 0)) if isinstance(meta, dict) else 0
            strata_meta = {
                "epoch_count": len(ctx_mgr.tier1_checkpoints) if ctx_mgr is not None else 0,
                "handle_count": len(hs.list_digests()) if hs is not None and hasattr(hs, "list_digests") else 0,
                "raw_bytes_offloaded": raw_bytes_offloaded,
                "todo_steps_zero_turn": int(getattr(todo, "step_count", 0)) if todo is not None else 0,
                "folds_performed": folds_performed,
                "tier0_cl100k_tokens": ctx_mgr.tier0_tokens() if ctx_mgr is not None else 0,
                "consecutive_singleton_eags_final": int(meta.get("consecutive_singleton_eags", 0)) if isinstance(meta, dict) else 0,
            }
            final_text = _extract_final_text(result)
            strict_ok, failures = spec.verifier(final_text, spec.root_dir)
        except Exception as exc:
            error_str = _sanitize_exc(exc)
            failures = [f"exception:{error_str[:140]}"]
            strict_ok = False

        wall_total_ms = (time.perf_counter() - t0) * 1000.0

    norm_ok = compute_normalized_task_success(workload_id, final_text, strict_ok, failures)
    agg = recorder.aggregate()
    behavior = _summarize_emergent_behavior(result, recorder)
    signals = _extract_v03_signals(result)

    # Also evaluate calibrated Sonnet 5.6 physics profile when applicable.
    calibrated_phys: dict[str, Any] | None = None
    if model_name == "claude-sonnet-5-6":
        cal_prof = get_provider_profile("anthropic_sonnet_5_6_calibrated")
        cp = CachePhysicsEngine(cal_prof, strict_breakpoints=False).simulate_trace(recorder.wire_recorder.invocations)
        srv_hit = agg["server_cache_hit_rate"]
        calibrated_phys = {
            "profile": cal_prof.name,
            "token_density_multiplier": cal_prof.token_density_multiplier,
            "total_input_tokens": cp.total_input_tokens,
            "cache_hit_tokens": cp.cache_hit_tokens,
            "cache_hit_rate": round(cp.cache_hit_rate, 6),
            "delta_server_minus_calibrated_hit": round(srv_hit - cp.cache_hit_rate, 6),
            "input_ratio_server_over_calibrated": round(
                (agg["total_input_tokens"] / cp.total_input_tokens) if cp.total_input_tokens else 0.0,
                4,
            ),
        }

    return {
        "run_key": run_key,
        "suite": "V03",
        "provider": provider,
        "model_name": model_name,
        "workload_id": workload_id,
        "architecture": "strata_v03",
        "isinstance_chat_anthropic": is_anth,
        "strict_task_success": strict_ok,
        "normalized_task_success": norm_ok,
        "task_success": strict_ok,
        "verification_failures": failures,
        "error": error_str,
        "wall_total_ms": round(wall_total_ms, 2),
        "raw_bytes_offloaded": raw_bytes_offloaded,
        "eag_calls": int((behavior.get("tool_calls") or {}).get("execute_eag", 0)),
        "inspect_calls": int(behavior.get("handle_inspections", 0)),
        "folds_performed": folds_performed,
        **signals,
        **v03_flags,
        "strata_meta": strata_meta,
        "behavior": behavior,
        "calibrated_physics_prediction": calibrated_phys,
        "final_text_excerpt": final_text[:1200],
        **agg,
    }


def _build_plan() -> list[dict[str, Any]]:
    all_models = [
        ("openai_direct", "gpt-6.1-terra"),
        ("openai_direct", "gpt-6-luna"),
        ("anthropic", "claude-sonnet-5-6"),
        ("anthropic", "claude-haiku-5-5"),
        ("openrouter", "qwen/qwen3.6-flash"),
        ("openrouter", "openai/gpt-4.1-mini"),
    ]
    plan: list[dict[str, Any]] = []
    # 1. W1 all 6 models (6)
    for prov, m in all_models:
        plan.append({"provider": prov, "model_name": m, "workload_id": "W1_repo_bug_hunt_12hop", "max_turns": 20, "recursion_limit": 44})
    # 2. W2 4 models (4)
    for prov, m in [
        ("openrouter", "openai/gpt-4.1-mini"),
        ("openai_direct", "gpt-6.1-terra"),
        ("openai_direct", "gpt-6-luna"),
        ("anthropic", "claude-sonnet-5-6"),
    ]:
        plan.append({"provider": prov, "model_name": m, "workload_id": "W2_log_triage_200kb", "max_turns": 20, "recursion_limit": 44})
    # 3. W4 all 6 models (6)
    for prov, m in all_models:
        plan.append({"provider": prov, "model_name": m, "workload_id": "W4_enterprise_50_tools", "max_turns": 20, "recursion_limit": 46})
    # 4. W5 3 models (3)
    for prov, m in [
        ("anthropic", "claude-sonnet-5-6"),
        ("openai_direct", "gpt-6.1-terra"),
        ("openai_direct", "gpt-6-luna"),
    ]:
        plan.append({"provider": prov, "model_name": m, "workload_id": "W5_live_parallel_incident_4subagents", "max_turns": 20, "recursion_limit": 35})
    # 5. W3 2 models (2)
    for prov, m in [
        ("anthropic", "claude-sonnet-5-6"),
        ("openai_direct", "gpt-6.1-terra"),
    ]:
        plan.append({"provider": prov, "model_name": m, "workload_id": "W3_epistemic_surprise_drift", "max_turns": 20, "recursion_limit": 44})
    assert len(plan) == 21, len(plan)
    return plan


def _save_outputs(runs: list[dict[str, Any]], replay_check: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    total_cost = round(sum(float(r.get("cost_usd", 0.0)) for r in runs), 6)
    payload = {
        "schema_version": 3,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "openai_direct_pricing_table_per_m": OPENAI_DIRECT_PRICING_PER_M,
        "anthropic_pricing_table_per_m": ANTHROPIC_PRICING_PER_M,
        "openrouter_pricing_note": "Actual server-billed usage.cost returned per response.",
        "wave_causal_replay_check": replay_check,
        "run_count": len(runs),
        "total_cost_usd": total_cost,
        "runs": runs,
    }
    V03_SUMMARY_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "provider",
        "model_name",
        "workload_id",
        "architecture",
        "strict_task_success",
        "normalized_task_success",
        "call_count",
        "eag_calls",
        "inspect_calls",
        "folds_performed",
        "batch_hints_triggered",
        "diag_hints_triggered",
        "delegate_depends_on_uses",
        "total_input_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "uncached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "server_cache_hit_rate",
        "physics_cache_hit_rate",
        "delta_hit_rate_server_minus_phys",
        "calibrated_hit_rate",
        "cost_usd",
        "cost_source",
        "wall_total_ms",
        "critical_path_llm_wall_ms",
        "raw_bytes_offloaded",
        "tool_schema_bytes_first",
        "tool_schema_bytes_last",
        "pin_initial_human_message",
        "include_constraints",
        "min_tier2_tokens_for_auto_fold",
        "min_turns_between_folds",
        "enable_top_level_cache_control",
        "drop_bound_thinking",
        "isinstance_chat_anthropic",
        "used_fallback_tokenizer",
        "error",
    ]
    with V03_CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in runs:
            phys = r.get("physics_prediction") or {}
            delta = r.get("delta_server_minus_physics") or {}
            cal = r.get("calibrated_physics_prediction") or {}
            w.writerow(
                {
                    "provider": r["provider"],
                    "model_name": r["model_name"],
                    "workload_id": r["workload_id"],
                    "architecture": r["architecture"],
                    "strict_task_success": r["strict_task_success"],
                    "normalized_task_success": r["normalized_task_success"],
                    "call_count": r["call_count"],
                    "eag_calls": r["eag_calls"],
                    "inspect_calls": r["inspect_calls"],
                    "folds_performed": r["folds_performed"],
                    "batch_hints_triggered": r["batch_hints_triggered"],
                    "diag_hints_triggered": r["diag_hints_triggered"],
                    "delegate_depends_on_uses": r["delegate_depends_on_uses"],
                    "total_input_tokens": r["total_input_tokens"],
                    "cache_read_tokens": r["cache_read_tokens"],
                    "cache_write_tokens": r["cache_write_tokens"],
                    "uncached_input_tokens": r["uncached_input_tokens"],
                    "output_tokens": r["output_tokens"],
                    "reasoning_tokens": r["reasoning_tokens"],
                    "server_cache_hit_rate": r["server_cache_hit_rate"],
                    "physics_cache_hit_rate": phys.get("cache_hit_rate", 0.0),
                    "delta_hit_rate_server_minus_phys": delta.get("cache_hit_rate", 0.0),
                    "calibrated_hit_rate": "" if not cal else cal.get("cache_hit_rate", ""),
                    "cost_usd": r["cost_usd"],
                    "cost_source": r["cost_source"],
                    "wall_total_ms": r["wall_total_ms"],
                    "critical_path_llm_wall_ms": r["critical_path_llm_wall_ms"],
                    "raw_bytes_offloaded": r["raw_bytes_offloaded"],
                    "tool_schema_bytes_first": r["tool_schema_bytes_first"],
                    "tool_schema_bytes_last": r["tool_schema_bytes_last"],
                    "pin_initial_human_message": r.get("pin_initial_human_message", ""),
                    "include_constraints": r.get("include_constraints", ""),
                    "min_tier2_tokens_for_auto_fold": r.get("min_tier2_tokens_for_auto_fold", ""),
                    "min_turns_between_folds": r.get("min_turns_between_folds", ""),
                    "enable_top_level_cache_control": r.get("enable_top_level_cache_control", ""),
                    "drop_bound_thinking": r.get("drop_bound_thinking", ""),
                    "isinstance_chat_anthropic": r["isinstance_chat_anthropic"],
                    "used_fallback_tokenizer": phys.get("used_fallback_tokenizer", False),
                    "error": r.get("error", ""),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    replay_check = _compute_wave_causal_replay_check()
    existing: dict[str, dict[str, Any]] = {}
    if args.resume and V03_SUMMARY_PATH.is_file():
        data = json.loads(V03_SUMMARY_PATH.read_text(encoding="utf-8"))
        for r in data.get("runs") or []:
            existing[r["run_key"]] = r

    plan = _build_plan()
    if args.only:
        plan = [
            p for p in plan
            if args.only in f"V03|{p['provider']}|{p['model_name']}|{p['workload_id']}|strata_v03"
        ]

    runs_by_key = dict(existing)
    print(f"v0.3 live plan: {len(plan)} runs (resume loaded: {len(existing)})", flush=True)
    print(f"Wave-Causal check: wave_1={replay_check['wave_1_sibling_hit_rates']}, wave_2={replay_check['wave_2_verifier_hit_rate']}", flush=True)

    for idx, spec in enumerate(plan, start=1):
        rk = f"V03|{spec['provider']}|{spec['model_name']}|{spec['workload_id']}|strata_v03"
        if args.resume and rk in existing:
            r = existing[rk]
            print(f"[{idx}/{len(plan)}] SKIP (cached) {rk} norm={r['normalized_task_success']} cost=${r['cost_usd']:.5f}", flush=True)
            continue

        print(f"[{idx}/{len(plan)}] RUN  {rk} ...", flush=True)
        res = execute_v03_experiment(**spec)
        runs_by_key[rk] = res
        _save_outputs(list(runs_by_key.values()), replay_check)
        phys_hit = res["physics_prediction"]["cache_hit_rate"]
        cal = res.get("calibrated_physics_prediction")
        cal_tag = f" cal={cal['cache_hit_rate']:5.1%}" if cal else ""
        print(
            f"    -> strict={str(res['strict_task_success']):5s} norm={str(res['normalized_task_success']):5s} | "
            f"c={res['call_count']:2d} (eag={res['eag_calls']},insp={res['inspect_calls']},fold={res['folds_performed']},bh={res['batch_hints_triggered']},dh={res['diag_hints_triggered']},dep={res['delegate_depends_on_uses']}) | "
            f"in={res['total_input_tokens']:6d} cr={res['cache_read_tokens']:6d} (srv={res['server_cache_hit_rate']:5.1%} phys={phys_hit:5.1%}{cal_tag}) | "
            f"out={res['output_tokens']:4d} | cost=${res['cost_usd']:.5f} | wall={res['wall_total_ms']/1000:.1f}s | off={res['raw_bytes_offloaded']}B",
            flush=True,
        )
        if res["verification_failures"]:
            print(f"    -> FAILURES: {res['verification_failures']}", flush=True)
        if res["error"]:
            print(f"    -> ERROR: {res['error']}", flush=True)

    final_runs = list(runs_by_key.values())
    total_cost = sum(float(r.get("cost_usd", 0.0)) for r in final_runs)
    print(f"\nDONE: {len(final_runs)} runs saved to {V03_SUMMARY_PATH} & {V03_CSV_PATH} (total=${total_cost:.4f})", flush=True)


if __name__ == "__main__":
    main()
