"""Phase B live evaluation: STRATA-ReAct v0.2 + direct OpenAI GPT-6 (35 runs).

Suites:
- Suite GPT-6 (24 runs): W1-W5 head-to-head on direct OpenAI `gpt-6.1-terra` and
  `gpt-6-luna` (including `ToolSearchMiddleware(loading="bind")` on W4 and
  isolated / `mode="fork"` / `strata_v02` on W5).
- Suite V02-Delta (11 runs): longitudinal v0.1 -> v0.2 re-verification with ZERO
  wrapper workarounds (`enable_top_level_cache_control=False`, `drop_bound_thinking=False`,
  default `create_strata_agent` settings) across `claude-sonnet-5-6`,
  `claude-haiku-5-5`, `qwen/qwen3.6-flash`, and `openai/gpt-4.1-mini`.

Saves incremental checkpoints to:
    benchmarks/results/live_v02_summary.json
    benchmarks/results/live_v02_comparison.csv

Usage:
    .\\.venv\\Scripts\\python.exe -m benchmarks.run_v02_live_experiments --suite all --resume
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

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.middleware._utils import is_anthropic_chat_model
from langchain.agents.middleware import ToolSearchMiddleware
from langchain.agents.middleware.tool_search import BM25ToolRetriever

from benchmarks.live_models import (
    ANTHROPIC_PRICING_PER_M,
    OPENAI_DIRECT_PRICING_PER_M,
    LiveDirectOpenAIChatModel,
    LiveInstrumentedChatAnthropic,
    LiveOpenRouterChatModel,
    LiveTraceRecorder,
)
from benchmarks.run_live_experiments import (
    SHARED_W5_INCIDENT_RUNBOOK,
    _build_live_workload,
    _extract_final_text,
    _fair_subagent_wave_tagger,
    _sanitize_exc,
    _summarize_emergent_behavior,
)
from strata_react import create_strata_agent

warnings.filterwarnings("ignore", message=".*is in beta.*")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
V02_SUMMARY_PATH = RESULTS_DIR / "live_v02_summary.json"
V02_CSV_PATH = RESULTS_DIR / "live_v02_comparison.csv"


def _physics_profile_for(provider: str, model_name: str) -> str:
    if provider == "anthropic":
        return "anthropic_sonnet"
    if provider == "openai_direct":
        if model_name == "gpt-6-luna":
            return "openai_gpt6_luna"
        return "openai_gpt6_1_terra"
    if "openai/" in model_name:
        return "openai_gpt4o_class"
    return "gemini_pro_class"


def _make_model(
    provider: str,
    model_name: str,
    recorder: LiveTraceRecorder,
) -> Any:
    if provider == "anthropic":
        # CRITICAL v0.2 ZERO-WORKAROUND RULE:
        # enable_top_level_cache_control=False and drop_bound_thinking=False!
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


def _check_w4_semantic_ok(final_text: str) -> bool:
    low = final_text.lower()
    has_total = ("31,000" in low) or ("31000" in low)
    has_avail = "99.94" in low
    has_burn = "0.42" in low
    has_res = "res-7741-ok" in low
    has_decision = "approv" in low
    return bool(has_total and has_avail and has_burn and has_res and has_decision)


def execute_v02_experiment(
    *,
    suite: str,
    provider: str,
    model_name: str,
    workload_id: str,
    architecture: str,
    max_turns: int = 20,
    recursion_limit: int = 44,
) -> dict[str, Any]:
    run_key = f"{suite}|{provider}|{model_name}|{workload_id}|{architecture}"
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
        task_success = False
        failures: list[str] = []
        raw_bytes_offloaded = 0
        folds_performed = 0
        v02_flags: dict[str, Any] = {
            "enable_top_level_cache_control": False,
            "drop_bound_thinking": False,
            "fold_expected_remaining_turns": None,
            "inline_threshold_bytes": None,
            "wave_inline_budget_bytes": None,
            "pin_tier2_tail": None,
            "min_tier2_tokens_for_auto_fold": None,
            "min_turns_between_folds": None,
            "keep_tail_on_auto_fold": None,
        }
        strata_meta: dict[str, Any] = {}

        t0 = time.perf_counter()
        try:
            if architecture in {
                "deepagents_default",
                "deepagents_tool_search_bind",
                "deepagents_isolated",
                "deepagents_fork",
            }:
                mw: list[Any] = []
                subagents: list[dict[str, Any]] | None = None
                sys_prompt: str | None = None
                if architecture == "deepagents_tool_search_bind":
                    mw.append(
                        ToolSearchMiddleware(
                            retriever=BM25ToolRetriever(k=3),
                            searchable_tools=spec.tools,
                            loading="bind",
                        )
                    )
                elif architecture == "deepagents_isolated":
                    sys_prompt = SHARED_W5_INCIDENT_RUNBOOK
                    subagents = [
                        {"name": role, "description": desc, "system_prompt": desc, "mode": "isolated"}
                        for role, desc in spec.subagent_roles.items()
                    ]
                elif architecture == "deepagents_fork":
                    sys_prompt = SHARED_W5_INCIDENT_RUNBOOK
                    subagents = [
                        {"name": role, "description": desc, "system_prompt": desc, "mode": "fork"}
                        for role, desc in spec.subagent_roles.items()
                    ]
                agent = create_deep_agent(
                    model=model,
                    tools=spec.tools,
                    system_prompt=sys_prompt,
                    backend=backend,
                    subagents=subagents,
                    middleware=mw,
                )
                result = agent.invoke(
                    {"messages": [("user", spec.user_prompt)]},
                    config={"recursion_limit": recursion_limit},
                )
                if architecture in {"deepagents_isolated", "deepagents_fork"}:
                    _fair_subagent_wave_tagger(recorder)

            elif architecture == "strata_v02":
                proj_digest = (
                    SHARED_W5_INCIDENT_RUNBOOK
                    if workload_id == "W5_live_parallel_incident_4subagents"
                    else ""
                )
                # Use 100% DEFAULT v0.2 `create_strata_agent` settings (ZERO workarounds!).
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
                v02_flags.update(
                    {
                        "fold_expected_remaining_turns": 6,
                        "inline_threshold_bytes": getattr(eag_exec, "inline_threshold_bytes", None),
                        "wave_inline_budget_bytes": getattr(eag_exec, "wave_inline_budget_bytes", None),
                        "pin_tier2_tail": getattr(ctx_mgr, "pin_tier2_tail", None),
                        "min_tier2_tokens_for_auto_fold": getattr(ctx_mgr, "min_tier2_tokens_for_auto_fold", None),
                        "min_turns_between_folds": getattr(ctx_mgr, "min_turns_between_folds", None),
                        "keep_tail_on_auto_fold": getattr(ctx_mgr, "keep_tail_on_auto_fold", None),
                    }
                )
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
                }
            else:
                raise ValueError(f"Unknown architecture {architecture!r}")

            final_text = _extract_final_text(result)
            task_success, failures = spec.verifier(final_text, spec.root_dir)
        except Exception as exc:
            error_str = _sanitize_exc(exc)
            failures = [f"exception:{error_str[:140]}"]
            task_success = False

        wall_total_ms = (time.perf_counter() - t0) * 1000.0

    agg = recorder.aggregate()
    behavior = _summarize_emergent_behavior(result, recorder)
    inspect_calls = int(behavior.get("handle_inspections", 0))
    eag_calls = int((behavior.get("tool_calls") or {}).get("execute_eag", 0))
    semantic_ok: bool | None = (
        _check_w4_semantic_ok(final_text) if workload_id == "W4_enterprise_50_tools" else None
    )

    return {
        "run_key": run_key,
        "suite": suite,
        "provider": provider,
        "model_name": model_name,
        "workload_id": workload_id,
        "architecture": architecture,
        "isinstance_chat_anthropic": is_anth,
        "task_success": task_success,
        "semantic_ok": semantic_ok,
        "verification_failures": failures,
        "error": error_str,
        "wall_total_ms": round(wall_total_ms, 2),
        "raw_bytes_offloaded": raw_bytes_offloaded,
        "inspect_calls": inspect_calls,
        "eag_calls": eag_calls,
        "folds_performed": folds_performed,
        **v02_flags,
        "strata_meta": strata_meta,
        "behavior": behavior,
        "final_text_excerpt": final_text[:1200],
        **agg,
    }


def _build_plan(suite: str) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    if suite in {"gpt6", "all"}:
        for model_name in ("gpt-6.1-terra", "gpt-6-luna"):
            for arch in ("deepagents_default", "strata_v02"):
                plan.append({
                    "suite": "GPT6", "provider": "openai_direct", "model_name": model_name,
                    "workload_id": "W1_repo_bug_hunt_12hop", "architecture": arch,
                    "max_turns": 20, "recursion_limit": 44,
                })
            for arch in ("deepagents_default", "strata_v02"):
                plan.append({
                    "suite": "GPT6", "provider": "openai_direct", "model_name": model_name,
                    "workload_id": "W2_log_triage_200kb", "architecture": arch,
                    "max_turns": 20, "recursion_limit": 44,
                })
            for arch in ("deepagents_default", "strata_v02"):
                plan.append({
                    "suite": "GPT6", "provider": "openai_direct", "model_name": model_name,
                    "workload_id": "W3_epistemic_surprise_drift", "architecture": arch,
                    "max_turns": 20, "recursion_limit": 44,
                })
            for arch in ("deepagents_default", "deepagents_tool_search_bind", "strata_v02"):
                plan.append({
                    "suite": "GPT6", "provider": "openai_direct", "model_name": model_name,
                    "workload_id": "W4_enterprise_50_tools", "architecture": arch,
                    "max_turns": 20, "recursion_limit": 46,
                })
            for arch in ("deepagents_isolated", "deepagents_fork", "strata_v02"):
                plan.append({
                    "suite": "GPT6", "provider": "openai_direct", "model_name": model_name,
                    "workload_id": "W5_live_parallel_incident_4subagents", "architecture": arch,
                    "max_turns": 20, "recursion_limit": 35,
                })

    if suite in {"v02_delta", "all"}:
        # 1. W1 on all 4 prior models (4 runs)
        for prov, mname in [
            ("anthropic", "claude-sonnet-5-6"),
            ("anthropic", "claude-haiku-5-5"),
            ("openrouter", "qwen/qwen3.6-flash"),
            ("openrouter", "openai/gpt-4.1-mini"),
        ]:
            plan.append({
                "suite": "V02_DELTA", "provider": prov, "model_name": mname,
                "workload_id": "W1_repo_bug_hunt_12hop", "architecture": "strata_v02",
                "max_turns": 20, "recursion_limit": 44,
            })
        # 2. W3 on claude-sonnet-5-6 (1 run — zero wrapper flags, default auto-fold=6!)
        plan.append({
            "suite": "V02_DELTA", "provider": "anthropic", "model_name": "claude-sonnet-5-6",
            "workload_id": "W3_epistemic_surprise_drift", "architecture": "strata_v02",
            "max_turns": 20, "recursion_limit": 44,
        })
        # 3. W4 on all 4 prior models (4 runs)
        for prov, mname in [
            ("anthropic", "claude-sonnet-5-6"),
            ("anthropic", "claude-haiku-5-5"),
            ("openrouter", "qwen/qwen3.6-flash"),
            ("openrouter", "openai/gpt-4.1-mini"),
        ]:
            plan.append({
                "suite": "V02_DELTA", "provider": prov, "model_name": mname,
                "workload_id": "W4_enterprise_50_tools", "architecture": "strata_v02",
                "max_turns": 20, "recursion_limit": 46,
            })
        # 4. W2 on claude-sonnet-5-6 and openai/gpt-4.1-mini (2 runs)
        for prov, mname in [
            ("anthropic", "claude-sonnet-5-6"),
            ("openrouter", "openai/gpt-4.1-mini"),
        ]:
            plan.append({
                "suite": "V02_DELTA", "provider": prov, "model_name": mname,
                "workload_id": "W2_log_triage_200kb", "architecture": "strata_v02",
                "max_turns": 20, "recursion_limit": 44,
            })

    return plan


def _save_outputs(runs: list[dict[str, Any]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    total_cost = round(sum(float(r.get("cost_usd", 0.0)) for r in runs), 6)
    payload = {
        "schema_version": 2,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "openai_direct_pricing_table_per_m": OPENAI_DIRECT_PRICING_PER_M,
        "anthropic_pricing_table_per_m": ANTHROPIC_PRICING_PER_M,
        "openrouter_pricing_note": "Actual server-billed usage.cost returned per response.",
        "run_count": len(runs),
        "total_cost_usd": total_cost,
        "runs": runs,
    }
    V02_SUMMARY_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "suite",
        "provider",
        "model_name",
        "workload_id",
        "architecture",
        "task_success",
        "semantic_ok",
        "call_count",
        "eag_calls",
        "inspect_calls",
        "folds_performed",
        "total_input_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "uncached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "server_cache_hit_rate",
        "physics_cache_hit_rate",
        "delta_hit_rate_server_minus_phys",
        "cost_usd",
        "cost_source",
        "wall_total_ms",
        "critical_path_llm_wall_ms",
        "raw_bytes_offloaded",
        "tool_schema_bytes_first",
        "tool_schema_bytes_last",
        "enable_top_level_cache_control",
        "drop_bound_thinking",
        "fold_expected_remaining_turns",
        "inline_threshold_bytes",
        "pin_tier2_tail",
        "isinstance_chat_anthropic",
        "used_fallback_tokenizer",
        "error",
    ]
    with V02_CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in runs:
            phys = r.get("physics_prediction") or {}
            delta = r.get("delta_server_minus_physics") or {}
            w.writerow(
                {
                    "suite": r["suite"],
                    "provider": r["provider"],
                    "model_name": r["model_name"],
                    "workload_id": r["workload_id"],
                    "architecture": r["architecture"],
                    "task_success": r["task_success"],
                    "semantic_ok": "" if r.get("semantic_ok") is None else r["semantic_ok"],
                    "call_count": r["call_count"],
                    "eag_calls": r["eag_calls"],
                    "inspect_calls": r["inspect_calls"],
                    "folds_performed": r["folds_performed"],
                    "total_input_tokens": r["total_input_tokens"],
                    "cache_read_tokens": r["cache_read_tokens"],
                    "cache_write_tokens": r["cache_write_tokens"],
                    "uncached_input_tokens": r["uncached_input_tokens"],
                    "output_tokens": r["output_tokens"],
                    "reasoning_tokens": r["reasoning_tokens"],
                    "server_cache_hit_rate": r["server_cache_hit_rate"],
                    "physics_cache_hit_rate": phys.get("cache_hit_rate", 0.0),
                    "delta_hit_rate_server_minus_phys": delta.get("cache_hit_rate", 0.0),
                    "cost_usd": r["cost_usd"],
                    "cost_source": r["cost_source"],
                    "wall_total_ms": r["wall_total_ms"],
                    "critical_path_llm_wall_ms": r["critical_path_llm_wall_ms"],
                    "raw_bytes_offloaded": r["raw_bytes_offloaded"],
                    "tool_schema_bytes_first": r["tool_schema_bytes_first"],
                    "tool_schema_bytes_last": r["tool_schema_bytes_last"],
                    "enable_top_level_cache_control": r["enable_top_level_cache_control"],
                    "drop_bound_thinking": r["drop_bound_thinking"],
                    "fold_expected_remaining_turns": "" if r["fold_expected_remaining_turns"] is None else r["fold_expected_remaining_turns"],
                    "inline_threshold_bytes": "" if r["inline_threshold_bytes"] is None else r["inline_threshold_bytes"],
                    "pin_tier2_tail": "" if r["pin_tier2_tail"] is None else r["pin_tier2_tail"],
                    "isinstance_chat_anthropic": r["isinstance_chat_anthropic"],
                    "used_fallback_tokenizer": phys.get("used_fallback_tokenizer", False),
                    "error": r.get("error", ""),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["gpt6", "v02_delta", "all"], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    existing: dict[str, dict[str, Any]] = {}
    if args.resume and V02_SUMMARY_PATH.is_file():
        data = json.loads(V02_SUMMARY_PATH.read_text(encoding="utf-8"))
        for r in data.get("runs") or []:
            existing[r["run_key"]] = r

    plan = _build_plan(args.suite)
    if args.only:
        plan = [
            p for p in plan
            if args.only in f"{p['suite']}|{p['provider']}|{p['model_name']}|{p['workload_id']}|{p['architecture']}"
        ]

    runs_by_key: dict[str, dict[str, Any]] = dict(existing)
    print(f"v0.2 live plan: {len(plan)} runs (resume loaded: {len(existing)})", flush=True)

    for idx, spec in enumerate(plan, start=1):
        rk = f"{spec['suite']}|{spec['provider']}|{spec['model_name']}|{spec['workload_id']}|{spec['architecture']}"
        if args.resume and rk in existing:
            r = existing[rk]
            print(f"[{idx}/{len(plan)}] SKIP (cached) {rk} ok={r['task_success']} cost=${r['cost_usd']:.4f}", flush=True)
            continue

        print(f"[{idx}/{len(plan)}] RUN  {rk} ...", flush=True)
        res = execute_v02_experiment(**spec)
        runs_by_key[rk] = res
        _save_outputs(list(runs_by_key.values()))
        phys_hit = res["physics_prediction"]["cache_hit_rate"]
        sem_tag = f" sem={res['semantic_ok']}" if res["semantic_ok"] is not None else ""
        print(
            f"    -> ok={str(res['task_success']):5s}{sem_tag} | calls={res['call_count']:2d} "
            f"(eag={res['eag_calls']}, insp={res['inspect_calls']}, fold={res['folds_performed']}) | "
            f"in={res['total_input_tokens']:6d} | cr={res['cache_read_tokens']:6d} "
            f"(srv={res['server_cache_hit_rate']:5.1%} vs phys={phys_hit:5.1%}) | "
            f"out={res['output_tokens']:4d} | cost=${res['cost_usd']:.5f} | "
            f"wall={res['wall_total_ms']/1000:.1f}s | off={res['raw_bytes_offloaded']}B",
            flush=True,
        )
        if res["verification_failures"]:
            print(f"    -> FAILURES: {res['verification_failures']}", flush=True)
        if res["error"]:
            print(f"    -> ERROR: {res['error']}", flush=True)

    final_runs = list(runs_by_key.values())
    total_cost = sum(float(r.get("cost_usd", 0.0)) for r in final_runs)
    print(f"\nDONE: {len(final_runs)} runs saved to {V02_SUMMARY_PATH} & {V02_CSV_PATH} (total=${total_cost:.4f})", flush=True)


if __name__ == "__main__":
    main()
