"""GPT-6 (`gpt-6-luna` & `gpt-6.1-terra`) Phase A measurement & Phase B fold verification runner.

Stages:
- `--stage baseline`: Stage A.5 (34 runs, v0.4 default; cold/warm proof + Luna W2 N=5 + W1/W4/W5 N=3).
- `--stage screen`:   Stage B.2 (60 runs, N=3 cold per arm × 5 arms × 2 models × 2 tuning tasks M1 & P1).
- `--stage confirm`:  Stage B.3 (sealed holdout H1/H2 — lazily imports `holdout_workloads.py` ONLY here!).
- `--stage report`:   Recomputes group stats & bootstrap CIs from saved JSONs without calling any LLM.

Budget circuit breaker: HARD_STOP_USD = 4.75 across all `benchmarks/results/gpt6_ab_*.json` files.
Scope: Direct OpenAI `gpt-6-luna` and `gpt-6.1-terra` ONLY. Zero secrets printed/logged/saved.

Usage:
    .\\.venv\\Scripts\\python.exe -m benchmarks.run_gpt6_ab_optimization --stage baseline --resume
    .\\.venv\\Scripts\\python.exe -m benchmarks.run_gpt6_ab_optimization --stage screen --resume
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import statistics
import tempfile
import time
import uuid
import warnings
from pathlib import Path
from typing import Any

from deepagents.backends import FilesystemBackend

from benchmarks.live_models import (
    OPENAI_DIRECT_PRICING_PER_M,
    LiveDirectOpenAIChatModel,
    LiveTraceRecorder,
)
from benchmarks.run_live_experiments import (
    SHARED_W5_INCIDENT_RUNBOOK,
    _build_live_workload,
    _extract_final_text,
    _sanitize_exc,
    _summarize_emergent_behavior,
)
from benchmarks.run_v04_production_suite import _build_p1_marathon_workload
from benchmarks.semantic_scoring import evaluate_dual_score
from benchmarks.tuning_workloads import build_m1_tuning_workload
from strata_react import create_strata_agent
from strata_react.physics import summarize_repeated_trials

warnings.filterwarnings("ignore", message=".*is in beta.*")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
BREAKEVEN_JSON_PATH = RESULTS_DIR / "gpt6_offline_breakeven_analysis.json"
BASELINE_JSON_PATH = RESULTS_DIR / "gpt6_ab_phase_a_baseline.json"
BASELINE_CSV_PATH = RESULTS_DIR / "gpt6_ab_phase_a_baseline.csv"
SCREEN_JSON_PATH = RESULTS_DIR / "gpt6_ab_phase_b_screening.json"
SCREEN_CSV_PATH = RESULTS_DIR / "gpt6_ab_phase_b_screening.csv"
LOCKED_CANDIDATES_PATH = RESULTS_DIR / "gpt6_ab_locked_candidates.json"
CONFIRM_JSON_PATH = RESULTS_DIR / "gpt6_ab_phase_b_confirm.json"
CONFIRM_CSV_PATH = RESULTS_DIR / "gpt6_ab_phase_b_confirm.csv"

HARD_STOP_USD = 4.75
H2_PROJECTED_STOP_USD = 4.50
EST_COST_USD = {
    "gpt-6.1-terra": 0.05,
    "gpt-6-luna": 0.006,
}
ALLOWED_MODELS = frozenset({"gpt-6.1-terra", "gpt-6-luna"})
BOOTSTRAP_SEED = 20261226
BOOTSTRAP_RESAMPLES = 10_000


def _physics_profile_for(model_name: str) -> str:
    return "openai_gpt6_luna" if model_name == "gpt-6-luna" else "openai_gpt6_1_terra"


def _load_cumulative_spend() -> float:
    total = 0.0
    for p in (BASELINE_JSON_PATH, SCREEN_JSON_PATH, CONFIRM_JSON_PATH):
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            total += sum(float(r.get("cost_usd", 0.0)) for r in (data.get("runs") or []))
    return total


def _load_fold_arm_configs(model_name: str) -> dict[str, dict[str, Any]]:
    """Read Step B.2 candidate configs from `@theorist`'s offline analysis JSON."""
    data = json.loads(BREAKEVEN_JSON_PATH.read_text(encoding="utf-8"))
    raw = data["candidate_fold_configs_step_b2"][model_name]["candidates"]
    prefix = "terra" if model_name == "gpt-6.1-terra" else "luna"

    def _strip(cfg: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in cfg.items() if k != "rationale"}

    return {
        "no_fold": _strip(raw["no_fold"]),
        "v04_default": _strip(raw["v04_default"]),
        "model_breakeven_no_tail": _strip(raw[f"{prefix}_shift_aware_no_tail"]),
        "model_breakeven_keep_tail": _strip(raw[f"{prefix}_shift_aware_keep_tail"]),
        "aggressive_1400_control": {
            "enable_epoch_folding": True,
            "min_tier2_tokens_for_auto_fold": 1400,
            "min_turns_between_folds": 2,
            "keep_tail_on_auto_fold": True,
            "fold_account_for_tail_shift": False,
            "fold_cache_hit_weight": 0.1,
            "fold_write_weight": 1.25,
            "fold_expected_remaining_turns": 6,
        },
    }


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _cost_per_correct(sample: list[dict[str, Any]]) -> float | None:
    passes = sum(1 for r in sample if r["semantic_success"])
    if passes == 0:
        return None
    return sum(float(r["cost_usd"]) for r in sample) / passes


def _bootstrap_rel_deltas(
    cand_runs: list[dict[str, Any]],
    ref_runs: list[dict[str, Any]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Deterministic 10,000-resample bootstrap 95% CI on relative Δ_CPC% and Δ_median_wall%."""
    rng = random.Random(seed)
    n_c = len(cand_runs)
    n_r = len(ref_runs)
    if n_c == 0 or n_r == 0:
        return {"delta_cpc_pct": None, "delta_median_wall_pct": None}

    cpc_deltas: list[float] = []
    wall_deltas: list[float] = []
    for _ in range(n_resamples):
        sc = [cand_runs[rng.randrange(n_c)] for _ in range(n_c)]
        sr = [ref_runs[rng.randrange(n_r)] for _ in range(n_r)]
        cpc_c = _cost_per_correct(sc)
        cpc_r = _cost_per_correct(sr)
        if cpc_c is not None and cpc_r is not None and cpc_r > 0.0:
            cpc_deltas.append((cpc_c / cpc_r - 1.0) * 100.0)
        mc = statistics.median(float(x["wall_total_s"]) for x in sc)
        mr = statistics.median(float(x["wall_total_s"]) for x in sr)
        if mr > 0.0:
            wall_deltas.append((mc / mr - 1.0) * 100.0)

    def _pack(vals: list[float], point: float | None) -> dict[str, float | int | None]:
        if point is None or not vals:
            return {"point_pct": point, "ci95_low_pct": None, "ci95_high_pct": None, "valid_resamples": len(vals)}
        sv = sorted(vals)
        return {
            "point_pct": round(point, 2),
            "ci95_low_pct": round(_quantile(sv, 0.025), 2),
            "ci95_high_pct": round(_quantile(sv, 0.975), 2),
            "valid_resamples": len(sv),
        }

    p_cpc_c = _cost_per_correct(cand_runs)
    p_cpc_r = _cost_per_correct(ref_runs)
    point_cpc = (
        round((p_cpc_c / p_cpc_r - 1.0) * 100.0, 2)
        if (p_cpc_c is not None and p_cpc_r is not None and p_cpc_r > 0.0)
        else None
    )
    pm_c = statistics.median(float(x["wall_total_s"]) for x in cand_runs)
    pm_r = statistics.median(float(x["wall_total_s"]) for x in ref_runs)
    point_wall = round((pm_c / pm_r - 1.0) * 100.0, 2) if pm_r > 0.0 else None
    return {
        "delta_cpc_pct": _pack(cpc_deltas, point_cpc),
        "delta_median_wall_pct": _pack(wall_deltas, point_wall),
    }


def _compute_4way_costs(model_name: str, agg: dict[str, Any]) -> dict[str, float]:
    rates = OPENAI_DIRECT_PRICING_PER_M[model_name]
    c_cw = agg["cache_write_tokens"] * rates["cache_write"] / 1_000_000.0
    c_cr = agg["cache_read_tokens"] * rates["cache_read"] / 1_000_000.0
    c_unc = agg["uncached_input_tokens"] * rates["input"] / 1_000_000.0
    c_out = agg["output_tokens"] * rates["output"] / 1_000_000.0
    total = c_cw + c_cr + c_unc + c_out
    denom = total if total > 0.0 else 1.0
    return {
        "cost_cache_write_usd": round(c_cw, 8),
        "cost_cache_read_usd": round(c_cr, 8),
        "cost_uncached_input_usd": round(c_unc, 8),
        "cost_output_usd": round(c_out, 8),
        "share_cache_write": round(c_cw / denom, 4),
        "share_cache_read": round(c_cr / denom, 4),
        "share_uncached_input": round(c_unc / denom, 4),
        "share_output": round(c_out / denom, 4),
    }


def _summarize_groups(runs: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        gkey = f"{r['model_name']}|{r['workload_id']}|{r['arm_id']}|{r['cache_mode']}"
        groups.setdefault(gkey, []).append(r)

    out: dict[str, Any] = {}
    for gkey, items in sorted(groups.items()):
        n = len(items)
        sem_pass = sum(1 for x in items if x["semantic_success"])
        str_pass = sum(1 for x in items if x["strict_success"])
        total_cost = sum(float(x["cost_usd"]) for x in items)
        walls = sorted(float(x["wall_total_s"]) for x in items)
        p25, p75 = _quantile(walls, 0.25), _quantile(walls, 0.75)
        folds = [int(x["folds_performed"]) for x in items]
        metric_stats = summarize_repeated_trials(
            items,
            keys=(
                "cost_usd",
                "wall_total_s",
                "total_input_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
                "output_tokens",
                "server_cache_hit_rate",
                "call_count",
                "folds_performed",
            ),
        )
        c_cw = sum(float(x["cost_cache_write_usd"]) for x in items)
        c_cr = sum(float(x["cost_cache_read_usd"]) for x in items)
        c_unc = sum(float(x["cost_uncached_input_usd"]) for x in items)
        c_out = sum(float(x["cost_output_usd"]) for x in items)
        c_tot = c_cw + c_cr + c_unc + c_out
        denom = c_tot if c_tot > 0.0 else 1.0

        sample = items[0]
        entry: dict[str, Any] = {
            "model_name": sample["model_name"],
            "workload_id": sample["workload_id"],
            "arm_id": sample["arm_id"],
            "cache_mode": sample["cache_mode"],
            "n": n,
            "cold_verified_count": sum(1 for x in items if x["cold_verified"]),
            "semantic_pass_count": sem_pass,
            "semantic_pass_rate": round(sem_pass / n, 4),
            "strict_pass_count": str_pass,
            "strict_pass_rate": round(str_pass / n, 4),
            "total_cost_usd": round(total_cost, 6),
            "cost_per_correct_usd": round(total_cost / sem_pass, 6) if sem_pass > 0 else None,
            "wall_median_s": round(statistics.median(walls), 3),
            "wall_p25_s": round(p25, 3),
            "wall_p75_s": round(p75, 3),
            "wall_iqr_s": round(p75 - p25, 3),
            "wall_mean_s": round(statistics.fmean(walls), 3),
            "wall_std_s": round(statistics.stdev(walls), 3) if n > 1 else 0.0,
            "folds_mean": round(statistics.fmean(folds), 3),
            "folds_min": min(folds),
            "folds_max": max(folds),
            "cost_4way_shares": {
                "cache_write": round(c_cw / denom, 4),
                "cache_read": round(c_cr / denom, 4),
                "uncached_input": round(c_unc / denom, 4),
                "output": round(c_out / denom, 4),
            },
            "metric_stats": {
                k: {fk: (round(fv, 6) if isinstance(fv, float) else fv) for fk, fv in v.to_dict().items()}
                for k, v in metric_stats.items()
            },
        }
        ref_key = f"{sample['model_name']}|{sample['workload_id']}|v04_default|{sample['cache_mode']}"
        if sample["arm_id"] != "v04_default" and ref_key in groups:
            entry["vs_v04_default_bootstrap"] = _bootstrap_rel_deltas(items, groups[ref_key])
        out[gkey] = entry
    return out


# ---------------------------------------------------------------------------
# Workload loader (STRICT LAZY HOLDOUT IMPORT!)
# ---------------------------------------------------------------------------

def _build_workload_for_stage(workload_id: str, base_dir: Path, stage: str) -> Any:
    if workload_id == "P1_long_horizon_incident_marathon":
        return _build_p1_marathon_workload(base_dir)
    if workload_id == "M1_tuning_12hop_causal_chain":
        return build_m1_tuning_workload(base_dir)
    if workload_id.startswith("H"):
        if stage != "confirm":
            raise RuntimeError(f"HOLDOUT SEAL VIOLATION: cannot load {workload_id!r} in stage={stage!r}")
        from benchmarks.holdout_workloads import (
            build_h1_holdout_workload,
            build_h2_holdout_workload,
        )
        if workload_id == "H1_holdout_12hop_healthcare_edi_chain":
            return build_h1_holdout_workload(base_dir)
        if workload_id == "H2_holdout_240kb_streaming_remediation":
            return build_h2_holdout_workload(base_dir)
    return _build_live_workload(workload_id, base_dir)


# ---------------------------------------------------------------------------
# Single-run executor
# ---------------------------------------------------------------------------

def execute_gpt6_run(spec_cfg: dict[str, Any], *, stage: str) -> dict[str, Any]:
    model_name = spec_cfg["model_name"]
    if model_name not in ALLOWED_MODELS:
        raise ValueError(f"Model {model_name!r} forbidden in GPT-6 Phase A/B scope.")
    workload_id = spec_cfg["workload_id"]
    arm_id = spec_cfg["arm_id"]
    arm_kwargs = dict(spec_cfg["arm_kwargs"])
    cache_mode = spec_cfg["cache_mode"]
    trial = int(spec_cfg["trial"])
    max_turns = int(spec_cfg.get("max_turns", 24))
    recursion_limit = int(spec_cfg.get("recursion_limit", 56))

    run_key = f"{stage}|{model_name}|{workload_id}|{arm_id}|{cache_mode}|t{trial}"
    if cache_mode == "cold":
        run_nonce = uuid.uuid4().hex
        prompt_cache_key = f"cold_{run_nonce[:16]}"
        isolation_header = f"[BENCHMARK_ISOLATION_ID: {run_nonce}]\n"
    elif cache_mode == "warm":
        run_nonce = "0" * 32
        prompt_cache_key = f"warm_{model_name}_{workload_id}_{arm_id}"
        isolation_header = f"[BENCHMARK_ISOLATION_ID: {run_nonce}]\n"
    else:
        raise ValueError(f"Unknown cache_mode={cache_mode!r}")

    recorder = LiveTraceRecorder(
        label=run_key,
        provider="openai_direct",
        model_name=model_name,
        physics_profile_name=_physics_profile_for(model_name),
    )
    started_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    locked_at_utc = spec_cfg.get("locked_at_utc")

    with tempfile.TemporaryDirectory() as td:
        spec = _build_workload_for_stage(workload_id, Path(td), stage)
        backend = FilesystemBackend(root_dir=spec.root_dir, virtual_mode=True)
        model = LiveDirectOpenAIChatModel(
            model_name=model_name,
            recorder=recorder,
            max_completion_tokens=4096,
            reasoning_effort="none",
            prompt_cache_key=prompt_cache_key,
        )

        result: Any = None
        error_str = ""
        final_text = ""
        dual: dict[str, Any] = {
            "semantic_success": False,
            "semantic_failures": [],
            "strict_success": False,
            "strict_failures": [],
        }
        raw_bytes_offloaded = 0
        folds_performed = 0
        fold_events: list[dict[str, Any]] = []
        strata_meta: dict[str, Any] = {}

        t0 = time.perf_counter()
        try:
            proj_digest = (
                SHARED_W5_INCIDENT_RUNBOOK
                if workload_id == "W5_live_parallel_incident_4subagents"
                else ""
            )
            agent = create_strata_agent(
                model=model,
                tools=spec.tools,
                system_prompt=isolation_header,
                backend=backend,
                project_digest=proj_digest,
                role_capsules=spec.subagent_roles or None,
                max_turns=max_turns,
                include_cache_control=False,
                **arm_kwargs,
            )
            hs = getattr(agent, "strata_handle_store", None)
            ctx_mgr = getattr(agent, "strata_context", None)
            result = asyncio.run(
                agent.ainvoke(
                    {"messages": [("user", spec.user_prompt)]},
                    config={"recursion_limit": recursion_limit},
                )
            )
            meta = getattr(agent, "strata_trace_meta", None) or {}
            raw_bytes_offloaded = int(getattr(hs, "raw_bytes_offloaded", 0)) if hs is not None else 0
            folds_performed = int(meta.get("folds_performed", 0)) if isinstance(meta, dict) else 0
            fold_events = list(meta.get("fold_events") or []) if isinstance(meta, dict) else []
            strata_meta = {
                "epoch_count": len(ctx_mgr.tier1_checkpoints) if ctx_mgr is not None else 0,
                "handle_count": len(hs.list_digests()) if hs is not None and hasattr(hs, "list_digests") else 0,
                "raw_bytes_offloaded": raw_bytes_offloaded,
                "folds_performed": folds_performed,
                "tier0_cl100k_tokens": ctx_mgr.tier0_tokens() if ctx_mgr is not None else 0,
            }
            final_text = _extract_final_text(result)
            dual = evaluate_dual_score(workload_id, final_text, spec.root_dir, spec.verifier)
        except Exception as exc:
            error_str = _sanitize_exc(exc)
            dual = {
                "semantic_success": False,
                "semantic_failures": [f"exception:{error_str[:160]}"],
                "strict_success": False,
                "strict_failures": [f"exception:{error_str[:160]}"],
            }

        wall_total_s = time.perf_counter() - t0

    agg = recorder.aggregate()
    behavior = _summarize_emergent_behavior(result, recorder)
    four_way = _compute_4way_costs(model_name, agg)
    calls = agg["calls"]
    call0_cr = int(calls[0]["cache_read"]) if calls else 0
    cold_verified = (call0_cr == 0) if cache_mode == "cold" else False
    if cache_mode == "cold" and not cold_verified:
        print(f"    !!! COLD ISOLATION BREACH: call0_cache_read_tokens={call0_cr} on {run_key} !!!", flush=True)

    call_walls = [float(c["wall_ms"]) / 1000.0 for c in calls]
    mean_call_wall_s = statistics.fmean(call_walls) if call_walls else 0.0
    p50_call_wall_s = statistics.median(call_walls) if call_walls else 0.0
    crit_llm_s = float(agg["critical_path_llm_wall_ms"]) / 1000.0
    non_llm_overhead_s = max(0.0, wall_total_s - crit_llm_s)

    return {
        "run_key": run_key,
        "stage": stage,
        "started_at_utc": started_at_utc,
        "locked_at_utc": locked_at_utc,
        "provider": "openai_direct",
        "model_name": model_name,
        "workload_id": workload_id,
        "arm_id": arm_id,
        "arm_kwargs": arm_kwargs,
        "cache_mode": cache_mode,
        "prompt_cache_key": prompt_cache_key,
        "isolation_header_bytes": len(isolation_header.encode("utf-8")),
        "trial": trial,
        "semantic_success": bool(dual["semantic_success"]),
        "semantic_failures": list(dual["semantic_failures"]),
        "strict_success": bool(dual["strict_success"]),
        "strict_failures": list(dual["strict_failures"]),
        "error": error_str,
        "call0_cache_read_tokens": call0_cr,
        "cold_verified": cold_verified,
        "wall_total_s": round(wall_total_s, 3),
        "wall_total_ms": round(wall_total_s * 1000.0, 2),
        "mean_call_wall_s": round(mean_call_wall_s, 3),
        "p50_call_wall_s": round(p50_call_wall_s, 3),
        "non_llm_overhead_s": round(non_llm_overhead_s, 3),
        "raw_bytes_offloaded": raw_bytes_offloaded,
        "folds_performed": folds_performed,
        "fold_events": fold_events,
        "strata_meta": strata_meta,
        "behavior": behavior,
        "final_text_excerpt": final_text[:1200],
        **four_way,
        **agg,
    }


# ---------------------------------------------------------------------------
# Stage Plans
# ---------------------------------------------------------------------------

def _build_baseline_plan() -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    # W2 cold N=5 Terra + N=5 Luna (10)
    for m in ("gpt-6.1-terra", "gpt-6-luna"):
        for t in range(1, 6):
            plan.append({"model_name": m, "workload_id": "W2_log_triage_200kb", "arm_id": "v04_default", "arm_kwargs": {}, "cache_mode": "cold", "trial": t, "max_turns": 20, "recursion_limit": 46})
    # W5 cold N=3 then warm N=3 for each model (12)
    for m in ("gpt-6.1-terra", "gpt-6-luna"):
        for mode in ("cold", "warm"):
            for t in range(1, 4):
                plan.append({"model_name": m, "workload_id": "W5_live_parallel_incident_4subagents", "arm_id": "v04_default", "arm_kwargs": {}, "cache_mode": mode, "trial": t, "max_turns": 20, "recursion_limit": 35})
    # W1 cold N=3 Terra + N=3 Luna (6)
    for m in ("gpt-6.1-terra", "gpt-6-luna"):
        for t in range(1, 4):
            plan.append({"model_name": m, "workload_id": "W1_repo_bug_hunt_12hop", "arm_id": "v04_default", "arm_kwargs": {}, "cache_mode": "cold", "trial": t, "max_turns": 20, "recursion_limit": 46})
    # W4 cold N=3 Terra + N=3 Luna (6)
    for m in ("gpt-6.1-terra", "gpt-6-luna"):
        for t in range(1, 4):
            plan.append({"model_name": m, "workload_id": "W4_enterprise_50_tools", "arm_id": "v04_default", "arm_kwargs": {}, "cache_mode": "cold", "trial": t, "max_turns": 20, "recursion_limit": 46})
    assert len(plan) == 34, len(plan)
    return plan


def _build_screen_plan() -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    arm_order = (
        "no_fold",
        "v04_default",
        "model_breakeven_no_tail",
        "model_breakeven_keep_tail",
        "aggressive_1400_control",
    )
    for wl in ("M1_tuning_12hop_causal_chain", "P1_long_horizon_incident_marathon"):
        for m in ("gpt-6.1-terra", "gpt-6-luna"):
            cfgs = _load_fold_arm_configs(m)
            for arm_id in arm_order:
                for t in range(1, 4):
                    plan.append({
                        "model_name": m,
                        "workload_id": wl,
                        "arm_id": arm_id,
                        "arm_kwargs": cfgs[arm_id],
                        "cache_mode": "cold",
                        "trial": t,
                        "max_turns": 28,
                        "recursion_limit": 64,
                    })
    assert len(plan) == 60, len(plan)
    return plan


def _load_locked_candidates() -> dict[str, Any]:
    if not LOCKED_CANDIDATES_PATH.is_file():
        raise RuntimeError(
            f"Missing {LOCKED_CANDIDATES_PATH}. Lock B.2 candidates before running --stage confirm."
        )
    data = json.loads(LOCKED_CANDIDATES_PATH.read_text(encoding="utf-8"))
    if not data.get("locked_at_utc"):
        raise RuntimeError("gpt6_ab_locked_candidates.json missing locked_at_utc timestamp.")
    return data


def _rotate_arms(arms: list[str], k: int) -> list[str]:
    """Rotate arm execution order deterministically across interleaved trials k=1..N."""
    if len(arms) != 3:
        shift = (k - 1) % max(1, len(arms))
        return arms[shift:] + arms[:shift]
    if k % 3 == 1:
        return [arms[0], arms[1], arms[2]]
    if k % 3 == 2:
        return [arms[1], arms[2], arms[0]]
    return [arms[2], arms[0], arms[1]]


def _build_confirm_plan(locked: dict[str, Any], n_trials: int) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    locked_ts = str(locked["locked_at_utc"])
    # Strictly interleaved trials per (workload, model), sequential with zero local contention.
    for wl in (
        "M1_tuning_12hop_causal_chain",
        "H1_holdout_12hop_healthcare_edi_chain",
        "H2_holdout_240kb_streaming_remediation",
    ):
        # Order Luna before Terra on H2 so if projected spend nears $4.50, Luna completes first.
        models = ("gpt-6-luna", "gpt-6.1-terra") if wl.startswith("H2") else ("gpt-6.1-terra", "gpt-6-luna")
        for m in models:
            m_info = locked["models"][m]
            locked_arms = list(m_info["locked_arms"])
            for k in range(1, n_trials + 1):
                for arm_id in _rotate_arms(locked_arms, k):
                    kwargs = dict(m_info["arms"][arm_id]["create_strata_agent_kwargs"])
                    plan.append({
                        "model_name": m,
                        "workload_id": wl,
                        "arm_id": arm_id,
                        "arm_kwargs": kwargs,
                        "cache_mode": "cold",
                        "trial": k,
                        "max_turns": 28,
                        "recursion_limit": 64,
                        "locked_at_utc": locked_ts,
                    })
    return plan


# ---------------------------------------------------------------------------
# Persistence & Reporting
# ---------------------------------------------------------------------------

def _paths_for_stage(stage: str) -> tuple[Path, Path]:
    if stage == "baseline":
        return BASELINE_JSON_PATH, BASELINE_CSV_PATH
    if stage == "screen":
        return SCREEN_JSON_PATH, SCREEN_CSV_PATH
    if stage == "confirm":
        return CONFIRM_JSON_PATH, CONFIRM_CSV_PATH
    raise ValueError(f"Unknown stage {stage!r}")


def _save_stage(stage: str, runs: list[dict[str, Any]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = _paths_for_stage(stage)
    total_cost = round(sum(float(r.get("cost_usd", 0.0)) for r in runs), 6)
    group_summaries = _summarize_groups(runs)
    cold_runs = [r for r in runs if r["cache_mode"] == "cold"]
    cold_breaches = [r["run_key"] for r in cold_runs if not r["cold_verified"]]
    payload = {
        "schema_version": 1,
        "stage": stage,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pricing_per_m": OPENAI_DIRECT_PRICING_PER_M,
        "hard_stop_usd": HARD_STOP_USD,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "run_count": len(runs),
        "total_cost_usd": total_cost,
        "cold_run_count": len(cold_runs),
        "cold_verified_count": len(cold_runs) - len(cold_breaches),
        "cold_breach_keys": cold_breaches,
        "group_summaries": group_summaries,
        "runs": runs,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "stage", "started_at_utc", "locked_at_utc", "model_name", "workload_id", "arm_id", "cache_mode", "trial",
        "semantic_success", "strict_success", "call0_cache_read_tokens", "cold_verified",
        "call_count", "folds_performed", "total_input_tokens", "cache_read_tokens",
        "cache_write_tokens", "uncached_input_tokens", "output_tokens",
        "server_cache_hit_rate", "physics_cache_hit_rate", "delta_hit_rate_server_minus_phys",
        "cost_usd", "cost_cache_write_usd", "cost_cache_read_usd",
        "cost_uncached_input_usd", "cost_output_usd",
        "wall_total_s", "mean_call_wall_s", "p50_call_wall_s", "non_llm_overhead_s",
        "raw_bytes_offloaded", "used_fallback_tokenizer", "error",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in runs:
            phys = r.get("physics_prediction") or {}
            delta = r.get("delta_server_minus_physics") or {}
            w.writerow({
                "stage": r["stage"],
                "started_at_utc": r.get("started_at_utc", ""),
                "locked_at_utc": r.get("locked_at_utc") or "",
                "model_name": r["model_name"],
                "workload_id": r["workload_id"],
                "arm_id": r["arm_id"],
                "cache_mode": r["cache_mode"],
                "trial": r["trial"],
                "semantic_success": r["semantic_success"],
                "strict_success": r["strict_success"],
                "call0_cache_read_tokens": r["call0_cache_read_tokens"],
                "cold_verified": r["cold_verified"],
                "call_count": r["call_count"],
                "folds_performed": r["folds_performed"],
                "total_input_tokens": r["total_input_tokens"],
                "cache_read_tokens": r["cache_read_tokens"],
                "cache_write_tokens": r["cache_write_tokens"],
                "uncached_input_tokens": r["uncached_input_tokens"],
                "output_tokens": r["output_tokens"],
                "server_cache_hit_rate": r["server_cache_hit_rate"],
                "physics_cache_hit_rate": phys.get("cache_hit_rate", 0.0),
                "delta_hit_rate_server_minus_phys": delta.get("cache_hit_rate", 0.0),
                "cost_usd": r["cost_usd"],
                "cost_cache_write_usd": r["cost_cache_write_usd"],
                "cost_cache_read_usd": r["cost_cache_read_usd"],
                "cost_uncached_input_usd": r["cost_uncached_input_usd"],
                "cost_output_usd": r["cost_output_usd"],
                "wall_total_s": r["wall_total_s"],
                "mean_call_wall_s": r["mean_call_wall_s"],
                "p50_call_wall_s": r["p50_call_wall_s"],
                "non_llm_overhead_s": r["non_llm_overhead_s"],
                "raw_bytes_offloaded": r["raw_bytes_offloaded"],
                "used_fallback_tokenizer": phys.get("used_fallback_tokenizer", False),
                "error": r.get("error", ""),
            })


def _print_stage_summary(stage: str) -> None:
    json_path, _ = _paths_for_stage(stage)
    if not json_path.is_file():
        print(f"[{stage}] no JSON found at {json_path}")
        return
    data = json.loads(json_path.read_text(encoding="utf-8"))
    print(f"\n=== {stage.upper()} SUMMARY ({data['run_count']} runs, ${data['total_cost_usd']:.6f}, cold_ok={data['cold_verified_count']}/{data['cold_run_count']}) ===")
    if data["cold_breach_keys"]:
        print("  COLD BREACHES:", data["cold_breach_keys"])
    for gkey, gs in data["group_summaries"].items():
        cpc = f"${gs['cost_per_correct_usd']:.6f}" if gs["cost_per_correct_usd"] is not None else "N/A"
        boot = gs.get("vs_v04_default_bootstrap") or {}
        b_str = ""
        if boot.get("delta_cpc_pct") and boot["delta_cpc_pct"]["point_pct"] is not None:
            dc = boot["delta_cpc_pct"]
            dw = boot["delta_median_wall_pct"]
            b_str = f" | dCPC={dc['point_pct']:+.1f}%[{dc['ci95_low_pct']},{dc['ci95_high_pct']}] dWall={dw['point_pct']:+.1f}%"
        print(
            f"  {gkey:82s} | n={gs['n']} sem={gs['semantic_pass_count']}/{gs['n']} str={gs['strict_pass_count']}/{gs['n']} "
            f"| CPC={cpc:>9s} | wall_med={gs['wall_median_s']:5.2f}s(IQR {gs['wall_iqr_s']:.2f}) "
            f"| f={gs['folds_mean']:.2f}[{gs['folds_min']}-{gs['folds_max']}] | cw={gs['cost_4way_shares']['cache_write']*100:4.1f}%{b_str}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("baseline", "screen", "confirm", "report"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", default="")
    parser.add_argument("--arms-terra", default="no_fold,v04_default,model_breakeven_no_tail")
    parser.add_argument("--arms-luna", default="no_fold,v04_default,model_breakeven_no_tail")
    parser.add_argument("--confirm-trials", type=int, default=10)
    args = parser.parse_args()

    if args.stage == "report":
        for st in ("baseline", "screen", "confirm"):
            _print_stage_summary(st)
        print(f"\nCumulative GPT-6 A/B spend: ${_load_cumulative_spend():.6f} / ${HARD_STOP_USD:.2f}")
        return

    json_path, csv_path = _paths_for_stage(args.stage)
    existing: dict[str, dict[str, Any]] = {}
    if args.resume and json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for r in data.get("runs") or []:
            existing[r["run_key"]] = r

    if args.stage == "baseline":
        plan = _build_baseline_plan()
    elif args.stage == "screen":
        plan = _build_screen_plan()
    else:
        locked = _load_locked_candidates()
        plan = _build_confirm_plan(locked, args.confirm_trials)

    if args.only:
        plan = [
            p for p in plan
            if args.only in f"{args.stage}|{p['model_name']}|{p['workload_id']}|{p['arm_id']}|{p['cache_mode']}|t{p['trial']}"
        ]

    runs_by_key = dict(existing)
    print(f"GPT-6 A/B stage={args.stage}: {len(plan)} runs planned (cached: {len(existing)}, spent_so_far=${_load_cumulative_spend():.4f}/{HARD_STOP_USD:.2f})", flush=True)

    for idx, spec_cfg in enumerate(plan, start=1):
        rk = f"{args.stage}|{spec_cfg['model_name']}|{spec_cfg['workload_id']}|{spec_cfg['arm_id']}|{spec_cfg['cache_mode']}|t{spec_cfg['trial']}"
        if args.resume and rk in existing:
            r = existing[rk]
            print(f"[{idx}/{len(plan)}] SKIP {rk} sem={r['semantic_success']} ${r['cost_usd']:.5f}", flush=True)
            continue

        spent = _load_cumulative_spend()
        est = EST_COST_USD[spec_cfg["model_name"]]
        if spec_cfg["workload_id"].startswith("H2") and spent + est > H2_PROJECTED_STOP_USD:
            print(
                f"!!! SKIPPING H2 run {rk}: spent=${spent:.4f} + est=${est:.4f} > H2_stop=${H2_PROJECTED_STOP_USD:.2f} !!!",
                flush=True,
            )
            continue
        if spent + est > HARD_STOP_USD:
            raise RuntimeError(
                f"BUDGET CIRCUIT BREAKER TRIPPED: spent=${spent:.4f} + est=${est:.4f} > hard_stop=${HARD_STOP_USD:.2f}"
            )

        print(f"[{idx}/{len(plan)}] RUN  {rk} ...", flush=True)
        res = execute_gpt6_run(spec_cfg, stage=args.stage)
        runs_by_key[rk] = res
        _save_stage(args.stage, list(runs_by_key.values()))
        print(
            f"    -> sem={str(res['semantic_success'])[0]} str={str(res['strict_success'])[0]} "
            f"| c0_cr={res['call0_cache_read_tokens']} cold_ok={str(res['cold_verified'])[0]} "
            f"| c={res['call_count']:2d} f={res['folds_performed']} "
            f"| in={res['total_input_tokens']:6d} cr={res['cache_read_tokens']:6d} cw={res['cache_write_tokens']:5d} out={res['output_tokens']:4d} "
            f"| srv={res['server_cache_hit_rate']*100:5.1f}% | ${res['cost_usd']:.5f} | {res['wall_total_s']:5.2f}s",
            flush=True,
        )
        if res["semantic_failures"]:
            print(f"    -> SEM_FAILS: {res['semantic_failures'][:6]}", flush=True)
        if res["error"]:
            print(f"    -> ERROR: {res['error']}", flush=True)

    _print_stage_summary(args.stage)
    print(f"Saved: {json_path} & {csv_path} (cumulative=${_load_cumulative_spend():.6f})", flush=True)


if __name__ == "__main__":
    main()
