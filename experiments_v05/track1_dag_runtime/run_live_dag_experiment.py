"""Live multi-model paired AB/BA DAG runtime experiments on unseen INC-94xx incident DAG.

SECURITY:
  - Uses benchmarks/live_models.py wrappers only (loads keys in memory, never prints/logs keys).
  - NEVER passes `temperature` to GPT-6 or Claude 5.5+ models.
  - Enforces strict hard USD spend ceiling (<= $0.42, safely under $0.45 cap).
  - Zero artificial timers in live runs: all latency is real end-to-end provider + tool execution.

Run modes:
  pilot  -> 1 run of each arm on GPT-6 + 1 pair on Claude to measure exact USD/run
  gpt6   -> order-balanced 3-arm Latin-square study (N=6 triples if budget fits, else N=4)
            comparing:
              A: v04_homo_barrier (all gpt-6.1-terra, unmodified src PrefixCoherentSubagentPool)
              B: v05_homo_event   (all gpt-6.1-terra, v0.5 event_driven + hedge_redirect + short_circuit)
              C: v05_hetero_event (terra analyzer/patcher + luna explorer/verifier, v0.5 event_driven)
  claude -> order-balanced AB/BA paired study (N=2 or N=3 pairs as remaining budget allows)
            comparing:
              A: v04_homo_barrier (all claude-sonnet-5-6, unmodified src PrefixCoherentSubagentPool)
              C: v05_hetero_event (sonnet analyzer/patcher + haiku explorer/verifier, v0.5 event_driven)
"""

from __future__ import annotations

import asyncio
import csv
import itertools
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.live_models import (
    LiveDirectOpenAIChatModel,
    LiveInstrumentedChatAnthropic,
    LiveTraceRecorder,
)
from strata_react.abi import KernelABI
from strata_react.eag import EAGExecutor
from strata_react.epochs import StratifiedContextManager
from strata_react.handles import HandleStore
from strata_react.swarm_runtime import PrefixCoherentSubagentPool
from strata_react.types import EpochCheckpoint

from experiments_v05.track1_dag_runtime.incident_task import (
    build_incident_fixture,
    grade_incident_digest,
)
from experiments_v05.track1_dag_runtime.scheduler import (
    PrefixCoherentSubagentPoolV05,
    verify_pool_prefix_coherence,
)
from experiments_v05.track1_dag_runtime.stats import paired_comparison

OUT_DIR = Path(__file__).resolve().parent
RAW_PATH = OUT_DIR / "live_raw.jsonl"
SUMMARY_JSON = OUT_DIR / "live_summary.json"
SUMMARY_CSV = OUT_DIR / "live_summary.csv"

HARD_BUDGET_USD = 0.42
SUBAGENT_MAX_OUT = 640


def _build_models_for_arm(
    provider: str,
    arm: str,
    label: str,
    cache_key_base: str,
) -> tuple[Any, dict[str, Any], list[LiveTraceRecorder]]:
    if provider == "openai":
        rec_strong = LiveTraceRecorder(f"{label}_terra", "openai", "gpt-6.1-terra", "openai_gpt6_1_terra")
        strong = LiveDirectOpenAIChatModel(
            model_name="gpt-6.1-terra",
            recorder=rec_strong,
            max_completion_tokens=SUBAGENT_MAX_OUT,
            reasoning_effort="none",
            prompt_cache_key=f"{cache_key_base}_gpt-6.1-terra",
        )
        if arm == "v05_hetero_event":
            rec_cheap = LiveTraceRecorder(f"{label}_luna", "openai", "gpt-6-luna", "openai_gpt6_luna")
            cheap = LiveDirectOpenAIChatModel(
                model_name="gpt-6-luna",
                recorder=rec_cheap,
                max_completion_tokens=SUBAGENT_MAX_OUT,
                reasoning_effort="none",
                prompt_cache_key=f"{cache_key_base}_gpt-6-luna",
            )
            return strong, {"explorer": cheap, "verifier": cheap, "analyzer": strong, "patcher": strong}, [rec_strong, rec_cheap]
        return strong, {"explorer": strong, "verifier": strong, "analyzer": strong, "patcher": strong}, [rec_strong]

    if provider == "anthropic":
        rec_strong = LiveTraceRecorder(f"{label}_sonnet", "anthropic", "claude-sonnet-5-6", "anthropic_sonnet")
        strong = LiveInstrumentedChatAnthropic(
            model="claude-sonnet-5-6",
            recorder=rec_strong,
            max_tokens=SUBAGENT_MAX_OUT,
            drop_bound_thinking=True,
        )
        if arm == "v05_hetero_event":
            rec_cheap = LiveTraceRecorder(f"{label}_haiku", "anthropic", "claude-haiku-5-5", "anthropic_sonnet")
            cheap = LiveInstrumentedChatAnthropic(
                model="claude-haiku-5-5",
                recorder=rec_cheap,
                max_tokens=SUBAGENT_MAX_OUT,
                drop_bound_thinking=True,
            )
            return strong, {"explorer": cheap, "verifier": cheap, "analyzer": strong, "patcher": strong}, [rec_strong, rec_cheap]
        return strong, {"explorer": strong, "verifier": strong, "analyzer": strong, "patcher": strong}, [rec_strong]

    raise KeyError(f"Unknown provider {provider!r}")


async def _run_single_live_trial(
    provider: str,
    arm: str,
    pair_idx: int,
    seed: int,
    order: list[str],
    stage: str,
) -> dict[str, Any]:
    fixture = build_incident_fixture(seed)
    abi = KernelABI(fixture.tools)
    store = HandleStore()
    store.put(abi.build_full_catalog_payload(), label="tool_catalog")
    ctx = StratifiedContextManager(
        tool_signature_directory=abi.compile_static_signature_directory(),
        shared_project_digest=fixture.shared_project_digest,
    )
    ctx.append_checkpoint(
        EpochCheckpoint(
            epoch_id=1,
            completed_subgoal="incident_intake",
            verified_facts=[f"incident={fixture.incident_id}", "5 read-only service tools ready"],
            active_handles=[],
            next_objective="run hedged multi-service incident DAG",
        )
    )
    eag = EAGExecutor(tools=abi.registered_tools, handle_store=store)

    # Fresh unique per-(stage, provider, pair, arm) cache key prevents cross-arm server cache leakage!
    cache_key_base = f"tr1_{stage}_{provider}_p{pair_idx}_{arm}_s{seed}"
    primary_model, role_models, recorders = _build_models_for_arm(
        provider, arm, f"{stage}_{provider}_p{pair_idx}_{arm}", cache_key_base
    )

    wire_records: list[dict[str, Any]] = []
    parent_cfg = {"configurable": {"strata_prompt_cache_key": cache_key_base}}
    t0 = time.perf_counter()

    if arm == "v04_homo_barrier":
        pool_v4 = PrefixCoherentSubagentPool(
            primary_model,
            abi,
            store,
            ctx,
            eag,
            enable_continuous_dag=False,
            enable_one_turn_leaf_commit=False,
            include_cache_control=(provider == "anthropic"),
            subagent_max_output_tokens=SUBAGENT_MAX_OUT,
        )
        envs = await pool_v4.run_wave(
            fixture.tasks,
            synthesis_mode="handles",
            wire_recorder=lambda rec: wire_records.append({**rec, "model_name": getattr(primary_model, "model_name", getattr(primary_model, "model", ""))}),
            parent_config=parent_cfg,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        hedge_wins = {}
        short_circuited: list[str] = []
        drain_ms = 0.0
    else:
        pool_v5 = PrefixCoherentSubagentPoolV05(
            primary_model,
            abi,
            store,
            ctx,
            eag,
            role_models=role_models,
            include_cache_control=(provider == "anthropic"),
            subagent_max_output_tokens=SUBAGENT_MAX_OUT,
            scheduler_mode="event_driven",
            failure_policy="short_circuit",
            priority_policy="critical_path",
            hedge_redirect=True,
            hedge_slot_policy="eager",
            prompt_cache_key_prefix=cache_key_base,
        )
        envs, met = await pool_v5.run_wave_with_metrics(
            fixture.tasks,
            synthesis_mode="handles",
            wire_recorder=lambda rec: wire_records.append(rec),
            parent_config=parent_cfg,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        hedge_wins = dict(met.hedge_wins)
        short_circuited = list(met.short_circuited_tasks)
        drain_ms = met.drain_ms

    # Aggregate server telemetry across model recorders.
    total_cost = 0.0
    total_in = 0
    total_read = 0
    total_write = 0
    total_out = 0
    total_calls = 0
    per_model_stats: dict[str, Any] = {}
    for rec in recorders:
        agg = rec.aggregate()
        total_cost += agg["cost_usd"]
        total_in += agg["total_input_tokens"]
        total_read += agg["cache_read_tokens"]
        total_write += agg["cache_write_tokens"]
        total_out += agg["output_tokens"]
        total_calls += agg["call_count"]
        per_model_stats[rec.model_name] = {
            "calls": agg["call_count"],
            "input_tokens": agg["total_input_tokens"],
            "cache_read": agg["cache_read_tokens"],
            "cache_write": agg["cache_write_tokens"],
            "output_tokens": agg["output_tokens"],
            "hit_rate": agg["server_cache_hit_rate"],
            "cost_usd": agg["cost_usd"],
            "cost_source": agg["cost_source"],
            "call_records": [
                {
                    "agent_id": c["agent_id"],
                    "wave_id": c["wave_id"],
                    "total_in": c["total_in"],
                    "cache_read": c["cache_read"],
                    "cache_write": c["cache_write"],
                    "out": c["out"],
                    "wall_ms": c["wall_ms"],
                    "cost_usd": c["cost_usd"],
                    "stop_reason": c["stop_reason"],
                }
                for c in agg["calls"]
            ],
        }

    env_map = {e.task_id: e for e in envs}
    verify_env = env_map["incident_verify"]
    grade = grade_incident_digest(verify_env.digest, fixture.ground_truth)
    coherence = verify_pool_prefix_coherence(wire_records)
    hit_rate = (total_read / total_in) if total_in > 0 else 0.0

    # Check whether v0.4 poisoned iam_correlate with cancelled loser.
    edge_a_cancelled = "cancelled_by_hedge_winner" in env_map["edge_recon_a"].digest
    edge_b_won = env_map["edge_recon_b"].status == "ok" and edge_a_cancelled

    # Extract tools byte size invariance check.
    tools_bytes = len(abi.serialized_tools_json().encode("utf-8"))
    row = {
        "stage": stage,
        "provider": provider,
        "pair_idx": pair_idx,
        "seed": seed,
        "incident_id": fixture.incident_id,
        "order": order,
        "arm": arm,
        "wall_ms": round(wall_ms, 2),
        "drain_ms": round(drain_ms, 2),
        "cost_usd": round(total_cost, 6),
        "call_count": total_calls,
        "total_input_tokens": total_in,
        "cache_read_tokens": total_read,
        "cache_write_tokens": total_write,
        "output_tokens": total_out,
        "server_cache_hit_rate": round(hit_rate, 6),
        "accuracy_score": round(grade["score"], 4),
        "exact_all_6": grade["exact_all_6"],
        "checks": grade["checks"],
        "verify_status": verify_env.status,
        "verify_digest": verify_env.digest,
        "edge_b_won_hedge": edge_b_won,
        "hedge_wins": hedge_wins,
        "short_circuited": short_circuited,
        "all_pools_coherent": coherence["all_pools_coherent"],
        "pool_count": coherence["pool_count"],
        "tools_bytes": tools_bytes,
        "tools_sha256": abi.serialized_tools_sha256(),
        "per_model": per_model_stats,
    }
    return row


def _existing_spend() -> float:
    if not RAW_PATH.exists():
        return 0.0
    total = 0.0
    for line in RAW_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            total += float(json.loads(line).get("cost_usd", 0.0))
        except json.JSONDecodeError:
            continue
    return total


def _append_row(row: dict[str, Any]) -> None:
    with RAW_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _summarize_all() -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in RAW_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    total_spend = sum(r["cost_usd"] for r in rows)
    total_calls = sum(r["call_count"] for r in rows)

    # Group paired non-pilot runs by provider and pair_idx.
    by_prov_arm: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["stage"] != "pilot":
            by_prov_arm[(r["provider"], r["arm"])].append(r)

    comparisons: dict[str, Any] = {}
    arm_agg: dict[str, Any] = {}
    for (prov, arm), lst in sorted(by_prov_arm.items()):
        lst_sorted = sorted(lst, key=lambda x: x["pair_idx"])
        arm_agg[f"{prov}:{arm}"] = {
            "n_runs": len(lst_sorted),
            "mean_wall_ms": round(sum(r["wall_ms"] for r in lst_sorted) / len(lst_sorted), 2),
            "mean_cost_usd": round(sum(r["cost_usd"] for r in lst_sorted) / len(lst_sorted), 6),
            "total_cost_usd": round(sum(r["cost_usd"] for r in lst_sorted), 6),
            "mean_accuracy": round(sum(r["accuracy_score"] for r in lst_sorted) / len(lst_sorted), 4),
            "exact_all_6_rate": round(sum(1 for r in lst_sorted if r["exact_all_6"]) / len(lst_sorted), 4),
            "mean_server_cache_hit": round(sum(r["server_cache_hit_rate"] for r in lst_sorted) / len(lst_sorted), 4),
            "all_coherent_rate": round(sum(1 for r in lst_sorted if r["all_pools_coherent"]) / len(lst_sorted), 4),
            "edge_b_won_count": sum(1 for r in lst_sorted if r["edge_b_won_hedge"]),
            "total_api_calls": sum(r["call_count"] for r in lst_sorted),
        }

    def _pair_metric(prov: str, base_arm: str, trt_arm: str, metric: str, higher_is_better: bool = False) -> None:
        b_map = {r["pair_idx"]: r for r in by_prov_arm.get((prov, base_arm), [])}
        t_map = {r["pair_idx"]: r for r in by_prov_arm.get((prov, trt_arm), [])}
        common = sorted(set(b_map) & set(t_map))
        if len(common) < 2:
            return
        comp = paired_comparison(
            [float(b_map[k][metric]) for k in common],
            [float(t_map[k][metric]) for k in common],
            seed=20261227,
            higher_is_better=higher_is_better,
        )
        comparisons[f"{prov}:{base_arm}__vs__{trt_arm}__{metric}"] = comp

    for prov in ("openai", "anthropic"):
        _pair_metric(prov, "v04_homo_barrier", "v05_homo_event", "wall_ms")
        _pair_metric(prov, "v04_homo_barrier", "v05_homo_event", "cost_usd")
        _pair_metric(prov, "v04_homo_barrier", "v05_homo_event", "accuracy_score", higher_is_better=True)
        _pair_metric(prov, "v04_homo_barrier", "v05_hetero_event", "wall_ms")
        _pair_metric(prov, "v04_homo_barrier", "v05_hetero_event", "cost_usd")
        _pair_metric(prov, "v04_homo_barrier", "v05_hetero_event", "accuracy_score", higher_is_better=True)
        _pair_metric(prov, "v05_homo_event", "v05_hetero_event", "cost_usd")
        _pair_metric(prov, "v05_homo_event", "v05_hetero_event", "wall_ms")

    summary = {
        "total_rows": len(rows),
        "total_api_calls": total_calls,
        "total_live_spend_usd": round(total_spend, 6),
        "budget_cap_usd": HARD_BUDGET_USD,
        "arms": arm_agg,
        "comparisons": comparisons,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(
            cf,
            fieldnames=[
                "comparison",
                "n_pairs",
                "baseline_mean",
                "baseline_p50",
                "baseline_p95",
                "treatment_mean",
                "treatment_p50",
                "treatment_p95",
                "mean_savings",
                "savings_ci95_low",
                "savings_ci95_high",
                "savings_ratio_pct",
                "wilcoxon_p",
                "sign_p",
                "ci_excludes_zero",
            ],
        )
        w.writeheader()
        for cname, c in comparisons.items():
            w.writerow(
                {
                    "comparison": cname,
                    "n_pairs": c["n_pairs"],
                    "baseline_mean": round(c["baseline_mean"], 6),
                    "baseline_p50": round(c["baseline_p50"], 6),
                    "baseline_p95": round(c["baseline_p95"], 6),
                    "treatment_mean": round(c["treatment_mean"], 6),
                    "treatment_p50": round(c["treatment_p50"], 6),
                    "treatment_p95": round(c["treatment_p95"], 6),
                    "mean_savings": round(c["mean_savings"], 6),
                    "savings_ci95_low": round(c["savings_ci95_low"], 6),
                    "savings_ci95_high": round(c["savings_ci95_high"], 6),
                    "savings_ratio_pct": round(c["savings_ratio_pct"], 2),
                    "wilcoxon_p": f"{c['wilcoxon_p']:.4e}",
                    "sign_p": f"{c['sign_p']:.4e}",
                    "ci_excludes_zero": c["ci_excludes_zero"],
                }
            )
    return summary


async def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    spent = _existing_spend()
    print(f"[mode={mode}] starting spend=${spent:.6f} / cap=${HARD_BUDGET_USD:.2f}", flush=True)

    if mode == "pilot":
        plan = [
            ("openai", "v04_homo_barrier", 0, 7101),
            ("openai", "v05_homo_event", 0, 7101),
            ("openai", "v05_hetero_event", 0, 7101),
        ]
        for prov, arm, pidx, seed in plan:
            if spent >= HARD_BUDGET_USD - 0.04:
                print(f"STOP: near budget cap (${spent:.6f})", flush=True)
                break
            row = await _run_single_live_trial(prov, arm, pidx, seed, [arm], "pilot")
            _append_row(row)
            spent += row["cost_usd"]
            print(
                f"  pilot {prov} {arm}: wall={row['wall_ms']:.0f}ms cost=${row['cost_usd']:.6f} "
                f"calls={row['call_count']} hit={row['server_cache_hit_rate']*100:.1f}% "
                f"acc={row['accuracy_score']:.2f} exact={row['exact_all_6']} coh={row['all_pools_coherent']} "
                f"edge_b_won={row['edge_b_won_hedge']} spent=${spent:.6f}",
                flush=True,
            )
            await asyncio.sleep(0.6)
        _summarize_all()
        return

    if mode == "gpt6":
        n_triples = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        arms = ["v04_homo_barrier", "v05_homo_event", "v05_hetero_event"]
        perms = list(itertools.permutations(arms))
        for pidx in range(n_triples):
            seed = 8100 + pidx * 17
            order = list(perms[pidx % len(perms)])
            # Estimate remaining cushion before starting a new triple.
            if spent >= HARD_BUDGET_USD - 0.06:
                print(f"STOP before pair {pidx}: spend=${spent:.6f} near cap", flush=True)
                break
            for arm in order:
                if spent >= HARD_BUDGET_USD - 0.015:
                    print(f"STOP inside pair {pidx} before {arm}: spend=${spent:.6f}", flush=True)
                    _summarize_all()
                    return
                row = await _run_single_live_trial("openai", arm, pidx, seed, order, "gpt6_paired")
                _append_row(row)
                spent += row["cost_usd"]
                print(
                    f"  gpt6 p{pidx} {arm}: wall={row['wall_ms']:.0f}ms cost=${row['cost_usd']:.6f} "
                    f"calls={row['call_count']} hit={row['server_cache_hit_rate']*100:.1f}% "
                    f"acc={row['accuracy_score']:.2f} exact={row['exact_all_6']} coh={row['all_pools_coherent']} "
                    f"edge_b={row['edge_b_won_hedge']} cum=${spent:.6f}",
                    flush=True,
                )
                await asyncio.sleep(0.5)
        summ = _summarize_all()
        print(json.dumps(summ, indent=2), flush=True)
        return

    if mode == "claude":
        n_pairs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
        arms = ["v04_homo_barrier", "v05_hetero_event"]
        for pidx in range(n_pairs):
            seed = 9100 + pidx * 23
            order = arms if (pidx % 2 == 0) else list(reversed(arms))
            if spent >= HARD_BUDGET_USD - 0.05:
                print(f"STOP before claude pair {pidx}: spend=${spent:.6f}", flush=True)
                break
            for arm in order:
                if spent >= HARD_BUDGET_USD - 0.01:
                    print(f"STOP inside claude pair {pidx} before {arm}: spend=${spent:.6f}", flush=True)
                    _summarize_all()
                    return
                row = await _run_single_live_trial("anthropic", arm, pidx, seed, order, "claude_paired")
                _append_row(row)
                spent += row["cost_usd"]
                print(
                    f"  claude p{pidx} {arm}: wall={row['wall_ms']:.0f}ms cost=${row['cost_usd']:.6f} "
                    f"calls={row['call_count']} hit={row['server_cache_hit_rate']*100:.1f}% "
                    f"acc={row['accuracy_score']:.2f} exact={row['exact_all_6']} coh={row['all_pools_coherent']} "
                    f"edge_b={row['edge_b_won_hedge']} cum=${spent:.6f}",
                    flush=True,
                )
                await asyncio.sleep(0.5)
        summ = _summarize_all()
        print(json.dumps(summ, indent=2), flush=True)
        return

    if mode == "summarize":
        print(json.dumps(_summarize_all(), indent=2), flush=True)
        return

    raise SystemExit(f"Unknown mode {mode!r}")


if __name__ == "__main__":
    asyncio.run(main())
