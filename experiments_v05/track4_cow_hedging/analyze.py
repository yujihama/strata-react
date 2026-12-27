"""Independent integrity check, statistical aggregation, and REPORT.md generator for Track 4."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from benchmarks.live_models import ANTHROPIC_PRICING_PER_M, OPENAI_DIRECT_PRICING_PER_M
from experiments_v05.track4_cow_hedging.stats_utils import (
    percentile_nearest_rank,
    summarize_paired_comparison,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _recompute_call_cost(c: dict[str, Any]) -> float:
    model = c["model_name"]
    if c["provider"] == "openai":
        r = OPENAI_DIRECT_PRICING_PER_M[model]
    else:
        r = ANTHROPIC_PRICING_PER_M[model]
    return (
        c["uncached_in"] * r["input"]
        + c["cache_write"] * r["cache_write"]
        + c["cache_read"] * r["cache_read"]
        + c["out"] * r["output"]
    ) / 1_000_000.0


def _audit_live(rows: list[dict[str, Any]]) -> dict[str, Any]:
    seen_uids: set[str] = set()
    dup_uids = 0
    max_cost_err = 0.0
    secret_hits = 0
    http_400_hits = 0
    total_calls = 0
    total_cost_recomputed = 0.0
    by_model_cost: dict[str, float] = {}
    by_model_calls: dict[str, int] = {}

    for row in rows:
        raw = json.dumps(row)
        for prefix in ("sk-ant-", "sk-or-", "sk-proj-"):
            if prefix in raw:
                secret_hits += 1
        for att in row.get("attempts", []):
            err = str(att.get("error") or "")
            if "400" in err:
                http_400_hits += 1
        for c in row.get("calls", []):
            total_calls += 1
            uid = c["call_uid"]
            if uid in seen_uids:
                dup_uids += 1
            seen_uids.add(uid)
            recomp = _recompute_call_cost(c)
            diff = abs(recomp - float(c["cost_usd"]))
            if diff > max_cost_err:
                max_cost_err = diff
            total_cost_recomputed += recomp
            m = c["model_name"]
            by_model_cost[m] = by_model_cost.get(m, 0.0) + recomp
            by_model_calls[m] = by_model_calls.get(m, 0) + 1

    return {
        "n_runs": len(rows),
        "total_calls": total_calls,
        "unique_calls": len(seen_uids),
        "duplicate_call_uids": dup_uids,
        "secret_hits": secret_hits,
        "http_400_hits": http_400_hits,
        "max_single_call_cost_err_usd": round(max_cost_err, 8),
        "total_cost_recomputed_usd": round(total_cost_recomputed, 6),
        "by_model_calls": by_model_calls,
        "by_model_cost_usd": {k: round(v, 6) for k, v in sorted(by_model_cost.items())},
    }


def _summarize_live_phase(rows: list[dict[str, Any]], phase: str) -> dict[str, Any]:
    sub = [r for r in rows if r["phase"] == phase]
    if not sub:
        return {}
    arms = ["pure_cheap", "pure_strong", "simultaneous_hedge", "cow_staggered_cascade"]
    arm_stats: dict[str, Any] = {}
    by_task_arm: dict[tuple[str, str], dict[str, Any]] = {}
    for r in sub:
        by_task_arm[(r["task_id"], r["arm"])] = r
    tasks = sorted({r["task_id"] for r in sub})

    for a in arms:
        arows = [r for r in sub if r["arm"] == a]
        if not arows:
            continue
        walls = [r["wall_to_commit_ms"] for r in arows]
        drains = [r["wall_to_commit_ms"] + r["drain_extra_ms"] for r in arows]
        costs = [r["total_cost_usd"] for r in arows]
        arm_stats[a] = {
            "n": len(arows),
            "public_pass_count": sum(int(r["public_pass"]) for r in arows),
            "holdout_pass_count": sum(int(r["holdout_pass"]) for r in arows),
            "public_acc": round(sum(int(r["public_pass"]) for r in arows) / len(arows), 4),
            "holdout_acc": round(sum(int(r["holdout_pass"]) for r in arows) / len(arows), 4),
            "guard_escape_count": sum(int(r["guard_escape"]) for r in arows),
            "escalation_count": sum(int(r["escalated"]) for r in arows),
            "stagger_triggered_count": sum(int(r["stagger_triggered"]) for r in arows),
            "rollback_clean_count": sum(int(r["rollback_clean"]) for r in arows),
            "wall_p50_ms": round(percentile_nearest_rank(walls, 0.50), 1),
            "wall_p95_ms": round(percentile_nearest_rank(walls, 0.95), 1),
            "wall_mean_ms": round(sum(walls) / len(walls), 1),
            "drain_p95_ms": round(percentile_nearest_rank(drains, 0.95), 1),
            "cost_mean_usd": round(sum(costs) / len(costs), 6),
            "cost_total_usd": round(sum(costs), 6),
            "winner_cheap_count": sum(1 for r in arows if r["winner_role"] == "cheap"),
            "winner_strong_count": sum(1 for r in arows if r["winner_role"] == "strong"),
        }

    paired: dict[str, Any] = {}
    for label, ctrl, trt in [
        ("cascade_vs_strong_wall", "pure_strong", "cow_staggered_cascade"),
        ("cascade_vs_strong_cost", "pure_strong", "cow_staggered_cascade"),
        ("cascade_vs_sim_cost", "simultaneous_hedge", "cow_staggered_cascade"),
        ("cascade_vs_sim_wall", "simultaneous_hedge", "cow_staggered_cascade"),
        ("cascade_vs_cheap_holdout", "pure_cheap", "cow_staggered_cascade"),
        ("sim_vs_strong_wall", "pure_strong", "simultaneous_hedge"),
    ]:
        paired_tasks = [t for t in tasks if (t, ctrl) in by_task_arm and (t, trt) in by_task_arm]
        if not paired_tasks:
            continue
        if label.endswith("_wall"):
            cv = [by_task_arm[(t, ctrl)]["wall_to_commit_ms"] for t in paired_tasks]
            tv = [by_task_arm[(t, trt)]["wall_to_commit_ms"] for t in paired_tasks]
            paired[label] = summarize_paired_comparison(cv, tv)
        elif label.endswith("_cost"):
            cv = [by_task_arm[(t, ctrl)]["total_cost_usd"] for t in paired_tasks]
            tv = [by_task_arm[(t, trt)]["total_cost_usd"] for t in paired_tasks]
            paired[label] = summarize_paired_comparison(cv, tv)
        else:
            cv = [1.0 if by_task_arm[(t, ctrl)]["holdout_pass"] else 0.0 for t in paired_tasks]
            tv = [1.0 if by_task_arm[(t, trt)]["holdout_pass"] else 0.0 for t in paired_tasks]
            paired[label] = summarize_paired_comparison(cv, tv, higher_is_better=True)

    return {"tasks": tasks, "arms": arm_stats, "paired": paired}


def main() -> None:
    sim_sum = json.loads((DATA_DIR / "sim_summary.json").read_text(encoding="utf-8"))
    s3_sweep = json.loads((DATA_DIR / "sim_s3_sweep.json").read_text(encoding="utf-8"))
    pilot_rows = _load_jsonl(DATA_DIR / "live_pilot.jsonl")
    main_rows = _load_jsonl(DATA_DIR / "live_main.jsonl")

    all_live = pilot_rows + main_rows
    audit = _audit_live(all_live)
    oai_sum = _summarize_live_phase(main_rows, "main_openai")
    anth_sum = _summarize_live_phase(main_rows, "main_anthropic")

    summary = {
        "audit": audit,
        "live_openai": oai_sum,
        "live_anthropic": anth_sum,
        "sim": sim_sum,
        "sim_s3_sweep": s3_sweep,
    }
    (DATA_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Flat CSV for quick verification / spreadsheets
    csv_path = DATA_DIR / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "section", "group", "arm_or_metric", "n", "acc_or_rate",
                "p50_ms", "p95_ms", "mean_usd_or_savings", "ci95_low", "ci95_high", "wilcoxon_p",
            ]
        )
        for reg, rv in sim_sum["S1"].items():
            for key in ("ungated_vs_ready", "gated_vs_ready"):
                s = rv[key]
                w.writerow(["S1", reg, key, s["n_pairs"], rv["gate_fire_rate"], s["treatment_p50"], s["treatment_p95"], s["mean_savings"], s["ci95_low"], s["ci95_high"], s["wilcoxon"]["p_value"]])
        for reg, rv in sim_sum["S2"].items():
            s = rv["latency_cow_dual_vs_single"]
            w.writerow(["S2", reg, "cow_dual_vs_single_ms", s["n_pairs"], rv["cow_dual_success_rate"], s["treatment_p50"], s["treatment_p95"], s["mean_savings"], s["ci95_low"], s["ci95_high"], s["wilcoxon"]["p_value"]])
        for reg, rv in sim_sum["S3"].items():
            for arm, av in rv["arms"].items():
                w.writerow(["S3_sim", reg, arm, rv["n_cases"], av["accuracy"], av["p50_ms"], av["p95_ms"], av["mean_cost_usd"], "", "", ""])
        for phase_name, psum in [("live_openai", oai_sum), ("live_anthropic", anth_sum)]:
            for arm, av in (psum.get("arms") or {}).items():
                w.writerow([phase_name, "all_tasks", arm, av["n"], av["holdout_acc"], av["wall_p50_ms"], av["wall_p95_ms"], av["cost_mean_usd"], "", "", ""])

    print("=== LIVE AUDIT ===")
    print(json.dumps(audit, indent=2))
    print("\n=== LIVE OPENAI ===")
    print(json.dumps(oai_sum.get("arms"), indent=2))
    print("\n=== LIVE ANTHROPIC ===")
    print(json.dumps(anth_sum.get("arms"), indent=2))


if __name__ == "__main__":
    main()
