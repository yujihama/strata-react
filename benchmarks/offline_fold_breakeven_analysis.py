"""Offline GPT-6 (gpt-6.1-terra & gpt-6-luna) epoch-fold break-even analysis.

Read-only over benchmarks/results/live_v02_summary.json, live_v03_summary.json,
and live_v04_summary.json. Writes benchmarks/results/gpt6_offline_breakeven_analysis.json.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from strata_react.physics import (  # noqa: E402
    idealized_fold_breakeven_calls,
    wire_fold_breakeven_calls,
    wire_fold_breakeven_dropped_tokens,
    wire_fold_net_savings_usd,
)

RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
SOURCE_FILES = (
    "live_v02_summary.json",
    "live_v03_summary.json",
    "live_v04_summary.json",
)
OUTPUT_PATH = RESULTS_DIR / "gpt6_offline_breakeven_analysis.json"

GPT6_PRICING_PER_M: dict[str, dict[str, float]] = {
    "gpt-6.1-terra": {
        "input": 1.00,
        "cache_write": 1.25,
        "cache_read": 0.05,
        "output": 5.00,
        "write_to_read_ratio": 25.0,
        "fold_cache_hit_weight": 0.05,
        "fold_write_weight": 1.25,
    },
    "gpt-6-luna": {
        "input": 0.10,
        "cache_write": 0.125,
        "cache_read": 0.01,
        "output": 0.50,
        "write_to_read_ratio": 12.5,
        "fold_cache_hit_weight": 0.01,
        "fold_write_weight": 0.125,
    },
}


def _cost_breakdown_usd(model: str, cw: int, cr: int, unc: int, out: int) -> dict[str, float]:
    p = GPT6_PRICING_PER_M[model]
    c_write = cw * p["cache_write"] / 1_000_000.0
    c_read = cr * p["cache_read"] / 1_000_000.0
    c_unc = unc * p["input"] / 1_000_000.0
    c_out = out * p["output"] / 1_000_000.0
    total = c_write + c_read + c_unc + c_out
    return {
        "cache_write_usd": round(c_write, 9),
        "cache_read_usd": round(c_read, 9),
        "uncached_input_usd": round(c_unc, 9),
        "output_usd": round(c_out, 9),
        "total_usd": round(total, 9),
        "cache_write_share": round(c_write / total, 6) if total > 0 else 0.0,
        "cache_read_share": round(c_read / total, 6) if total > 0 else 0.0,
        "uncached_input_share": round(c_unc / total, 6) if total > 0 else 0.0,
        "output_share": round(c_out / total, 6) if total > 0 else 0.0,
    }


def _analyze_p1_counterfactual(run: dict[str, Any]) -> dict[str, Any]:
    """Replay a folded P1 marathon run against a counterfactual no_fold trajectory."""
    model = run["model_name"]
    p = GPT6_PRICING_PER_M[model]
    calls = run["calls"]
    pinned_prefix = int(calls[0]["cache_write"])

    fold_indices: list[int] = []
    nonfold_deltas: list[int] = []
    prev_tier = calls[0].get("tier_tag", "")
    for i, c in enumerate(calls):
        tier = c.get("tier_tag", "")
        if i == 0:
            prev_tier = tier
            continue
        if tier != prev_tier:
            fold_indices.append(i)
        else:
            nonfold_deltas.append(int(c["total_in"]) - int(calls[i - 1]["total_in"]))
        prev_tier = tier

    mean_delta = float(statistics.fmean(nonfold_deltas)) if nonfold_deltas else 0.0
    median_delta = float(statistics.median(nonfold_deltas)) if nonfold_deltas else 0.0

    fold_call_diagnostics: list[dict[str, Any]] = []
    for idx in fold_indices:
        prev_c = calls[idx - 1]
        cur_c = calls[idx]
        net_drop = int(prev_c["total_in"]) - int(cur_c["total_in"])
        rewritten = int(cur_c["cache_write"])
        remaining_calls = len(calls) - idx
        # Estimated excess re-write above what a normal incremental append would write
        excess_write_vs_mean = rewritten - mean_delta
        h_star = wire_fold_breakeven_calls(
            dropped_tokens=max(net_drop + 55.0, 55.0),
            checkpoint_tokens=55.0,
            shifted_tail_tokens=max(rewritten - 55.0 - mean_delta, 0.0),
            prior_epoch_tokens=0.0,
            cache_read_price_per_m=p["cache_read"],
            cache_write_price_per_m=p["cache_write"],
        )
        fold_call_diagnostics.append(
            {
                "call_index": idx,
                "tier_tag": cur_c.get("tier_tag"),
                "prev_total_in": int(prev_c["total_in"]),
                "cur_total_in": int(cur_c["total_in"]),
                "net_tokens_dropped_incl_new_turn": net_drop,
                "cache_read_after_fold": int(cur_c["cache_read"]),
                "cache_write_after_fold": rewritten,
                "estimated_excess_write_vs_mean_delta": round(excess_write_vs_mean, 2),
                "remaining_calls_incl_this": remaining_calls,
                "estimated_h_star_wire": None if h_star == float("inf") else round(h_star, 3),
                "hit_pinned_prefix_only": int(cur_c["cache_read"]) == pinned_prefix,
            }
        )

    # Counterfactual no_fold replays across 3 conservative-to-realistic fold-turn delta assumptions.
    delta_scenarios = {
        "zero_delta_on_fold_turns": 0.0,
        "median_nonfold_delta": median_delta,
        "mean_nonfold_delta": mean_delta,
    }
    observed_cw = int(run["cache_write_tokens"])
    observed_cr = int(run["cache_read_tokens"])
    observed_unc = int(run["uncached_input_tokens"])
    observed_out = int(run["output_tokens"])
    observed_breakdown = _cost_breakdown_usd(model, observed_cw, observed_cr, observed_unc, observed_out)

    counterfactuals: dict[str, dict[str, Any]] = {}
    fold_set = set(fold_indices)
    for scen_name, fold_delta in delta_scenarios.items():
        sim_total_in = int(calls[0]["total_in"])
        sim_prev_in = sim_total_in
        sim_cw = int(calls[0]["cache_write"])
        sim_cr = int(calls[0]["cache_read"])
        sim_unc = int(calls[0]["uncached_in"])
        per_call: list[dict[str, Any]] = [
            {
                "idx": 0,
                "total_in": sim_total_in,
                "cache_read": sim_cr,
                "cache_write": sim_cw,
                "uncached_in": sim_unc,
            }
        ]
        for i in range(1, len(calls)):
            if i in fold_set:
                inc = fold_delta
            else:
                inc = float(int(calls[i]["total_in"]) - int(calls[i - 1]["total_in"]))
            cur_total = sim_prev_in + inc
            cur_unc = int(calls[i]["uncached_in"])
            cur_cr = max(0.0, sim_prev_in - cur_unc)
            cur_cw = max(0.0, cur_total - cur_cr - cur_unc)
            sim_cr += cur_cr
            sim_cw += cur_cw
            sim_unc += cur_unc
            sim_total_in += cur_total
            sim_prev_in = cur_total
            per_call.append(
                {
                    "idx": i,
                    "total_in": round(cur_total, 2),
                    "cache_read": round(cur_cr, 2),
                    "cache_write": round(cur_cw, 2),
                    "uncached_in": cur_unc,
                }
            )
        cf_bd = _cost_breakdown_usd(
            model, round(sim_cw), round(sim_cr), round(sim_unc), observed_out
        )
        fold_delta_usd = observed_breakdown["total_usd"] - cf_bd["total_usd"]
        counterfactuals[scen_name] = {
            "assumed_fold_turn_new_tokens": round(fold_delta, 2),
            "no_fold_total_input_tokens": round(sim_total_in),
            "no_fold_cache_read_tokens": round(sim_cr),
            "no_fold_cache_write_tokens": round(sim_cw),
            "no_fold_uncached_input_tokens": round(sim_unc),
            "no_fold_cost_breakdown": cf_bd,
            "observed_fold_minus_no_fold_usd": round(fold_delta_usd, 9),
            "observed_fold_minus_no_fold_pct": (
                round(fold_delta_usd / cf_bd["total_usd"] * 100.0, 2)
                if cf_bd["total_usd"] > 0
                else 0.0
            ),
            "observed_fold_minus_no_fold_cw_tokens": observed_cw - round(sim_cw),
            "observed_fold_minus_no_fold_cr_tokens": observed_cr - round(sim_cr),
            "per_call_replay": per_call,
        }

    return {
        "run_key": run["run_key"],
        "model_name": model,
        "folds_performed": int(run.get("folds_performed", 0)),
        "call_count": len(calls),
        "pinned_prefix_tokens": pinned_prefix,
        "nonfold_incremental_deltas": nonfold_deltas,
        "mean_nonfold_delta_tokens": round(mean_delta, 2),
        "median_nonfold_delta_tokens": round(median_delta, 2),
        "observed_totals": {
            "total_input_tokens": int(run["total_input_tokens"]),
            "cache_read_tokens": observed_cr,
            "cache_write_tokens": observed_cw,
            "uncached_input_tokens": observed_unc,
            "output_tokens": observed_out,
            "reported_cost_usd": float(run["cost_usd"]),
            "recomputed_cost_breakdown": observed_breakdown,
            "cost_reconciliation_abs_err_usd": round(
                abs(float(run["cost_usd"]) - observed_breakdown["total_usd"]), 9
            ),
        },
        "fold_call_diagnostics": fold_call_diagnostics,
        "counterfactual_no_fold_replays": counterfactuals,
    }


def _build_breakeven_tables(model: str) -> dict[str, Any]:
    p = GPT6_PRICING_PER_M[model]
    rho = p["write_to_read_ratio"]
    c_r = p["cache_read"]
    c_w = p["cache_write"]
    s = 55.0

    # Representative shift parameters grounded in P1 traces:
    # - keep_tail=False: only inflight_ai shifts behind [EPOCH k] (~150 tok)
    # - keep_tail=True: retained tail (AIMessage + ToolMessage group) + inflight_ai (~800 tok)
    # - E_prior: 0 on fold #1, ~110 on fold #3 (two prior ~55-tok checkpoints rewritten)
    scenarios = {
        "idealized_zero_shift_alpha_0_2": {
            "S": s,
            "R_shift": 0.0,
            "E_prior": 0.0,
            "H_ideal_alpha_0_2": round(idealized_fold_breakeven_calls(0.2, rho), 4),
        },
        "keep_tail_false_fold1": {"S": s, "R_shift": 150.0, "E_prior": 0.0},
        "keep_tail_false_fold3": {"S": s, "R_shift": 150.0, "E_prior": 110.0},
        "keep_tail_true_fold1": {"S": s, "R_shift": 800.0, "E_prior": 0.0},
        "keep_tail_true_fold3": {"S": s, "R_shift": 800.0, "E_prior": 110.0},
    }
    horizons = [3, 4, 6, 8, 10, 12]
    tables: dict[str, Any] = {}
    for name, params in scenarios.items():
        rows = []
        for h in horizons:
            w_star = wire_fold_breakeven_dropped_tokens(
                remaining_calls=h,
                checkpoint_tokens=params["S"],
                shifted_tail_tokens=params["R_shift"],
                prior_epoch_tokens=params["E_prior"],
                cache_read_price_per_m=c_r,
                cache_write_price_per_m=c_w,
            )
            sample_drop = max(2500.0, round(w_star + 500.0, -2))
            savings_at_2500 = wire_fold_net_savings_usd(
                dropped_tokens=2500.0,
                remaining_calls=h,
                checkpoint_tokens=params["S"],
                shifted_tail_tokens=params["R_shift"],
                prior_epoch_tokens=params["E_prior"],
                cache_read_price_per_m=c_r,
                cache_write_price_per_m=c_w,
            )
            h_at_sample = wire_fold_breakeven_calls(
                dropped_tokens=sample_drop,
                checkpoint_tokens=params["S"],
                shifted_tail_tokens=params["R_shift"],
                prior_epoch_tokens=params["E_prior"],
                cache_read_price_per_m=c_r,
                cache_write_price_per_m=c_w,
            )
            rows.append(
                {
                    "remaining_calls_H": h,
                    "breakeven_dropped_tokens_W_star": round(w_star, 2),
                    "net_savings_at_2500_drop_usd": round(savings_at_2500, 7),
                    "h_star_at_sample_drop": round(h_at_sample, 2),
                }
            )
        tables[name] = {**params, "rows": rows}
    return tables


def _build_candidate_configs() -> dict[str, dict[str, Any]]:
    """Concrete Wave 2 Step B.2 candidate fold configs for Terra (rho=25) & Luna (rho=12.5)."""
    return {
        "gpt-6.1-terra": {
            "pricing_ratio_rho": 25.0,
            "idealized_H_star_alpha_0_2": round(idealized_fold_breakeven_calls(0.2, 25.0), 4),
            "candidates": {
                "no_fold": {
                    "enable_epoch_folding": False,
                    "rationale": "Exact zero-shift/zero-rewrite baseline; never pays 25x re-write penalty on short/medium runs.",
                },
                "v04_default": {
                    "enable_epoch_folding": True,
                    "fold_cache_hit_weight": 0.1,
                    "fold_write_weight": 1.25,
                    "fold_account_for_tail_shift": False,
                    "keep_tail_on_auto_fold": True,
                    "min_tier2_tokens_for_auto_fold": 4500,
                    "min_turns_between_folds": 4,
                    "fold_expected_remaining_turns": 6,
                    "rationale": "Unmodified v0.4 baseline (assumes rho=12.5, ignores R_shift and E_prior).",
                },
                "terra_shift_aware_no_tail": {
                    "enable_epoch_folding": True,
                    "fold_cache_hit_weight": 0.05,
                    "fold_write_weight": 1.25,
                    "fold_account_for_tail_shift": True,
                    "keep_tail_on_auto_fold": False,
                    "min_tier2_tokens_for_auto_fold": 2400,
                    "min_turns_between_folds": 3,
                    "fold_expected_remaining_turns": 6,
                    "rationale": "Minimal-shift regime (R_shift~inflight AI only). At H=6, S=55, R_shift=150: W*_drop=875 tok (fold #1), 1315 tok (fold #3).",
                },
                "terra_shift_aware_keep_tail": {
                    "enable_epoch_folding": True,
                    "fold_cache_hit_weight": 0.05,
                    "fold_write_weight": 1.25,
                    "fold_account_for_tail_shift": True,
                    "keep_tail_on_auto_fold": True,
                    "min_tier2_tokens_for_auto_fold": 4800,
                    "min_turns_between_folds": 4,
                    "fold_expected_remaining_turns": 6,
                    "rationale": "Preserves latest (AI, Tool) pair; exact gate enforces W_drop > 55 + (24/6)*(55+R_shift+E_prior) ~= 3475..3915 tok.",
                },
            },
        },
        "gpt-6-luna": {
            "pricing_ratio_rho": 12.5,
            "idealized_H_star_alpha_0_2": round(idealized_fold_breakeven_calls(0.2, 12.5), 4),
            "candidates": {
                "no_fold": {
                    "enable_epoch_folding": False,
                    "rationale": "Exact zero-shift/zero-rewrite baseline.",
                },
                "v04_default": {
                    "enable_epoch_folding": True,
                    "fold_cache_hit_weight": 0.1,
                    "fold_write_weight": 1.25,
                    "fold_account_for_tail_shift": False,
                    "keep_tail_on_auto_fold": True,
                    "min_tier2_tokens_for_auto_fold": 4500,
                    "min_turns_between_folds": 4,
                    "fold_expected_remaining_turns": 6,
                    "rationale": "Unmodified v0.4 baseline (rho=12.5 matches Luna, but ignores R_shift and E_prior).",
                },
                "luna_shift_aware_no_tail": {
                    "enable_epoch_folding": True,
                    "fold_cache_hit_weight": 0.01,
                    "fold_write_weight": 0.125,
                    "fold_account_for_tail_shift": True,
                    "keep_tail_on_auto_fold": False,
                    "min_tier2_tokens_for_auto_fold": 1800,
                    "min_turns_between_folds": 3,
                    "fold_expected_remaining_turns": 6,
                    "rationale": "Minimal-shift regime (R_shift~inflight AI only). At H=6, S=55, R_shift=150: W*_drop=448 tok (fold #1), 658 tok (fold #3).",
                },
                "luna_shift_aware_keep_tail": {
                    "enable_epoch_folding": True,
                    "fold_cache_hit_weight": 0.01,
                    "fold_write_weight": 0.125,
                    "fold_account_for_tail_shift": True,
                    "keep_tail_on_auto_fold": True,
                    "min_tier2_tokens_for_auto_fold": 3200,
                    "min_turns_between_folds": 4,
                    "fold_expected_remaining_turns": 6,
                    "rationale": "Preserves latest (AI, Tool) pair; exact gate enforces W_drop > 55 + (11.5/6)*(55+R_shift+E_prior) ~= 1694..1905 tok.",
                },
            },
        },
    }


def main() -> None:
    all_gpt6_runs: list[dict[str, Any]] = []
    aggregates: dict[str, dict[str, Any]] = {
        m: {
            "run_count": 0,
            "cache_write_tokens": 0,
            "cache_read_tokens": 0,
            "uncached_input_tokens": 0,
            "output_tokens": 0,
            "reported_cost_usd": 0.0,
        }
        for m in GPT6_PRICING_PER_M
    }
    p1_replays: dict[str, dict[str, Any]] = {}

    for fname in SOURCE_FILES:
        data = json.loads((RESULTS_DIR / fname).read_text(encoding="utf-8"))
        for r in data["runs"]:
            model = r.get("model_name")
            if model not in GPT6_PRICING_PER_M:
                continue
            cw = int(r["cache_write_tokens"])
            cr = int(r["cache_read_tokens"])
            unc = int(r["uncached_input_tokens"])
            out = int(r["output_tokens"])
            bd = _cost_breakdown_usd(model, cw, cr, unc, out)
            reported = float(r["cost_usd"])
            all_gpt6_runs.append(
                {
                    "source_file": fname,
                    "run_key": r["run_key"],
                    "model_name": model,
                    "workload_id": r["workload_id"],
                    "architecture": r["architecture"],
                    "call_count": int(r["call_count"]),
                    "folds_performed": int(r.get("folds_performed", 0)),
                    "total_input_tokens": int(r["total_input_tokens"]),
                    "cache_write_tokens": cw,
                    "cache_read_tokens": cr,
                    "uncached_input_tokens": unc,
                    "output_tokens": out,
                    "reported_cost_usd": reported,
                    "cost_breakdown": bd,
                    "cost_reconciliation_abs_err_usd": round(abs(reported - bd["total_usd"]), 9),
                }
            )
            agg = aggregates[model]
            agg["run_count"] += 1
            agg["cache_write_tokens"] += cw
            agg["cache_read_tokens"] += cr
            agg["uncached_input_tokens"] += unc
            agg["output_tokens"] += out
            agg["reported_cost_usd"] += reported

            if (
                fname == "live_v04_summary.json"
                and r["workload_id"] == "P1_long_horizon_incident_marathon"
                and r["architecture"] == "strata_v04_marathon"
            ):
                p1_replays[model] = _analyze_p1_counterfactual(r)

    aggregate_summaries: dict[str, Any] = {}
    for model, agg in aggregates.items():
        bd = _cost_breakdown_usd(
            model,
            agg["cache_write_tokens"],
            agg["cache_read_tokens"],
            agg["uncached_input_tokens"],
            agg["output_tokens"],
        )
        aggregate_summaries[model] = {
            **agg,
            "reported_cost_usd": round(agg["reported_cost_usd"], 9),
            "cost_breakdown": bd,
        }

    output = {
        "schema_version": "1.0",
        "source_files_read_only": list(SOURCE_FILES),
        "pricing_per_m": GPT6_PRICING_PER_M,
        "aggregate_4way_cost_breakdown": aggregate_summaries,
        "p1_counterfactual_replays": p1_replays,
        "wire_breakeven_tables": {
            model: _build_breakeven_tables(model) for model in GPT6_PRICING_PER_M
        },
        "candidate_fold_configs_step_b2": _build_candidate_configs(),
        "per_run_4way_cost_breakdown": all_gpt6_runs,
    }
    OUTPUT_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {OUTPUT_PATH} ({len(all_gpt6_runs)} GPT-6 runs)")
    for model, s in aggregate_summaries.items():
        bd = s["cost_breakdown"]
        print(
            f"  {model}: runs={s['run_count']} total=${bd['total_usd']:.6f} "
            f"[write={bd['cache_write_share']*100:.1f}%, read={bd['cache_read_share']*100:.1f}%, "
            f"unc={bd['uncached_input_share']*100:.2f}%, out={bd['output_share']*100:.1f}%]"
        )
    for model, rp in p1_replays.items():
        cf_mean = rp["counterfactual_no_fold_replays"]["mean_nonfold_delta"]
        cf_zero = rp["counterfactual_no_fold_replays"]["zero_delta_on_fold_turns"]
        print(
            f"  P1 {model}: obs=${rp['observed_totals']['reported_cost_usd']:.6f} (cw={rp['observed_totals']['cache_write_tokens']}), "
            f"no_fold[zero]=${cf_zero['no_fold_cost_breakdown']['total_usd']:.6f} (diff {cf_zero['observed_fold_minus_no_fold_pct']:+.2f}%), "
            f"no_fold[mean]=${cf_mean['no_fold_cost_breakdown']['total_usd']:.6f} (diff {cf_mean['observed_fold_minus_no_fold_pct']:+.2f}%)"
        )


if __name__ == "__main__":
    main()
