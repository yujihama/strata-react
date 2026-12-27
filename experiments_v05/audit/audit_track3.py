"""Independent audit script for Track 3 (folding-physics)."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
import re
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
T3 = ROOT / "experiments_v05" / "track3_folding_physics"

# Pricing from benchmarks/live_models.py
ANTHROPIC = {
    "claude-sonnet-5-6": {"input": 3.00, "cache_write": 3.75, "cache_read": 0.30, "output": 15.00},
    "claude-haiku-5-5": {"input": 1.00, "cache_write": 1.25, "cache_read": 0.10, "output": 5.00},
}
OPENAI = {
    "gpt-6.1-terra": {"input": 1.00, "cache_write": 1.25, "cache_read": 0.05, "output": 5.00},
    "gpt-6-luna": {"input": 0.10, "cache_write": 0.125, "cache_read": 0.01, "output": 0.50},
}

SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_-]{12,}"),
    re.compile(r"sk-or-[A-Za-z0-9_-]{12,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"ANTHROPIC_API_KEY\s*=\s*['\"]?[A-Za-z0-9_-]{12,}"),
    re.compile(r"OPENAI_API_KEY\s*=\s*['\"]?[A-Za-z0-9_-]{12,}"),
    re.compile(r"OPENROUTER_API_KEY\s*=\s*['\"]?[A-Za-z0-9_-]{12,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}"),
]


def scan_secrets(directory: pathlib.Path) -> list[str]:
    hits = []
    for p in sorted(directory.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                hits.append(f"{p.relative_to(ROOT)}: matched {pat.pattern}")
    return hits


def check_baseline_invariance() -> dict:
    base = json.loads((ROOT / "experiments_v05/audit/baseline_hashes.json").read_text(encoding="utf-8"))
    changed = []
    missing = []
    for rel, expected in base.items():
        fp = ROOT / rel
        if not fp.exists():
            missing.append(rel)
            continue
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != expected:
            changed.append((rel, expected, actual))
    from strata_react.abi import KernelABI
    abi_bytes = KernelABI().serialized_tools_json().encode("utf-8")
    return {
        "checked_files": len(base),
        "changed": changed,
        "missing": missing,
        "kernel_abi_bytes": len(abi_bytes),
        "kernel_abi_sha256": hashlib.sha256(abi_bytes).hexdigest(),
    }


def bootstrap_mean_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(vals)
    mean = sum(vals) / n
    boots = []
    for _ in range(n_boot):
        s = sum(vals[rng.randrange(n)] for _ in range(n))
        boots.append(s / n)
    boots.sort()
    return mean, boots[int(0.025 * n_boot)], boots[min(n_boot - 1, int(0.975 * n_boot))]


def sign_test_two_sided(diffs: list[float]) -> float:
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p)


def wilcoxon_normal_approx(diffs: list[float]) -> float:
    nz = [d for d in diffs if abs(d) > 1e-15]
    n = len(nz)
    if n == 0:
        return 1.0
    abs_sorted = sorted((abs(d), i, d) for i, d in enumerate(nz))
    ranks = [0.0] * n
    i = 0
    tie_corr = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs_sorted[j + 1][0] == abs_sorted[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[abs_sorted[k][1]] = avg_rank
        t = j - i + 1
        if t > 1:
            tie_corr += t * (t * t - 1)
        i = j + 1
    w_pos = sum(ranks[idx] for idx, d in enumerate(nz) if d > 0)
    w_neg = sum(ranks[idx] for idx, d in enumerate(nz) if d < 0)
    w = min(w_pos, w_neg)
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 0:
        return 1.0
    z = (abs(w - mean_w) - 0.5) / math.sqrt(var_w)
    return math.erfc(max(0.0, z) / math.sqrt(2.0))


def audit_sim() -> dict:
    path = T3 / "sim_2400_traces.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = json.loads((T3 / "sim_2400_summary.json").read_text(encoding="utf-8"))
    by_key = defaultdict(dict)
    for r in rows:
        key = (r["provider"], r["trace_id"])
        by_key[key][r["policy"]] = r

    # Check primary 2400 rows vs ablations
    providers = sorted({r["provider"] for r in rows})
    policies = sorted({r["policy"] for r in rows})
    horizons = sorted({r["horizon"] for r in rows})

    results = {}
    for prov in providers:
        results[prov] = {}
        for pol in policies:
            if pol == "never_fold":
                continue
            pct_diffs = []
            cost_diffs = []
            for (pr, tid), polmap in sorted(by_key.items()):
                if pr != prov or "never_fold" not in polmap or pol not in polmap:
                    continue
                base_c = polmap["never_fold"]["total_cost_usd"]
                cur_c = polmap[pol]["total_cost_usd"]
                if base_c > 0:
                    pct_diffs.append(100.0 * (cur_c - base_c) / base_c)
                    cost_diffs.append(cur_c - base_c)
            if pct_diffs:
                m, lo, hi = bootstrap_mean_ci(pct_diffs, n_boot=2000, seed=1234)
                results[prov][pol] = {
                    "n": len(pct_diffs),
                    "mean_pct": round(m, 3),
                    "ci95": [round(lo, 3), round(hi, 3)],
                    "wilcoxon_p": wilcoxon_normal_approx(cost_diffs),
                    "sign_p": sign_test_two_sided(cost_diffs),
                }

    # Per-horizon check for v05_adaptive_H_structured vs never_fold and vs wireshift_static_H_structured
    per_h = {}
    for prov in providers:
        per_h[prov] = {}
        for h in horizons:
            diffs_vs_never = []
            diffs_vs_static_struct = []
            for (pr, tid), polmap in sorted(by_key.items()):
                if pr != prov or "never_fold" not in polmap:
                    continue
                if polmap["never_fold"]["horizon"] != h:
                    continue
                base_c = polmap["never_fold"]["total_cost_usd"]
                if "v05_adaptive_H_structured" in polmap:
                    c5 = polmap["v05_adaptive_H_structured"]["total_cost_usd"]
                    diffs_vs_never.append(100.0 * (c5 - base_c) / base_c)
                    if "wireshift_static_H_structured" in polmap:
                        cs = polmap["wireshift_static_H_structured"]["total_cost_usd"]
                        diffs_vs_static_struct.append(100.0 * (c5 - cs) / cs)
            entry = {}
            if diffs_vs_never:
                m, lo, hi = bootstrap_mean_ci(diffs_vs_never, 2000, 1234)
                entry["v05_vs_never"] = {"n": len(diffs_vs_never), "mean_pct": round(m, 3), "ci95": [round(lo, 3), round(hi, 3)], "wilcoxon_p": wilcoxon_normal_approx(diffs_vs_never)}
            if diffs_vs_static_struct:
                m, lo, hi = bootstrap_mean_ci(diffs_vs_static_struct, 2000, 1234)
                entry["v05_vs_static_struct"] = {"n": len(diffs_vs_static_struct), "mean_pct": round(m, 3), "ci95": [round(lo, 3), round(hi, 3)], "wilcoxon_p": wilcoxon_normal_approx(diffs_vs_static_struct)}
            per_h[prov][str(h)] = entry

    return {
        "total_jsonl_rows": len(rows),
        "providers": providers,
        "policies": policies,
        "horizons": horizons,
        "summary_keys": list(summary.keys()),
        "pooled_vs_never": results,
        "per_horizon": per_h,
    }


def audit_live() -> dict:
    raw_path = T3 / "live_track3_raw.jsonl"
    runs = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    total_reported = 0.0
    total_recomputed = 0.0
    max_run_diff = 0.0
    seen_call_sigs = set()
    dup_calls = 0
    errors = []
    run_details = []
    for r in runs:
        model = r.get("model_name", "")
        calls = r.get("calls") or []
        rep_cost = float(r.get("cost_usd", 0.0))
        total_reported += rep_cost
        recomp_run = 0.0
        for c in calls:
            unc = int(c.get("uncached_in", 0))
            cw = int(c.get("cache_write", 0))
            cr = int(c.get("cache_read", 0))
            out = int(c.get("out", 0))
            if model in ANTHROPIC:
                rates = ANTHROPIC[model]
            elif model in OPENAI:
                rates = OPENAI[model]
            else:
                rates = None
                errors.append(f"Unknown model {model}")
            if rates:
                cc = (unc * rates["input"] + cw * rates["cache_write"] + cr * rates["cache_read"] + out * rates["output"]) / 1e6
                recomp_run += cc
            sig = (r.get("pair_id"), r.get("architecture"), c.get("idx"), c.get("start_ms"), c.get("end_ms"), unc, cw, cr, out)
            if sig in seen_call_sigs:
                dup_calls += 1
            seen_call_sigs.add(sig)
        total_recomputed += recomp_run
        diff = abs(rep_cost - recomp_run)
        max_run_diff = max(max_run_diff, diff)
        run_details.append({
            "pair": r.get("pair_id"),
            "slot": r.get("order_slot"),
            "arm": r.get("architecture"),
            "model": model,
            "strict": r.get("strict_task_success"),
            "pin": r.get("pinned_recall_of_3"),
            "http400": r.get("http_400_error"),
            "calls": len(calls),
            "c0_cr": calls[0].get("cache_read") if calls else None,
            "c0_cw": calls[0].get("cache_write") if calls else None,
            "rep_cost": round(rep_cost, 6),
            "recomp_cost": round(recomp_run, 6),
            "cost_diff": round(diff, 7),
            "error": (r.get("error") or "")[:60],
            "folds": r.get("folds_applied"),
            "cp_tokens": r.get("committed_cp_tokens"),
            "schema_b": (r.get("tool_schema_bytes_first"), r.get("tool_schema_bytes_last")),
            "total_in": r.get("total_input_tokens"),
            "cw": r.get("cache_write_tokens"),
            "cr": r.get("cache_read_tokens"),
            "out": r.get("output_tokens"),
        })
    return {
        "run_count": len(runs),
        "total_reported_usd": round(total_reported, 6),
        "total_recomputed_usd": round(total_recomputed, 6),
        "max_run_cost_diff_usd": round(max_run_diff, 8),
        "duplicate_calls": dup_calls,
        "errors": errors,
        "runs": run_details,
    }


def main() -> None:
    report = {
        "secrets": scan_secrets(T3),
        "baseline": check_baseline_invariance(),
        "sim": audit_sim(),
        "live": audit_live(),
    }
    out = ROOT / "runs/track3_audit.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "secrets": report["secrets"],
        "baseline_changed": report["baseline"]["changed"],
        "baseline_missing": report["baseline"]["missing"],
        "abi": (report["baseline"]["kernel_abi_bytes"], report["baseline"]["kernel_abi_sha256"]),
        "sim_rows": report["sim"]["total_jsonl_rows"],
        "sim_policies": report["sim"]["policies"],
        "live_runs": report["live"]["run_count"],
        "live_cost_reported": report["live"]["total_reported_usd"],
        "live_cost_recomputed": report["live"]["total_recomputed_usd"],
        "live_max_diff": report["live"]["max_run_cost_diff_usd"],
        "live_dups": report["live"]["duplicate_calls"],
    }, indent=2))
    print("\n--- POOLED VS NEVER ---")
    for prov, pmap in report["sim"]["pooled_vs_never"].items():
        print(prov)
        for pol, stats in pmap.items():
            print(f"  {pol:32s}: n={stats['n']:3d} mean={stats['mean_pct']:+7.3f}% CI={stats['ci95']} wilcoxon_p={stats['wilcoxon_p']:.3e} sign_p={stats['sign_p']:.3e}")
    print("\n--- PER HORIZON (v05_adaptive_H_structured vs never_fold) ---")
    for prov, hmap in report["sim"]["per_horizon"].items():
        for h, d in hmap.items():
            v = d.get("v05_vs_never", {})
            print(f"  {prov:20s} T={h:>2s}: mean={v.get('mean_pct', 0):+7.3f}% CI={v.get('ci95')} p={v.get('wilcoxon_p', 1):.3e}")
    s = json.loads((T3 / "sim_2400_summary.json").read_text(encoding="utf-8"))
    print("\n--- CHECKPOINT RECALL ---")
    print(json.dumps(s["checkpoint_recall"], indent=2))
    print("\n--- PARITY ---")
    print(json.dumps(s["parity_check"], indent=2))
    print("\n--- ABLATIONS ---")
    for name, pmap in s["ablations_and_sensitivity"].items():
        vals = [f"{pr}={d['vs_never_fold']['mean_delta_pct']:+.2f}% {d['vs_never_fold']['delta_pct_ci95']} p={d['vs_never_fold']['wilcoxon_p']}" for pr, d in pmap.items()]
        print(f"  {name:32s}: " + " ; ".join(vals))
    print("\n--- LIVE RUNS ---")
    for r in report["live"]["runs"]:
        print(r)
    # Also inspect T3_terra_r1 v04 cache drops to verify claim of 7 cliffs to cr=3000
    raw_runs = [json.loads(line) for line in (T3 / "live_track3_raw.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    for rr in raw_runs:
        if rr["pair_id"] == "T3_terra_r1" and rr["architecture"] == "v04_strata_middleware":
            cliffs = [c["idx"] for i, c in enumerate(rr["calls"]) if i > 0 and c["cache_read"] < rr["calls"][i-1]["cache_read"] - 64]
            cr_vals = [(c["idx"], c["cache_read"], c["cache_write"]) for c in rr["calls"] if c["idx"] in cliffs]
            print("\nT3_terra_r1 v04 cliffs:", cr_vals)
        if rr["committed_cp_texts"]:
            print(f"\nCP texts for {rr['pair_id']}/{rr['architecture']}:", list(zip(rr["committed_cp_tokens"], rr["committed_cp_texts"])))


if __name__ == "__main__":
    main()
