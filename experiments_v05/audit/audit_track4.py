"""Independent audit script for Track 4 (cow-hedging)."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
import re
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
T4 = ROOT / "experiments_v05" / "track4_cow_hedging"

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


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(vals)
    mean = sum(vals) / n
    boots = [sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    boots.sort()
    return mean, boots[int(0.025 * n_boot)], boots[min(n_boot - 1, int(0.975 * n_boot))]


def wilcoxon_p(diffs: list[float]) -> float:
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    if n <= 15:
        # Exact two-sided Wilcoxon signed-rank test (with average ranks for ties)
        abs_sorted = sorted((abs(d), i, d) for i, d in enumerate(nz))
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(abs_sorted[j + 1][0] - abs_sorted[i][0]) < 1e-12:
                j += 1
            ar = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[abs_sorted[k][1]] = ar
            i = j + 1
        w_obs = sum(ranks[idx] for idx, d in enumerate(nz) if d > 0)
        total = 1 << n
        lo_cnt = 0
        hi_cnt = 0
        for mask in range(total):
            w = sum(ranks[b] for b in range(n) if (mask >> b) & 1)
            if w <= w_obs + 1e-9:
                lo_cnt += 1
            if w >= w_obs - 1e-9:
                hi_cnt += 1
        return min(1.0, 2.0 * min(lo_cnt, hi_cnt) / total)
    abs_sorted = sorted((abs(d), i, d) for i, d in enumerate(nz))
    ranks = [0.0] * n
    i = 0
    tie_corr = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_sorted[j + 1][0] - abs_sorted[i][0]) < 1e-12:
            j += 1
        ar = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[abs_sorted[k][1]] = ar
        t = j - i + 1
        if t > 1:
            tie_corr += t * (t * t - 1)
        i = j + 1
    w_pos = sum(ranks[idx] for idx, d in enumerate(nz) if d > 0)
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 0:
        return 1.0
    z = (abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w)
    return math.erfc(max(0.0, z) / math.sqrt(2.0))


def sign_p(diffs: list[float]) -> float:
    pos = sum(1 for d in diffs if d > 1e-12)
    neg = sum(1 for d in diffs if d < -1e-12)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    base = json.loads((ROOT / "experiments_v05/audit/baseline_hashes.json").read_text(encoding="utf-8"))
    missing = [rel for rel in base if not (ROOT / rel).is_file()]
    print("baseline_missing:", missing)
    changed = [rel for rel, h in base.items() if rel not in missing and hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != h]
    from strata_react.abi import KernelABI
    abi_b = KernelABI().serialized_tools_json().encode("utf-8")

    print("secrets:", scan_secrets(T4))
    print("baseline_changed:", changed)
    print("abi:", len(abi_b), hashlib.sha256(abi_b).hexdigest())

    # S1 case-clustered (average over AB and BA orders per case_id)
    print("\n--- S1 (ungated vs ready, case-clustered) ---")
    s1 = load_jsonl(T4 / "data/sim_s1_raw.jsonl")
    by_rc = defaultdict(list)
    for r in s1:
        by_rc[(r["regime"], r["case_id"])].append(r)
    for reg in sorted({r["regime"] for r in s1}):
        diffs_u, diffs_g, gf = [], [], []
        for (rg, cid), rs in sorted(by_rc.items()):
            if rg != reg:
                continue
            diffs_u.append(sum(x["ready_ms"] - x["ungated_ms"] for x in rs) / len(rs))
            diffs_g.append(sum(x["ready_ms"] - x["gated_ms"] for x in rs) / len(rs))
            gf.append(sum(float(x["gate_fired"]) for x in rs) / len(rs))
        mu, lu, hu = bootstrap_ci(diffs_u)
        mg, lg, hg = bootstrap_ci(diffs_g)
        print(f"  {reg:20s} n={len(diffs_u)} gate={sum(gf)/len(gf):.2f} ungated={mu:+.2f} [{lu:+.2f},{hu:+.2f}] p={wilcoxon_p(diffs_u):.2e} | gated={mg:+.2f} [{lg:+.2f},{hg:+.2f}]")

    # S2 case-clustered
    print("\n--- S2 (single - cow_dual, case-clustered) ---")
    s2 = load_jsonl(T4 / "data/sim_s2_raw.jsonl")
    by_rc2 = defaultdict(list)
    for r in s2:
        by_rc2[(r["regime"], r["case_id"])].append(r)
    for reg in sorted({r["regime"] for r in s2}):
        dl, dc = [], []
        for (rg, cid), rs in sorted(by_rc2.items()):
            if rg != reg:
                continue
            dl.append(sum(x["single_ms"] - x["cow_dual_ms"] for x in rs) / len(rs))
            dc.append(sum(x["single_cost_usd"] - x["cow_dual_cost_usd"] for x in rs) / len(rs))
        ml, ll, hl = bootstrap_ci(dl)
        mc, lc, hc = bootstrap_ci(dc)
        print(f"  {reg:20s} n={len(dl)} lat={ml:+.1f} [{ll:+.1f},{hl:+.1f}] p={wilcoxon_p(dl):.3e} | cost={mc:+.6f} [{lc:+.6f},{hc:+.6f}]")

    # S3 case-clustered
    print("\n--- S3 (staggered cascade vs strong, case-clustered) ---")
    s3 = load_jsonl(T4 / "data/sim_s3_raw.jsonl")
    by_rc3 = defaultdict(list)
    for r in s3:
        by_rc3[(r["regime"], r["case_id"])].append(r)
    for reg in sorted({r["regime"] for r in s3}):
        dcost, dacc_stag, dacc_strong = [], [], []
        for (rg, cid), rs in sorted(by_rc3.items()):
            if rg != reg:
                continue
            dcost.append(sum(x["pure_strong_cost_usd"] - x["cow_staggered_cascade_cost_usd"] for x in rs) / len(rs))
            dacc_stag.append(sum(float(x["cow_staggered_cascade_correct"]) for x in rs) / len(rs))
            dacc_strong.append(sum(float(x["pure_strong_correct"]) for x in rs) / len(rs))
        mc, lc, hc = bootstrap_ci(dcost)
        print(f"  {reg:20s} n={len(dcost)} acc_strong={sum(dacc_strong)/len(dacc_strong):.2f} acc_stag={sum(dacc_stag)/len(dacc_stag):.2f} save_usd={mc:+.6f} [{lc:+.6f},{hc:+.6f}] p={wilcoxon_p(dcost):.3e}")

    # Live audit
    print("\n--- LIVE AUDIT (pilot + main) ---")
    pilot = load_jsonl(T4 / "data/live_pilot.jsonl")
    main_runs = load_jsonl(T4 / "data/live_main.jsonl")
    all_live = pilot + main_runs
    seen_uids = set()
    dup_uids = 0
    total_calls = 0
    total_rep = 0.0
    total_recomp = 0.0
    max_call_err = 0.0
    by_model = defaultdict(float)
    temp_hits = []
    for r in all_live:
        total_rep += float(r["total_cost_usd"])
        for c in r["calls"]:
            total_calls += 1
            uid = c["call_uid"]
            if uid in seen_uids:
                dup_uids += 1
            seen_uids.add(uid)
            m = c["model_name"]
            rates = ANTHROPIC.get(m) or OPENAI.get(m)
            assert rates, f"Unknown model {m}"
            cc = (c["uncached_in"] * rates["input"] + c["cache_write"] * rates["cache_write"] + c["cache_read"] * rates["cache_read"] + c["out"] * rates["output"]) / 1e6
            max_call_err = max(max_call_err, abs(cc - float(c["cost_usd"])))
            total_recomp += cc
            by_model[m] += cc
    # Check temperature in live_eval.py
    le_text = (T4 / "live_eval.py").read_text(encoding="utf-8")
    for i, line in enumerate(le_text.splitlines(), 1):
        if "temperature" in line.lower():
            temp_hits.append((i, line.strip()))
    print(f"runs={len(all_live)} (pilot={len(pilot)}, main={len(main_runs)}) calls={total_calls} dup_uids={dup_uids}")
    print(f"total_reported={total_rep:.6f} total_recomputed={total_recomp:.6f} max_call_err={max_call_err:.8f}")
    print("by_model:", {k: round(v, 6) for k, v in sorted(by_model.items())})
    print("temperature mentions in live_eval.py:", temp_hits)

    # OpenAI main paired stats
    print("  main providers:", sorted({r["provider"] for r in main_runs}))
    oai = [r for r in main_runs if "openai" in r["provider"]]
    by_task = defaultdict(dict)
    orders = defaultdict(set)
    for r in oai:
        by_task[r["task_id"]][r["arm"]] = r
        orders[r["task_id"]].add((r["order_tag"], r["arm"]))
    print("\nOpenAI main tasks:", len(by_task))
    for arm in ("pure_cheap", "pure_strong", "simultaneous_hedge", "cow_staggered_cascade"):
        rs = [by_task[t][arm] for t in sorted(by_task)]
        pub = sum(int(x["public_pass"]) for x in rs)
        hold = sum(int(x["holdout_pass"]) for x in rs)
        rb = sum(int(x["rollback_clean"]) for x in rs)
        mean_c = sum(x["total_cost_usd"] for x in rs) / len(rs)
        walls = sorted(x["wall_to_commit_ms"] for x in rs)
        print(f"  {arm:22s}: pub={pub}/{len(rs)} hold={hold}/{len(rs)} rb={rb}/{len(rs)} mean_usd={mean_c:.6f} total={sum(x['total_cost_usd'] for x in rs):.6f} walls={[round(w) for w in walls]}")
    for label, a, b, key in [
        ("cascade_vs_sim_cost", "simultaneous_hedge", "cow_staggered_cascade", "total_cost_usd"),
        ("cascade_vs_strong_cost", "pure_strong", "cow_staggered_cascade", "total_cost_usd"),
        ("sim_vs_strong_wall", "pure_strong", "simultaneous_hedge", "wall_to_commit_ms"),
        ("cascade_vs_strong_wall", "pure_strong", "cow_staggered_cascade", "wall_to_commit_ms"),
    ]:
        diffs = [by_task[t][a][key] - by_task[t][b][key] for t in sorted(by_task)]
        m, lo, hi = bootstrap_ci(diffs, 2000, 42)
        print(f"  {label:24s}: mean={m:+.6f} CI=[{lo:+.6f}, {hi:+.6f}] W_p={wilcoxon_p(diffs):.5f} S_p={sign_p(diffs):.5f}")
    # Check order tags
    print("  OpenAI order tags:", sorted({(r["task_id"], r["order_tag"]) for r in oai}))
    # Anthropic main
    ant = [r for r in main_runs if r["provider"] == "anthropic"]
    print("\nAnthropic main runs:", len(ant))
    for r in ant:
        print(f"  {r['task_id']:18s} {r['arm']:22s} win={r['winner_role']:6s} stag={r['stagger_triggered']} wall={r['wall_to_commit_ms']:.0f} drain={r['drain_extra_ms']:.0f} hold={r['holdout_pass']} usd={r['total_cost_usd']:.6f}")


if __name__ == "__main__":
    main()
