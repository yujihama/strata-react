"""Independent audit script for Track 1 (dag-runtime)."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
import re
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
T1 = ROOT / "experiments_v05" / "track1_dag_runtime"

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


def scan_secrets(d: pathlib.Path) -> list[str]:
    hits = []
    for p in sorted(d.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(t):
                hits.append(f"{p.relative_to(ROOT)}: {pat.pattern}")
    return hits


def boot_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(vals)
    m = sum(vals) / n
    bs = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return m, bs[int(0.025 * n_boot)], bs[min(n_boot - 1, int(0.975 * n_boot))]


def wilcoxon_p(diffs: list[float]) -> float:
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    abs_sorted = sorted((abs(d), i, d) for i, d in enumerate(nz))
    ranks = [0.0] * n
    i = 0
    tc = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_sorted[j + 1][0] - abs_sorted[i][0]) < 1e-12:
            j += 1
        ar = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[abs_sorted[k][1]] = ar
        t = j - i + 1
        if t > 1:
            tc += t * (t * t - 1)
        i = j + 1
    if n <= 15:
        w_obs = sum(ranks[idx] for idx, d in enumerate(nz) if d > 0)
        tot = 1 << n
        lo = sum(1 for mask in range(tot) if sum(ranks[b] for b in range(n) if (mask >> b) & 1) <= w_obs + 1e-9)
        hi = sum(1 for mask in range(tot) if sum(ranks[b] for b in range(n) if (mask >> b) & 1) >= w_obs - 1e-9)
        return min(1.0, 2.0 * min(lo, hi) / tot)
    w_pos = sum(ranks[idx] for idx, d in enumerate(nz) if d > 0)
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tc) / 24.0
    z = (abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w)
    return math.erfc(max(0.0, z) / math.sqrt(2.0))


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    base = json.loads((ROOT / "experiments_v05/audit/baseline_hashes.json").read_text(encoding="utf-8"))
    missing = [rel for rel in base if not (ROOT / rel).is_file()]
    print("baseline_missing:", missing)
    changed = [rel for rel, h in base.items() if rel not in missing and hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != h]
    from strata_react.abi import KernelABI
    abi_b = KernelABI().serialized_tools_json().encode("utf-8")
    print("secrets:", scan_secrets(T1))
    print("baseline_changed:", changed)
    print("abi:", len(abi_b), hashlib.sha256(abi_b).hexdigest())

    # Check stress suite
    sr = load_jsonl(T1 / "stress_raw.jsonl")
    by_tkp = defaultdict(dict)
    orders_by_tk = defaultdict(lambda: defaultdict(int))
    for r in sr:
        tk = (r["topology"], r["max_concurrency"])
        by_tkp[(tk, r["pair_idx"])][r["arm"]] = r
        orders_by_tk[tk][f"{r['arm']}:{r['order']}"] += 1
    print(f"\nstress rows={len(sr)}")
    for tk in sorted(orders_by_tk):
        arms = sorted({r["arm"] for r in sr if (r["topology"], r["max_concurrency"]) == tk})
        print(f"  {tk}: arms={arms} sample_orders={dict(list(orders_by_tk[tk].items())[:6])}")

    contrasts = [
        (("T1_fork_join", None), "v04_barrier", "v05_event"),
        (("T2_diamond", None), "v04_barrier", "v05_event"),
        (("T3_hedged_early_unblock", None), "v04_barrier", "v05_event_redirect"),
        (("T4_fanout12", 2), "event_fifo", "event_cp"),
        (("T4_fanout12", 4), "event_fifo", "event_cp"),
        (("T4_fanout12", 8), "event_fifo", "event_cp"),
        (("T5_upstream_failure_cascade", None), "v04_barrier", "v05_event_short_circuit"),
        (("T4_congested_fanout_12", 2), "event_outdeg", "event_cp"),
        (("T4_congested_fanout_12", 4), "event_outdeg", "event_cp"),
        (("T4_congested_fanout_12", 8), "event_outdeg", "event_cp"),
        (("T6_congested_hedge_hetero", 2), "barrier_fifo_eager", "event_cp_eager"),
        (("T6_congested_hedge_hetero", 4), "barrier_fifo_eager", "event_cp_eager"),
        (("T6_congested_hedge_hetero", 2), "event_cp_eager", "event_cp_defer"),
        (("T6_congested_hedge_hetero", 4), "event_cp_eager", "event_cp_defer"),
        (("T7_symmetric_null", None), "v04_barrier", "v05_event"),
    ]
    topos_seen = sorted({(r["topology"], r["max_concurrency"]) for r in sr})
    print("topos_seen:", topos_seen)
    for tk, a, b in contrasts:
        # match topology prefix
        matches = [t for t in topos_seen if t[0].startswith(tk[0][:3]) and t[1] == tk[1]]
        if not matches:
            continue
        m_tk = matches[0]
        avail_arms = sorted({r["arm"] for r in sr if (r["topology"], r["max_concurrency"]) == m_tk})
        if a not in avail_arms or b not in avail_arms:
            print(f"  SKIP {m_tk} ({a} vs {b}) -> avail={avail_arms}")
            continue
        diffs = [by_tkp[(m_tk, p)][a]["wall_ms"] - by_tkp[(m_tk, p)][b]["wall_ms"] for p in range(48) if a in by_tkp[(m_tk, p)] and b in by_tkp[(m_tk, p)]]
        mean_d, lo, hi = boot_ci(diffs, 2000, 42)
        print(f"  {str(m_tk):34s} {a:18s} vs {b:18s} n={len(diffs)} save={mean_d:+7.2f} [{lo:+7.2f},{hi:+7.2f}] p={wilcoxon_p(diffs):.3e}")

    # Check live suite
    lr = load_jsonl(T1 / "live_raw.jsonl")
    total_rep = 0.0
    total_recomp = 0.0
    max_diff = 0.0
    call_sigs = set()
    dups = 0
    total_calls = 0
    print(f"\nlive runs={len(lr)}")
    for r in lr:
        rep = float(r["cost_usd"])
        total_rep += rep
        rc_run = 0.0
        assert r["tools_bytes"] == 2162
        assert r["tools_sha256"] == "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"
        for mname, mdata in r["per_model"].items():
            rates = ANTHROPIC.get(mname) or OPENAI.get(mname)
            assert rates, f"Unknown model {mname}"
            for c in mdata.get("call_records", []):
                total_calls += 1
                unc = int(c["total_in"]) - int(c["cache_read"]) - int(c["cache_write"])
                cc = (unc * rates["input"] + c["cache_write"] * rates["cache_write"] + c["cache_read"] * rates["cache_read"] + c["out"] * rates["output"]) / 1e6
                rc_run += cc
                sig = (r["stage"], r["pair_idx"], r["arm"], mname, c.get("agent_id"), c.get("wave_id"), c.get("wall_ms"), c["total_in"], c["cache_write"], c["cache_read"], c["out"])
                if sig in call_sigs:
                    dups += 1
                call_sigs.add(sig)
        total_recomp += rc_run
        max_diff = max(max_diff, abs(rep - rc_run))
    print(f"live total_calls={total_calls} dups={dups} rep=${total_rep:.6f} recomp=${total_recomp:.6f} max_diff=${max_diff:.8f}")

    # OpenAI paired N=6 stats
    oai = [r for r in lr if r["provider"] == "openai" and r["stage"] == "main"]
    if not oai:
        print("stages:", sorted({(r["provider"], r["stage"]) for r in lr}))
        oai = [r for r in lr if r["provider"] == "openai" and r["pair_idx"] >= 0 and "pilot" not in str(r["stage"])]
    by_p = defaultdict(dict)
    pos_counts = defaultdict(lambda: defaultdict(int))
    for r in oai:
        by_p[r["pair_idx"]][r["arm"]] = r
        pos_counts[r["arm"]][tuple(r["order"]).index(r["arm"])] += 1
    print("OpenAI main pairs:", len(by_p), "orders:", {k: dict(v) for k, v in pos_counts.items()})
    for a, b, key in [
        ("v04_homo_barrier", "v05_homo_event", "wall_ms"),
        ("v04_homo_barrier", "v05_homo_event", "cost_usd"),
        ("v04_homo_barrier", "v05_hetero_event", "cost_usd"),
        ("v05_homo_event", "v05_hetero_event", "cost_usd"),
        ("v04_homo_barrier", "v05_hetero_event", "wall_ms"),
        ("v04_homo_barrier", "v05_hetero_event", "accuracy_score"),
    ]:
        ps = sorted(k for k in by_p if a in by_p[k] and b in by_p[k])
        if ps:
            diffs = [by_p[k][a][key] - by_p[k][b][key] for k in ps]
            m, lo, hi = boot_ci(diffs, 2000, 42)
            print(f"  {a} - {b} ({key:14s}) n={len(ps)} mean={m:+.6f} CI=[{lo:+.6f},{hi:+.6f}] W_p={wilcoxon_p(diffs):.5f}")

    # Verify cross-role cache_read=1225 in v05_hetero_event
    for r in oai:
        if r["arm"] == "v05_hetero_event" and r["pair_idx"] == 1:
            print("\nSample v05_hetero_event pair 1 per_model call_records:")
            for mn, md in r["per_model"].items():
                print(" ", mn, [(c.get("agent_id"), c.get("cache_read"), c.get("cache_write"), c.get("stop_reason")) for c in md.get("call_records", [])])

    # Anthropic runs
    print("\nAnthropic runs:")
    for r in lr:
        if r["provider"] == "anthropic":
            print(f"  {r['stage']} p{r['pair_idx']} {r['arm']}: wall={r['wall_ms']:.1f} usd={r['cost_usd']:.6f} coh={r['all_pools_coherent']} acc={r['accuracy_score']}")
            for mn, md in r["per_model"].items():
                print("    ", mn, [(c.get("agent_id"), c.get("cache_read"), c.get("cache_write"), c.get("out"), c.get("stop_reason")) for c in md.get("call_records", [])])

    # Temperature check in run_live_dag_experiment.py
    src_live = (T1 / "run_live_dag_experiment.py").read_text(encoding="utf-8")
    temp_lines = [(i, l.strip()) for i, l in enumerate(src_live.splitlines(), 1) if "temperature" in l.lower()]
    print("\ntemperature mentions in run_live_dag_experiment.py:", temp_lines)


if __name__ == "__main__":
    main()
