"""Independent audit script for Track 2 (dataplane-eag)."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
import re
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
T2 = ROOT / "experiments_v05" / "track2_dataplane_eag"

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


def sign_p(diffs: list[float]) -> float:
    pos = sum(1 for d in diffs if d > 1e-12)
    neg = sum(1 for d in diffs if d < -1e-12)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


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
    print("secrets:", scan_secrets(T2))
    print("baseline_changed:", changed)
    print("abi:", len(abi_b), hashlib.sha256(abi_b).hexdigest())

    # Offline summary check
    off_sum = json.loads((T2 / "offline_summary.json").read_text(encoding="utf-8"))
    print("\noffline_summary keys:", list(off_sum.keys()))
    print("  security_audit:", json.dumps(off_sum.get("security_audit"), indent=2))
    print("  leaf_commit_suite mix:", json.dumps(off_sum.get("leaf_commit_suite", {}).get("realistic_mix"), indent=2)[:800])
    off_rows = load_jsonl(T2 / "offline_raw.jsonl")
    suites = defaultdict(list)
    for r in off_rows:
        suites[r["suite"]].append(r)
    print("offline suites:", {k: len(v) for k, v in sorted(suites.items())})
    for sname in ("offline_telemetry_buried_200kb", "offline_w4_hard_invoices"):
        if sname in suites:
            rs = suites[sname]
            print(f"  {sname}: n={len(rs)} insp30={sum(r['insp30_ok'] for r in rs)} v1={sum(r['v1_ok'] for r in rs)} v2={sum(r['v2_ok'] for r in rs)}")
    # Check realistic mix
    for sname, rs in sorted(suites.items()):
        if "mix" in sname or "leaf" in sname:
            print(f"  {sname}: n={len(rs)} sample_keys={sorted(rs[0].keys())}")
            if "policy" in rs[0]:
                bp = defaultdict(list)
                for r in rs:
                    bp[r["policy"]].append(r)
                for pol, prs in sorted(bp.items()):
                    print(f"    {pol:28s}: n={len(prs)} ok={sum(int(x.get('ok', x.get('success', 0))) for x in prs)} prem={sum(int(x.get('premature_exit', 0)) for x in prs)} mean_turns={sum(x.get('turns', 0) for x in prs)/len(prs):.3f}")

    # Primary live suite
    lr = load_jsonl(T2 / "live_raw.jsonl")
    lf = load_jsonl(T2 / "live_followup_raw.jsonl")
    print(f"\nlive_raw={len(lr)} unique_ids={len({r['run_id'] for r in lr})} sum_usd={sum(r['cost_usd'] for r in lr):.6f} http400={sum(int(r['http_400']) for r in lr)}")
    print(f"live_followup={len(lf)} unique_ids={len({r['run_id'] for r in lf})} sum_usd={sum(r['cost_usd'] for r in lf):.6f} http400={sum(int(r['http_400']) for r in lf)}")
    print(f"combined_usd={sum(r['cost_usd'] for r in lr) + sum(r['cost_usd'] for r in lf):.6f}")

    # Exp A check
    exp_a = [r for r in lr if r["experiment"] == "exp_a_dataplane"]
    by_pair = defaultdict(dict)
    order_cnt = defaultdict(lambda: defaultdict(int))
    for r in exp_a:
        by_pair[r["pair_id"]][r["arm"]] = r
        order_cnt[r["arm"]][r["order_pos"]] += 1
        assert r["abi_bytes"] == 2162
        assert r["abi_sha256"] == "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"
        # Check OpenAI direct cost plausibility bound
        if r["provider"] == "openai_direct" and r["model_name"] in OPENAI:
            rt = OPENAI[r["model_name"]]
            tin = r["total_input_tokens"]
            cr = r["cache_read_tokens"]
            out = r["output_tokens"]
            rem = max(0, tin - cr)
            c_min = (cr * rt["cache_read"] + rem * rt["input"] + out * rt["output"]) / 1e6
            c_max = (cr * rt["cache_read"] + rem * rt["cache_write"] + out * rt["output"]) / 1e6
            if not (c_min - 1e-5 <= r["cost_usd"] <= c_max + 1e-5):
                print(f"  COST BOUND MISMATCH: {r['run_id']} rep={r['cost_usd']} range=[{c_min:.6f},{c_max:.6f}]")
    print("Exp A pairs:", len(by_pair), "order_cnt:", {k: dict(v) for k, v in order_cnt.items()})
    for key in ("cost_usd", "success", "turns", "wall_ms"):
        diffs = [float(by_pair[p]["v05_dp_v2"][key]) - float(by_pair[p]["v04_dp_v1"][key]) for p in sorted(by_pair) if "v04_dp_v1" in by_pair[p] and "v05_dp_v2" in by_pair[p]]
        m, lo, hi = boot_ci(diffs, 2000, 42)
        print(f"  Exp A v05-v04 ({key:10s}) n={len(diffs)} mean={m:+.6f} CI=[{lo:+.6f},{hi:+.6f}] W_p={wilcoxon_p(diffs):.5f} S_p={sign_p(diffs):.5f}")

    # Exp B check
    exp_b = [r for r in lr if r["experiment"] != "exp_a_dataplane"]
    print(f"\nExp B rows={len(exp_b)} exps={sorted({r['experiment'] for r in exp_b})}")
    by_b = defaultdict(list)
    for r in exp_b:
        by_b[(r.get("regime", r["experiment"]), r.get("policy", r.get("arm")))].append(r)
    for (ex, arm), rs in sorted(by_b.items()):
        print(f"  {ex:26s} {arm:28s}: n={len(rs)} ok={sum(int(x['success']) for x in rs)} mean_turns={sum(x['turns'] for x in rs)/len(rs):.2f} usd={sum(x['cost_usd'] for x in rs)/len(rs):.6f}")

    # Followup C1 detailed rows
    print("\nFollowup C1 pairs:")
    c1 = defaultdict(dict)
    for r in lf:
        if r["followup"] == "C1_b1_catalog_clean":
            c1[r["pair_id"]][r["policy"]] = r
        else:
            print(f"  {r['followup']} {r['model_name']} {r['arm']} ok={r['success']} turns={r['turns']} usd={r['cost_usd']:.6f} err={r['error'][:40]}")
    for pid, pmap in sorted(c1.items()):
        v4 = pmap.get("v04_two_turn_standard", {})
        v5 = pmap.get("verified_1turn_auto_commit", {})
        print(f"  {pid:16s} | v04: ok={v4.get('success')} t={v4.get('turns')} ${v4.get('cost_usd',0):.6f} w={v4.get('wall_ms',0):.0f} | v05: ok={v5.get('success')} t={v5.get('turns')} t1={v5.get('committed_turn1')} ${v5.get('cost_usd',0):.6f} w={v5.get('wall_ms',0):.0f}")
    c1_cost_d = [c1[p]["verified_1turn_auto_commit"]["cost_usd"] - c1[p]["v04_two_turn_standard"]["cost_usd"] for p in sorted(c1)]
    c1_wall_d = [c1[p]["verified_1turn_auto_commit"]["wall_ms"] - c1[p]["v04_two_turn_standard"]["wall_ms"] for p in sorted(c1)]
    c1_turn_d = [c1[p]["verified_1turn_auto_commit"]["turns"] - c1[p]["v04_two_turn_standard"]["turns"] for p in sorted(c1)]
    for lbl, ds in [("cost_usd", c1_cost_d), ("wall_ms", c1_wall_d), ("turns", c1_turn_d)]:
        m, lo, hi = boot_ci(ds, 2000, 42)
        print(f"  C1 v05-v04 ({lbl:8s}) n={len(ds)} mean={m:+.6f} CI=[{lo:+.6f},{hi:+.6f}] W_p={wilcoxon_p(ds):.5f} S_p={sign_p(ds):.5f}")

    # Temperature check in live runners
    for fn in ("run_live_experiments.py", "run_live_followup.py"):
        txt = (T2 / fn).read_text(encoding="utf-8")
        hits = [(i, l.strip()) for i, l in enumerate(txt.splitlines(), 1) if "temperature" in l.lower()]
        print(f"temperature in {fn}:", hits)


if __name__ == "__main__":
    main()
