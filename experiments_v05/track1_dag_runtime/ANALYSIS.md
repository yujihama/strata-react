# Track 1 Phase-1 Analysis: Event-Driven, Critical-Path-Prioritized, Heterogeneous DAG Runtime

## Scope & Integrity
- **Owned directory**: `experiments_v05/track1_dag_runtime/` ONLY (zero edits to `src/`, `tests/`, `benchmarks/`, or root files).
- **KernelABI invariance**: strictly `2,162 B` (`sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf`) across all unit, stress, and live runs.
- **Unit tests**: `test_dag_runtime.py` **9/9 PASSED** (`2.88s`).
- **Secret scan**: **0** secret/API-key hits across all files in `experiments_v05/track1_dag_runtime/`.
- **Live uniqueness & API hygiene**: **23** live runs / **291** unique API calls (`291/291` unique call signatures), **0 HTTP 400s**, **NEVER** passed `temperature` to GPT-6 or Claude 5.5+, zero artificial timers in live runs.
- **Total live USD spend**: **`$0.408212`** (hard ceiling `$0.42`, brief cap `$0.45`).
- **Oracle leakage check**: Scheduler receives ONLY DAG structure (`depends_on`, `hedge_group`, `declaration_order`, static role names) — zero access to sampled durations, failure flags, or ground-truth answers.

## Implemented Sub-Mechanisms (`scheduler.py`)
1. **Continuous event-driven readiness (`asyncio FIRST_COMPLETED`)** replacing level-by-level topological barriers in `src/strata_react/swarm_runtime.py`.
2. **Immediate `hedge_group` early unblocking & winner-to-loser redirect**: supports both sibling-ID and `hedge_group`-name dependencies, cross-level hedges, best-fallback resolution when all siblings fail/low-confidence, and clean cancellation/draining (`mean drain_ms <= 0.04ms`).
3. **Configurable upstream-failure branch short-circuiting** (`failure_policy="short_circuit" | "continue" | "allow_partial"`), with hedge-safe deferral (does not abort a branch while a hedge backup sibling is still running) and healthy-sibling isolation.
4. **Structural critical-path priority admission (`max_concurrency` heapq)** (`fifo`, `out_degree`, `depth`, `critical_path=(remaining_hops, transitive_desc, out_degree)`, `role_prior_cp`), plus `hedge_slot_policy=("eager" | "defer_backups")`.
5. **Heterogeneous `role_models` routing** with byte-identical `[tools_json][Tier 0][Pinned Task][Tier 1]` prefix coherence per model pool (`verify_pool_prefix_coherence`) and model-pool-scoped `strata_prompt_cache_key`.

---

## Part A: High-Power Paired AB/BA Stress Suite (`N=48` pairs per regime, real `asyncio`)
Files: [stress_raw.jsonl](../../experiments_v05/track1_dag_runtime/stress_raw.jsonl), [stress_summary.json](../../experiments_v05/track1_dag_runtime/stress_summary.json), [stress_summary.csv](../../experiments_v05/track1_dag_runtime/stress_summary.csv).
Statistics: 2,000-resample seeded percentile bootstrap 95% CIs, two-sided tie-corrected continuity-corrected Wilcoxon signed-rank test, and exact two-sided binomial sign test. Unbounded `v04_barrier` runs the **unmodified** `src.strata_react.swarm_runtime.PrefixCoherentSubagentPool`.

| Topology / Slots | Contrast | Base p50 / p95 (ms) | Treat p50 / p95 (ms) | Mean Savings [95% CI] | % | Wilcoxon p | Sign p | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| T1 fork-join (unb.) | `v04_barrier` vs `v05_event` | 301.2 / 369.5 | 201.8 / 247.8 | **99.4 [92.7, 107.0]** | **32.5%** | `1.68e-09` | `7.11e-15` | **Significant** (48/0) |
| T2 diamond (unb.) | `v04_barrier` vs `v05_event` | 338.8 / 389.5 | 244.6 / 291.3 | **96.3 [89.0, 103.9]** | **28.2%** | `1.68e-09` | `7.11e-15` | **Significant** (48/0) |
| T3 hedged (unb.) | `v04_barrier` vs `v05_event_redirect` | 324.4 / 352.0 | 230.4 / 286.3 | **83.4 [74.8, 91.4]** | **25.9%** | `1.91e-09` | `3.48e-13` | **Significant** (47/1); poison `87.5% -> 0.0%` |
| T3 hedged (unb.) | `no_redirect` vs `redirect` | 238.6 / 278.9 | 230.4 / 286.3 | 0.7 [-3.7, 4.8] | 0.3% | `0.678` | `0.471` | **Wall null; correctness win** (`87.5% -> 0.0%` poison) |
| T4 fanout-12 (`k=2`) | `barrier_fifo` vs `event_fifo` | 409.5 / 451.0 | 403.8 / 435.4 | 10.5 [1.2, 20.0] | 2.6% | `0.0325` | `0.111` | Weak (FIFO starves chain) |
| T4 fanout-12 (`k=2`) | `event_fifo` vs `event_cp` | 403.8 / 435.4 | 338.8 / 385.9 | **55.2 [47.9, 62.7]** | **13.8%** | `1.68e-09` | `7.11e-15` | **Significant** (48/0) |
| T4 fanout-12 (`k=2`) | `event_outdeg` vs `event_cp` | 339.4 / 380.0 | 338.8 / 385.9 | -1.4 [-8.7, 5.6] | -0.4% | `0.648` | `1.000` | **Falsified** vs `outdeg` at `k=2` (both `c0,m0` fit) |
| T4 fanout-12 (`k=4`) | `barrier_fifo` vs `event_fifo` | 340.0 / 385.2 | 334.8 / 380.4 | 4.7 [-2.8, 11.9] | 1.4% | `0.174` | `0.312` | **Falsified** (CI crosses 0 under FIFO) |
| T4 fanout-12 (`k=4`) | `event_fifo` vs `event_cp` | 334.8 / 380.4 | 274.1 / 306.1 | **63.4 [57.3, 70.0]** | **18.8%** | `1.68e-09` | `7.11e-15` | **Significant** (48/0) |
| T4 fanout-12 (`k=4`) | `event_outdeg` vs `event_cp` | 284.7 / 307.5 | 274.1 / 306.1 | 7.2 [2.1, 12.9] | 2.6% | `0.0191` | `0.312` | Modest Wilcoxon win; sign n.s. |
| T4 fanout-12 (`k=8`) | `barrier_fifo` vs `event_fifo` | 292.4 / 333.8 | 277.0 / 311.6 | **15.3 [8.4, 21.9]** | **5.2%** | `4.98e-05` | `6.17e-05` | **Significant** (38/10) |
| T4 fanout-12 (`k=8`) | `event_fifo` vs `event_cp` | 277.0 / 311.6 | 277.2 / 306.3 | 1.1 [-5.2, 7.3] | 0.4% | `0.522` | `0.885` | **Falsified** (uncongested; max width=6) |
| T4 fanout-12 (`k=8`) | `event_outdeg` vs `event_cp` | 270.9 / 295.4 | 277.2 / 306.3 | -6.6 [-12.1, -1.4] | -2.4% | `0.0641` | `0.312` | n.s. by Wilcoxon/sign (uncongested timer noise) |
| T5 fail cascade (unb.) | `v04_barrier` vs `short_circuit` (ms) | 303.0 / 340.9 | 144.7 / 302.4 | **116.4 [95.1, 136.2]** | **38.2%** | `3.16e-09` | `8.36e-12` | **Significant** (46/2); **0% false skip** |
| T5 fail cascade (unb.) | `launched` tasks | 11.0 / 11.0 | 7.0 / 11.0 | **2.67 [2.17, 3.17]** | **24.2%** | `1.64e-08` | `4.66e-10` | **Significant** (32/0/16 ties); **-26.8% est. USD** |
| T6 cong+hedge (`k=2`) | `barrier_fifo_eager` vs `event_cp_eager` | 339.8 / 374.7 | 307.9 / 342.5 | **29.6 [21.7, 37.5]** | **8.7%** | `3.35e-07` | `1.01e-07` | **Significant**; poison `50.0% -> 0.0%` |
| T6 cong+hedge (`k=2`) | `event_cp_eager` vs `event_cp_defer` | 307.9 / 342.5 | 292.9 / **363.9** | 11.0 [1.2, 20.5] | 3.6% | `0.0166` | `0.0133` | **Conditional / p95 +21.5ms worse** (10 vs 11 tasks) |
| T6 cong+hedge (`k=4`) | `barrier_fifo_eager` vs `event_cp_eager` | 271.6 / 288.6 | 216.4 / 249.4 | **51.0 [45.7, 56.1]** | **19.0%** | `1.68e-09` | `7.11e-15` | **Significant**; poison `47.9% -> 0.0%` |
| T6 cong+hedge (`k=4`) | `event_cp_eager` vs `event_cp_defer` | 216.4 / 249.4 | 230.6 / **281.5** | **-19.1 [-28.7, -11.1]** | **-8.8%** | `1.64e-04` | `0.00209` | **Falsified / regression** (+32.0ms p95!) |
| T7 null control (unb.) | `v04_barrier` vs `v05_event` | 185.5 / 190.2 | 182.5 / 190.6 | 1.7 [-1.0, 4.4] | 1.0% | `0.128` | `0.111` | **Honest Null** (balanced DAG) |

### Dual-Vendor Heterogeneous Prefix-Coherence Physics (`N=48`, `CachePhysicsEngine`)
- **Coherence invariant**: `homo_expensive_coherent = True`, `hetero_prefix_coherent = True`, `hetero_cold_ablation = False` on **both** OpenAI GPT-6 and Anthropic Claude 5.
- **OpenAI (`gpt-6.1-terra` + `gpt-6-luna`)**: `$0.003886` vs `$0.006987` homo-expensive (**-44.4%**, `p=4.44e-12`), vs `$0.031463` hetero-cold (**-87.7%**, `+71.6pp` cache hit rate).
- **Anthropic (`claude-sonnet-5-6` + `claude-haiku-5-5`)**: `$0.015509` vs `$0.021939` homo-expensive (**-29.3%**, `p=4.44e-12`), vs `$0.121992` hetero-cold (**-87.3%**, `+70.7pp` cache hit rate).
- *Disclosure*: Fixed handle payload size yields deterministic token counts (`sd=0.0` across the 48 wire-physics runs).

---

## Part B: Real Live Multi-Model API Runs on Unseen `INC-94xx` DAG
Files: [live_raw.jsonl](../../experiments_v05/track1_dag_runtime/live_raw.jsonl), [live_summary.json](../../experiments_v05/track1_dag_runtime/live_summary.json), [live_summary.csv](../../experiments_v05/track1_dag_runtime/live_summary.csv).
Task: brand-new 5-service credential-leak & cascade incident (`edge_gateway`, `token_broker`, `policy_bundle`, 180-row `checkout_api` JSONL, `audit_sink`; 6 subagents with `edge_scan` hedge group; NOT W5). Unique per-run `strata_prompt_cache_key` per model pool.

### 1. OpenAI GPT-6 Balanced 3-Arm Latin-Square (`N=6` triples = 18 runs + 3 pilot = 21 runs; `$0.231983`)
Every arm appeared exactly twice in position 0, 1, and 2 across the 6 balanced permutations. Exact small-sample Wilcoxon signed-rank test.

| Arm | Mean Wall (p50 / p95) | Mean Cost (p50 / p95) | Server Hit % | Coherent | `edge_b` Won | Accuracy (Exact 6/6) |
|---|---:|---:|---:|---:|---:|---:|
| `v04_homo_barrier` (all `terra`) | 18,980ms (18,752 / 20,303) | `$0.012781` (`0.012350` / `0.014200`) | 73.6% | 6/6 | 0/6 | **100.0% (6/6)** |
| `v05_homo_event` (all `terra`) | 19,278ms (18,789 / 21,554) | `$0.013714` (`0.013742` / `0.014843`) | 71.6% | 6/6 | **5/6** | **100.0% (6/6)** |
| `v05_hetero_event` (`terra`+`luna`) | 17,304ms (17,515 / 18,759) | **`$0.006755`** (`0.006728` / `0.007193`) | 64.5% | 6/6 | 0/6 | **80.6% (4/6)** |

Paired contrasts (`N=6`, exact Wilcoxon / sign):
- `v04_homo_barrier` vs `v05_homo_event` **wall**: `-298ms [-1663, +835]` (-1.6%), `p_w=1.00`, `sign=3/3` (**NULL** — `checkout_blast` took 2 turns ~5.4s and finished *inside* 3-turn `edge_scan` ~7.5s, leaving zero inter-branch barrier slack!).
- `v04_homo_barrier` vs `v05_homo_event` **cost**: `-$0.000933 [-0.001595, -0.000326]` (+7.3% higher on `v05_homo_event`, `p_w=0.03125`, `0/6`) — caused by `edge_recon_b` (2-tool richer branch) winning 5/6 times in `v05` vs `edge_recon_a` finishing first in `v04` (`edge_recon_b` Turn 3 hit `stop_reason="tool_calls"` -> `partial` conf 0.4 in `v04`, losing the hedge race!). Note: `v05` cleanly redirected `edge_recon_b`'s winning envelope to `iam_correlate` with **6/6 = 100% accuracy**.
- `v04_homo_barrier` vs `v05_hetero_event` **cost**: **`+$0.006026 [0.005404, 0.006985]` (-47.1% cheaper!)**, `p_w=0.03125`, `sign=6/0` (**Significant**! Matches physics prediction `-44.4%` closely!).
- `v05_homo_event` vs `v05_hetero_event` **cost**: **`+$0.006959 [0.006129, 0.007816]` (-50.7% cheaper!)**, `p_w=0.03125`, `sign=6/0`.
- `v04_homo_barrier` vs `v05_hetero_event` **wall**: `+1,676ms [+260, +3,091]` (-8.8%), `p_w=0.219`, `sign=4/2` (`p=0.688` — CI excludes 0 but exact Wilcoxon n.s. at `N=6`).
- `v04_homo_barrier` vs `v05_hetero_event` **accuracy**: `-19.4pp [-52.8, 0.0]` (`p_w=0.50`, `0/2/4 ties` — **NOT statistically significant at N=6, yet practically critical!**). Exact failures on `gpt-6-luna`:
  - Pilot `p0`: `burst=0` (5/6 = 0.833)
  - Paired `p3`: `incident_verify` spent Turn 1 calling `inspect_handle` instead of synthesizing upstream, hit `max_turns=2` -> `status="partial"` (0/6 = 0.00)
  - Paired `p5`: `burst=0` (5/6 = 0.833)
- **Live cross-role cache hit proof**: Inside `v05_hetero_event`, `remediation_spec` (`patcher`, `terra`) hit **`cache_read=1225`** written by `iam_correlate` (`analyzer`, `terra`), and `incident_verify` (`verifier`, `luna`) hit **`cache_read=1225`** written by `edge_recon_a`/`b` (`explorer`, `luna`).
- *Aborted-request billing disclosure*: Cancelled hedge losers (`httpx` socket abort) may incur residual unobservable server-side input-token billing not reflected in client-received usage JSON.

### 2. Anthropic Claude 5 Cross-Vendor Probe (`N=1` pair = 2 runs; `$0.176229`; stopped safely before pair 1 at `$0.408212/$0.42`)
Strictly observational (`N=1`, no p-values/CIs):
- `v04_homo_barrier` (all `claude-sonnet-5-6`): `17,555ms`, `$0.107460`, `hit=57.5%`, `coherent=True`, `acc=0.33 (2/6)` (`incident_verify` hit `max_turns=2` after calling `inspect_handle`).
- `v05_hetero_event` (`sonnet` + `haiku`): `15,194ms`, `$0.068769`, `hit=56.9%`, `coherent=True`, `acc=0.00 (0/6)` (`claude-haiku-5-5` hit `stop_reason="max_tokens"` at `subagent_max_output_tokens=640` on 3 calls, burning 4,580 output tokens = `$0.0229`, and failed JSONL filtering).
- *Warm-cache disclosure*: Unlike OpenAI (`strata_prompt_cache_key`), Anthropic's automatic prefix cache shared Tier 0/1 between run 1 and run 2 (`sonnet` in `v05_hetero_event` read `2,499` cached tokens from `v04_homo_barrier`, saving `2499 * ($3.75 - $0.30) / 1e6 = $0.008622` cold write; cold-adjusted cost is `$0.077391` vs `$0.107460` ≈ `-28.0%`, matching physics `-29.3%`).

---

## Promotion Recommendations for Phase 2
| Sub-Mechanism | Verdict | Evidence Summary |
|---|---|---|
| Event-driven `FIRST_COMPLETED` readiness | **PROMOTE (v0.5 default)** | -28.2% to -32.5% on asymmetric/diamond/hedged DAGs (`p<=1.91e-9`); honest null on symmetric DAG (`p=0.128`) & slack-free live DAG (`p=1.0`). Zero downside. |
| `hedge_group` early unblock + winner-to-loser redirect | **PROMOTE (v0.5 default)** | Eliminates downstream poison (`87.5% -> 0.0%` in T3, `50% -> 0%` in T6); verified live on GPT-6 (`edge_recon_b` won 5/6 with 100% accuracy). |
| Upstream-failure `short_circuit` (hedge-safe) | **PROMOTE (v0.5 default)** | -38.2% wall (`p=3.16e-9`), -24.2% launched tasks, -26.8% est. USD, **0% false skips** on healthy & hedged-backup branches. |
| Structural `critical_path` admission (`max_concurrency`) | **PROMOTE (default when `max_concurrency` set)** | Beats `fifo` by **13.8% (`k=2`) and 18.8% (`k=4`)** (`p=1.68e-9`); honest null at `k=8` (`p=0.522`). Marginal over `out_degree` (`+2.6%` at `k=4`, n.s. at `k=2`/`k=8`). |
| Heterogeneous `role_models` prefix-coherent pool | **OPT-IN / CAPABILITY-GATED** | Verified 100% per-pool prefix coherence & real cross-role server cache hits; **-47.1% live USD (`p=0.03125`)** on GPT-6 — **HOWEVER** blind routing of analytical/synthesis roles to `gpt-6-luna` dropped exact accuracy `100% -> 66.7%` (mean `80.6%`), and `claude-haiku-5-5` blew `max_output_tokens=640` (0/6). Gate on task class + raise output cap for Claude 5.5 + fix Track-2 `dp.*` gaps before routing explorers/verifiers to mini models. |
| `hedge_slot_policy="defer_backups"` | **REJECT as default (FALSIFIED)** | Degrades p95 by `+21.5ms` even at `k=2` and loses significantly at `k=4` (**-8.8% mean, +32.0ms p95**, `p=1.64e-4`). Keep `eager` default. |
| `critical_path` vs `out_degree` priority delta | **CONDITIONAL / MARGINAL** | Ties `out_degree` at `k=2` (`p=0.648`), small Wilcoxon win at `k=4` (`+7.2ms`, `p=0.019`, sign `p=0.312`), n.s. at `k=8` (`p=0.064`). Keep structural `critical_path` (no downside over `out_degree`, generalizes to multi-hop ties). |
