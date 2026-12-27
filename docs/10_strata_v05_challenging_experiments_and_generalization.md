# STRATA-ReAct v0.5.0 — Challenging Experiments, Falsifications, Generalization & Live Validation

> **Executive Summary**: STRATA-ReAct `v0.5.0` upgrades the harness from `v0.4.0` through a 3-phase evidence-gated engineering cycle: (1) **4 independent Phase-1 research tracks** (138 logged live API runs, `$1.791599` logged + `~$0.020–$0.025` est. aborted haiku run, plus `N=48–60`/regime simulations and a `2,400`-trace KV-cache simulation), independently audited by `@verifier` with 51/51 baseline files unchanged; (2) **Phase-2 production generalization** preserving the exact `2,162 B` `KernelABI` invariant (`sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf`) with **`155 passed in 6.10s`** (`pytest -q tests`); and (3) **Phase-3 end-to-end live `v0.5.0` validation** across 5 challenging unseen workloads (`24` active runs, `$0.856468` active + `$0.161120` replaced harness-bug runs = **`$1.017588`** all-in, **0 HTTP 400s**). Combined with v0.1–v0.4 (`124` runs, `$3.715423`), cumulative logged validation reaches **`286` active runs (`$6.524610` logged; `294` incl. 8 replaced Phase-3 runs, `~$6.54–$6.55` est. incl. 1 aborted haiku)**.

- Primary artifacts:
  - Phase-1 Audit: [PHASE1_AUDIT_SUMMARY.md](../experiments_v05/audit/PHASE1_AUDIT_SUMMARY.md)
  - Track Reports: [Track 1 ANALYSIS.md](../experiments_v05/track1_dag_runtime/ANALYSIS.md) · [Track 2 ANALYSIS.md](../experiments_v05/track2_dataplane_eag/ANALYSIS.md) · [Track 3 ANALYSIS.md](../experiments_v05/track3_folding_physics/ANALYSIS.md) · [Track 4 REPORT.md](../experiments_v05/track4_cow_hedging/REPORT.md)
  - Phase-3 Live Results: [live_v05_summary.json](../benchmarks/results/live_v05_summary.json) · [live_v05_comparison.csv](../benchmarks/results/live_v05_comparison.csv)
  - Manifests: [snapshot.json](../snapshot.json) (public v0.4 manifest) · [snapshot_v05.json](../snapshot_v05.json)

The public release omits response excerpts and local paths. Original capture hashes are retained in [the provenance record](../experiments_v05/source-hashes.json). Costs are estimates from logged usage, not invoice reconciliation.

---

## 1. Theoretical Foundations Added in v0.5

### 1.1 Wire-Shift Epoch Folding Break-Even with Provider Write-to-Read Ratio $\rho$
On real prefix-cached LLM wires where cache writes cost $c_w$ and reads cost $c_r$ ($\rho = c_w / c_r$: Anthropic `12.5`, OpenAI `gpt-6.1-terra` `25.0`, `gpt-6-luna` `12.5`, `gpt-4o-class` `2.0`, uncached `1.0`), folding `W_drop` tokens into an `S`-token checkpoint invalidates `R_shift` surviving-tail tokens plus `E_prior` unpinned prior Tier-1 tokens:

$$\Delta C(H) = c_r \left[ H (W_{\text{drop}} - S) - (\rho - 1)(S + R_{\text{shift}} + E_{\text{prior}}) \right]$$

Break-even droppable tokens:

$$W^*_{\text{drop}} = S + \frac{\rho - 1}{H}(S + R_{\text{shift}} + E_{\text{prior}})$$

`should_fold_epoch_adaptive(...)` gates folds on $\Delta C_{\text{read-eq}}(H) > \max(m_{\min},\, \gamma (\rho - 1)(S + R_{\text{shift}} + E_{\text{prior}}))$ with default `gamma = 0.15`, `m_min = 120` tokens, and `E_prior = 0` only when `breakpoint_pinned_tier1=True`.

### 1.2 Critical-Path Slack Theorem for Speculative Verification (`S1`)
For a candidate speculative verification launched ahead of confirmation with critical-path slack $S = T_{\text{other}} - T_{\text{verify}}$ (positive when another branch dominates wall time):

$$S \ge 0 \implies \text{Gain}_{\text{hit}} = 0 \text{ identically}$$

Under slot congestion, speculative tasks also displace ready critical-path tasks, making ungated speculation strictly net-negative (`-1.22 ms`, `p=1.54e-5` at 2 slots). Speculative verification must therefore require `slack < -1`, `free_slots >= 3`, and `EV > margin`.

### 1.3 `CommitLedger` Monotonic-Version ABA Prevention
Content-hash-only optimistic concurrency (`sha256(content) == base_sha`) misses true `A -> C -> A` ABA mutations (`48/48` missed in Track 4). `CommitLedger` assigns strictly monotonic `global_version` and per-path `path_version(path)` integers plus patch-key deduplication (`has_patch_key`), catching `48/48` ABA races and `48/48` double-patches alongside backup-journal rollback on mid-commit I/O faults.

---

## 2. Phase 1 — Four Independent Challenging Experimental Tracks

Global Phase-1 audit ([PHASE1_AUDIT_SUMMARY.md](../experiments_v05/audit/PHASE1_AUDIT_SUMMARY.md)): **4/4 tracks PASS**, **51/51 baseline files unchanged**, **0 secret hits** across 66 files, **0 HTTP 400s**, **0 `temperature` args** to GPT-6 / Claude 5.5+, logged live spend **`$1.791599`** (T1 `$0.408212`, T2 `$0.280666`, T3 `$0.687288` [disclosed `+$0.037288` budget stop], T4 `$0.415433` + est. `~$0.020–$0.025` aborted haiku).

### 2.1 Track 1 — Event-Driven DAG Scheduler & Heterogeneous Prefix-Coherent Pools (`dag-runtime`)
- **Stress Suite** (`N=48` pairs/regime, `1,680` balanced AB/BA & Latin-square rows, 2,000-resample bootstrap 95% CIs, Wilcoxon `p_w`, sign `p_s`):
  - **T1 fork-join** (`v04_barrier` vs `v05_event`): p50 `301.2 -> 201.8 ms`, p95 `369.5 -> 247.8 ms`, save `99.4 ms [92.7, 107.0]` (`-32.5%`), `p_w=1.68e-9`, `p_s=7.11e-15` (48/0).
  - **T2 diamond**: p50 `338.8 -> 244.6 ms`, p95 `389.5 -> 291.3 ms`, save `96.3 ms [89.0, 103.9]` (`-28.2%`), `p_w=1.68e-9`, `p_s=7.11e-15` (48/0).
  - **T3 hedged** (`v04_barrier` vs `v05_event_redirect`): p50 `324.4 -> 230.4 ms`, p95 `352.0 -> 286.3 ms`, save `83.4 ms [74.8, 91.4]` (`-25.9%`), `p_w=1.91e-9`; losing-sibling handle poison `87.5% -> 0.0%`. Redirect isolation wall diff: `+0.7 ms [-3.7, 4.8]`, `p_w=0.678` (correctness win, not extra speed).
  - **T4 fanout-12** (zero-oracle structural CP):
    - `k=2`: `event_fifo` vs `event_cp` p50 `403.8 -> 338.8 ms`, p95 `435.4 -> 385.9 ms`, save `55.2 ms [47.9, 62.7]` (`-13.8%`), `p_w=1.68e-9`; `outdeg` vs `cp` `-1.4 ms [-8.7, 5.6]`, `p_w=0.648` (tie).
    - `k=4`: `event_fifo` vs `event_cp` p50 `334.8 -> 274.1 ms`, p95 `380.4 -> 306.1 ms`, save `63.4 ms [57.3, 70.0]` (`-18.8%`), `p_w=1.68e-9`; `outdeg` vs `cp` `+7.2 ms [2.1, 12.9]` (`+2.6%`), `p_w=0.0191`, `p_s=0.312` (marginal).
    - `k=8` (uncongested): `barrier_fifo` vs `event_fifo` `+15.3 ms [8.4, 21.9]` (`-5.2%`), `p_w=4.98e-5`; `fifo` vs `cp` `+1.1 ms [-5.2, 7.3]`, `p_w=0.522` (honest null); `outdeg` vs `cp` `-6.6 ms [-12.1, -1.4]`, `p_w=0.0641` (n.s.).
  - **T5 failure cascade**: p50 `303.0 -> 144.7 ms`, p95 `340.9 -> 302.4 ms`, save `116.4 ms [95.1, 136.2]` (`-38.2%`), `p_w=3.16e-9`; tasks launched `11.0 -> 8.33` (`-24.2%`, `p_w=1.64e-8`), est. USD `-26.8%`, `0.0%` false skip.
  - **T6 congested + hedged**: `k=2` save `29.6 ms [21.7, 37.5]` (`-8.7%`), `p_w=3.35e-7`, poison `50% -> 0%`; `k=4` save `51.0 ms [45.7, 56.1]` (`-19.0%`), `p_w=1.68e-9`, poison `47.9% -> 0%`. **`defer_backups` FALSIFIED**: `k=4` eager vs defer `-19.1 ms [-28.7, -11.1]` (`-8.8%` worse, p95 `249.4 -> 281.5 ms`, `p_w=1.64e-4`); `k=2` p95 `+21.5 ms` worse.
  - **T7 symmetric null**: `+1.7 ms [-1.0, 4.4]`, `p_w=0.128`, `p_s=0.111` (honest null).
  - **Hetero prefix-coherence physics** (`N=48`): GPT-6 `-44.4%` vs homo-expensive / `-87.7%` vs cold (`+71.6 pp` hit); Claude 5 `-29.3%` / `-87.3%` (`+70.7 pp` hit).
- **Live Unseen INC-94xx DAG** (`23` runs, `291/291` unique calls, `$0.408212`, max USD diff `$5.9e-7`):
  - OpenAI GPT-6 (`N=6` balanced Latin-square triples): `v04_homo_barrier` (all terra) p50 `18,752` / p95 `20,303 ms`, `$0.012781`, exact `6/6`; `v05_homo_event` p50 `18,789` / p95 `21,554 ms`, `$0.013714` (`+7.3%`, `p_w=0.03125`, richer `edge_b` won 5/6), exact `6/6`, wall `-298 ms [-1663, +835]` (`p_w=1.00`); `v05_hetero_event` (terra+luna) p50 `17,515` / p95 `18,759 ms`, **`$0.006755`** (`-47.1%` vs v04, `p_w=0.03125`, 6/0; `-50.7%` vs v05_homo), cross-role cache hits verified (`cr=1225` on both pools), exact **`4/6`** (`80.6%` mean, `-19.4 pp [-52.8, 0.0]`, `p_w=0.50`).
  - Anthropic `claude_paired` (`N=1` probe, `$0.176229`): `sonnet` `$0.107460` (`17.6s`, acc `2/6`) vs `sonnet+haiku` `$0.068769` (`15.2s`, warm `cr=2499` disclosed, cold-adj `~$0.077391`, acc `0/6` due to `max_tokens=640` hits on 3 `haiku` calls).

### 2.2 Track 2 — Data-Plane v2, Dotted `$ref`, Security & Verified 1-Turn Auto-Commit (`dataplane-eag`)
- **Offline Suite** (`1,560` rows, `N=60`/workload; `23/23` AST exploits & `6/6` template exploits blocked; dunder `$ref` blocked; currency literals preserved; fuzzy diagnostics mean `72.2 B`, max `93 B < 200 B`, `100.0%` top-3):
  - `telemetry_buried_200kb` (`>215 KB`, anomalies >= line 420): `insp30=0.0%`, `v1=0.0%`, **`v2=100.0%`** (`+1.00 [+1.00, +1.00]`, sign `p=1.73e-18`), tokens `74,487.4 -> 55.0` (`-99.93%`).
  - `w4_hard_invoices` (50 tools, 60 multi-currency rows): `insp30=0.0%`, `v1=0.0%`, **`v2=100.0%`** (`+1.00 [+1.00, +1.00]`, sign `p=1.73e-18`), tokens `5,319.5 -> 35.9` (`-99.33%`).
  - Leaf Commit 3-Way realistic mix (`N=120`): `v04` `100%` acc / `0%` prem-exit / `2.392` turns; **`naive`** `55%` acc / **`45%` prem-exit** / `1.000` turn (`-0.45 [-0.542, -0.358]`); **`verified`** **`100%` acc / `0%` prem-exit / `1.842` turns** (`-0.55 [-0.642, -0.458]`, `-23.0%`).
- **Live Paired AB/BA** (`56` primary + `16` follow-up = `72` runs, `$0.280666`, `0` HTTP 400s):
  - `Exp A` (`N=16` balanced pairs, 4 models × 2 workloads): cost `$0.007710 -> $0.005706` (`-26.0%`, `-$0.002004`, verifier exact `W_p=0.0162` / norm `0.0131`, `S_p=0.0213`); accuracy `3/16 (18.75%) -> 6/16 (37.50%)` (`+18.75 pp [0.00, +43.75 pp]`, verifier `W_p=0.25` trend only). `gpt-6-luna` `telemetry_buried` `0/2 -> 2/2` (`-27.9%`); `gpt-6.1-terra` `telemetry_buried` `1/2 -> 2/2` (`-36.1%`), `w4_hard` `2/2 -> 2/2` (`-14.2%`).
  - `Exp B` adversarial 2-wave + mislabeled analyzer (`n=5` pairs): `naive` **`0/5`** (`100%` prem-exit, unpatched disk) vs `v04` `5/5` and `verified` `5/5` (`S_p=0.0625`). Unguided `B1` (no `$h_tool_catalog`) held back 1 `terra` run to `ok=False`, proving `$h_tool_catalog` registration is required.
  - `Follow-up C1` (`B1` with `$h_tool_catalog`, `n=5` pairs): `v04` `5/5` (`2.00` turns, `$0.001428`, `5,096 ms`) vs `verified` `5/5` (`1.00` turn, exact two-sided `W_p=0.0625` [note: norm-approx `0.0369`], wall `2,673 ms` `-47.5%` `W_p=0.0625`, cost `$0.000597` `-58.2%` `W_p=0.1875`).
  - **Falsifications**: `C2` (`luna w4_hard max_turns=12`: `0/2` both arms, hallucinated `$84,600` in prose from exact subtotals), `C3` (`qwen telemetry max_tokens=4096`: `0/1` both arms), `gpt-4.1-mini` (`0/2` both workloads, `w4_hard` cost regressed `$0.006086 -> $0.009331`).

### 2.3 Track 3 — Wire-Shift Folding Physics & Structured Checkpoints (`folding-physics`)
- **v0.4 Root Cause**: `StrataMiddleware._maybe_fold_messages()` was stateless across `wrap_model_call` invocations, causing continuous **re-folding and cache invalidation** on every turn once `total_tokens >= 4500 & ai_turns >= 4` (v0.4 P2 Sonnet W2 `c4/c5` `cw=9,231/10,374`; Track 3 `T3_terra_r1 v04` **7 resets to `cr=3,000`**, `cw=40,464`, `GraphRecursionError@56`).
- **2,400-Trace Physics Sim** (`T in {5,8,16,32} x 3 providers x 4 policies x 50 paired traces`, parity diff `0.0` / `0 tok`):
  - `anthropic_sonnet` ($\rho=12.5$, `n=200`): `v04_default` **`+78.81% [+70.68, +87.21]`** | `v04_persistent_no_shift` `+4.64% [+2.50, +6.69]` | `wireshift_static_H` `-5.69% [-7.37, -4.14]` | **`wireshift_static_H_structured` `-11.50% [-13.20, -9.88]`** | `v05_adaptive_H_structured` `-10.65% [-12.29, -9.01]` (`p<1e-12`, `-45.71%` vs v04).
  - `openai_gpt6_1_terra` ($\rho=25.0$, `n=200`): `v04_default` **`+98.26% [+89.68, +107.19]`** | `v04_persistent_no_shift` `+11.92%` | `wireshift_static_H` `-2.54% [-3.60, -1.53]` | **`wireshift_static_H_structured` `-6.03% [-7.09, -5.03]`** | `v05_adaptive_H_structured` `-5.78% [-6.80, -4.79]` (`p<1e-12`, `-48.06%` vs v04).
  - `uncached` ($\rho=1.0$, `n=200`): `v04_default` `-17.21%` | `wireshift_static_H` `-32.15%` | `v05_adaptive_H_structured` `-36.79% [-40.06, -33.51]`.
  - **Key ablations**: `v04_default_zero_amnesia` still `+33.00%` Sonnet / `+50.96%` Terra (while `v05` holds `-10.77%` / `-5.90%` / `-36.94%`). `keep_tail=2` unlocks `-16.23%` Sonnet / `-9.04%` Terra / `-45.47%` uncached vs `keep_tail=4` (`-10.65%/-5.78%/-36.79%`) and `keep_tail=6` (`-6.39%/-2.72%/-28.19%`). **Falsification**: `OnlineHorizonEstimator` did **not** beat static `H=6` on pooled cost with structured CPs (`+0.85 pp` Sonnet, `+0.25 pp` Terra).
  - **100-trace Epoch-2 recall**: v0.4 61-char snippet (`73 tok`) `0%/0%/0%/100%` vs v0.5 structured (`max 76 tok <= 90` on both `cl100k_base` and `o200k_base`) **`100%/100%/100%/100%`**.
- **Live Track 3 Suite** (`10` runs, `9/10` strict, `0` HTTP 400s, **`$0.687288`** — disclosed `+$0.037288` over `$0.65` cap, budget-stopped immediately after `T3_sonnet_r1 v05` `$0.238453`):
  - `W2_sonnet_r1`: `v05` (cold slot 1, `f=0`) `$0.086935` (`-18.00%` vs vanilla `$0.106022`, `-40.14%` vs v0.4 P2 `$0.145235`); `v04` (warm slot 2, `c0 cr=5025, cw=0`, `f=0`) `$0.037080`.
  - `W2_terra_r1`: `v05` (cold slot 1, `f=0`) `$0.010995` (`-74.35%` vs vanilla `$0.042862`); `v04` (warm slot 2, `c0 cr=2640, cw=0`, `f=0`) `$0.008695`.
  - `T3_terra_r1` (audit + HTTP 410 drift + 2-file patch + unittest): `v05` (cold slot 1) `S=T`, `f=2`, `pin=3/3`, `hit=89.9%`, **`$0.032943`** (`-35.78%` vs vanilla `$0.051299`, **`-54.25%` vs v04 `$0.072004`**); `v04` `S=F`, `pin=0/3`, `hit=78.6%`, `cw=40,464`, 7 resets to `cr=3000`, `GraphRecursionError@56`.
  - `T3_sonnet_r1`: `v05` `S=T`, `f=2`, `pin=3/3`, `hit=81.7%`, `$0.238453`, `CP=87/84 tok`, `0` HTTP 400s. (Live regex/recency/stale-value bugs fixed in Phase 2.)

### 2.4 Track 4 — Copy-on-Write Overlay, Slack-Gated Verification & Cross-Model Cascade (`cow-hedging`)
- **Concurrent Safety (`N=48`)**: shared-disk corruption `24/48 (50.0%) -> 0/48 (0.0%)`, double-write `48/48 -> 0/48`, hash-only ABA missed `48/48` vs `CommitLedger` caught `48/48`, double-patch prevented `48/48`, commit p50/p95 `0.371/0.406 ms`, materialize+unittest p50/p95 `295.3/342.1 ms`.
- **Paired AB/BA Discrete-Event Sims** (`N=48` cases × 2 orders/regime):
  - **S1 Slack-Gated Spec Verify**: `negative_slack` `+4.07 ms [+3.31, +4.76]`, `p=9.43e-9` (gated identical); `zero_slack` `+0.11 [-0.19, +0.41]`, `p=0.508` (CI crosses 0); `positive_slack_w5` `+0.00 ms` (wastes `1.17x` verify); `congested_2slots` **`-1.22 ms [-1.76, -0.71]`**, `p=1.54e-5` regression; `low_hit_drift` `-0.24 [-1.28, +0.93]`, `p=0.526` (`1.67x` waste).
  - **S2 Dual-Patcher Hedging**: `heavy_tail_flaky` `+1263.5 ms [+315.6, +2329.6]`, `p=0.114` (n.s.), cost `-$0.003187`; `tight_reliable` `+281.5 ms`, `p=0.057` (n.s.), cost `-$0.004219`; `high_retry_stress` `+1904.5 ms`, `p=1.29e-3`, cost `-$0.002812`.
  - **S3 Cross-Model Cascade**: `easy_luna_90` acc `0.88 -> 1.00`, `$0.00480 -> $0.00185` (`p=2.06e-7`); `mixed_luna_55` acc `0.56 -> 1.00`, `$0.00325` (`W_p=0.0541` marginal); `cheap_slow_tail` p95 `9374 -> 7424 ms`, `$0.00295` (`p=0.0055`); **`drift_acc_collapse` FALSIFIED** (acc `0.83` vs `0.94`, `$0.00485` vs `$0.00480`).
- **Live Paired API** (`33` logged runs, `185/185` unique calls, `$0.415433` logged + 1 disclosed aborted haiku `KeyError` est. `~$0.020–$0.025`, `0` HTTP 400s):
  - OpenAI GPT-6 (6 unseen 3-file bug-fixes, Latin-square, `Delta=14.5s`, `6/6` rollback clean): `pure_luna` pub `5/6` / hold `4/6` `$0.001020`; `pure_terra` `6/6` / `6/6` `$0.008159`; `simultaneous_hedge` `6/6` / `5/6` `$0.008954` (`+9.7%` vs strong); `cow_staggered_cascade` **`6/6` / `6/6`**, p50 `9,322 ms` / p95 `27,491 ms`, **`$0.002303`** (`-71.8%` vs strong exact `W_p=0.0625` / `S_p=0.21875`, `-74.3%` vs sim `W_p=0.03125`). Caveat: `luna` passed `ttl_lru_cache` holdout only 1/4 draws.
  - Anthropic falsification (`haiku-5-5` / `sonnet-5-6`, `Delta=16.0s`): `haiku` `$0.023964` (`16.1s`), `sonnet` `$0.054640` (`14.0s`), `simultaneous` `$0.082507` (`+51.0%`), `staggered` `$0.093233` (`+70.6%` double-bill trap, drain `35.3s`).

### 2.5 Rejected / Falsified Hypotheses Summary
| Hypothesis Rejected | Track | Empirical Reason |
|---|---|---|
| `hedge_slot_policy="defer_backups"` | T1 | `-8.8%` / `+32.0 ms` p95 regression at `k=4` (`p=1.64e-4`) |
| `naive_unconditional_1turn` leaf commit | T2 | `45%` offline / `100%` live adversarial premature exit |
| Unassisted small-model FX DAG composition | T2 | `0%` on `gpt-4.1-mini`, `qwen3.6-flash`, unguided `gpt-6-luna` (even at `mt=12` / `4096`) |
| Stateless v0.4 re-folding & `v04_persistent_no_shift` | T3 | `+78.81%/+98.26%` (stateless), `+4.64%/+11.92%` (no wire-shift) |
| `OnlineHorizonEstimator` beating static `H=6` (pooled) | T3 | `+0.85 pp` Sonnet / `+0.25 pp` Terra slight drag with struct CPs (kept opt-in) |
| Ungated spec verify & unconditional S2 dual-patcher | T4 | W5 `1.17x` waste, `-1.22 ms` contention regression, negative cost savings |
| Simultaneous & tight-ratio (`<5x`) Anthropic cascade | T4 | `+9.7%` OpenAI sim, `+51.0%`–`+70.6%` Anthropic double-bill trap |

---

## 3. Phase 2 — Production Generalization into `STRATA-ReAct v0.5.0`

Original v0.4 modules backed up in `experiments_v05/v04_baseline_snapshot/`. **`KernelABI` remained strictly untouched (`2,162 B`, `sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf`)**. Full test suite: **`.\\.venv\\Scripts\\python.exe -m pytest -q tests` -> `155 passed in 6.10s`**.

| Module | Key v0.5.0 Production Additions & Default Flags |
|---|---|
| `src/strata_react/handles.py` | `dp.aggregate` v2 (`min/max/mean/avg/median/p50/p95/p99/stats/group_by/where`), `dp.top_k`, `dp.sort_by`, AST-whitelisted zero-`eval` `dp.compute`, provenance-checked `dp.render_template` (`{{var}}`), `<200 B` UTF-8 fuzzy key diagnostics (11 `dp.*` ops total). |
| `src/strata_react/eag.py` | Generalized dotted JSON-path `$ref` (`$n1.max_p99`, `$h1.totals.net_cents`, `$h1.rows[0].amount`, dunder-blocked, currency-safe), fuzzy zero-result hints, duck-typed `on_tx_begin`/`on_tx_commit`/`on_tx_rollback` hooks. |
| `src/strata_react/swarm_runtime.py` | `enable_continuous_dag=True`, `short_circuit_on_failure=True`, `max_concurrency=None`, `priority_policy="critical_path"`, opt-in `role_models`/`role_model_names`/`prompt_cache_key_prefix`, `enable_one_turn_leaf_commit=True` (verified only), `catalog_store`/`catalog_handle_id`, `overlay_factory`. |
| `src/strata_react/physics.py` | `FoldingProviderEconomics`, `PROVIDER_ECONOMICS`, `resolve_provider_economics`, opt-in `OnlineHorizonEstimator`, `should_fold_epoch_adaptive` (default `expected_remaining_turns=6`, `enable_adaptive_horizon=False`). |
| `src/strata_react/epochs.py` | `build_structured_checkpoint` (`<=90` tok) fixing `_SCALAR_KV_RE` (`GRANT-V2-8843`), `_PINNED_ID_RE` (drops `MULTI-PHASE`), recency-ordered handles (`dedup_rev[:max_handles]`), and stale pre-patch scalar invalidation (`backoff_base=0 -> 3`). `DEFAULT_KERNEL_CONSTITUTION` adds concise 1-line `dp.*` v2 + `group_by->compute` recipe (`643` cl100k tokens `< 650`). |
| `src/strata_react/middleware.py` | Persistent append-only `self._epochs` tape, `droppable_tokens` gate, post-fold AI-turn delta cooldown, wire-shift `Delta_C(H)` with auto-detected provider `rho`, `keep_tail_messages=2`, `expected_remaining_turns=6`, `enable_adaptive_horizon=False`, structured `<=90`-tok checkpoints. |
| `src/strata_react/transactional.py` | `CommitLedger`, `TransactionalOverlayBackend(BackendProtocol)` (`fork`, `materialize_to_tempdir`, backup-journal `commit`/`rollback`), opt-in `SlackGatedSpecVerifyPolicy`, `CascadeDriftMonitor`, `CoWStaggeredCascadeRunner` (`cost_ratio_min=5.0`). |
| `src/strata_react/agent.py` & `__init__.py` | `__version__ = "0.5.0"`, wires all v0.5 defaults (`enable_transactions=True`, `fold_account_for_tail_shift=True`, `use_structured_checkpoints=True`, `enable_continuous_dag=True`, `enable_one_turn_leaf_commit=True`, `enable_adaptive_horizon=False`) via `_ContextVarBackendProxy` + `_ScopedSubagentOverlay` + shared `CommitLedger`. |

---

## 4. Phase 3 — End-to-End Live `v0.5.0` Production Benchmark (`live_v05_summary.json`)

24 active live runs (plus 8 replaced harness-bug runs accounting `$0.161120`), **`total_cost_usd=$0.856468`**, **`all_in_billed_cost_usd=$1.017588 <= $1.40` cap**, **`http_400_total=0`**, **`strict_pass_count=15/24`**, **`normalized_pass_count=15/24`** (plus 3 comma-formatted substantive exact matches noted below = **18/24 substantive**), `deterministic_cow_rollback_check.rollback_clean=True`, `KernelABI=2,162 B` exact.

| Workload / Run ID | Model | Arch | Strict | Calls | In / Read / Write | Hit % | Cost USD | Wall (ms) | Notes / Honest Disclosures |
|---|---|---|---|---:|---|---:|---:|---:|---|
| `V5_1\|v05_hetero_event` | `gpt-6.1-terra` (+`luna`) | `strata_v05_hetero_event` | **T** | **8** | `14,661` / `7,387` / `7,250` | 50.4% | `$0.009814` | **13,771.55** | Cold `w0=0`; **`-27.3%` calls, `-22.0%` wall** vs v04 |
| `V5_1\|v04_homo_barrier` | `gpt-6.1-terra` | `strata_v04_homo_barrier` | T | 11 | `20,515` / `18,149` / `2,333` | 88.5% | `$0.008687` | 17,658.41 | Warm `w0=1596` from v05 run 1 (disclosed) |
| `V5_2\|terra\|strata_v05` | `gpt-6.1-terra` | `strata_v05` | F* | 4 | `14,933` / `12,902` / `2,019` | 86.4% | `$0.007836` | 17,298.33 | *Comma-only (`1,864`, `$76,760` verbatim!) |
| `V5_2\|luna\|strata_v05` | `gpt-6-luna` | `strata_v05` | F* | 8 | `35,970` / `32,358` / `3,588` | 90.0% | **`$0.001424`** | 19,198.91 | *Comma-only (`1,864`, `$76,760`, `396.3`, `78`, `88`, `7` exact!) |
| `V5_2\|41mini\|strata_v05` | `openai/gpt-4.1-mini` | `strata_v05` | F | 14 | `63,025` / `58,624` / `0` | 93.0% | `$0.010228` | 33,208.15 | Exact currency sums + `disputed=7`; stopped pre-FX multiply (`-84.4%` vs DA) |
| `V5_2\|terra\|deepagents` | `gpt-6.1-terra` | `deepagents` | F | 2 | `11,881` / `7,862` / `4,013` | 66.2% | `$0.006170` | 5,295.21 | Stated `dp.*` unavailable (prompt mentions `dp.*`) |
| `V5_2\|luna\|deepagents` | `gpt-6-luna` | `deepagents` | F | 15 | `260,891` / `239,018` / `21,828` | 91.6% | `$0.005504` | 28,986.89 | `GraphRecursionError@30` |
| `V5_2\|41mini\|deepagents` | `openai/gpt-4.1-mini` | `deepagents` | F | 15 | `431,761` / `360,960` / `0` | 83.6% | `$0.065640` | 33,449.18 | `GraphRecursionError@30` |
| `V5_3a_W2\|terra\|strata_middleware_v05` | `gpt-6.1-terra` | `strata_middleware_v05` | **T** | 8 | `26,934` / `21,953` / `4,957` | 81.5% | **`$0.010023`** | 20,827.71 | 1 fold, `224,820 -> 1,225 B`, **`-65.0%`** vs vanilla |
| `V5_3a_W2\|terra\|deepagents_vanilla` | `gpt-6.1-terra` | `deepagents_vanilla` | T | 5 | `33,532` / `13,595` / `19,922` | 40.5% | `$0.028612` | 14,498.80 | Cold baseline |
| `V5_3a_W2\|sonnet\|strata_middleware_v05` | `claude-sonnet-5-6` | `strata_middleware_v05` | **T** | 8 | `64,732` / `51,278` / `13,436` | 79.2% | `$0.096092` | 21,413.68 | 1 fold, `-33.8%` vs v0.4 P2 `$0.145235`, 0 HTTP 400s (`vanilla` 2 calls `$0.063620`) |
| `V5_3a_W2\|sonnet\|deepagents_vanilla` | `claude-sonnet-5-6` | `deepagents_vanilla` | T | 2 | `18,027` / `4,183` / `13,838` | 23.2% | `$0.063620` | 6,311.34 | Solved W2 in 2 calls |
| `V5_3b_marathon\|terra\|strata_middleware_v05` | `gpt-6.1-terra` | `strata_middleware_v05` | T | 7 | `88,280` / `48,028` / `40,231` | 54.4% | `$0.055691` | 18,999.79 | 0 folds (aggressive test kwargs `1800/2/400`) |
| `V5_3b_marathon\|terra\|deepagents_vanilla` | `gpt-6.1-terra` | `deepagents_vanilla` | T | 4 | `115,130` / `77,408` / `37,710` | 67.2% | `$0.053065` | 13,282.21 | Baseline |
| `V5_3b_marathon\|sonnet\|strata_middleware_v05` | `claude-sonnet-5-6` | `strata_middleware_v05` | **F** | 17 | `130,857` / `96,619` / `34,202` | 73.8% | **`$0.290251`** | 64,704.95 | **Honest regression**: **7 folds**, aggressive kwargs (`1800/2/400`) + `breakpoint_pinned_tier1=False` reset `cr=5226` every 2 turns -> `GraphRecursionError@34` |
| `V5_4\|token_bucket\|pure_luna` | `gpt-6-luna` | `pure_luna` | T | 1 | `477` / `0` / `0` | 0.0% | `$0.000193` | 2,573.05 | pub+hold PASS |
| `V5_4\|token_bucket\|pure_terra` | `gpt-6.1-terra` | `pure_terra` | T | 1 | `477` / `0` / `0` | 0.0% | `$0.001907` | 4,837.52 | pub+hold PASS |
| `V5_4\|token_bucket\|cow_staggered_cascade` | `luna+terra` | `cow_staggered_cascade` | **T** | 1 | `477` / `0` / `0` | 0.0% | **`$0.000193`** | 2,731.73 | **`-89.9%` vs terra**, pub+hold PASS |
| `V5_4\|subscription_proration\|pure_luna` | `gpt-6-luna` | `pure_luna` | T | 1 | `535` / `0` / `0` | 0.0% | `$0.000217` | 3,259.00 | pub+hold PASS |
| `V5_4\|subscription_proration\|pure_terra` | `gpt-6.1-terra` | `pure_terra` | T | 1 | `535` / `0` / `0` | 0.0% | `$0.001950` | 4,845.60 | pub+hold PASS |
| `V5_4\|subscription_proration\|cow_staggered_cascade` | `luna+terra` | `cow_staggered_cascade` | **T** | 1 | `535` / `0` / `0` | 0.0% | **`$0.000212`** | 3,026.25 | **`-89.1%` vs terra**, pub+hold PASS |
| `V5_5\|luna\|strata_v05` | `gpt-6-luna` | `strata_v05` | **T** | 5 | `21,524` / `14,138` / `7,371` | 65.7% | **`$0.002013`** | 17,514.46 | All 6 `err_5xx` + 6 `sha8` + `45000` + unittest PASS |
| `V5_5\|terra\|strata_v05` | `gpt-6.1-terra` | `strata_v05` | F* | 4 | `12,437` / `9,954` / `2,471` | 80.0% | **`$0.009543`** | 20,260.90 | *Comma-only (`net_50000=45000`); **`-92.5%`** vs DA |
| `V5_5\|terra\|deepagents` | `gpt-6.1-terra` | `deepagents` | F | 9 | `117,026` / `19,869` / `97,130` | 17.0% | `$0.127583` | 19,892.69 | `SHA prefix: Unavailable` for all 6 shards |

---

## 5. Honest Operational Caveats & v0.5.1 Next Steps
1. **`V5-3b marathon sonnet` aggressive-folding caveat**: Passing aggressive test overrides (`min_tier2_tokens_for_auto_fold=1800, min_turns_between_folds=2, min_droppable_tokens=400`) with `breakpoint_pinned_tier1=False` caused 7 folds resetting `cr=5,226` every 2 turns (`$0.290251`, `GraphRecursionError@34`). In production, keep conservative defaults (`min_tier2_tokens_for_auto_fold=4500, min_turns_between_folds=4, min_droppable_tokens=800`) or enable `enable_epoch_folding=False` on short Claude sessions.
2. **Comma-formatted strict scoring**: `V5-2` (`terra`/`luna`) and `V5-5` (`terra`) emitted exact answers formatted with thousands commas (`1,864`, `$76,760`, `45,000`), triggering strict literal-substring misses despite substantively solving every metric (and proving the Tier-0 `group_by->compute` recipe flipped `gpt-6-luna` from Track 2 `0/4` to exact `$76,760`).
3. **`openai/gpt-4.1-mini` FX completion**: Successfully computed exact per-currency sums and `disputed=7` (`-84.4%` cost vs `deepagents`), but stopped prior to the final FX multiplication step.
4. **Sequential cache warming & harness reruns**: `V5-1 v04` read `w0=1596` cached tokens written by `V5-1 v05`; Phase 3 cleanly replaced 8 harness-bug runs (`compute_normalized_task_success` arg order / `guard_fn` signature) whose `$0.161120` prior spend is fully included in `all_in_billed_cost_usd=$1.017588`.
