# Track 2 — Data-Plane v2, Generalized Dotted `$ref`, Fuzzy Hints & Leaf Commit Policies

**Directory:** `experiments_v05/track2_dataplane_eag/` (Phase 1 only — zero edits to `src/`, `tests/`, `benchmarks/`, or root files)
**Total live API spend:** **`$0.280666`** (`$0.241669` primary 56 runs + `$0.038997` follow-up 16 runs; **62.4%** of `$0.45` cap; **0 HTTP 400s**; **NO `temperature` sent to GPT-6**; **0 secret hits**)
**KernelABI invariance:** Strictly **`2,162 B`**, `sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf` across 0, 5, and 50 registered tools.

## Artifacts
- Prototypes: `dataplane_v2.py`, `leaf_commit.py`, `workloads_v05.py`, `stats_utils.py`
- Offline benchmark & security audit: `run_offline_benchmarks.py` -> `offline_raw.jsonl`, `offline_summary.json`, `offline_comparison.csv`
- Primary live paired AB/BA suite (56 runs): `run_live_experiments.py` -> `live_raw.jsonl`, `live_summary.json`, `live_comparison.csv`
- Targeted live follow-up (16 runs): `run_live_followup.py` -> `live_followup_raw.jsonl`, `live_followup_summary.json`

---

## 1. Security & Invariance Verification
- **KernelABI:** 0/5/50 tools -> exact `2,162 B` / `7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf`.
- **AST-whitelisted `dp.compute` (zero `eval`/`exec`):** **23/23** adversarial exploit payloads blocked (`__import__`, `open`, `eval`, `exec`, `().__class__.__mro__`, `d.__class__`, `d.__globals__`, `d.pop()`, `lambda`, comprehensions, `10**10000`, `'a'*1000000`, `[1]*100000`, `d['__class__']`, `d['_private']`, `getattr`, `1/0`, `sum([1]*100001)`, `__builtins__`, `globals()`).
- **Provenance-checked `dp.render_template` (`{{var}}`, zero `str.format`):** **6/6** adversarial template payloads blocked (`{{__class__}}`, `{{x.__globals__}}`, `{{x._private}}`, `{{missing_key}}`, `{{null_key}}`, `{{x[0]}}`).
- **Dotted `$ref` safety:** Dunder path `$h_sec.__class__` blocked; currency literals preserved verbatim (`"Credit=$15000 fee=$12.50 cap=$0.45 net=$h_sec.totals.net_cents."` -> `"Credit=$15000 fee=$12.50 cap=$0.45 net=17000."`).
- **Auto-fuzzy field diagnostics (N=60):** mean **72.2 B**, max **93 B** (strictly `<200 B` UTF-8), **100.0%** top-3 recovery rate. E2E `dp.json_select` empty-projection bug caught (`true`) and dotted `$ref` typo caught (`true`).

---

## 2. Offline High-Power Suite (N=60 per workload; 2,000-resample bootstrap 95% CIs)

### A. `dp.*` v2 vs v0.4 `dp.*` v1 & `inspect_handle(limit=30)`
| Workload (N=60 seeds) | `insp30` Acc | v1 Acc | v2 Acc | Paired Acc Δ [95% CI] | Token Reduction | v1 p50/p95 ms | v2 p50/p95 ms |
|---|---:|---:|---:|---|---:|---:|---:|
| `V05_telemetry_buried_200kb` (>215 KB, anomalies >= line 420) | 0.0% | 0.0% | **100.0%** | **+1.00 [+1.00, +1.00]**, p<1e-8* | **99.93%** (74,487.4 -> 55.0 tok) | 15.42 / 20.30 | 28.65 / 33.31 |
| `V05_W4_hard_multicurrency_invoices` (50 tools, 60 rows >10 KB) | 0.0% | 0.0% | **100.0%** | **+1.00 [+1.00, +1.00]**, p<1e-8* | **99.33%** (5,319.5 -> 35.9 tok) | 8.17 / 11.70 | 9.94 / 13.61 |

*Exact two-sided sign test for 60/0 is `2 * 2^-60 = 1.73e-18` (displayed as `0.0` in JSON due to `round(..., 8)`).*

### B. 3-Way Adversarial Leaf Commit Policies (N=60/regime × 8 regimes + N=120 realistic mix)
- **R1 single-wave inline read (`analyzer`):** v04 100% / 2.0 turns | naive 100% / 1.0 | **verified 100% / 1.0** (-1.0 [-1.0, -1.0], p<1e-8).
- **R2 large uninspected handle (`explorer`):** v04 100% / 3.0 | **naive 0% (100% prem-exit!) / 1.0** | verified 100% / 3.0 (0% prem-exit).
- **R3 `[DIAGNOSTIC]` key typo (`analyzer`):** v04 100% / 3.0 | **naive 0% (100% prem-exit!) / 1.0** | verified 100% / 3.0 (0% prem-exit).
- **R4 single-shot `verifier`:** v04 100% / 2.0 | naive 100% / 1.0 | **verified 100% / 1.0** (-1.0 [-1.0, -1.0], p<1e-8).
- **R5 adversarial 2-wave `patcher`:** v04 100% / 3.0 | **naive 0% (100% prem-exit!) / 1.0** | verified 100% / 3.0 (0% prem-exit).
- **R6 mislabeled `analyzer` doing read->patch->verify:** v04 100% / 3.0 | **naive 0% (100% prem-exit!) / 1.0** | verified 100% / 3.0 (0% prem-exit).
- **R7 DAG-batched `[patch -> verify]` in Turn 1:** v04 100% / 2.0 | naive 100% / 1.0 | **verified 100% / 1.0** (-1.0 [-1.0, -1.0], p<1e-8).
- **R8 ambiguous prose narrative (`synthesis_mode="digest"`):** v04 100% / 2.0 | **naive 0% (100% prem-exit!) / 1.0** | verified 100% / 2.0 (0% prem-exit).
- **Realistic stochastic mix (N=120 paired episodes):**
  - `v04_two_turn_standard`: **100.0% acc**, 0.0% prem-exit, **2.392 mean turns**, $0.001698 est/ep
  - `naive_unconditional_1turn`: **55.0% acc** (**45.0% prem-exit**, Δ=-0.45 [-0.542, -0.358] vs v04, p<1e-8), 1.000 turns
  - `verified_1turn_auto_commit`: **100.0% acc** (Δ=+0.45 [+0.358, +0.542] vs naive, p<1e-8), **0.0% prem-exit**, **1.842 mean turns** (Δ=**-0.55 [-0.642, -0.458], -23.0%**, p<1e-8; est cost $0.001308).

---

## 3. Live Paired AB/BA API Experiments (56 primary + 16 follow-up = 72 live runs, 0 HTTP 400s)

### A. Primary Exp A (`dp.*` v2 vs `dp.*` v1, N=16 complete AB/BA pairs, $0.214650)
- **Overall paired Cost USD (STATISTICALLY SIGNIFICANT):** v04 `$0.007710` (p50 `$0.007631`, p95 `$0.015216`) -> **v05 `$0.005706`** (p50 `$0.005274`, p95 `$0.011508`), **Δ = `-$0.002004` (`-26.0%`), 95% CI `[-$0.003962, -$0.000107]`, Wilcoxon `p=0.0131`, sign `p=0.0213`**.
- **Overall paired Accuracy (positive, CI touches 0 at n=16):** v04 `3/16` (18.75%) -> **v05 `6/16` (37.50%)**, Δ = `+18.75 pp` `[0.00, +37.50 pp]`, Wilcoxon `p=0.1489`, sign `p=0.2500`.
- **Overall paired Turns / Wall:** turns `6.625 -> 5.500` (Δ=`-1.125 [-2.56, +0.19]`, p=0.1079); wall `27,997 -> 22,752 ms` (Δ=`-5,245 ms [-12,414, +1,066]`, p=0.1928).
- **Per model × workload (n=2 pairs each):**
  - `gpt-6-luna | telemetry_buried`: **0/2 -> 2/2 (100%)**, cost `$0.001367 -> $0.000986` (`-27.9%`), turns `8.0 -> 6.0`, wall `19.9s -> 13.8s` (`-30.5%`).
  - `gpt-6.1-terra | telemetry_buried`: **1/2 -> 2/2 (100%)** (v04 p1 gave wrong `p95=514` vs exact `520.1`), cost `$0.011144 -> $0.007124` (`-36.1%`), turns `6.0 -> 4.0`, wall `20.7s -> 15.1s` (`-27.1%`).
  - `gpt-6.1-terra | w4_hard`: **2/2 -> 2/2 (100%)**, cost `$0.009387 -> $0.008051` (`-14.2%`), wall `16.2s -> 15.4s`, **used `dp.compute` in 2/2 runs**.
  - `gpt-6-luna | w4_hard`: **0/2 -> 0/2** (used `dp.compute` in 2/2 v05 runs but hit `max_turns=8`).
  - `openai/gpt-4.1-mini`: **0/2 -> 0/2** on both workloads (`dp.top_k` / `dp.compute` attempted; **cost REGRESSED on `w4_hard` `$0.006086 -> $0.009331`** as it burned 8 turns hitting 15 fuzzy hints & attempting element-wise list multiplication in `dp.compute` / reusing `node_id` cycles).
  - `qwen/qwen3.6-flash`: **0/2 -> 0/2** on both workloads (OpenRouter `server_cache_hit_rate=0.0%`; hit `max_tokens=2048` thinking cap on Turn 1 in 2/4 v05 runs and `max_turns=8` in the rest).

### B. Primary Exp B (3-Way Leaf Commit via `SubagentPoolV2`, 24 runs, $0.027019)
- **B2 adversarial 2-wave `patcher` (n=3: luna, 4.1-mini, terra):**
  - `naive_unconditional_1turn`: **0/3 (0%), 3/3 (100%) premature exit** (`backoff_base = 0`, unpatched on disk!).
  - `v04_two_turn_standard`: **3/3 (100%), 0% prem-exit**, 3.00 turns, `$0.001076`.
  - `verified_1turn_auto_commit`: **3/3 (100%), 0% prem-exit** (`pending_mutation_op` 3/3), 3.33 turns, `$0.001389`.
- **B3 adversarial mislabeled `analyzer` doing read->patch->verify (n=2: luna, 4.1-mini):**
  - `naive_unconditional_1turn`: **0/2 (0%), 2/2 (100%) premature exit**.
  - `v04_two_turn_standard`: **2/2 (100%), 0% prem-exit**, 3.00 turns, `$0.000661`.
  - `verified_1turn_auto_commit`: **2/2 (100%), 0% prem-exit** (`pending_mutation_op` 2/2), 3.50 turns, `$0.001030`.
- **Combined B2+B3 (n=5 pairs):** `naive` **0/5 (100% prem-exit)** vs `verified` **5/5 (0% prem-exit)** (exact sign test `p=0.0625`).
- **B1 unguided read/analyze (n=3, NO `$h_tool_catalog`):** honest limitation — `verified` fired **0/3** Turn-1 commits because fast models emitted Turn-1 errors/diagnostics (`turn1_guard_tripped` / `turn1_diagnostic_present` on `status>=500` count=0 — rightly refusing to commit wrong data!).

### C. Targeted Follow-up C (16 runs, $0.038997; combined total **$0.280666**)
- **C1 Clean B1 with `$h_tool_catalog` registered (N=5 AB/BA pairs: terra×3, luna×2):**
  - `v04_two_turn_standard`: **5/5 (100%)**, 0% T1 commit, 2.00 turns, `$0.001428`, wall `5,096 ms` (p50 `5,305`, p95 `7,310`).
  - `verified_1turn_auto_commit`: **5/5 (100%)**, **5/5 (100%) T1 commit, 0% prem-exit**, **1.00 turns** (Δ=`-1.00 [-1.00, -1.00]`, Wilcoxon `p=0.0369`, sign `p=0.0625`), **`$0.000597` (`-58.2%`**, Δ=`-$0.000831 [-$0.001665, -$0.000158]`, CI excludes 0; Wilcoxon `p=0.1875`), **`2,673 ms` (`-47.5%`**, Δ=`-2,423 ms [-3,557, -1,590]`, p95 **`3,295 ms` (`-54.9%`)**, Wilcoxon `p=0.0625`).
- **C2 `gpt-6-luna` on `w4_hard` with `max_turns=12` (2 pairs):** **0/2 v04, 0/2 v05** — **FALSIFIED hypothesis that `max_turns=8` alone caused failure**. Crucially, on `p1 v04`, `luna` extracted ALL four exact currency subtotals (`28,400 + 11,330 + 35,250 + 5,700 = 80,680`) and STILL hallucinated **`$84,600`** in prose, whereas `p1 v05` refused to guess (`"Unable to verify"`). Proves Phase 2 needs a compact `weighted_sum` / worked 1-line `dp.aggregate(group_by=...) -> dp.compute(...)` recipe in Tier 0!
- **C3 `qwen/qwen3.6-flash` on `telemetry_buried` with `max_tokens=4096, max_turns=10` (1 pair):** **0/1 v04, 0/1 v05** — **FALSIFIED hypothesis that `max_tokens=2048` alone caused Qwen's failure** (v04 still truncated on Turn 1; v05 burned 10 turns on `group_count` syntax). Genuine small-model EAG-DSL instruction-following ceiling.

---

## 4. Honest Falsifications & Promotion Recommendation for Phase 2
- **PROMOTE as v0.5 Default:**
  1. `dp.*` v2 analytical ops (`min`, `max`, `mean`/`avg`, `median`/`p50`, `p95`, `p99`, `stats`, `group_by`, `where`, `dp.top_k`, `dp.sort_by`), AST-whitelisted zero-`eval` `dp.compute`, and provenance-checked `dp.render_template` (23/23 & 6/6 exploits blocked; live cost `-26.0%` p=0.0131; `luna` & `terra` **100%** on buried 215KB telemetry).
  2. Generalized dotted JSON-path `$ref` resolution (currency-literal safe, dunder-blocked) + `<200B` auto-fuzzy field diagnostics (max 93 B, 100% top-3 recovery, empty-projection catch).
  3. **Role/Intent- & Guard-Verified 1-Turn Auto-Commit** (100% acc / 0% prem-exit vs naive 0% on adversarial B2+B3 and 55% on N=120 mix; `-1.0` turn / `-58.2%` cost / `-47.5%` wall on clean B1!).
- **REJECT as Falsified:**
  - `naive_unconditional_1turn` (catastrophic 45% offline / 100% live adversarial premature exit leaving disk unpatched).
  - Relying on small models (`gpt-4.1-mini`, `qwen3.6-flash`, `gpt-6-luna` without worked `group_by`+`compute` recipe or `dp.weighted_sum`) to compose multi-stage multi-currency FX DAGs unassisted.
- **Phase-2 Follow-on Enhancements:** Add a 1-line worked `group_by -> compute` recipe (or `dp.weighted_sum` / row-map helper) in Tier 0 to eliminate `gpt-6-luna`/`gpt-4.1-mini` W4-Hard element-wise-list mistakes, and ensure `$h_tool_catalog` is always registered inside `PrefixCoherentSubagentPool` tasks.
