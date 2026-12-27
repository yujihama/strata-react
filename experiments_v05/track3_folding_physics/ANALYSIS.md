# Track 3 Analysis — Folding Physics, Wire-Shift Policy & Structured Checkpoints (Phase 1)

## 1. Root-Cause Forensics of v0.4 `claude-sonnet-5-6` W2 `+105.09%` Regression

Inspecting `benchmarks/results/live_v04_summary.json` (`P2|anthropic|claude-sonnet-5-6|W2_log_triage_200kb`) and `src/strata_react/middleware.py`, `epochs.py`, and `agent.py` uncovered **four compounding root causes**:

1. **Stateless Re-Fold Cache-Thrashing Bug (`middleware.py:382-433`)**: `StrataMiddleware._maybe_fold_messages()` ran inside `wrap_model_call` without persisting committed epoch boundaries. Because LangGraph state retained the full unfolded history, once `total_tokens >= 4500` and `ai_turns >= 4`, **every subsequent turn re-folded from index `fold_start` with a larger `older_slice`**, mutating the checkpoint message and invalidating the KV cache after `[TOOLS][SYS]` on every turn.
   - Observed in v0.4 P2 Sonnet W2: `c4` dropped to `cr=5,025 / cw=9,231`; `c5` dropped again to `cr=5,025 / cw=10,374` (`$0.0735` wasted in cache writes alone — exceeding the entire `$0.070816` vanilla run).
   - Reproduced live in Track 3 `T3_terra_r1 | v04_strata_middleware`: **7 consecutive cache drops to `cr=3,000`** (`calls [17, 18, 20, 22, 23, 24, 30]`), `cw=40,464` (3.0× v0.5), amnesia loop spawning a 27K-token subagent, ending in `GraphRecursionError` (`S=False`, `pin=0/3`, `$0.072004`).
2. **Wrong Token & Turn Gates (`middleware.py:364-392`)**: Gated on `total_tokens` (including pinned prompt + surviving tail) instead of `droppable_tokens`, and counted `ai_turns_since_fold` over `messages[fold_start:]` (which included surviving-tail `AIMessage`s), enabling cascading back-to-back folds.
3. **Zero Wire-Shift / Provider-$\rho$ Accounting (`agent.py:693`, `middleware.py`)**: `agent.py` defaulted `fold_account_for_tail_shift=False` and static `fold_expected_remaining_turns=6`. Neither accounted for $\Delta C(\hat{H}_t) = c_r[\hat{H}_t(W_{\text{drop}} - S) - (\rho - 1)(S + R_{\text{shift}} + E_{\text{prior}})]$ with provider write-to-read ratio $\rho = c_w / c_r$ (Anthropic `12.5`, GPT-6.1 Terra `25.0`, GPT-6-luna `12.5`, uncached `1.0`).
4. **Lossy 61-Char Snippet Checkpoints (`middleware.py:415-416`, `types.py:106`)**: Dropped pinned uppercase IDs, file edit clues, active `$hN` handle schemas/keys, and compact scalars across folds (`0.0%` Epoch-2 recall on IDs/edits/schemas in our 100-trace test).

---

## 2. Phase-1 Prototype (`experiments_v05/track3_folding_physics/adaptive_folding.py`)

Strictly confined to `experiments_v05/track3_folding_physics/` (no edits to `src/`, `tests/`, `benchmarks/`, or root files; `STRATA_MIDDLEWARE_PROTOCOL` and offload thresholds kept identical to v0.4 for unconfounded A/B testing):

- **`FoldingProviderEconomics`**: exact `rho = c_w / c_r` registry (Anthropic `12.5`, GPT-6.1 Terra `25.0`, GPT-6-luna `12.5`, uncached `1.0`).
- **`OnlineHorizonEstimator`**: strictly non-oracle $\hat{H}_t$ from turn budget ceiling (`max_turns - t`), Bayesian-smoothed subgoal velocity, observable phase transition (`explore -> patch -> verify_fail -> verify_pass -> synthesis`), and survival-conditioned short/long posterior.
- **`evaluate_wire_shift_fold`**: $\Delta C(\hat{H}_t) > \text{safety\_margin}$ (`max(120 tok, 0.15 * penalty_eq)`) matching `strata_react.physics.wire_fold_net_savings_usd` to `abs_tol=1e-12`. Supports `breakpoint_pinned_tier1` (`E_prior=0` when pinned, `E_prior=tier1_tokens()` for unpinned middleware).
- **`build_structured_checkpoint` (`<= 90` tokens)**: deterministic two-pass balanced packer retaining pinned uppercase IDs, file edit clues, active `$hN:kind(n)[k1,k2]` schemas from `HandleStore`, and compact inline scalars, strictly bounded `<= 90` tokens on both `cl100k_base` and `o200k_base`, with multi-epoch carry-forward.
- **`StructuredStratifiedContextManager`** & **`AdaptiveStrataMiddleware`**: drop-in subclasses fixing stateless re-folding via append-only committed `(tail_start, cp_msg)` epochs and post-fold AI turn delta counting (`total_ai_turns - _last_fold_ai_count`).

Unit tests (`test_track3_unit.py`): **5/5 PASSED**. Parity check vs `CachePhysicsEngine.simulate_trace()` across 16 stratified traces: `max_cost_formula_diff_usd = 0.0`, `max_hit_diff_tokens = 0`.

---

## 3. 2,400-Trace Physics Simulation (`sim_2400.py`)

Design: $T \in \{5, 8, 16, 32\} \times$ 3 providers (`anthropic_sonnet` $\rho=12.5$, `openai_gpt6_1_terra` $\rho=25.0$, `uncached` $\rho=1.0$) $\times$ 4 policies $\times$ 50 paired traces = **2,400 primary traces**, 2,000-resample paired bootstrap 95% CIs, paired Wilcoxon signed-rank test (continuity-corrected normal approx with tie correction) and exact sign test.

### 3.1 Pooled Provider Summary (`n=200` paired traces/provider)

| Provider ($\rho$) | Policy | Mean Cost | vs `never_fold` [95% CI] | Wilcoxon $p$ | vs `v04_default` | Hit Rate | Folds | Re-Fold Muts | Amnesia Turns |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `anthropic_sonnet` (12.5) | `never_fold` | `$0.25777` | baseline | — | `-38.60%` | 0.841 | 0.00 | 0.00 | 0.00 |
| `anthropic_sonnet` (12.5) | `v04_default` | `$0.41990` | `+78.81% [+70.68, +87.21]` | `<1e-12` | baseline | 0.558 | 19.00 | 18.00 | 15.05 |
| `anthropic_sonnet` (12.5) | `wireshift_static_H` | `$0.22223` | `-5.69% [-7.37, -4.14]` | `<1e-12` | `-42.86%` | 0.769 | 2.69 | 0.00 | 2.16 |
| `anthropic_sonnet` (12.5) | **`v05_adaptive_H_structured`** | **`$0.20563`** | **`-10.65% [-12.29, -9.01]`** | **`<1e-12`** | **`-45.71%`** | 0.775 | 1.99 | **0.00** | **0.04** |
| `openai_gpt6_1_terra` (25.0) | `never_fold` | `$0.07022` | baseline | — | `-44.86%` | 0.834 | 0.00 | 0.00 | 0.00 |
| `openai_gpt6_1_terra` (25.0) | `v04_default` | `$0.13591` | `+98.26% [+89.68, +107.19]` | `<1e-12` | baseline | 0.541 | 18.88 | 17.88 | 15.07 |
| `openai_gpt6_1_terra` (25.0) | `wireshift_static_H` | `$0.06526` | `-2.54% [-3.60, -1.53]` | `1e-6` | `-46.50%` | 0.783 | 1.59 | 0.00 | 1.22 |
| `openai_gpt6_1_terra` (25.0) | **`v05_adaptive_H_structured`** | **`$0.06252`** | **`-5.78% [-6.80, -4.79]`** | **`<1e-12`** | **`-48.06%`** | 0.788 | 1.30 | **0.00** | **0.04** |
| `uncached` (1.0) | `never_fold` | `$0.14438` | baseline | — | `+57.96%` | 0.000 | 0.00 | 0.00 | 0.00 |
| `uncached` (1.0) | `v04_default` | `$0.06989` | `-17.21% [-22.40, -11.80]` | `<1e-12` | baseline | 0.000 | 18.81 | 17.81 | 14.60 |
| `uncached` (1.0) | `wireshift_static_H` | `$0.06387` | `-32.15% [-35.42, -28.95]` | `<1e-12` | `-11.26%` | 0.000 | 3.85 | 0.00 | 2.40 |
| `uncached` (1.0) | **`v05_adaptive_H_structured`** | **`$0.05687`** | **`-36.79% [-40.06, -33.51]`** | **`<1e-12`** | **`-18.54%`** | 0.000 | 3.10 | **0.00** | **0.11** |

*Per-horizon `v05_adaptive_H_structured` vs `never_fold`*:
- **T=5**: Anthropic `0.00%` (0 folds vs v04 `+26.61%`), GPT-6.1 `0.00%` (0 folds vs v04 `+29.93%`), uncached `-9.67%`.
- **T=8**: Anthropic `-2.06%` (`p=9e-6`), GPT-6.1 `+0.02% [-0.21, +0.30]` (`p=0.834`, CI crosses zero vs `never_fold`, `-58.59%` vs v04), uncached `-18.98%`.
- **T=16**: Anthropic `-10.71%`, GPT-6.1 `-5.65%`, uncached `-49.21%`.
- **T=32**: Anthropic `-29.82%`, GPT-6.1 `-17.50%`, uncached `-69.29%`.

### 3.2 Factorial Ablation & Sensitivity (Honest Component Attribution)

| Mechanism Isolated | Anthropic (`vs never_fold`) | GPT-6.1 Terra (`vs never_fold`) | Uncached (`vs never_fold`) | Verdict |
|---|---:|---:|---:|---|
| `v04_default` (buggy baseline) | `+78.81%` | `+98.26%` | `-17.21%` | **Reject** |
| `v04_persistent_no_shift` (bugfix only, no wire-shift) | `+4.64% [+2.50, +6.69]` (`p=0.981`) | `+11.92% [+10.28, +13.52]` | `-31.61%` | Still regresses on cached providers |
| `wireshift_static_H` (bugfix + wire-shift, lossy) | `-5.69%` | `-2.54%` | `-32.15%` | **Promote** (`-10.33` / `-14.46 pp`) |
| `wireshift_static_H_structured` (static `H=6` + struct CP) | **`-11.50%`** | **`-6.03%`** | `-36.75%` | **Promote** (strongest pooled cost!) |
| `v05_adaptive_H_structured` (adaptive $\hat{H}_t$ + struct CP) | `-10.65%` | `-5.78%` | `-36.79%` | **Gated/Optional** vs static `H=6`! |
| `v05_adaptive_H_lossy` (adaptive $\hat{H}_t$, lossy) | `-5.57%` | `-3.16%` | `-32.21%` | Beats static on lossy GPT-6.1 (`-0.62 pp`) |
| `v04_default_zero_amnesia` (amnesia=0 check) | `+33.00%` | `+50.96%` | `-37.99%` | v04 still blows up cached cost w/o amnesia |
| `v05_adaptive_zero_amnesia` (amnesia=0 check) | `-10.77%` | `-5.90%` | `-36.94%` | Gains hold purely from KV physics |
| `v05_adaptive_keep_tail_2` (`R_shift` shrunk!) | **`-16.23%`** | **`-9.04%`** | **`-45.47%`** | **Major lever — recommend `keep_tail=2`** |
| `v05_adaptive_keep_tail_6` | `-6.39%` | `-2.72%` | `-28.19%` | High `R_shift` cuts savings >2× |

**Honest Falsification**: Once persistent epoch taping, wire-shift gating, and structured checkpoints are enabled, `OnlineHorizonEstimator` (`v05_adaptive_H_structured`) **did NOT beat** `wireshift_static_H_structured` on pooled cost across all horizons (`+0.85 pp` on Anthropic, `+0.25 pp` on GPT-6.1 Terra, `-0.04 pp` on uncached) because conservative early damping slightly delays folding on `T=16/32`. Its advantage appears primarily on short/lossy cached traces (`T=8` lossy: Anthropic `-2.06%` vs `+3.28%`, GPT-6.1 `-3.16%` vs `-2.54%` pooled lossy) and end-of-budget protection (`T3_terra_r1` refused folding at `t=23..27` when `drop=5,721`).

### 3.3 100-Trace Multi-Fold Checkpoint Recall (`checkpoint_recall.json`)

Epoch-2 recall (original IDs/edits/schemas absent from Epoch 2 messages):
- **v0.4 61-char snippet** (`73.0 tok`): `pinned_ids=0.00`, `edits=0.00`, `handle_schemas=0.00`, `scalars=1.00`.
- **v0.5 structured checkpoint** (`max=76 tok <= 90` on **both** `cl100k_base` and `o200k_base`): **`pinned_ids=1.00`, `edits=1.00`, `handle_schemas=1.00`, `scalars=1.00`**.

---

## 4. Live Paired API Experiments (`run_live_track3.py`)

**Budget & Security Disclosure**: 10 live API runs completed, **0 HTTP 400 errors**, **0 secret leaks** (verified via regex scan), **NO `temperature` passed to Claude or GPT-6**. Total spend: **`$0.687288`** (`+$0.037288` over the `$0.65` target; `T3_sonnet_r1 | v05` ran under a `$0.11` pre-flight estimate based on `T3_terra_r1` and actually cost `$0.238453` due to 7,602 output tokens across 14 turns, immediately triggering `[BUDGET STOP]` so runs 11–18 did not execute).

| Pair / Slot | Model | Workload | Architecture | Strict | Pin | Calls | Folds | Input | Read / Write | Hit % | Cost USD | Wall (s) | Note |
|---|---|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `W2_sonnet_r1/1` | `claude-sonnet-5-6` | W2 (200KB) | `v05_adaptive` (cold) | T | — | 5 | 0 | 43,367 | 26,850 / 16,505 | 61.9% | `$0.086935` | 12.34 | `-18.00%` vs vanilla; `-40.14%` vs v0.4 P2 (`$0.145235`) |
| `W2_sonnet_r1/2` | `claude-sonnet-5-6` | W2 (200KB) | `v04_mw` (warm!) | T | — | 5 | 0 | 31,983 | 28,392 / 3,579 | 88.8% | `$0.037080` | 10.19 | Did NOT fold; `c0: cr=5025, cw=0` warm from slot 1 |
| `W2_sonnet_r1/3` | `claude-sonnet-5-6` | W2 (200KB) | `vanilla` | T | — | 3 | 0 | 41,796 | 18,050 / 23,738 | 43.2% | `$0.106022` | 7.09 | Baseline |
| `W2_terra_r1/1` | `gpt-6.1-terra` | W2 (200KB) | `v05_adaptive` (cold) | T | — | 12 | 0 | 43,732 | 39,213 / 4,483 | 89.7% | `$0.010995` | 27.71 | `-74.35%` vs vanilla; abstained (`d_eq < 0`) |
| `W2_terra_r1/2` | `gpt-6.1-terra` | W2 (200KB) | `v04_mw` (warm!) | T | — | 10 | 0 | 38,948 | 36,244 / 2,674 | 93.1% | `$0.008695` | 23.86 | Did NOT fold; `c0: cr=2640, cw=0` warm from slot 1 |
| `W2_terra_r1/3` | `gpt-6.1-terra` | W2 (200KB) | `vanilla` | T | — | 5 | 0 | 45,328 | 13,549 / 31,764 | 29.9% | `$0.042862` | 14.11 | Baseline |
| **`T3_terra_r1/1`** | `gpt-6.1-terra` | **T3 Marathon** | **`v05_adaptive` (cold)** | **T** | **3/3** | 27 | **2** | 133,806 | 120,274 / 13,451 | **89.9%** | **`$0.032943`** | 77.98 | **`-35.78%` vs vanilla, `-54.25%` vs v04; CP=85/85 tok** |
| **`T3_terra_r1/2`** | `gpt-6.1-terra` | **T3 Marathon** | `v04_mw` | **F** | **0/3** | 32 | ≥7* | 189,811 | 149,251 / 40,464 | 78.6% | `$0.072004` | 90.38 | **7 cliffs to `cr=3000`; `GraphRecursionError` @ 56** |
| `T3_terra_r1/3` | `gpt-6.1-terra` | T3 Marathon | `vanilla` | T | 3/3 | 14 | 0 | 297,580 | 270,009 / 27,529 | 90.7% | `$0.051299` | 34.09 | Baseline |
| `T3_sonnet_r1/1` | `claude-sonnet-5-6` | T3 Marathon | `v05_adaptive` (cold) | T | 3/3 | 14 | **2** | 133,827 | 109,393 / 24,404 | 81.7% | `$0.238453` | 54.00 | **Zero HTTP 400s; CP=87/84 tok; paired arm budget-stopped** |

*\*`mw.stats["epoch_folds_applied"]` was not captured on `T3_terra_r1/2` because `GraphRecursionError` aborted `ainvoke` before dict snapshot; per-call telemetry directly confirms 7 cache-prefix resets to `cr=3000` (`calls [17, 18, 20, 22, 23, 24, 30]`).*

### Live Phase-2 Refinements Discovered from Real Checkpoints
1. `_SCALAR_KV_RE` truncated `MIGRATION_GRANT=GRANT-V2-8843` to `MIGRATION_GRANT=GRANT` (missing digits/hyphens in value pattern) — caused `T3_sonnet_r1` to re-call `fetch_v2_schema_token` after Fold #1 and Fold #2!
2. `_PINNED_ID_RE` admitted pure-letter header word `MULTI-PHASE`, crowding out `GRANT-V2-8843`; Phase 2 should prioritize tokens containing digits.
3. On `T3_terra_r1`, `CP2` repeated `$h1..$h4` instead of surfacing newer handles created in Epoch 2; Phase 2 should prioritize recently referenced handles alongside carry-forward IDs.
4. `W2` slot-2 runs benefited from cross-run prefix warming from slot 1 (`c0: cw=0`), so only `T3_terra_r1` (where `v04` crashed) and `v05` vs `vanilla` (distinct tool/system prefixes) are cold-comparable. Note live `n=1` per model×workload cell cannot yield powered live p-values — statistical power comes from the 2,400-trace simulation.

---

## 5. Artifacts
- [adaptive_folding.py](../../experiments_v05/track3_folding_physics/adaptive_folding.py)
- [test_track3_unit.py](../../experiments_v05/track3_folding_physics/test_track3_unit.py)
- [sim_2400.py](../../experiments_v05/track3_folding_physics/sim_2400.py), [sim_2400_traces.jsonl](../../experiments_v05/track3_folding_physics/sim_2400_traces.jsonl), [sim_2400_summary.json](../../experiments_v05/track3_folding_physics/sim_2400_summary.json), [sim_2400_summary.csv](../../experiments_v05/track3_folding_physics/sim_2400_summary.csv), [checkpoint_recall.json](../../experiments_v05/track3_folding_physics/checkpoint_recall.json)
- [run_live_track3.py](../../experiments_v05/track3_folding_physics/run_live_track3.py), [live_track3_raw.jsonl](../../experiments_v05/track3_folding_physics/live_track3_raw.jsonl), [live_track3_summary.json](../../experiments_v05/track3_folding_physics/live_track3_summary.json), [live_track3_comparison.csv](../../experiments_v05/track3_folding_physics/live_track3_comparison.csv)
