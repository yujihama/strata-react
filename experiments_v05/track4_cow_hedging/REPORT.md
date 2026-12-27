# Track 4 — Transactional COW Overlay, Rollback EAG & Hedging/Cascade Evaluation

Phase-1 isolated deliverable in `experiments_v05/track4_cow_hedging/` (zero edits to `src/`, `tests/`, `benchmarks/`, or root files; `snapshot.json` verified untouched; `KernelABI` invariant at `2,162 B`, `sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf`).

## 1. Implementation Summary

- **`overlay.py`** (zero external dependencies beyond Python stdlib + `deepagents.backends.protocol`):
  - `TransactionalOverlayBackend(BackendProtocol)`: thread-safe in-memory Copy-on-Write filesystem overlay wrapping any `BackendProtocol` (`ls`, `read`, `write`, `edit`, `delete`, `grep`, `glob`, `upload_files`, `download_files`, plus `fork()`, `diff()`, `commit()`, `rollback()`, and `materialize_to_tempdir()` for real subprocess `unittest`/`pytest` verification). Compatible directly with `strata_react.agent.make_backend_tools()`.
  - `CommitLedger`: shared lock + monotonic global/path version counter + `(path, old_sha->new_sha)` patch fingerprint set catching true `A -> C -> A` ABA updates (invisible to hash-only OCC) and double-patching across sibling/sequential overlays.
  - `commit()` runs Phase-1 OCC/ABA/read-set/double-patch validation before writing a single byte, and Phase-2 backup-journal recovery on mid-commit I/O faults.
  - `TransactionalEAGExecutor`: wraps `strata_react.eag.EAGExecutor` so multi-file wave mutations run in an overlay, auto-rollback on `abort_all` guard trips or exceptions, isolate mutating `hedge_group` siblings in forked child overlays (only winner commits), and commit atomically on success.
- **`test_overlay.py`**: 6/6 pytest tests passing (1.12s), covering full `BackendProtocol`, real `FilesystemBackend` + subprocess `unittest`, OCC/ABA/double-patch, mid-commit fault restoration, `fork()` + `make_backend_tools` compatibility, and `TransactionalEAGExecutor` `abort_all` rollback + hedge isolation.
- **`workloads.py`**: 6 brand-new unseen 3-file Python bug-fix mini-repositories (`ledger_settlement`, `acl_resolver`, `interval_scheduler`, `ttl_lru_cache`, `semver_resolver`, `dag_retry_engine`; zero W5 overlap). Each has `public_tests` (used by `EpistemicGuard`) and hidden `holdout_tests` (NEVER exposed to LLMs or guards). Self-check: 6/6 fail before patch, 6/6 pass both suites with reference patch.

## 2. Real Concurrent Safety Suite (`N=48`, `data/sim_real_safety.json`)

| Metric | Without CoW / Hash-Only | With `TransactionalOverlayBackend` + `CommitLedger` |
|---|---:|---:|
| Corrupted multi-file repos under interleaved dual patchers | **24/48 (50.0%)** | **0/48 (0.0%)** |
| Double writes on shared disk | **48/48 (100%)** | **0/48 (0.0%)** |
| True `A->C->A` ABA updates missed | **48/48 (100% missed)** | **0/48 (48/48 caught)** |
| Duplicate `A->B` double-patches prevented | — | **48/48 (100%)** |
| CoW atomic `commit()` latency p50 / p95 | — | **0.371 / 0.406 ms** |
| `materialize_to_tempdir()` + public+holdout `unittest` p50 / p95 | — | **295.3 / 342.1 ms** |

## 3. S1 — Critical-Path Slack-Gated vs Ungated Speculative Verification

**Theorem (Slack Barrier):** Let $T_O$ be parallel sibling duration, $T_P$ patch duration, $T_V$ verification duration, $\alpha \in (0, T_P]$ lead time, $p$ hit probability, and slack $S = T_O - (T_P + T_V)$. Without slot contention:
- Hit gain $= \min(\alpha, \max(0, -S))$. Whenever **$S \ge 0$**, hit gain is **identically $0$**.
- Expected wall gain $= p \cdot \min(\alpha, \max(0, -S)) - (1 - p) \cdot \max(0, T_P + T_V + r_{\text{miss}} - \max(T_O, T_P + T_V)) - \delta_{\text{iso}}$.
- Under bounded slots with contention slowdown, even $S < 0$ flips strictly net-negative.

Paired discrete-event AB/BA simulation (`N=48` cases × 2 orders per regime, case-clustered 2,000-resample bootstrap 95% CIs, Wilcoxon signed-rank; zero Windows `asyncio.sleep` rounding jitter):

| Regime | Gate Fire | Analytical EV (ms) | Ungated vs Ready [95% CI] | Wilcoxon p | Verify Units (Ungated / Gated) | Gated vs Ready [95% CI] | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `negative_slack` | 1.00 | +4.02 | **+4.07 [+3.31, +4.76]** | `9.43e-09` | 1.15 / 1.15 | **+4.07 [+3.31, +4.76]** | **Net-positive** |
| `zero_slack` | 0.19 | -0.05 | +0.11 [-0.19, +0.41] | `0.508` | 1.17 / 1.02 | +0.18 [-0.01, +0.39] | Falsified (CI crosses 0) |
| `positive_slack_w5` | 0.00 | -0.35 | +0.00 [+0.00, +0.00] | `1.000` | **1.17 / 1.00** | +0.00 [+0.00, +0.00] | **Falsified** (reproduces `whole/opt.py` W5 waste) |
| `congested_2slots` | 0.00 | +3.93* | **-1.22 [-1.76, -0.71]** | `1.54e-05` | **1.21 / 1.00** | +0.00 [+0.00, +0.00] | **Falsified** (contention regression!) |
| `low_hit_drift` | 0.00 | -0.74 | -0.24 [-1.28, +0.93] | `0.526` | **1.67 / 1.00** | +0.00 [+0.00, +0.00] | **Falsified** (+66.7% wasted verify) |

*\*Naive uncongested formula predicts +3.93 ms; slot-aware gate correctly disables speculation when free slots < 3.*

## 4. S2 — Simultaneous CoW-Isolated Dual-Patcher Hedging (`N=48` cases × 2 orders)

| Regime | Success (1x → 2x) | Latency Savings [95% CI] | Wilcoxon p | p95 (ms) (1x → 2x) | Cost Delta [95% CI] |
|---|---:|---:|---:|---:|---:|
| `heavy_tail_flaky` | 0.96 → 0.94 | +1263.5 [+315.6, +2329.6] | `0.114` | 11025 → 11027 | -$0.003187 [-0.003750, -0.002625] |
| `tight_reliable` | 1.00 → 1.00 | +281.5 [+132.4, +476.8] | `0.057` | 4626 → 2753 | -$0.004219 [-0.004500, -0.003844] |
| `high_retry_stress` | 0.77 → 0.79 | **+1904.5 [+1075.3, +2874.0]** | `1.29e-03` | **9954 → 5930** | -$0.002812 [-0.003375, -0.002156] |

Honest verdict: **CoW isolation is mandatory** (0% vs 50% corruption), but **unconditional dual-patcher hedging is rejected as default** because cost rises ~$0.0028–$0.0042/task and Wilcoxon is non-significant outside `high_retry_stress`.

## 5. S3 — Cross-Model Cascade Hedging Simulation (`N=48` cases × 2 orders, GPT-6 pricing)

| Regime | Holdout Acc (cheap / strong / sim / casc / stag) | p95 ms (strong / stag / casc) | Mean USD (strong / sim / stag) | Stag vs Strong Cost Savings [95% CI] | Stag vs Casc Wall Savings [95% CI] |
|---|---:|---:|---:|---:|---:|
| `easy_luna_90` | 0.88 / 0.98 / 1.00 / 1.00 / 1.00 | 5750 / 5906 / 5906 | .00480 / .00525 / **.00185** | **+$0.002950 [+$0.002250, +$0.003550]** (`2.06e-07`) | +0.0 [+0.0, +0.0] |
| `mixed_luna_55` | 0.56 / 1.00 / 1.00 / 1.00 / 1.00 | 5270 / 7870 / 8174 | .00480 / .00525 / **.00325** | +$0.001550 [+$0.000850, +$0.002250] (`0.054`) | +130.6 [+13.6, +309.4] (`0.0078`) |
| `hard_luna_20` | 0.21 / 0.96 / 0.94 / 0.94 / 0.94 | 6490 / 8951 / 10895 | .00480 / .00525 / .00445 | +$0.000350 [-$0.000150, +$0.000850] (`0.010`) | +347.6 [+147.9, +603.6] (`4.88e-04`) |
| `cheap_slow_tail` | 0.69 / 0.94 / 1.00 / 1.00 / 1.00 | 5749 / **7424** / 9374 | .00480 / .00525 / **.00295** | **+$0.001850 [+$0.001250, +$0.002550]** (`0.0055`) | **+383.6 [+128.3, +720.7]** (`9.77e-04`) |
| `drift_acc_collapse` | 0.10 / **0.94** / 0.83 / 0.79 / **0.83** | 7368 / 8457 / 11924 | .00480 / .00525 / **.00485** | -$0.000050 [-$0.000350, +$0.000350] | +619.9 [+330.5, +956.7] |

Stagger $\Delta$ Pareto sweep (`cheap_slow_tail`, `data/sim_s3_sweep.json`): $\Delta=500\text{ms}$ gives p95 `5,391 ms` / `$0.00525` (100% esc); $\Delta=2500\text{ms}$ gives p95 `7,324 ms` / `$0.00305` (54.2% esc); $\Delta=\infty$ gives p95 `9,374 ms` / `$0.00195` (31.3% esc).

**Drift falsification:** Under `drift_acc_collapse` (`p_cheap=0.15`, `p_guard_escape=0.18`), staggered cascade loses accuracy vs pure strong (`0.83` vs `0.94`) AND costs slightly more (`$0.00485` vs `$0.00480`).

## 6. Real Live Paired API Evaluation (`data/live_pilot.jsonl` + `data/live_main.jsonl`)

Audit: **33 logged runs** (4 pilot + 24 OpenAI Latin-square + 5 Anthropic), **185/185 unique API calls**, **0 duplicates**, **0 HTTP 400s**, **0 secrets in any data/report artifact**, max single-call USD recompute error `$5e-07`, **NO `temperature` passed to GPT-6 or Claude 5.5+**. Logged spend: **`$0.415434`** (`gpt-6-luna`: `$0.020532`, `gpt-6.1-terra`: `$0.121717`, `claude-haiku-5-5`: `$0.094795`, `claude-sonnet-5-6`: `$0.178389`). Disclosed unlogged abort: 1 initial `claude-haiku-5-5` attempt raised `KeyError: 'anthropic_haiku'` on `recorder.aggregate()` (est. `~$0.020–$0.025`; total estimated spend **`~$0.44`**, comfortably below `$0.55` cap). `BudgetGuard` halted the Anthropic phase cleanly at `cum=$0.44518` (including conservative `$0.02975` buffer).

### 6a. OpenAI GPT-6 (`gpt-6-luna` / `gpt-6.1-terra`, 6 unseen tasks × 4 arms, rotated order, $\Delta=14.5\text{s}$)

| Arm | Pub Acc | Holdout Acc | Guard Escapes | Rollback Clean | p50 / p95 ms (drain p95) | Mean Cost USD | Total USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pure_cheap` | 5/6 (83.3%) | 4/6 (66.7%) | 1 | 6/6 | 12,501 / 17,127 (17,127) | $0.001020 | $0.006119 |
| `pure_strong` | 6/6 (100%) | 6/6 (100%) | 0 | 6/6 | 14,356 / 18,811 (18,811) | $0.008159 | $0.048956 |
| `simultaneous_hedge` | 6/6 (100%) | 5/6 (83.3%) | 1 | 6/6 | 11,979 / 14,597 (15,896) | $0.008954 | $0.053725 |
| `cow_staggered_cascade` | 6/6 (100%) | **6/6 (100%)** | 0 | 6/6 | **9,322** / 27,491 (27,491) | **$0.002303** | **$0.013817** |

Paired OpenAI comparisons (`N=6`, 2,000-resample bootstrap 95% CI, exact Wilcoxon/sign):
- `cascade_vs_sim_cost`: **`+$0.006651 [+$0.004069, +$0.008568]`**, Wilcoxon `p = 0.03125`, Sign `p = 0.03125` (6/6 wins; **-74.3% cost**).
- `cascade_vs_strong_cost`: `+$0.005857 [+$0.003086, +$0.008026]`, Wilcoxon `p = 0.0625` (5/6 wins; **-71.8% cost**; 1 escalated task `ledger_settlement` paid `$0.009371` vs `$0.008845`).
- `sim_vs_strong_wall`: `+$2,618 ms [+$456, +$5,307]`, Wilcoxon `p = 0.03125` (6/6 wins), but costs +9.7% more and suffered 1 guard escape on `ttl_lru_cache`.
- `cascade_vs_strong_wall`: `+$777 ms [-$5,457, +$6,091]`, Wilcoxon `p = 0.6875` (CI crosses 0; sequential escalation inflated p95 to `27,491 ms` on `ledger_settlement`).
- **Important stochastic caveat (`ttl_lru_cache`)**: `gpt-6-luna` passed `public_tests` on `ttl_lru_cache` in 4/4 runs (pilot + 3 main), yet failed `holdout_tests` (`test_overwrite_same_key_budget_and_atomic_fail`) in 3/4 attempts (pilot, `pure_cheap`, `simultaneous_hedge`) and passed only in the `cow_staggered_cascade` draw. Thus `6/6` vs `5/6` reflects `luna` variance under a leaky public guard — **NOT** immunity to weak guards! Guard coverage determines cascade holdout integrity.

### 6b. Cross-Provider Anthropic Falsification (`claude-haiku-5-5` / `claude-sonnet-5-6`, $\Delta=16.0\text{s}$, budget-stopped at 5 runs)

| Task / Arm | Winner | Wall / Drain ms | Holdout | Cost USD |
|---|---|---:|---:|---:|
| `ttl_lru_cache` / `pure_cheap` | haiku | 16,100 / 16,100 | 1 | $0.023964 |
| `ttl_lru_cache` / `pure_strong` | sonnet | **14,036 / 14,036** | 1 | $0.054640 |
| `ttl_lru_cache` / `simultaneous_hedge` | haiku | 15,894 / 19,203 | 1 | $0.082507 (+51.0% vs sonnet) |
| `ttl_lru_cache` / `cow_staggered_cascade` | haiku (stag fired!) | 18,259 / **35,267** | 1 | **$0.093233 (+70.6% vs sonnet!)** |
| `semver_resolver` / `pure_cheap` | haiku | 9,063 / 9,063 | 1 | $0.018840 |

**Key falsification:** When `cost_strong / cost_cheap ≈ 2.3x–3x` (Anthropic) rather than `10x` (OpenAI GPT-6) and `haiku` is NOT faster than `sonnet` on multi-turn edits (`16.1s` vs `14.0s`), a tight stagger timer ($\Delta=16.0\text{s}$) causes a **double-bill trap** (`$0.093233` vs `$0.054640`). Staggered racing requires high cost asymmetry (`c_strong / c_cheap >= 5x`) AND a stagger $\Delta \ge p_{75}\text{–}p_{90}$ of the cheap tier; otherwise use sequential guard-triggered cascade ($\Delta = \infty$) or skip cascading.

## 7. Phase-2 Promotion Recommendations

| Mechanism | Recommendation | Evidence |
|---|---|---|
| `TransactionalOverlayBackend` + `CommitLedger` | **Promote as v0.5 Default (opt-in wrapper on mutable waves/subagents)** | 0% vs 50% corruption, 48/48 ABA & double-patch caught, 0.37 ms commit overhead, 6/6 tests pass |
| `TransactionalEAGExecutor` (`abort_all` auto-rollback + mutating `hedge_group` isolation) | **Promote as v0.5 Default for mutating EAG waves** | Eliminates partial multi-file edits on guard failure and sibling disk corruption |
| Slack- & Slot-Gated Speculative Verification (S1) | **Promote as Opt-In / Strictly Gated (`slack < -1`, `free_slots >= 3`, `EV > margin`)** | Net-positive only when `negative_slack` (+4.07 ms, `9.4e-09`); ungated falsified on W5 slack, 2-slot contention (-1.22 ms), and low hit rate |
| CoW-Guarded Staggered Cross-Model Cascade (S3) | **Promote as Opt-In Gated (`cost_ratio >= 5x`, strong guard suite, drift monitor)** | OpenAI GPT-6: -71.8% vs strong, -74.3% vs sim (`p=0.031`), 6/6 holdout; falsified on tight-$\Delta$ Anthropic (+70.6%) & drift collapse |
| Unconditional Speculative Verification / Unconditional Dual-Patcher Hedging / Simultaneous Cross-Model Hedge | **Reject as Default (Falsified)** | Fails W5 slack & contention (S1); ~2× cost with weak Wilcoxon (S2); +9.7% (OpenAI) / +51.0% (Anthropic) cost + guard escapes (S3) |
