# STRATA-ReAct v0.5.1 — Improvements & `gpt-6.2-sol` Live Production Report

> **Executive Summary**: `STRATA-ReAct v0.5.1` integrates **8 targeted production upgrades** derived from `v0.5.0` operational findings alongside full first-class support for OpenAI **`gpt-6.2-sol`** over `/v1/responses`. Full pytest suite: **`172 passed in 9.60s`**; `KernelABI` invariant untouched (**`2,162 B`**, `sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf`). Wave C executed **28 live API runs** across Campaigns C1–C5 (**`strict=19/28`**, **`norm=19/28`**, **`all_in_billed_cost_usd=$1.245759`** vs `$1.65` cap, **`0` HTTP 400s**, **`0` secret leaks**), achieving **`11.94s` W5 mean (`-48.5%` / `1.94x` speedup vs barrier, `contract=3/3`)**, **`11.24x` cheaper `V5-5` strict PASS vs `deepagents`**, and **`4.94x` cheaper / `2.55x` faster architecture-neutral `V5-2-Neutral` strict PASS** — while honestly uncovering 3 concrete `v0.5.2` fixes (`/v1/responses` cold-shard `prompt_cache_key`, `strata_dp_dag` retry loop in `V5-3b`, and `ttl_lru_cache` public-test guard escape).

- Public copy: response IDs are SHA-256 hashed and final-answer excerpts are removed. Costs are estimates from logged usage.
- Wave C artifacts:
  - Runner: [run_v051_sol_and_improvements.py](../benchmarks/run_v051_sol_and_improvements.py)
  - Data: [live_v051_sol_summary.json](../benchmarks/results/live_v051_sol_summary.json) · [live_v051_sol_comparison.csv](../benchmarks/results/live_v051_sol_comparison.csv)
  - Interactive Dashboard: [v051_sol_comparison.html](../benchmarks/results/v051_sol_comparison.html) (self-contained HTML with 5 inline SVG charts)
  - Manifests: [snapshot.json](../snapshot.json) (`v0.4.0`) · [snapshot_v05.json](../snapshot_v05.json) (`v0.5.0`) · [snapshot_v051.json](../snapshot_v051.json) (`v0.5.1`)
  - Prior Report: [10_strata_v05_challenging_experiments_and_generalization.md](10_strata_v05_challenging_experiments_and_generalization.md)

---

## 1. `gpt-6.2-sol` Wire Protocol Discovery & Pricing Economics

Empirical live probe confirmed a critical transport constraint for Direct OpenAI **`gpt-6.2-sol`**:
- **`/v1/chat/completions` with bound function tools**: **REJECTED (HTTP 400)** across ALL `reasoning_effort` values.
- **`/v1/responses` (`LiveDirectOpenAIResponsesChatModel`)**: **HTTP 200** with `reasoning={"effort": "low"}` (supported: `'low'|'medium'|'high'|'xhigh'|'max'`), stateless multi-turn `[system, user, function_call, function_call_output]`, and `prompt_cache_key`.
- **Official pricing (`<=272k`)**:

| Model | Input ($/M) | Cache Write ($/M) | Cache Read ($/M) | Output ($/M) | $\rho = c_w / c_r$ | Ratio vs `luna` | Block / Enc |
|---|---:|---:|---:|---:|---:|---:|---|
| `gpt-6.2-sol` | `$2.00` | `$2.50` | `$0.10` | `$10.00` | `25.0` | **`20.0x`** | `128` / `o200k_base` |
| `gpt-6.1-terra` | `$1.00` | `$1.25` | `$0.05` | `$5.00` | `25.0` | `10.0x` | `128` / `o200k_base` |
| `gpt-6-luna` | `$0.10` | `$0.125` | `$0.01` | `$0.50` | `12.5` | `1.0x` | `128` / `o200k_base` |
| `claude-sonnet-5-6` | `$3.00` | `$3.75` | `$0.30` | `$15.00` | `12.5` | `3.0x` vs `haiku` | `1` / `cl100k_base` |
| `claude-haiku-5-5` | `$1.00` | `$1.25` | `$0.10` | `$5.00` | `12.5` | `1.0x` | `1` / `cl100k_base` |

---

## 2. `STRATA-ReAct v0.5.1` Architectural Upgrades (Waves A1–B)

All upgrades shipped without touching `src/strata_react/abi.py` (`KernelABI` exact **`2,162 B`**), verified by **`.\\.venv\\Scripts\\python.exe -m pytest -q tests` -> `172 passed in 9.60s`**:

| Component | File(s) | Exact v0.5.1 Additions & Defaults |
|---|---|---|
| `gpt-6.2-sol` Economics | `physics.py` | `PROVIDER_ECONOMICS["openai_gpt6_2_sol"]` (`$2.00/$2.50/$0.10/$10.00`, `rho=25.0`); `"sol"` matches before generic `"gpt-6"` / `"gpt6"`. |
| Auto Tier-1 Pinning & Post-Pass Suppress | `middleware.py`, `epochs.py` | `breakpoint_pinned_tier1: bool \| Literal["auto"] = "auto"` (Anthropic `True`, others `False`; pins **only** latest checkpoint if existing `cache_control` blocks `< 4`). `suppress_fold_after_verify_pass: bool = True` (middleware) and `suppress_fold_on_verify_pass` (`StratifiedContextManager`, wired `True` in `create_strata_agent`) via `is_post_verify_pass_clean(...)`. Retains `VERIFY=PASS` across epochs. |
| Raw Numeral Constitution Cue | `epochs.py` | `DEFAULT_KERNEL_CONSTITUTION` adds `chain group_by->compute in ONE wave` and `Emit raw ungrouped numerals (e.g. 76760 beside $76,760).` (`586` `cl100k_base` tok `< 650`). |
| Provenance Ledger | `handles.py`, `eag.py` | `HandleStore.record_provenance(op, args, handle_id, sha256, byte_size, *, is_mutation=None, is_verification=None, status="ok")`, `provenance_entries`, `verified_paths_read()` (cleared on `store.clear()`); recorded automatically in `EAGExecutor` and direct tools. |
| Idempotent Mutation Guard | `eag.py`, `agent.py` | `deduplicate_identical_mutations=True` default in `create_strata_agent` (calls `reset_mutation_history()` on Turn 1); exact repeat canonical `(op, args)` returns `[IDEMPOTENT_NOOP]`, conflicting writes invalidate path cache, `abort_all` restores snapshot. |
| `weighted_sum`/`dot` & Ungrouped Template | `handles.py`, `eag.py` | Pure AST-whitelisted `weighted_sum(values_map, weights_map)` & `dot(seq_a, seq_b)` in `dp.compute` (all 23 exploit blocks intact); `dp.render_template` omits thousands commas (`76760`, `45000`); `transaction_overlay.commit()` checks `.ok` (`CommitResult.ok`) and legacy `.committed`. |
| First-Class COW Cascade & Slack Gate | `swarm_runtime.py` | `cascade_strong_model=None`, `cascade_strong_model_name=None`, `cascade_cost_ratio_min=5.0`, `cascade_on_statuses=("failed","partial","surprise")`, `slack_spec_policy=None`, `should_launch_speculative_dependent(...)`, `SchedulerMetrics.escalated_task_ids` & `slack_spec_decisions`, `"strata_served_model_name"` per call. Auto-disables `<5x` pairs (Anthropic `3.0x`). |
| Declarative `OutputContract` | `types.py`, `agent.py`, `__init__.py` | Frozen `OutputContract(template, extractors, required_paths_read=(), require_verification_pass=True, verification_op_prefixes=("verify","run_","test"))`. Zero-turn parent finalization via `_route_after_tools -> END` (`meta["evidence_finalizer_used"]=True`) when all reads, post-mutation verify PASS, and strict `dp.render_template` succeed; seamless fallback to `model` otherwise. |
| Auto-Router & Per-Call Telemetry | `benchmarks/live_models.py` | `make_live_gpt6_model(...)` routes `*-sol*`/`*-astra*` or non-`"none"` effort to `/v1/responses` with `prompt_cache_key` (`NO temperature`). `LiveTraceRecorder` records per-call `model_name`, `response_id`, and `models_used`. |

---

## 3. Wave C Live Evaluation Results (Campaigns C1–C5, 28 Runs, `$1.245759`)

Global metadata from [live_v051_sol_summary.json](../benchmarks/results/live_v051_sol_summary.json): `schema_version="0.5.1-sol-wave-c-live-suite"`, `run_count=28`, `strict_pass_count=19`, `normalized_pass_count=19`, `total_cost_usd=$1.245759`, `replaced_runs_cost_usd=$0.0`, `budget_cap_usd=$1.65`, `http_400_total=0`.

### 3.1 C1 — Full W5 (`W5_live_parallel_incident_4subagents`) on `gpt-6.2-sol` (`N=3` Latin-Square Blocks, 12/12 Strict PASS)

| Architecture | Walls (s) | Mean Wall (s) | Mean Cost | Mean Hit % | Calls (Parent) | `OutputContract` | Speedup vs Barrier |
|---|---|---:|---:|---:|---:|---:|---|
| `sol_v04_barrier` | `[19.35, 24.89, 25.34]` | `23.19` | `$0.02638` | `85.0%` | `10.3` (`2.0`) | `0/3` | baseline |
| `sol_v051_homo` | `[17.06, 20.46, 14.75]` | `17.42` | `$0.04737` | `52.3%` | `8.3` (`2.0`) | `0/3` | `-24.9%` (`1.33x`) |
| `sol_luna_v051_hetero` | `[17.01, 14.91, 18.92]` | `16.95` | `$0.02971` | `61.4%` | `9.0` (`2.0`) | `0/3` | `-26.9%` (`1.37x`) |
| **`sol_luna_v051_contract`** | `[10.45, 13.58, 11.79]` | **`11.94`** | `$0.02679` | `51.8%` | **`7.3` (`1.0`)** | **`3/3`** | **`-48.5%` (`1.94x`)** |

- **Cross-generation context** (reference values from `whole/REPORT.md` & `v0.5.0` dashboard): `sol_luna_v051_contract` (`11.94s`) beats historical `gpt-6.1-terra` (`21.13s -> 13.41s`) and `gpt-6-luna` (`16.69s`).
- **Critical `/v1/responses` cold-shard finding**: Inspecting `C1_b1` per-call cache telemetry proved why `sol_v051_homo` cost `$0.04737` vs `sol_v04_barrier`'s `$0.02638`:
  - `sol_v04_barrier`: `c0=(cr=0, cw=3558)`, `c1=(cr=3558, cw=114)`, `c2=(cr=3558, cw=119)`, `c3=(cr=3558, cw=124)` — all 3 subagents HIT the shared prefix!
  - `sol_v051_homo`: `c0=(cr=0, cw=3558)`, `c1=(cr=0, cw=3679)`, `c2=(cr=0, cw=3686)`, `c3=(cr=0, cw=3676)` — passing per-role suffixed `prompt_cache_key_prefix` routed identical-prefix subagents to **cold cache shards**, wasting `~$0.02/run` in cache writes! **Fix for `v0.5.2`**: share the parent's exact `prompt_cache_key` across identical-prefix subagents.

### 3.2 Full Per-Run Table (C2, C3, C4, C5 + C1 Block Means Above)

| Run ID | Model(s) Used | Strict / WS | Calls (P) | In / Read / Write | Hit % | Out (`reas`) | Cost USD | Wall (ms) | Notes |
|---|---|---|---|---|---:|---|---:|---:|---|
| `C2_V5_5\|sol\|strata_v051` | `gpt-6.2-sol` | **T** / — | 4 (4) | `10,134` / `6,572` / `3,550` | 64.9% | 1,039 (0) | **`$0.019946`** | 19,025.73 | Raw-numeral `strict=True` (all 6 `sha8` + `45000`) |
| `C2_V5_5\|sol\|deepagents` | `gpt-6.2-sol` | F / — | 4 (4) | `243,933` / `163,309` / `80,612` | 66.9% | 637 (0) | `$0.224255` | 14,782.02 | Missed all 6 `sha8` (**`11.24x` costlier**) |
| `C2_marathon\|sol\|strata_v051_homo` | `gpt-6.2-sol` | F / **T** | 10 (5) | `23,058` / `14,518` / `8,510` | 63.0% | 1,233 (0) | `$0.035117` | 25,571.22 | WS-only (`845ms`/`DLQ_ENABLED=true`); prov `4/10` (missed `ops_shard_1..6.log`) |
| `C2_marathon\|sol\|strata_v051_hetero` | `sol+luna` | F / **T** | 12 (5) | `27,946` / `18,389` / `9,521` | 65.8% | 1,414 (0) | `$0.030696` | 33,174.86 | WS-only; prov `4/10` (missed `ops_shard_1..6.log`) |
| `C2_marathon\|sol\|deepagents` | `gpt-6.2-sol` | F / **T** | 18 (4) | `88,259` / `57,967` / `30,238` | 65.7% | 1,777 (0) | `$0.099270` | 37,732.43 | WS-only; prov `6/10` (`tool_call_args_only`, missed all 4 `incident.log`) |
| `C3_V5_2_neutral\|sol\|strata_v051` | `gpt-6.2-sol` | **T** / — | **3** (3) | `9,283` / `5,647` / `3,627` | 60.8% | 588 (19) | **`$0.015530`** | **12,055.15** | Zero `dp.*` prompt hint! Strict+norm PASS |
| `C3_V5_2_neutral\|sol\|deepagents` | `gpt-6.2-sol` | F / — | 10 (3) | `88,896` / `65,017` / `23,849` | 73.1% | 1,061 (208) | `$0.076794` | 30,708.03 | Missed `1864`, `88`, `76760` (**`4.94x` cost, `2.55x` slower**) |
| `C3_V5_2_neutral\|luna\|strata_v051` | `gpt-6-luna` | F / — | 14 (14) | `57,773` / `48,821` / `8,910` | 84.5% | 1,750 (0) | `$0.002481` | 32,708.99 | Missed `paid_usd_total=76760` |
| `C4\|ledger_settlement\|pure_luna` | `gpt-6-luna` | T / — | 1 (1) | `773` / `0` / `0` | 0.0% | 573 (0) | `$0.000364` | 3,956.04 | pub+hold PASS |
| `C4\|ledger_settlement\|pure_sol` | `gpt-6.2-sol` | T / — | 1 (1) | `773` / `0` / `0` | 0.0% | 611 (0) | `$0.007656` | 8,738.51 | pub+hold PASS |
| `C4\|ledger_settlement\|cow_staggered_cascade` | `gpt-6-luna` | **T** / — | 1 (1) | `773` / `0` / `0` | 0.0% | 601 (0) | **`$0.000378`** | 4,513.28 | **`20.3x` cheaper** than `pure_sol`, `esc=False` |
| `C4\|ttl_lru_cache\|pure_luna` | `gpt-6-luna` | T / — | 1 (1) | `985` / `0` / `0` | 0.0% | 811 (0) | `$0.000504` | 4,930.81 | pub+hold PASS |
| `C4\|ttl_lru_cache\|pure_sol` | `gpt-6.2-sol` | T / — | 1 (1) | `985` / `0` / `0` | 0.0% | 642 (0) | `$0.008390` | 9,107.38 | pub+hold PASS |
| `C4\|ttl_lru_cache\|cow_staggered_cascade` | `gpt-6-luna` | **F** / — | 1 (1) | `985` / `0` / `0` | 0.0% | 758 (0) | `$0.000478` | 4,957.94 | **Honest guard escape**: `pub=True`, **`hold=False`** (`rb=True`) |
| `C5_V5_3b\|sonnet\|strata_middleware_v051` | `claude-sonnet-5-6` | **F** / — | 17 (17) | `149,727` / `114,134` / `35,557` | **76.2%** | 8,471 (2,083) | `$0.294752` | 65,958.28 | `GraphRecursionError@34`; 5 folds, `dp_dag_calls=11` |
| `C5_V5_3b\|sol\|strata_middleware_v051` | `gpt-6.2-sol` | **F** / — | 17 (17) | `62,609` / `55,687` / `6,871` | **88.9%** | 1,553 (0) | `$0.038378` | 48,865.73 | `GraphRecursionError@34`; 2 folds, `dp_dag_calls=9` |

*(C1 all 12 individual block runs are logged verbatim in [live_v051_sol_comparison.csv](../benchmarks/results/live_v051_sol_comparison.csv): `C1_b1` `$0.026304`/`$0.051688`/`$0.030392`/`$0.031104`, `C1_b2` `$0.026634`/`$0.041374`/`$0.028206`/`$0.025702`, `C1_b3` `$0.026214`/`$0.049042`/`$0.030533`/`$0.023577`.)*

### 3.3 Honest Diagnostic Analysis of `C5` (`V5-3b` Aggressive `1800/2/400`)
- **`breakpoint_pinned_tier1="auto"` DID fix the cache cliff**: Sonnet's `cache_read` climbed monotonically across turns (`5,226 -> 5,739 -> 5,815 -> 6,820 -> 8,125` and `7,774 -> 12,382 -> 13,261`, `76.2%` overall hit vs `v0.5.0`'s repeated `cr=5,226` ping-pong), and `gpt-6.2-sol` hit **`88.9%`**.
- **Why both still hit `GraphRecursionError@34`**: Both models spent **9–11 turns retrying `strata_dp_dag`** (`dp_dag_calls=11` Sonnet, `9` Sol; Sol never even called `run_v5_3b_tests`). On Sonnet, `call 13` emitted `['inspect_handle', 'run_v5_3b_tests']`, and `fold_decisions[-1]` shows `turn=14` folded (`delta_eq=9560 > margin=2965`, `phase='patch'`) right before `call 13`'s `run_v5_3b_tests` result returned (subsequent `call 14` did NOT fold).

---

## 4. Prioritized `v0.5.2` Follow-Up Backlog

1. **Share exact parent `prompt_cache_key` on `/v1/responses`**: Remove per-role suffixing on `prompt_cache_key_prefix` for identical-prefix subagent forks so `sol_v051_homo` / `sol_luna_v051_contract` hit `cr=3,558` across subagents and recover `~$0.02/run`.
2. **Diagnose `StrataMiddleware` `strata_dp_dag` 9–11 turn retry loop (`C5`)**: Inspect `strata_dp_dag` error/schema feedback inside `create_deep_agent` and tighten brownfield middleware protocol + `keep_tail` / retry cap; also verify post-verify fold timing in `wrap_model_call` on parallel `[inspect_handle, run_tests]` turns.
3. **Close `marathon_35step` provenance & whitespace strictness**: Ensure `ops_shard_1..6.log` tool reads record normalized shard filenames inside subagents, and keep `845ms` / `DLQ_ENABLED=True` formatting consistent in synthesis prompts.
4. **Strengthen COW cascade test guards (`C4 ttl_lru_cache`)**: Public tests alone allowed a `luna` false-pass (`pub=True, hold=False`); pair `CoWStaggeredCascadeRunner` with edge-case property/boundary guards on stateful cache/concurrency tasks.
