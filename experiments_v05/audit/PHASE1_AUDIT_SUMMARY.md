# STRATA-ReAct v0.5 — Phase 1 Independent Audit Summary

**Auditor:** `@verifier` (read-only over tracks; artifacts strictly inside `experiments_v05/audit/`)
**Date:** 2026-12-27
**Overall Verdict:** **ALL 4 TRACKS PASS** (with documented minor statistical/scope notes and Phase-2 implementation caveats below).

## 1. Global Invariance, Security & Budget Verification

| Check | Result | Evidence |
|---|---|---|
| Baseline files unchanged (incl. `src/`, `tests/`, `benchmarks/`, root) | **PASS** | 51/51 files match `baseline_hashes.json` (`changed=[]`, `missing=[]`) |
| `snapshot.json` invariance (root & `runs/20261226-235810-847172/`) | **PASS** | Both `5,131 B`, `sha256=36b3939f9710aec93210cdb29e7fbe2d8a79921fd4b9eb9e068ffdb6fd2aa150` |
| `KernelABI().serialized_tools_json()` invariance | **PASS** | `2,162 B`, `sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf` |
| Secret / API key scan across all of `experiments_v05/` | **PASS** | **0 hits** across **66** files |
| `pytest` unit/overlay suites run independently | **PASS** | Track 1: **9/9** (2.73s), Track 3: **5/5** (1.18s), Track 4: **6/6** (0.86s) |
| Live HTTP 400 errors / `temperature` sent to GPT-6 or Claude 5.5+ | **PASS** | **0 HTTP 400s**; **0** `temperature` args passed in any live runner |
| Live USD spend vs track caps (combined cap `$2.10`) | **PASS*** | T1 `$0.408212`/`$0.45`, T2 `$0.280666`/`$0.45`, T3 **`$0.687288`/`$0.65` (+`$0.037288`, disclosed, stopped immediately)**, T4 `$0.415433` logged + est `~$0.020–$0.025` aborted haiku (`~$0.44`/`$0.55`). **Total logged: `$1.791599` (~`$1.81–$1.82` est.)** |

## 2. Per-Track Verification Findings & Minor Audit Notes

### Track 1 — `dag-runtime` (#13) — **PASS**
- **Verified independently** (`audit_track1.py`): 1,680 balanced AB/BA & Latin-square stress rows; 23 live runs / 291/291 unique call signatures; USD `$0.408212` reported vs `$0.408211` recomputed (max diff `$5.9e-7`); balanced 3-arm Latin square (`{0:2,1:2,2:2}` each) on OpenAI `gpt6_paired`; `tools_bytes=2162` & exact SHA-256 on all 23 live runs.
- **Verified live cross-role prefix hits**: `remediation_spec` (`terra`) hit `cr=1225` written by `iam_correlate` (`terra`); `incident_verify` (`luna`) hit `cr=1225` written by `edge_recon_a/b` (`luna`).
- **Minor notes**: `T4 k=8` `outdeg - cp = -6.59ms [-12.23,-1.19]`, `p_w=0.0641` (n.s. uncongested jitter). `v05_homo_event` cost `+7.3%` (`p_w=0.03125`) because richer `edge_recon_b` won 5/6 (6/6 accuracy). Anthropic `claude_paired` (`N=1`) had warm `cr=2499` on `sonnet` (disclosed) and 3 `haiku` `max_tokens=640` hits (0/6 acc).

### Track 2 — `dataplane-eag` (#16) — **PASS (with minor notes)**
- **Verified independently** (`audit_track2.py`): 1,560 offline rows (60/60 `v2` vs 0/60 `v1` & `insp30` on buried telemetry & W4-Hard; `realistic_mix_n120` verified 100% acc / 0% prem-exit / -0.55 turns vs naive 55% acc / 45% prem-exit); security audit confirmed 23/23 AST exploits & 6/6 template exploits blocked, dunder `$ref` blocked, currency literals preserved, fuzzy diagnostics max `93B` (<200B).
- **Live verified**: 56 primary + 16 follow-up = 72 unique run IDs, `$0.280666`, 0 HTTP 400s, `openai_direct` cost bounds all valid, OpenRouter `openrouter_billed`. `Exp A` (`N=16` balanced 8/8 pairs): cost `-$0.002004` (`-26.0%`, CI `[-$0.003836,-$0.000107]`, `W_p=0.0162` exact / `0.0131` norm-approx, `S_p=0.0213`); accuracy `+18.75pp [0.00,+43.75pp]`, `W_p=0.25` (trend only, CI touches 0).
- **Minor audit notes**:
  1. `live_raw.jsonl` / `live_followup_raw.jsonl` store run-level aggregates rather than per-call arrays (so call-level dedup relied on unique `run_id`s + `openai_direct` token-bound validation).
  2. In `C1` (`n=5`), exact two-sided Wilcoxon on `turns` (`[-1]*5`) is **`p=0.0625`** (Track 2 reported normal-approx `0.0369`), `wall_ms` is `p=0.0625` (5/5 wins), and `cost_usd` is `p=0.1875` (4/5 wins; `luna p0` cold-first lost by `$0.000079`, `terra p0` cold-v04 inflated mean delta `-$0.002461`).
  3. In unguided `B1` (no `$h_tool_catalog`), `verified` turned 1 `terra` pass into `ok=False` (`turn1_diagnostic_present`), confirming `$h_tool_catalog` registration is required in Phase 2.

### Track 3 — `folding-physics` (#9) — **PASS (with minor notes)**
- **Verified independently** (`audit_track3.py`): 2,400 primary paired traces; exact 2,000-resample bootstrap CIs & Wilcoxon/sign match report (`anthropic_sonnet` v04 `+78.81%`, `wireshift_static_H_structured` `-11.50%`, `v05_adaptive_H_structured` `-10.65%`; `openai_gpt6_1_terra` v04 `+98.26%`, `wireshift_static_H_structured` `-6.03%`, `v05_adaptive_H_structured` `-5.78%`; `uncached` `-36.79%`). `checkpoint_recall.json` max 76 tok <= 90 (cl100k & o200k), 100% recall vs v04 0%/0%/0%/100%.
- **Live verified**: 10 runs, 0 dupes, 0 HTTP 400s, USD `$0.687288` reported vs `$0.687287` recomputed (max diff `$5e-7`). Confirmed exact 7 `root` cache resets to `cr=3000` on `T3_terra_r1 v04` (calls `[17, 18, 20, 22, 23, 24, 30]`, plus subagent calls `26..29` peaking at `27K` tokens).
- **Minor audit notes**:
  1. Disclosed `+$0.037288` budget overshoot (`T3_sonnet_r1 v05` spent `$0.238453` on 7,602 output tokens -> immediate budget stop).
  2. Due to budget stop skipping `r2_BA`, all executed live pairs ran `v05` cold in slot 1 (favoring `v04` warm `cr=5025/2640, cw=0` on W2, making `T3_terra_r1` `v05`'s `-54.25%` win conservative).
  3. Phase-2 checkpoint fixes required: `_SCALAR_KV_RE` truncated `GRANT-V2-8843` -> `GRANT`, `_PINNED_ID_RE` admitted `MULTI-PHASE`, `CP2` repeated `$h1..$h4` instead of newer handles, and verifier also caught stale pre-patch `backoff_base=0` carried into `T3_sonnet_r1` `e2`.

### Track 4 — `cow-hedging` (#12) — **PASS (with minor notes)**
- **Verified independently** (`audit_track4.py`): `N=48` safety suite (`24/48` corrupt -> `0/48`, `48/48` ABA & double-patch caught, `0.37ms` commit); `S1/S2/S3` exact `AB`/`BA` balance (`240/240`, `144/144`, `240/240`); case-clustered 2,000-resample CIs & Wilcoxon match report verbatim. Live: 33 logged runs (4 pilot + 29 main), 185/185 unique `call_uid`s, `$0.415433` reported vs `$0.415434` recomputed (max diff `$5e-7`), 0 HTTP 400s, zero holdout leakage (`write_task_repo` writes only `repo_files` + `public_tests`), balanced Latin rotation on OpenAI 6 tasks.
- **Minor audit notes**:
  1. 1 disclosed unlogged `claude-haiku-5-5` abort (`KeyError: 'anthropic_haiku'`, est `~$0.020–$0.025`).
  2. OpenAI live `n=6`: `cascade_vs_sim_cost` `W_p=0.03125`, `cascade_vs_strong_cost` exact `W_p=0.0625` / `S_p=0.21875` (5/6 wins; 1 escalated task inflated p95 to `27,491 ms`), and `ttl_lru_cache` holdout passed on `luna` only 1/4 draws (guard coverage governs escape risk).
  3. In S3 simulation, `mixed_luna_55` `save_usd` vs strong has `W_p=0.0541` (marginal), and `hard_luna_20` CI crosses zero (`[-$0.00015, +$0.00085]`).

## 3. Verified Phase-2 Promotion Matrix

### Promote as v0.5 Default
1. **Event-driven `FIRST_COMPLETED` DAG readiness + `hedge_group` early unblock & winner-to-loser redirect + hedge-safe upstream-failure `short_circuit` + structural `critical_path` admission (when `max_concurrency` set)** — Track 1 (#13). `-25.9%` to `-38.2%` wall (`p<=1.91e-9`), poison `87.5%->0%`, `-24.2%` tasks launched on failure cascades with `0%` false skip, `+13.8%/+18.8%` vs FIFO under `k=2/4`, honest nulls on symmetric/slack-free/`k=8` DAGs.
2. **`dp.*` v2 analytical ops (`min/max/mean/median/p50/p95/p99/stats/group_by/where/top_k/sort_by`), AST-whitelisted zero-`eval` `dp.compute`, provenance-checked `dp.render_template`, generalized dotted `$ref` (currency-safe, dunder-blocked), and `<200B` fuzzy field diagnostics** — Track 2 (#16). 100% vs 0% offline, 23/23 & 6/6 exploits blocked, live `-26.0%` cost (`W_p=0.0162` exact / `0.0131` norm).
3. **Role/Intent- & Guard-Verified 1-Turn Auto-Commit** (strictly paired with `$h_tool_catalog` registration in subagents) — Track 2 (#16). 100% acc / 0% prem-exit vs naive 0% live adversarial & 55% offline mix; `-1.0` turn (`5/5`) & `-47.5%` wall (`5/5`) on clean `B1`.
4. **Persistent append-only epoch tape + wire-shift `Delta_C(H)` gating (provider `rho`) + structured `<=90`-tok checkpoints (with regex/recency/stale-value fixes) + `keep_tail=2` option** — Track 3 (#9). Fixes v0.4's `+78.81%/+98.26%` sim & `+105.09%` live regression; `-11.50%` Sonnet / `-6.03%` Terra / `-36.75%` uncached (static `H=6` + struct CP, `keep_tail=4`), `-16.23%` / `-9.04%` / `-45.47%` (`keep_tail=2`); live `T3_terra_r1` `-54.25%` vs v04 crash.
5. **`TransactionalOverlayBackend` + `CommitLedger` + `TransactionalEAGExecutor`** (`abort_all` auto-rollback + mutating `hedge_group` isolation) — Track 4 (#12). `50%->0%` corruption, `48/48` ABA & double-patch caught, `0.37 ms` commit p50.

### Promote as Opt-In / Strictly Gated
1. **Heterogeneous `role_models` prefix-coherent pool** — Track 1 (#13). Live `-47.1%` USD (`p=0.03125`) & verified cross-role cache hits, **BUT** blind routing hurt `luna` accuracy (`100%->66.7%` exact) & `haiku` (`0/6` at `max_tokens=640`). Gate on task class + raise Claude output cap + pair with Track-2 `dp.*` v2 & worked `group_by->compute` recipe.
2. **`OnlineHorizonEstimator` (`adaptive_H_hat`)** — Track 3 (#9). **Did NOT beat** static `H=6` with structured CPs on pooled cost (`-10.65%` vs `-11.50%` Sonnet, `-5.78%` vs `-6.03%` Terra); keep opt-in for short/lossy cached traces & end-of-budget suppression.
3. **Slack- & slot-gated speculative verification (`S1`: `slack < -1`, `free_slots >= 3`, `EV > margin`)** — Track 4 (#12). Net-positive only at `negative_slack` (`+4.07 ms`, `p=9.43e-9`); must gate off under W5 slack & slot contention.
4. **CoW-guarded staggered cross-model cascade (`S3`: `cost_ratio >= 5x`, strong guard suite, drift monitor)** — Track 4 (#12). OpenAI `-71.8%` vs strong (`W_p=0.0625`), `-74.3%` vs sim (`W_p=0.03125`); watch sequential escalation p95 (`27.5s`) and leaky-guard escape risk (`ttl_lru_cache`).

### Reject as Falsified
1. **`hedge_slot_policy="defer_backups"`** — Track 1 (#13). `-8.8%` / `+32.0ms` p95 regression at `k=4` (`p=1.64e-4`), `+21.5ms` p95 at `k=2`.
2. **`naive_unconditional_1turn` auto-commit** — Track 2 (#16). `45%` offline / `100%` live adversarial premature exit (unpatched disk).
3. **Unassisted small-model multi-currency FX DAG composition (`gpt-4.1-mini`, `qwen3.6-flash`, unguided `gpt-6-luna`)** — Track 2 (#16). `0%` even with `max_turns=12` / `max_tokens=4096`; `gpt-4.1-mini` cost regressed on `w4_hard`.
4. **Stateless v0.4 `StrataMiddleware` re-folding & `v04_persistent_no_shift` (no wire-shift gating)** — Track 3 (#9). Still regresses `+4.64%` Sonnet / `+11.92%` Terra without wire-shift math.
5. **Ungated speculative verification, unconditional dual-patcher hedging (`S2`), simultaneous cross-model hedging, & tight-`Delta` staggered hedging on low cost-ratio pairs (Anthropic `haiku`/`sonnet` `2.3x`)** — Track 4 (#12). W5 waste, `-1.22ms` contention regression, `+9.7%` OpenAI / `+51.0%`–`+70.6%` Anthropic double-bill traps, drift collapse (`0.83` vs `0.94`).
