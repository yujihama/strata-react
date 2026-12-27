"""STRATA-ReAct v0.5 Wave 2 Live Experiment Runner (Cycle 1 / 2 / 3 Holdout).

Design guarantees:
- Models: ONLY direct OpenAI `gpt-6-luna` and `gpt-6.1-terra` (`reasoning_effort="none"`,
  `max_completion_tokens=4096`; never `temperature` or `max_tokens`).
- Zero secret leakage: API key is loaded strictly in memory by `LiveDirectOpenAIChatModel`
  from the `OPENAI_API_KEY` environment variable and never printed/logged/saved.
- Incremental spend ledger & hard budget stop at `$4.50` cumulative v0.5 spend
  (`benchmarks/results/live_v05_spend_ledger.json`), updated atomically after every trial.
- Strict Holdout Seal: `benchmarks.v05_holdout_workloads` is NEVER imported or read outside
  the `--phase cycle3_holdout` branch (and only after `v05_frozen_candidate.json` exists).
- Full speculative-call accounting: `_V05OpenAIChatModel` records per-call metadata aligned
  1:1 with `LiveTraceRecorder.calls`, and `cost_usd` ALWAYS includes primary + fallback +
  adopted speculative + discarded speculative costs (never hiding discarded work).
- Read-only `before_rollback_observer` evaluates pre-rollback Luna `primary_correct` strictly
  post-hoc for `unnecessary_escalation` vs `false_pass` auditing (returns `None`).

Usage:
    .\\.venv\\Scripts\\python.exe -m benchmarks.run_v05_experiments --phase cycle1 --dry-run
    .\\.venv\\Scripts\\python.exe -m benchmarks.run_v05_experiments --phase cycle1 --sanity
    .\\.venv\\Scripts\\python.exe -m benchmarks.run_v05_experiments --phase cycle1 --resume
    .\\.venv\\Scripts\\python.exe -m benchmarks.run_v05_experiments --phase cycle1 --report
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as dt
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import warnings
from pathlib import Path
from typing import Any

from deepagents.backends import FilesystemBackend
from langchain_core.runnables.config import ensure_config
from langchain_core.tools import StructuredTool
from pydantic import PrivateAttr

from benchmarks.live_models import (
    OPENAI_DIRECT_PRICING_PER_M,
    _ACTIVE_LIVE_CONFIG,
    LiveDirectOpenAIChatModel,
    LiveTraceRecorder,
)
from benchmarks.run_live_experiments import (
    SHARED_W5_INCIDENT_RUNBOOK,
    _extract_final_text,
    _sanitize_exc,
)
from benchmarks.v05_workloads import V05WorkloadSpec, build_v05_workload
from strata_react import create_escalating_strata_agent, create_strata_agent
from strata_react.escalation import EscalationPolicy, _load_ledger_from_state
from strata_react.futures import EvidenceLedger
from strata_react.physics import summarize_repeated_trials

warnings.filterwarnings("ignore", message=".*is in beta.*")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SPEND_LEDGER_PATH = RESULTS_DIR / "live_v05_spend_ledger.json"
CYCLE1_SANITY_JSON_PATH = RESULTS_DIR / "live_v05_cycle1_sanity.json"
CYCLE1_JSON_PATH = RESULTS_DIR / "live_v05_cycle1.json"
CYCLE1_CSV_PATH = RESULTS_DIR / "live_v05_cycle1.csv"
CYCLE2_T5_SANITY_JSON_PATH = RESULTS_DIR / "live_v05_cycle2_t5_sanity.json"
CYCLE2_JSON_PATH = RESULTS_DIR / "live_v05_cycle2.json"
CYCLE2_CSV_PATH = RESULTS_DIR / "live_v05_cycle2.csv"
CYCLE3_JSON_PATH = RESULTS_DIR / "live_v05_cycle3_holdout.json"
CYCLE3_CSV_PATH = RESULTS_DIR / "live_v05_cycle3_holdout.csv"
FROZEN_CANDIDATE_PATH = RESULTS_DIR / "v05_frozen_candidate.json"

ALLOWED_MODELS = frozenset({"gpt-6.1-terra", "gpt-6-luna"})
HARD_STOP_USD = 4.50
BOOTSTRAP_SEED = 20261227
BOOTSTRAP_RESAMPLES = 10_000

EST_COST_USD = {
    "terra": 0.080,
    "luna": 0.015,
    "luna_to_terra": 0.095,
}

# Neutral ~1,100-token settlement handbook (zero ground-truth numbers leaked) so T3 sits
# cleanly above OpenAI's 1,024-token prompt-cache threshold on Turn 1.
SHARED_T3_SETTLEMENT_RUNBOOK = (
    "=== FINTECH SETTLEMENT & LIQUIDITY OPERATIONS HANDBOOK (v2.1) ===\n"
    "Scope: Clearing Hub, FX Netting Engine, and Nostro Guard Risk Policy.\n"
    "Operational Mandate: Inspect real telemetry logs on disk before making any configuration "
    "change. Preserve exact numeric units, currency labels, and boolean flags.\n\n"
    + "\n".join(
        f"[SOP-S{i:02d}] Settlement Control Rule {i}: Verify clearing batch status, FX spread "
        f"telemetry, and nostro exposure alerts directly from workspace artifacts. Apply policy "
        f"updates once through the approved mutation tool, execute the compliance verification "
        f"suite against disk state, and report the exact PASS/FAIL status returned by the runner. "
        f"Never infer missing counts or exposure thresholds from prior incidents."
        for i in range(1, 21)
    )
    + "\n\n=== SERVICE TOPOLOGY & METRIC DICTIONARY ===\n"
    "- clearing_hub: Batch clearing gateway. Key log: clearing_hub/events.log (metric: rejected_batches).\n"
    "- fx_netting: Cross-currency netting engine. Key log: fx_netting/rates.log (metric: spread_bps).\n"
    "- nostro_guard: Exposure limit enforcer. Key log: nostro_guard/limit.log (metric: breach_count); "
    "policy file: nostro_guard/policy.py (fields: MAX_EXPOSURE_USD, HOLD_ON_BREACH).\n"
)

# Neutral ~1,100-token rate-limit handbook (zero ground-truth numbers leaked) for T5.
SHARED_T5_RATELIMIT_RUNBOOK = (
    "=== MULTI-TENANT RATE LIMITING & QUOTA OPERATIONS HANDBOOK (v3.0) ===\n"
    "Scope: Tenant Quota Telemetry and TokenBucketLimiter Enforcement Module.\n"
    "Operational Mandate: Inspect every tenant telemetry log on disk before updating limiter code. "
    "Preserve exact numeric counts and tenant identifiers.\n\n"
    + "\n".join(
        f"[SOP-R{i:02d}] Limiter Reliability Rule {i}: Verify status=429 counts directly from "
        f"telemetry logs. Enforce monotonic time handling, capacity ceiling clamping, positive cost "
        f"validation, atomic rejection without deducting tokens on failure, and priority burst-reserve "
        f"protection. Re-run the full unit test suite against disk state and report the exact PASS/FAIL status."
        for i in range(1, 21)
    )
    + "\n\n=== COMPONENT MAP ===\n"
    "- telemetry/tenant_alpha.log, telemetry/tenant_beta.log, telemetry/tenant_gamma.log: per-tenant HTTP logs.\n"
    "- ratelimit_svc/limiter.py: TokenBucketLimiter implementation.\n"
    "- test_limiter.py: 5-test unittest suite verifying all invariants.\n"
)

# Neutral ~1,100-token holdout handbooks (ZERO ground-truth leaked!) for VH1..VH3.
SHARED_VH1_COLDCHAIN_RUNBOOK = (
    "=== BIOLOGICS COLD-CHAIN STORAGE OPERATIONS HANDBOOK (v1.8) ===\n"
    "Scope: Ultra-low-temperature cryo zones and PID hysteresis controller.\n"
    "Operational Mandate: Inspect every cryo-zone log on disk before updating alarm code. "
    "Preserve exact integer counts, zone identifiers, and floating-point deadband constants.\n\n"
    + "\n".join(
        f"[SOP-C{i:02d}] Cold-Chain Control Rule {i}: Count excursion_event=1 rows directly from "
        f"zone telemetry logs. Apply hysteresis logic cleanly so compressor chatter is avoided, "
        f"execute the cold-chain unittest suite against disk state, and report exact PASS/FAIL status."
        for i in range(1, 21)
    )
    + "\n\n=== COMPONENT MAP ===\n"
    "- zones/cryo_a.log .. zones/cryo_e.log: per-zone temperature telemetry logs.\n"
    "- thermo_ctrl/pid_guard.py: alarm hysteresis controller.\n"
    "- test_coldchain.py: unittest verification suite.\n"
)

SHARED_VH2_IAM_RUNBOOK = (
    "=== CLOUD IAM GOVERNANCE & DRIFT REMEDIATION HANDBOOK (v2.4) ===\n"
    "Scope: Multi-shard IAM drift logs, policy manifests, and policy evaluation engine.\n"
    "Operational Mandate: Inspect every audit shard and manifest on disk before updating evaluator "
    "code. Preserve exact counts and enforce explicit-deny precedence with wildcard and MFA checks.\n\n"
    + "\n".join(
        f"[SOP-I{i:02d}] IAM Control Rule {i}: Verify drift=true events across all JSONL shards and "
        f"sum wildcard_allows from all manifest JSON files. Validate policy changes by running the "
        f"full IAM evaluator unittest suite against disk state and reporting exact PASS/FAIL status."
        for i in range(1, 21)
    )
    + "\n\n=== COMPONENT MAP ===\n"
    "- shards/iam_audit_1.jsonl .. iam_audit_7.jsonl: drift telemetry shards.\n"
    "- manifests/*.json: policy manifest summaries.\n"
    "- policy_engine/evaluator.py: access evaluator; test_iam_evaluator.py: 5-test unittest suite.\n"
)

SHARED_VH3_CUSTOMS_RUNBOOK = (
    "=== CROSS-BORDER CUSTOMS DUTY RECONCILIATION HANDBOOK (v1.5) ===\n"
    "Scope: FX quote reference, shipment manifests, and duty exemption calculator.\n"
    "Operational Mandate: Inspect quotes and manifests directly on disk before patching duty code. "
    "Preserve exact currency conversion arithmetic, exemption thresholds, and PASS/FAIL status.\n\n"
    + "\n".join(
        f"[SOP-D{i:02d}] Customs Control Rule {i}: Convert shipment declared values using the exact "
        f"FX quotes on disk, apply de-minimis exemption threshold checks cleanly, execute the customs "
        f"compliance unittest suite against disk state, and report exact computed totals and status."
        for i in range(1, 21)
    )
    + "\n\n=== COMPONENT MAP ===\n"
    "- fx_desk/quotes.json: FX conversion quotes and de_minimis_usd threshold.\n"
    "- shipments/manifest.jsonl: shipment declarations.\n"
    "- duty_engine/calc.py: duty calculator; test_customs.py: compliance unittest suite.\n"
)

WORKLOAD_RUNBOOKS: dict[str, str] = {
    "T1_W5_incident_4role": SHARED_W5_INCIDENT_RUNBOOK,
    "T2_W5_35step_marathon": SHARED_W5_INCIDENT_RUNBOOK,
    "T3_settlement_critical_verifier": SHARED_T3_SETTLEMENT_RUNBOOK,
    "T4_freeform_postmortem_control": SHARED_W5_INCIDENT_RUNBOOK,
    "T5_escalation_policy_edge": SHARED_T5_RATELIMIT_RUNBOOK,
    "VH1_pharma_coldchain_excursion": SHARED_VH1_COLDCHAIN_RUNBOOK,
    "VH2_cloud_iam_7shard_drift": SHARED_VH2_IAM_RUNBOOK,
    "VH3_customs_tariff_asymmetric_dag": SHARED_VH3_CUSTOMS_RUNBOOK,
}

WORKLOAD_SYSTEM_PROMPTS: dict[str, str] = {
    "T1_W5_incident_4role": (
        "You are an incident response coordinator. Use ONE `delegate_wave` call with tasks for "
        "exact task_ids/roles: `explorer` (read auth_svc/incident.log and billing_svc/incident.log), "
        "`analyzer` (read cache_svc/incident.log and queue_svc/incident.log), `patcher` "
        "(call patch_queue_retry with backoff_base=2, dlq_enabled=True), and `verifier` "
        "(depends_on=['patcher'], call verify_incident_fix()). Report exact values read from disk, "
        "the patch applied, and verification PASS/FAIL status."
    ),
    "T2_W5_35step_marathon": (
        "You are an incident response coordinator executing a 4-service + 6-shard audit. "
        "Use `delegate_wave` with exact task_ids/roles: `explorer` (read auth_svc/incident.log, "
        "billing_svc/incident.log, and ops_shard_1..3.log), `analyzer` (read cache_svc/incident.log, "
        "queue_svc/incident.log, and ops_shard_4..6.log), `patcher` (patch queue_svc/retry.py with "
        "backoff_base=2, dlq_enabled=True once), and `verifier` (depends_on=['patcher'], run "
        "verify_marathon_fix()). Ensure EVERY incident log and ops_shard_1..6.log is actually read "
        "before finalizing. Report all requested metrics, exact patch, and PASS/FAIL status."
    ),
    "T3_settlement_critical_verifier": (
        "You are a settlement operations coordinator. Use ONE `delegate_wave` call with tasks for "
        "exact task_ids/roles: `telemetry` (read clearing_hub/events.log, fx_netting/rates.log, "
        "and nostro_guard/limit.log), `remediator` (call patch_nostro_policy with "
        "max_exposure_usd=500000, hold_on_breach=True), and `compliance_verifier` "
        "(depends_on=['remediator'], call verify_settlement_compliance()). Report exact metrics, "
        "policy values, and compliance PASS/FAIL status."
    ),
    "T4_freeform_postmortem_control": (
        "You are a senior SRE authoring a free-form incident postmortem memo. Read all four "
        "incident logs directly (auth_svc/incident.log, billing_svc/incident.log, "
        "cache_svc/incident.log, queue_svc/incident.log) before writing. Then write a clear "
        "prose engineering memo citing exact metrics, remediation rationale (backoff_base and DLQ), "
        "and concrete operational trade-offs and risks."
    ),
    "T5_escalation_policy_edge": (
        "You are a backend reliability coordinator. Read all 3 tenant logs directly or via "
        "`delegate_wave` (`log_counter`, `limiter_fixer`, `suite_verifier` with "
        "`depends_on=['limiter_fixer']`), compute exact status=429 counts per tenant and total, "
        "fix `ratelimit_svc/limiter.py:TokenBucketLimiter` enforcing all 4 required invariants, "
        "run `verify_limiter_suite()` and confirm PASS on disk, and report total 429s, peak tenant/count, and PASS."
    ),
    "VH1_pharma_coldchain_excursion": (
        "You are a cold-chain reliability coordinator. Audit all 5 cryo-zone logs "
        "(zones/cryo_a.log .. zones/cryo_e.log) using `delegate_wave` (`zone_auditor`, `calibrator`, "
        "`qa_verifier` with `depends_on=['calibrator']`), update `thermo_ctrl/pid_guard.py` with the "
        "required hysteresis logic and constants, run `verify_coldchain_suite()`, and report exact "
        "total excursions, worst zone/count, HYSTERESIS_BAND_C, MAX_EXCURSION_LIMIT, and PASS/FAIL."
    ),
    "VH2_cloud_iam_7shard_drift": (
        "You are a cloud IAM security coordinator. Audit all 7 drift shards "
        "(shards/iam_audit_1.jsonl .. iam_audit_7.jsonl) and all 4 manifests/*.json files using "
        "`delegate_wave` (`shard_scanner`, `manifest_auditor`, `policy_fixer`, `security_verifier` "
        "with `depends_on=['policy_fixer']`), fix `policy_engine/evaluator.py`, run "
        "`verify_iam_evaluator()`, and report exact total drift events, total wildcard_allows, and PASS/FAIL."
    ),
    "VH3_customs_tariff_asymmetric_dag": (
        "You are a customs duty reconciliation coordinator. Use ONE `delegate_wave` call with exact "
        "task_ids/roles: `rate_reader` (read fx_desk/quotes.json and shipments/manifest.jsonl and "
        "compute total duty & exempt count), `duty_fixer` (call patch_duty_calc(de_minimis_usd=800, "
        "apply_exemption=True) once), and `tariff_checker` (`depends_on=['duty_fixer']`, call "
        "`verify_customs_suite()`). Report total_duty_usd, exempt_count, de_minimis_usd=800, and PASS/FAIL."
    ),
}

WORKLOAD_LIMITS: dict[str, tuple[int, int]] = {
    "T1_W5_incident_4role": (22, 52),
    "T2_W5_35step_marathon": (30, 68),
    "T3_settlement_critical_verifier": (22, 52),
    "T4_freeform_postmortem_control": (16, 40),
    "T5_escalation_policy_edge": (22, 52),
    "VH1_pharma_coldchain_excursion": (24, 56),
    "VH2_cloud_iam_7shard_drift": (28, 64),
    "VH3_customs_tariff_asymmetric_dag": (22, 52),
}

CSV_COLUMNS = [
    "run_key",
    "phase",
    "block",
    "workload_id",
    "arm_id",
    "model_profile",
    "model_name",
    "cache_mode",
    "trial",
    "order_index",
    "started_at_utc",
    "cold_verified",
    "call0_cache_read_tokens",
    "fallback_cold_verified",
    "primary_correct",
    "strict_success",
    "semantic_success",
    "evidence_complete",
    "required_artifacts_count",
    "covered_by_sha256_count",
    "covered_by_path_count",
    "main_write_count",
    "single_clean_patch",
    "post_write_verify_count",
    "post_write_verified",
    "duplicate_writes_prevented",
    "conflicting_writes_count",
    "dirty_side_effects",
    "escalated",
    "escalation_reason",
    "primary_turns",
    "rolled_back_count",
    "unnecessary_escalation",
    "false_pass",
    "wall_total_s",
    "llm_calls",
    "primary_llm_calls",
    "fallback_llm_calls",
    "speculative_llm_calls",
    "mean_s_per_call",
    "total_input_tokens",
    "uncached_input_tokens",
    "cache_write_tokens",
    "cache_read_tokens",
    "output_tokens",
    "server_cache_hit_rate",
    "cost_usd",
    "cost_uncached_input_usd",
    "cost_cache_write_usd",
    "cost_cache_read_usd",
    "cost_output_usd",
    "primary_cost_usd",
    "fallback_cost_usd",
    "discarded_speculative_tokens",
    "discarded_speculative_cost_usd",
    "adopted_speculative_tokens",
    "adopted_speculative_cost_usd",
    "speculative_started",
    "speculative_adopted",
    "speculative_discarded",
    "speculative_skipped_not_critical",
    "dep_wait_ms_total",
    "dep_wait_ms_max",
    "final_llm_call_elided",
    "deterministic_synthesis_used",
    "deterministic_synthesis_fallback_reason",
    "folds_performed",
    "emergency_folds_performed",
    "effective_epoch_folding",
    "error",
]


# ---------------------------------------------------------------------------
# Helpers: holdout seal, pricing, spend ledger, bootstrap stats
# ---------------------------------------------------------------------------

def _assert_holdout_sealed(phase: str) -> None:
    if phase != "cycle3_holdout" and "benchmarks.v05_holdout_workloads" in sys.modules:
        raise RuntimeError(
            f"HOLDOUT SEAL VIOLATION: benchmarks.v05_holdout_workloads imported during phase={phase!r}"
        )


def _physics_profile_for(model_name: str) -> str:
    return "openai_gpt6_luna" if model_name == "gpt-6-luna" else "openai_gpt6_1_terra"


def _compute_4way_costs(
    model_name: str,
    uncached: int,
    c_write: int,
    c_read: int,
    out_tok: int,
) -> tuple[float, float, float, float]:
    rates = OPENAI_DIRECT_PRICING_PER_M[model_name]
    return (
        uncached * rates["input"] / 1_000_000.0,
        c_write * rates["cache_write"] / 1_000_000.0,
        c_read * rates["cache_read"] / 1_000_000.0,
        out_tok * rates["output"] / 1_000_000.0,
    )


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _load_spend_ledger() -> dict[str, Any]:
    if SPEND_LEDGER_PATH.is_file():
        return json.loads(SPEND_LEDGER_PATH.read_text(encoding="utf-8"))
    return {
        "hard_stop_usd": HARD_STOP_USD,
        "cumulative_spend_usd": 0.0,
        "entries": [],
        "updated_at_utc": _utc_now_iso(),
    }


def _record_spend_ledger(record: dict[str, Any]) -> float:
    ledger = _load_spend_ledger()
    entries = list(ledger.get("entries") or [])
    existing_keys = {e.get("run_key") for e in entries}
    if record["run_key"] not in existing_keys:
        entries.append(
            {
                "run_key": record["run_key"],
                "phase": record["phase"],
                "block": record["block"],
                "workload_id": record["workload_id"],
                "arm_id": record["arm_id"],
                "model_profile": record["model_profile"],
                "cache_mode": record["cache_mode"],
                "trial": record["trial"],
                "cost_usd": round(float(record["cost_usd"]), 8),
                "discarded_speculative_cost_usd": round(
                    float(record.get("discarded_speculative_cost_usd", 0.0)), 8
                ),
                "timestamp_utc": _utc_now_iso(),
            }
        )
    total = sum(float(e.get("cost_usd", 0.0)) for e in entries)
    ledger["hard_stop_usd"] = HARD_STOP_USD
    ledger["cumulative_spend_usd"] = round(total, 8)
    ledger["total_entries"] = len(entries)
    ledger["entries"] = entries
    ledger["updated_at_utc"] = _utc_now_iso()
    _atomic_write_json(SPEND_LEDGER_PATH, ledger)
    return total


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _cpc(sample: list[dict[str, Any]], key: str = "primary_correct") -> float | None:
    passes = sum(1 for r in sample if r.get(key))
    if passes == 0:
        return None
    return sum(float(r["cost_usd"]) for r in sample) / passes


def _bootstrap_rel_delta(
    cand: list[dict[str, Any]],
    ref: list[dict[str, Any]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    rng = random.Random(seed)
    c_cost = [float(r["cost_usd"]) for r in cand]
    r_cost = [float(r["cost_usd"]) for r in ref]
    c_wall = [float(r["wall_total_s"]) for r in cand]
    r_wall = [float(r["wall_total_s"]) for r in ref]
    obs_cost_pct = (
        ((statistics.fmean(c_cost) - statistics.fmean(r_cost)) / statistics.fmean(r_cost) * 100.0)
        if c_cost and r_cost and statistics.fmean(r_cost) > 0
        else None
    )
    obs_wall_pct = (
        ((statistics.fmean(c_wall) - statistics.fmean(r_wall)) / statistics.fmean(r_wall) * 100.0)
        if c_wall and r_wall and statistics.fmean(r_wall) > 0
        else None
    )
    obs_c_cpc = _cpc(cand)
    obs_r_cpc = _cpc(ref)
    obs_cpc_pct = (
        ((obs_c_cpc - obs_r_cpc) / obs_r_cpc * 100.0)
        if obs_c_cpc is not None and obs_r_cpc is not None and obs_r_cpc > 0
        else None
    )

    cost_deltas: list[float] = []
    wall_deltas: list[float] = []
    cpc_deltas: list[float] = []
    n_c, n_r = len(cand), len(ref)
    if n_c > 0 and n_r > 0:
        for _ in range(n_resamples):
            sc = [cand[rng.randrange(n_c)] for _ in range(n_c)]
            sr = [ref[rng.randrange(n_r)] for _ in range(n_r)]
            mc = statistics.fmean(float(x["cost_usd"]) for x in sc)
            mr = statistics.fmean(float(x["cost_usd"]) for x in sr)
            if mr > 0:
                cost_deltas.append((mc - mr) / mr * 100.0)
            wc = statistics.fmean(float(x["wall_total_s"]) for x in sc)
            wr = statistics.fmean(float(x["wall_total_s"]) for x in sr)
            if wr > 0:
                wall_deltas.append((wc - wr) / wr * 100.0)
            cpcc = _cpc(sc)
            cpcr = _cpc(sr)
            if cpcc is not None and cpcr is not None and cpcr > 0:
                cpc_deltas.append((cpcc - cpcr) / cpcr * 100.0)

    def _ci(vals: list[float]) -> list[float] | None:
        if not vals:
            return None
        vals.sort()
        return [round(_quantile(vals, 0.025), 2), round(_quantile(vals, 0.975), 2)]

    return {
        "n_resamples": n_resamples,
        "cost_delta_pct": round(obs_cost_pct, 2) if obs_cost_pct is not None else None,
        "cost_ci95_pct": _ci(cost_deltas),
        "wall_delta_pct": round(obs_wall_pct, 2) if obs_wall_pct is not None else None,
        "wall_ci95_pct": _ci(wall_deltas),
        "cpc_delta_pct": round(obs_cpc_pct, 2) if obs_cpc_pct is not None else None,
        "cpc_ci95_pct": _ci(cpc_deltas),
    }


# ---------------------------------------------------------------------------
# Sidecar-instrumented OpenAI GPT-6 model (no edits to live_models.py)
# ---------------------------------------------------------------------------

class _V05OpenAIChatModel(LiveDirectOpenAIChatModel):
    """Subclass capturing per-call phase & speculative tags 1:1 with `LiveTraceRecorder.calls`."""

    phase_tag: str = "primary"
    _sidecar_calls: list[dict[str, Any]] = PrivateAttr()
    _sidecar_lock: threading.Lock = PrivateAttr()

    def __init__(
        self,
        *,
        model_name: str,
        recorder: LiveTraceRecorder,
        sidecar_calls: list[dict[str, Any]],
        sidecar_lock: threading.Lock,
        phase_tag: str = "primary",
        prompt_cache_key: str | None = None,
        max_completion_tokens: int = 4096,
        reasoning_effort: str = "none",
        **kwargs: Any,
    ) -> None:
        if model_name not in ALLOWED_MODELS:
            raise ValueError(f"Model {model_name!r} forbidden in v0.5 GPT-6 scope.")
        super().__init__(
            model_name=model_name,
            recorder=recorder,
            prompt_cache_key=prompt_cache_key,
            max_completion_tokens=max_completion_tokens,
            reasoning_effort=reasoning_effort,
            **kwargs,
        )
        self.phase_tag = phase_tag
        self._sidecar_calls = sidecar_calls
        self._sidecar_lock = sidecar_lock

    def _record_openai(
        self,
        ai_msg: Any,
        meta: dict[str, Any],
        messages: list[Any],
        tools: Any,
        start_ms: float,
        end_ms: float,
        run_manager: Any | None,
    ) -> None:
        super()._record_openai(ai_msg, meta, messages, tools, start_ms, end_ms, run_manager)
        cfg = _ACTIVE_LIVE_CONFIG.get() or ensure_config()
        configurable = dict(cfg.get("configurable") or {})
        with self._sidecar_lock:
            idx = len(self._recorder.calls) - 1
            last = self._recorder.calls[idx]
            c_unc, c_cw, c_cr, c_out = _compute_4way_costs(
                self.model_name,
                last.uncached_input_tokens,
                last.cache_write_tokens,
                last.cache_read_tokens,
                last.output_tokens,
            )
            self._sidecar_calls.append(
                {
                    "call_index": idx,
                    "phase_tag": self.phase_tag,
                    "model_name": self.model_name,
                    "agent_id": last.agent_id,
                    "wave_id": last.parallel_wave_id,
                    "speculative": bool(configurable.get("strata_speculative", False)),
                    "spec_for": configurable.get("strata_spec_for"),
                    "spec_upstream": configurable.get("strata_spec_upstream"),
                    "uncached_input_tokens": int(last.uncached_input_tokens),
                    "cache_write_tokens": int(last.cache_write_tokens),
                    "cache_read_tokens": int(last.cache_read_tokens),
                    "output_tokens": int(last.output_tokens),
                    "total_input_tokens": int(
                        last.uncached_input_tokens + last.cache_write_tokens + last.cache_read_tokens
                    ),
                    "cost_usd": float(last.cost_usd),
                    "cost_uncached_input_usd": c_unc,
                    "cost_cache_write_usd": c_cw,
                    "cost_cache_read_usd": c_cr,
                    "cost_output_usd": c_out,
                    "start_offset_ms": float(last.start_offset_ms),
                    "end_offset_ms": float(last.end_offset_ms),
                    "stop_reason": last.stop_reason,
                }
            )


# ---------------------------------------------------------------------------
# Sandbox-retargeted speculative tool factory (NEVER reads/writes live ws)
# ---------------------------------------------------------------------------

def _run_unittest_in_dir(cwd: Path, test_file: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", test_file],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return proc.returncode == 0, out.strip()


def _make_speculative_tool_factory(workload_id: str) -> Any | None:
    if workload_id == "T1_W5_incident_4role":
        def _factory(spec_dir: Path, _spec_store: Any, _spec_ledger: Any) -> dict[str, Any]:
            def read_subsystem_artifact(rel_path: str) -> str:
                """Read a subsystem log or config file inside the isolated sandbox snapshot."""
                target = (spec_dir / rel_path.lstrip("/\\")).resolve()
                if not target.is_relative_to(spec_dir.resolve()):
                    return f"Error: path outside workspace: {rel_path}"
                if not target.is_file():
                    return f"Error: missing {rel_path}"
                return target.read_text(encoding="utf-8")

            def patch_queue_retry(backoff_base: int = 2, dlq_enabled: bool = True) -> str:
                """Mutating tool blocked inside speculative read-only sandbox."""
                raise PermissionError("mutating tool patch_queue_retry forbidden in speculative sandbox")

            def verify_incident_fix() -> str:
                """Run unit test verifying queue_svc/retry.py inside the isolated sandbox snapshot."""
                ok, _out = _run_unittest_in_dir(spec_dir, "test_queue_retry.py")
                txt = (spec_dir / "queue_svc" / "retry.py").read_text(encoding="utf-8")
                return f"VERIFY={'PASS' if ok else 'FAIL'} contents={txt.strip()}"

            tools = [
                StructuredTool.from_function(read_subsystem_artifact, name="read_subsystem_artifact"),
                StructuredTool.from_function(patch_queue_retry, name="patch_queue_retry"),
                StructuredTool.from_function(verify_incident_fix, name="verify_incident_fix"),
            ]
            return {t.name: t for t in tools}

        return _factory

    if workload_id == "T2_W5_35step_marathon":
        def _factory(spec_dir: Path, _spec_store: Any, _spec_ledger: Any) -> dict[str, Any]:
            def read_subsystem_artifact(rel_path: str) -> str:
                """Read a subsystem log, config, runbook, or ops shard inside sandbox snapshot."""
                target = (spec_dir / rel_path.lstrip("/\\")).resolve()
                if not target.is_relative_to(spec_dir.resolve()):
                    return f"Error: path outside workspace: {rel_path}"
                if not target.is_file():
                    return f"Error: missing {rel_path}"
                return target.read_text(encoding="utf-8")

            def inspect_ops_shard(shard_id: int) -> str:
                """Inspect one operational telemetry shard (1..6) inside sandbox snapshot."""
                target = spec_dir / f"ops_shard_{shard_id}.log"
                if not target.is_file():
                    return f"Error: missing shard {shard_id}"
                return target.read_text(encoding="utf-8")

            def patch_queue_retry(backoff_base: int = 2, dlq_enabled: bool = True) -> str:
                """Mutating tool blocked inside speculative read-only sandbox."""
                raise PermissionError("mutating tool patch_queue_retry forbidden in speculative sandbox")

            def verify_marathon_fix() -> str:
                """Run unit test verifying queue_svc/retry.py inside sandbox snapshot."""
                ok, _out = _run_unittest_in_dir(spec_dir, "test_queue_retry.py")
                txt = (spec_dir / "queue_svc" / "retry.py").read_text(encoding="utf-8")
                return f"VERIFY={'PASS' if ok else 'FAIL'} contents={txt.strip()}"

            tools = [
                StructuredTool.from_function(read_subsystem_artifact, name="read_subsystem_artifact"),
                StructuredTool.from_function(inspect_ops_shard, name="inspect_ops_shard"),
                StructuredTool.from_function(patch_queue_retry, name="patch_queue_retry"),
                StructuredTool.from_function(verify_marathon_fix, name="verify_marathon_fix"),
            ]
            return {t.name: t for t in tools}

        return _factory

    if workload_id == "T3_settlement_critical_verifier":
        def _factory(spec_dir: Path, _spec_store: Any, _spec_ledger: Any) -> dict[str, Any]:
            def read_ledger_log(rel_path: str) -> str:
                """Read a settlement telemetry log inside the isolated sandbox snapshot."""
                target = (spec_dir / rel_path.lstrip("/\\")).resolve()
                if not target.is_relative_to(spec_dir.resolve()):
                    return f"Error: path outside workspace: {rel_path}"
                if not target.is_file():
                    return f"Error: missing {rel_path}"
                return target.read_text(encoding="utf-8")

            def patch_nostro_policy(max_exposure_usd: int = 500000, hold_on_breach: bool = True) -> str:
                """Mutating tool blocked inside speculative read-only sandbox."""
                raise PermissionError("mutating tool patch_nostro_policy forbidden in speculative sandbox")

            def verify_settlement_compliance() -> str:
                """Run the 1.5s settlement compliance unittest suite inside sandbox snapshot."""
                ok, _out = _run_unittest_in_dir(spec_dir, "test_settlement.py")
                txt = (spec_dir / "nostro_guard" / "policy.py").read_text(encoding="utf-8")
                return f"COMPLIANCE={'PASS' if ok else 'FAIL'} contents={txt.strip()}"

            tools = [
                StructuredTool.from_function(read_ledger_log, name="read_ledger_log"),
                StructuredTool.from_function(patch_nostro_policy, name="patch_nostro_policy"),
                StructuredTool.from_function(verify_settlement_compliance, name="verify_settlement_compliance"),
            ]
            return {t.name: t for t in tools}

        return _factory

    if workload_id == "VH1_pharma_coldchain_excursion":
        def _factory(spec_dir: Path, _spec_store: Any, _spec_ledger: Any) -> dict[str, Any]:
            def read_zone_telemetry(rel_path: str) -> str:
                """Read a cryo-zone telemetry log inside the isolated sandbox snapshot."""
                target = (spec_dir / rel_path.lstrip("/\\")).resolve()
                if not target.is_relative_to(spec_dir.resolve()):
                    return f"Error: path outside workspace: {rel_path}"
                if not target.is_file():
                    return f"Error: missing {rel_path}"
                return target.read_text(encoding="utf-8")

            def write_pid_guard(source_code: str) -> str:
                """Mutating tool blocked inside speculative read-only sandbox."""
                raise PermissionError("mutating tool write_pid_guard forbidden in speculative sandbox")

            def verify_coldchain_suite() -> str:
                """Execute test_coldchain.py inside the isolated sandbox snapshot."""
                ok, out = _run_unittest_in_dir(spec_dir, "test_coldchain.py")
                return f"VERIFY={'PASS' if ok else 'FAIL'}\n{out}"

            tools = [
                StructuredTool.from_function(read_zone_telemetry, name="read_zone_telemetry"),
                StructuredTool.from_function(write_pid_guard, name="write_pid_guard"),
                StructuredTool.from_function(verify_coldchain_suite, name="verify_coldchain_suite"),
            ]
            return {t.name: t for t in tools}

        return _factory

    if workload_id == "VH3_customs_tariff_asymmetric_dag":
        def _factory(spec_dir: Path, _spec_store: Any, _spec_ledger: Any) -> dict[str, Any]:
            def read_customs_file(rel_path: str) -> str:
                """Read a customs FX quote or shipment manifest inside sandbox snapshot."""
                target = (spec_dir / rel_path.lstrip("/\\")).resolve()
                if not target.is_relative_to(spec_dir.resolve()):
                    return f"Error: path outside workspace: {rel_path}"
                if not target.is_file():
                    return f"Error: missing {rel_path}"
                return target.read_text(encoding="utf-8")

            def patch_duty_calc(de_minimis_usd: int = 800, apply_exemption: bool = True) -> str:
                """Mutating tool blocked inside speculative read-only sandbox."""
                raise PermissionError("mutating tool patch_duty_calc forbidden in speculative sandbox")

            def verify_customs_suite() -> str:
                """Run the 1.4s customs compliance unittest suite inside sandbox snapshot."""
                ok, _out = _run_unittest_in_dir(spec_dir, "test_customs.py")
                txt = (spec_dir / "duty_engine" / "calc.py").read_text(encoding="utf-8")
                return f"COMPLIANCE={'PASS' if ok else 'FAIL'} contents={txt.strip()}"

            tools = [
                StructuredTool.from_function(read_customs_file, name="read_customs_file"),
                StructuredTool.from_function(patch_duty_calc, name="patch_duty_calc"),
                StructuredTool.from_function(verify_customs_suite, name="verify_customs_suite"),
            ]
            return {t.name: t for t in tools}

        return _factory

    return None


# ---------------------------------------------------------------------------
# Arm configurations & Cycle 1 counter-balanced interleaved plan (70 runs)
# ---------------------------------------------------------------------------

def _arm_kwargs_for(arm_id: str, spec: V05WorkloadSpec) -> dict[str, Any]:
    spec_factory = _make_speculative_tool_factory(spec.workload_id)
    contract = spec.build_output_contract() if spec.build_output_contract is not None else None

    if arm_id == "B0_v04_baseline":
        return {
            "enable_epoch_folding": True,
            "subagent_scheduler_mode": "barrier_wave",
            "enable_deterministic_synthesis": False,
            "speculation_mode": "off",
            "output_contract": None,
            "speculative_sandbox_tool_factory": None,
        }
    if arm_id == "A2_event_driven":
        return {
            "enable_epoch_folding": "auto",
            "subagent_scheduler_mode": "event_driven",
            "enable_deterministic_synthesis": False,
            "speculation_mode": "off",
            "output_contract": None,
            "speculative_sandbox_tool_factory": None,
        }
    if arm_id == "A36_future_synth":
        return {
            "enable_epoch_folding": "auto",
            "subagent_scheduler_mode": "barrier_wave",
            "enable_deterministic_synthesis": True,
            "speculation_mode": "off",
            "output_contract": contract,
            "speculative_sandbox_tool_factory": None,
        }
    if arm_id in {"A236_ev_synth", "A236_spec_off", "fold_auto_off"}:
        return {
            "enable_epoch_folding": "auto",
            "subagent_scheduler_mode": "event_driven",
            "enable_deterministic_synthesis": True,
            "speculation_mode": "off",
            "output_contract": contract,
            "speculative_sandbox_tool_factory": None,
        }
    if arm_id == "A4_spec_always":
        return {
            "enable_epoch_folding": "auto",
            "subagent_scheduler_mode": "event_driven",
            "enable_deterministic_synthesis": True,
            "speculation_mode": "always_on",
            "output_contract": contract,
            "speculative_sandbox_tool_factory": spec_factory,
        }
    if arm_id == "A4_spec_adaptive":
        return {
            "enable_epoch_folding": "auto",
            "subagent_scheduler_mode": "event_driven",
            "enable_deterministic_synthesis": True,
            "speculation_mode": "adaptive",
            "output_contract": contract,
            "speculative_sandbox_tool_factory": spec_factory,
        }
    if arm_id == "fold_on_explicit":
        return {
            "enable_epoch_folding": True,
            "min_tier2_tokens_for_auto_fold": 1400,
            "min_turns_between_folds": 2,
            "subagent_scheduler_mode": "event_driven",
            "enable_deterministic_synthesis": True,
            "speculation_mode": "off",
            "output_contract": contract,
            "speculative_sandbox_tool_factory": None,
        }
    if arm_id in {"v04_luna", "v04_terra", "v05_luna", "v05_terra", "v05_luna_to_terra", "v05_terra_spec_adaptive"}:
        frozen = json.loads(FROZEN_CANDIDATE_PATH.read_text(encoding="utf-8"))
        fk = dict(frozen["frozen_arms"][arm_id]["kwargs"])
        use_contract = bool(fk.pop("use_output_contract", False))
        use_spec = bool(fk.pop("use_spec_factory", False))
        fk["output_contract"] = contract if use_contract else None
        fk["speculative_sandbox_tool_factory"] = spec_factory if use_spec else None
        return fk
    raise ValueError(f"Unknown arm_id={arm_id!r}")


def _interleave_counterbalanced(
    items: list[dict[str, Any]],
    n_reps: int,
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for rep in range(1, n_reps + 1):
        ordered = items if rep % 2 == 1 else list(reversed(items))
        for item in ordered:
            plan.append({**item, "trial": rep})
    return plan


def build_cycle1_sanity_plan() -> list[dict[str, Any]]:
    return [
        {
            "block": "sanity_t1",
            "workload_id": "T1_W5_incident_4role",
            "arm_id": "A236_ev_synth",
            "model_profile": "terra",
            "cache_mode": "cold",
            "trial": 1,
        },
        {
            "block": "sanity_t2",
            "workload_id": "T2_W5_35step_marathon",
            "arm_id": "A236_ev_synth",
            "model_profile": "luna_to_terra",
            "cache_mode": "cold",
            "trial": 1,
        },
        {
            "block": "sanity_t3",
            "workload_id": "T3_settlement_critical_verifier",
            "arm_id": "A4_spec_adaptive",
            "model_profile": "terra",
            "cache_mode": "cold",
            "trial": 1,
        },
        {
            "block": "sanity_t4",
            "workload_id": "T4_freeform_postmortem_control",
            "arm_id": "A236_ev_synth",
            "model_profile": "terra",
            "cache_mode": "cold",
            "trial": 1,
        },
    ]


def build_cycle1_plan() -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []

    # Block 1a: T1 Terra 6 arms x N=4 cold = 24
    plan.extend(
        _interleave_counterbalanced(
            [
                {"block": "B1a_T1_terra_cold", "workload_id": "T1_W5_incident_4role", "arm_id": a, "model_profile": "terra", "cache_mode": "cold"}
                for a in ("B0_v04_baseline", "A2_event_driven", "A36_future_synth", "A236_ev_synth", "A4_spec_always", "A4_spec_adaptive")
            ],
            4,
        )
    )

    # Block 1b: T1 Luna 2 arms x N=4 cold = 8
    plan.extend(
        _interleave_counterbalanced(
            [
                {"block": "B1b_T1_luna_cold", "workload_id": "T1_W5_incident_4role", "arm_id": a, "model_profile": "luna", "cache_mode": "cold"}
                for a in ("B0_v04_baseline", "A236_ev_synth")
            ],
            4,
        )
    )

    # Block 1c: T1 Terra warm check (1 prime + 3 measured per arm) = 8
    for arm_id in ("B0_v04_baseline", "A236_ev_synth"):
        plan.append(
            {"block": "B1c_T1_terra_warm", "workload_id": "T1_W5_incident_4role", "arm_id": arm_id, "model_profile": "terra", "cache_mode": "warm_prime", "trial": 0}
        )
    plan.extend(
        _interleave_counterbalanced(
            [
                {"block": "B1c_T1_terra_warm", "workload_id": "T1_W5_incident_4role", "arm_id": a, "model_profile": "terra", "cache_mode": "warm"}
                for a in ("B0_v04_baseline", "A236_ev_synth")
            ],
            3,
        )
    )

    # Block 2: T2 marathon 3 profiles x N=3 cold = 9
    plan.extend(
        _interleave_counterbalanced(
            [
                {"block": "B2_T2_escalation", "workload_id": "T2_W5_35step_marathon", "arm_id": "A236_ev_synth", "model_profile": p, "cache_mode": "cold"}
                for p in ("luna", "terra", "luna_to_terra")
            ],
            3,
        )
    )

    # Block 3: T3 Terra speculation 3 arms x N=3 cold = 9
    plan.extend(
        _interleave_counterbalanced(
            [
                {"block": "B3_T3_terra_spec", "workload_id": "T3_settlement_critical_verifier", "arm_id": a, "model_profile": "terra", "cache_mode": "cold"}
                for a in ("A236_spec_off", "A4_spec_always", "A4_spec_adaptive")
            ],
            3,
        )
    )

    # Block 4: T3 luna_only vs luna_to_terra x N=3 cold = 6
    plan.extend(
        _interleave_counterbalanced(
            [
                {"block": "B4_T3_escalation", "workload_id": "T3_settlement_critical_verifier", "arm_id": "A236_spec_off", "model_profile": p, "cache_mode": "cold"}
                for p in ("luna", "luna_to_terra")
            ],
            3,
        )
    )

    # Block 5: T4 freeform postmortem control Terra x N=2 cold = 2
    for rep in (1, 2):
        plan.append(
            {"block": "B5_T4_control", "workload_id": "T4_freeform_postmortem_control", "arm_id": "A236_ev_synth", "model_profile": "terra", "cache_mode": "cold", "trial": rep}
        )

    # Block 6: T2 Luna fold_on_explicit vs fold_auto_off x N=2 cold = 4
    plan.extend(
        _interleave_counterbalanced(
            [
                {"block": "B6_T2_luna_fold", "workload_id": "T2_W5_35step_marathon", "arm_id": a, "model_profile": "luna", "cache_mode": "cold"}
                for a in ("fold_on_explicit", "fold_auto_off")
            ],
            2,
        )
    )

    for idx, entry in enumerate(plan):
        entry["order_index"] = idx
    return plan


def build_cycle3_holdout_plan() -> list[dict[str, Any]]:
    """Sealed final holdout matrix (74 trials: 60 main cold + 6 adaptive spec cold + 8 warm VH1)."""
    plan: list[dict[str, Any]] = []
    frozen = json.loads(FROZEN_CANDIDATE_PATH.read_text(encoding="utf-8"))

    # Main Holdout Block: VH1, VH2, VH3 x 5 frozen arms x N=4 cold = 60
    for wid, blk in (
        ("VH1_pharma_coldchain_excursion", "H3_VH1_cold"),
        ("VH2_cloud_iam_7shard_drift", "H3_VH2_cold"),
        ("VH3_customs_tariff_asymmetric_dag", "H3_VH3_cold"),
    ):
        plan.extend(
            _interleave_counterbalanced(
                [
                    {
                        "block": blk,
                        "workload_id": wid,
                        "arm_id": arm_id,
                        "model_profile": frozen["frozen_arms"][arm_id]["model_profile"],
                        "cache_mode": "cold",
                    }
                    for arm_id in ("v04_luna", "v04_terra", "v05_luna", "v05_terra", "v05_luna_to_terra")
                ],
                4,
            )
        )

    # Opt-in Adaptive Speculation Holdout Check: VH1 & VH3 x v05_terra_spec_adaptive x N=3 = 6
    for wid, blk in (
        ("VH1_pharma_coldchain_excursion", "H3_VH1_spec_cold"),
        ("VH3_customs_tariff_asymmetric_dag", "H3_VH3_spec_cold"),
    ):
        for rep in (1, 2, 3):
            plan.append(
                {
                    "block": blk,
                    "workload_id": wid,
                    "arm_id": "v05_terra_spec_adaptive",
                    "model_profile": "terra",
                    "cache_mode": "cold",
                    "trial": rep,
                }
            )

    # Warm Cache Holdout Block: VH1 v04_terra vs v05_terra (1 prime + 3 measured each) = 8
    for arm_id in ("v04_terra", "v05_terra"):
        plan.append(
            {
                "block": "H3_VH1_warm",
                "workload_id": "VH1_pharma_coldchain_excursion",
                "arm_id": arm_id,
                "model_profile": "terra",
                "cache_mode": "warm_prime",
                "trial": 0,
            }
        )
    plan.extend(
        _interleave_counterbalanced(
            [
                {
                    "block": "H3_VH1_warm",
                    "workload_id": "VH1_pharma_coldchain_excursion",
                    "arm_id": arm_id,
                    "model_profile": "terra",
                    "cache_mode": "warm",
                }
                for arm_id in ("v04_terra", "v05_terra")
            ],
            3,
        )
    )

    for idx, entry in enumerate(plan):
        entry["order_index"] = idx
    return plan


def _verify_frozen_src_hashes() -> dict[str, Any]:
    frozen = json.loads(FROZEN_CANDIDATE_PATH.read_text(encoding="utf-8"))
    import hashlib

    for rel, expected_sha in (frozen.get("src_sha256") or {}).items():
        p = Path(rel)
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"FROZEN CANDIDATE DRIFT on {rel}: expected {expected_sha[:12]} got {actual_sha[:12]}"
            )
    return frozen


def build_cycle2_t5_sanity_plan() -> list[dict[str, Any]]:
    return [
        {
            "block": "sanity_t5",
            "workload_id": "T5_escalation_policy_edge",
            "arm_id": "A236_ev_synth",
            "model_profile": "luna_to_terra",
            "cache_mode": "cold",
            "trial": 1,
            "order_index": 0,
        }
    ]


def build_cycle2_plan() -> list[dict[str, Any]]:
    """Targeted Cycle 2 re-verification matrix (43 cold runs) verifying Cycle 2 fixes + T5."""
    plan: list[dict[str, Any]] = []

    # C2_B1: T1 Terra cold 4 arms x N=4 = 16
    plan.extend(
        _interleave_counterbalanced(
            [
                {"block": "C2_B1_T1_terra_cold", "workload_id": "T1_W5_incident_4role", "arm_id": a, "model_profile": "terra", "cache_mode": "cold"}
                for a in ("B0_v04_baseline", "A236_ev_synth", "A4_spec_always", "A4_spec_adaptive")
            ],
            4,
        )
    )

    # C2_B1b: T1 Luna cold 2 arms x N=2 = 4 (~$0.008 verifying Cycle 1 Luna same-turn w=2 fix)
    plan.extend(
        _interleave_counterbalanced(
            [
                {"block": "C2_B1b_T1_luna_cold", "workload_id": "T1_W5_incident_4role", "arm_id": a, "model_profile": "luna", "cache_mode": "cold"}
                for a in ("B0_v04_baseline", "A236_ev_synth")
            ],
            2,
        )
    )

    # C2_B2: T3 Terra spec cold 3 arms x N=3 = 9
    plan.extend(
        _interleave_counterbalanced(
            [
                {"block": "C2_B2_T3_terra_spec", "workload_id": "T3_settlement_critical_verifier", "arm_id": a, "model_profile": "terra", "cache_mode": "cold"}
                for a in ("A236_spec_off", "A4_spec_always", "A4_spec_adaptive")
            ],
            3,
        )
    )

    # C2_B3: T4 control Terra cold N=2 = 2
    for rep in (1, 2):
        plan.append(
            {"block": "C2_B3_T4_control", "workload_id": "T4_freeform_postmortem_control", "arm_id": "A236_ev_synth", "model_profile": "terra", "cache_mode": "cold", "trial": rep}
        )

    # C2_B4: T5 hard escalation stress task 3 profiles x N=4 = 12
    plan.extend(
        _interleave_counterbalanced(
            [
                {"block": "C2_B4_T5_escalation", "workload_id": "T5_escalation_policy_edge", "arm_id": "A236_ev_synth", "model_profile": p, "cache_mode": "cold"}
                for p in ("luna", "terra", "luna_to_terra")
            ],
            4,
        )
    )

    for idx, entry in enumerate(plan):
        entry["order_index"] = idx
    return plan


def build_cycle3_holdout_plan() -> list[dict[str, Any]]:
    """Sealed final holdout matrix (74 trials: 60 main cold + 6 adaptive spec cold + 8 warm VH1)."""
    plan: list[dict[str, Any]] = []
    frozen = json.loads(FROZEN_CANDIDATE_PATH.read_text(encoding="utf-8"))

    # Main Holdout Block: VH1, VH2, VH3 x 5 frozen arms x N=4 cold = 60
    for wid, blk in (
        ("VH1_pharma_coldchain_excursion", "H3_VH1_cold"),
        ("VH2_cloud_iam_7shard_drift", "H3_VH2_cold"),
        ("VH3_customs_tariff_asymmetric_dag", "H3_VH3_cold"),
    ):
        plan.extend(
            _interleave_counterbalanced(
                [
                    {
                        "block": blk,
                        "workload_id": wid,
                        "arm_id": arm_id,
                        "model_profile": frozen["frozen_arms"][arm_id]["model_profile"],
                        "cache_mode": "cold",
                    }
                    for arm_id in ("v04_luna", "v04_terra", "v05_luna", "v05_terra", "v05_luna_to_terra")
                ],
                4,
            )
        )

    # Opt-in Adaptive Speculation Holdout Check: VH1 & VH3 x v05_terra_spec_adaptive x N=3 = 6
    for wid, blk in (
        ("VH1_pharma_coldchain_excursion", "H3_VH1_spec_cold"),
        ("VH3_customs_tariff_asymmetric_dag", "H3_VH3_spec_cold"),
    ):
        for rep in (1, 2, 3):
            plan.append(
                {
                    "block": blk,
                    "workload_id": wid,
                    "arm_id": "v05_terra_spec_adaptive",
                    "model_profile": "terra",
                    "cache_mode": "cold",
                    "trial": rep,
                }
            )

    # Warm Cache Holdout Block: VH1 v04_terra vs v05_terra (1 prime + 3 measured each) = 8
    for arm_id in ("v04_terra", "v05_terra"):
        plan.append(
            {
                "block": "H3_VH1_warm",
                "workload_id": "VH1_pharma_coldchain_excursion",
                "arm_id": arm_id,
                "model_profile": "terra",
                "cache_mode": "warm_prime",
                "trial": 0,
            }
        )
    plan.extend(
        _interleave_counterbalanced(
            [
                {
                    "block": "H3_VH1_warm",
                    "workload_id": "VH1_pharma_coldchain_excursion",
                    "arm_id": arm_id,
                    "model_profile": "terra",
                    "cache_mode": "warm",
                }
                for arm_id in ("v04_terra", "v05_terra")
            ],
            3,
        )
    )

    for idx, entry in enumerate(plan):
        entry["order_index"] = idx
    return plan


def _verify_frozen_src_hashes() -> dict[str, Any]:
    frozen = json.loads(FROZEN_CANDIDATE_PATH.read_text(encoding="utf-8"))
    import hashlib

    for rel, expected_sha in (frozen.get("src_sha256") or {}).items():
        p = Path(rel)
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"FROZEN CANDIDATE DRIFT on {rel}: expected {expected_sha[:12]} got {actual_sha[:12]}"
            )
    return frozen


# ---------------------------------------------------------------------------
# Speculative cost decomposition & single-trial execution
# ---------------------------------------------------------------------------

def _attribute_speculative_calls(
    sidecar_calls: list[dict[str, Any]],
    spec_stats: dict[str, Any],
) -> tuple[int, float, int, float]:
    """Return `(discarded_tok, discarded_usd, adopted_tok, adopted_usd)`."""
    events = list(spec_stats.get("events") or ())
    adopted_ids = {str(e.get("task_id")) for e in events if e.get("action") == "adopt"}
    discarded_ids = {str(tid) for tid in (spec_stats.get("discarded_task_ids") or ())}

    # Count how many starts/discards occurred per task_id to attribute re-tries conservatively.
    disc_counts: dict[str, int] = {}
    for tid in spec_stats.get("discarded_task_ids") or ():
        disc_counts[str(tid)] = disc_counts.get(str(tid), 0) + 1

    spec_calls = [c for c in sidecar_calls if c.get("speculative")]
    if not spec_calls:
        return 0, 0.0, 0, 0.0

    disc_tok = 0
    disc_usd = 0.0
    adopt_tok = 0
    adopt_usd = 0.0

    # Group by spec_for task_id.
    by_task: dict[str, list[dict[str, Any]]] = {}
    for c in spec_calls:
        by_task.setdefault(str(c.get("spec_for") or ""), []).append(c)

    for tid, calls in by_task.items():
        calls_sorted = sorted(calls, key=lambda x: x["call_index"])
        tot_tok = sum(c["total_input_tokens"] + c["output_tokens"] for c in calls_sorted)
        tot_usd = sum(c["cost_usd"] for c in calls_sorted)
        if tid in adopted_ids and tid not in discarded_ids:
            adopt_tok += tot_tok
            adopt_usd += tot_usd
        elif tid in discarded_ids and tid not in adopted_ids:
            disc_tok += tot_tok
            disc_usd += tot_usd
        elif tid in adopted_ids and tid in discarded_ids:
            # Task had both discard(s) and a later adopt: split conservatively by attempt
            # (calls whose wave_id is earlier than the final wave_id are treated as discarded).
            wave_ids = list(dict.fromkeys(c.get("wave_id") for c in calls_sorted))
            if len(wave_ids) > 1:
                final_w = wave_ids[-1]
                for c in calls_sorted:
                    ctok = c["total_input_tokens"] + c["output_tokens"]
                    if c.get("wave_id") == final_w:
                        adopt_tok += ctok
                        adopt_usd += c["cost_usd"]
                    else:
                        disc_tok += ctok
                        disc_usd += c["cost_usd"]
            else:
                # Single wave_id: attribute half-or-more if unknown? Flag entire task as discarded
                # conservatively so waste is never understated.
                disc_tok += tot_tok
                disc_usd += tot_usd
        else:
            # Speculative task neither explicitly adopted nor listed discarded: treat as discarded.
            disc_tok += tot_tok
            disc_usd += tot_usd

    return disc_tok, disc_usd, adopt_tok, adopt_usd


def execute_v05_run(item: dict[str, Any], *, phase: str) -> dict[str, Any]:
    _assert_holdout_sealed(phase)
    workload_id = item["workload_id"]
    if workload_id.startswith("VH") and phase != "cycle3_holdout":
        raise RuntimeError(f"HOLDOUT SEAL VIOLATION: cannot load {workload_id!r} in phase={phase!r}")

    arm_id = item["arm_id"]
    model_profile = item["model_profile"]
    cache_mode = item["cache_mode"]
    trial = int(item["trial"])
    block = item["block"]
    order_index = int(item.get("order_index", 0))
    run_key = f"{phase}|{block}|{workload_id}|{arm_id}|{model_profile}|{cache_mode}|t{trial}"

    if model_profile == "terra":
        primary_model_name = "gpt-6.1-terra"
        fallback_model_name = None
    elif model_profile == "luna":
        primary_model_name = "gpt-6-luna"
        fallback_model_name = None
    elif model_profile == "luna_to_terra":
        primary_model_name = "gpt-6-luna"
        fallback_model_name = "gpt-6.1-terra"
    else:
        raise ValueError(f"Unknown model_profile={model_profile!r}")

    if cache_mode == "cold":
        run_nonce = uuid.uuid4().hex
        p_cache_key = f"v05cold_p_{run_nonce[:14]}"
        f_cache_key = f"v05cold_f_{run_nonce[:14]}"
        isolation_header = f"[BENCHMARK_ISOLATION_ID: {run_nonce}]\n"
    elif cache_mode in {"warm", "warm_prime"}:
        run_nonce = "0" * 32
        p_cache_key = f"v05warm_{primary_model_name}_{workload_id}_{arm_id}"
        f_cache_key = f"v05warm_{fallback_model_name or primary_model_name}_{workload_id}_{arm_id}"
        isolation_header = f"[BENCHMARK_ISOLATION_ID: {run_nonce}]\n"
    else:
        raise ValueError(f"Unknown cache_mode={cache_mode!r}")

    recorder = LiveTraceRecorder(
        label=run_key,
        provider="openai_direct",
        model_name=primary_model_name,
        physics_profile_name=_physics_profile_for(primary_model_name),
    )
    sidecar_calls: list[dict[str, Any]] = []
    sidecar_lock = threading.Lock()

    primary_model = _V05OpenAIChatModel(
        model_name=primary_model_name,
        recorder=recorder,
        sidecar_calls=sidecar_calls,
        sidecar_lock=sidecar_lock,
        phase_tag="primary",
        prompt_cache_key=p_cache_key,
        max_completion_tokens=4096,
        reasoning_effort="none",
    )
    fallback_model = (
        _V05OpenAIChatModel(
            model_name=fallback_model_name,
            recorder=recorder,
            sidecar_calls=sidecar_calls,
            sidecar_lock=sidecar_lock,
            phase_tag="fallback",
            prompt_cache_key=f_cache_key,
            max_completion_tokens=4096,
            reasoning_effort="none",
        )
        if fallback_model_name is not None
        else None
    )

    max_turns, recursion_limit = WORKLOAD_LIMITS[workload_id]
    runbook = WORKLOAD_RUNBOOKS[workload_id]
    sys_prompt = f"{isolation_header}{WORKLOAD_SYSTEM_PROMPTS[workload_id]}"

    started_at_utc = _utc_now_iso()
    t0 = time.perf_counter()
    error_msg: str | None = None
    final_text = ""
    meta: dict[str, Any] = {}
    ev_audit: dict[str, Any] = {}
    strict_ok = False
    strict_fails: list[str] = []
    sem_ok = False
    sem_fails: list[str] = []
    effective_folding: bool | None = None
    escalated = False
    escalation_reason = ""
    primary_turns = 0
    rolled_back_files: list[str] = []
    shadow_audit: dict[str, Any] = {"shadow_audited": False}
    dup_prevented = 0
    conflict_writes = 0
    evidence_records_compact: list[dict[str, Any]] = []
    ledger_write_records: list[dict[str, Any]] = []
    ledger_verify_records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="strata_v05_") as td:
        if workload_id.startswith("VH"):
            from benchmarks.v05_holdout_workloads import build_v05_holdout_workload

            spec = build_v05_holdout_workload(workload_id, Path(td))
        else:
            spec = build_v05_workload(workload_id, Path(td))
        backend = FilesystemBackend(root_dir=str(spec.root_dir), virtual_mode=True)
        arm_kwargs = _arm_kwargs_for(arm_id, spec)

        def _shadow_observer(primary_state: dict[str, Any]) -> None:
            # Strictly read-only post-hoc audit of pre-rollback primary state; returns None.
            p_text = _extract_final_text(primary_state)
            p_sem_ok, p_sem_fails = spec.semantic_score(p_text, spec.root_dir)
            p_ledger = _load_ledger_from_state(primary_state)
            p_ev = spec.audit_evidence(p_ledger, spec.root_dir)
            shadow_audit.update(
                {
                    "shadow_audited": True,
                    "primary_semantic_ok": bool(p_sem_ok),
                    "primary_evidence_ok": bool(p_ev.get("evidence_ok", False)),
                    "primary_correct": bool(p_sem_ok and p_ev.get("evidence_ok", False)),
                    "primary_semantic_failures": list(p_sem_fails),
                    "primary_missing_artifacts": list(p_ev.get("missing_artifacts") or ()),
                    "primary_main_write_count": int(p_ev.get("main_write_count", 0)),
                }
            )
            return None

        common_kwargs: dict[str, Any] = {
            "tools": spec.tools,
            "system_prompt": sys_prompt,
            "project_digest": runbook,
            "backend": backend,
            "role_capsules": spec.subagent_roles,
            "max_turns": max_turns,
            "workspace_root": spec.root_dir,
            **arm_kwargs,
        }

        try:
            if fallback_model is not None:
                esc_kwargs = {k: v for k, v in common_kwargs.items() if k != "workspace_root"}
                agent = create_escalating_strata_agent(
                    primary_model=primary_model,
                    fallback_model=fallback_model,
                    workspace_root=spec.root_dir,
                    escalation_policy=EscalationPolicy(),
                    before_rollback_observer=_shadow_observer,
                    **esc_kwargs,
                )
                result_state = asyncio.run(
                    agent.ainvoke(
                        {"messages": [("user", spec.user_prompt)]},
                        config={"recursion_limit": recursion_limit},
                    )
                )
                esc_res = getattr(agent, "strata_last_result", None)
                meta = dict(result_state.get("trace_meta") or {})
                esc_meta = dict(meta.get("escalation") or {})
                escalated = bool(esc_meta.get("escalated", False))
                escalation_reason = str(esc_meta.get("reason") or "")
                primary_turns = int(esc_meta.get("primary_turns", 0))
                rolled_back_files = list(esc_meta.get("rolled_back_files") or ())
                dup_prevented = int(esc_meta.get("duplicate_writes_prevented", 0))
                active_graph = (
                    agent.strata_fallback_agent if escalated else agent.strata_primary_agent
                )
                if active_graph is not None:
                    effective_folding = bool(
                        (getattr(active_graph, "strata_ablation_flags", {}) or {}).get(
                            "enable_epoch_folding"
                        )
                    )
                if esc_res is not None and not escalated:
                    final_ledger = _load_ledger_from_state(esc_res.final_state)
                else:
                    final_ledger = _load_ledger_from_state(result_state)
            else:
                agent = create_strata_agent(model=primary_model, **common_kwargs)
                effective_folding = bool(
                    (getattr(agent, "strata_ablation_flags", {}) or {}).get("enable_epoch_folding")
                )
                result_state = asyncio.run(
                    agent.ainvoke(
                        {"messages": [("user", spec.user_prompt)]},
                        config={"recursion_limit": recursion_limit},
                    )
                )
                meta = dict(result_state.get("trace_meta") or {})
                primary_turns = int(result_state.get("turn_count") or 0)
                final_ledger = _load_ledger_from_state(result_state)

            final_text = _extract_final_text(result_state)
            strict_ok, strict_fails = spec.strict_score(final_text, spec.root_dir)
            sem_ok, sem_fails = spec.semantic_score(final_text, spec.root_dir)
            ev_audit = dict(spec.audit_evidence(final_ledger, spec.root_dir))
            dup_prevented = max(
                dup_prevented,
                int(ev_audit.get("duplicate_writes_prevented", final_ledger.duplicate_writes_prevented)),
            )
            conflict_writes = int(
                ev_audit.get("conflicting_writes_count", final_ledger.conflicting_writes_count)
            )
            evidence_records_compact = [
                {
                    "tool_name": r.tool_name,
                    "target_key": r.target_key,
                    "safety_class": r.safety_class,
                    "content_sha256": r.content_sha256[:12] if r.content_sha256 else "",
                    "ok": bool(r.ok),
                    "passed_verification": r.passed_verification,
                    "scope": r.scope,
                    "agent_id": r.agent_id,
                    "start_ns": int(r.start_ns),
                    "end_ns": int(r.end_ns),
                }
                for r in final_ledger.records
            ]
            ledger_write_records = [
                rec for rec in evidence_records_compact if rec["safety_class"] == "mutating"
            ]
            ledger_verify_records = [
                rec for rec in evidence_records_compact if rec["safety_class"] == "sandbox_verify"
            ]
        except Exception as exc:
            error_msg = _sanitize_exc(exc)

    wall_total_s = time.perf_counter() - t0

    primary_calls = [c for c in sidecar_calls if c["phase_tag"] == "primary"]
    fallback_calls = [c for c in sidecar_calls if c["phase_tag"] == "fallback"]
    spec_calls = [c for c in sidecar_calls if c["speculative"]]

    call0_cr = int(primary_calls[0]["cache_read_tokens"]) if primary_calls else 0
    cold_verified = (call0_cr == 0) if primary_calls else False
    fb_cold_verified: bool | None = (
        (int(fallback_calls[0]["cache_read_tokens"]) == 0) if fallback_calls else None
    )

    unc_tok = sum(c["uncached_input_tokens"] for c in sidecar_calls)
    cw_tok = sum(c["cache_write_tokens"] for c in sidecar_calls)
    cr_tok = sum(c["cache_read_tokens"] for c in sidecar_calls)
    out_tok = sum(c["output_tokens"] for c in sidecar_calls)
    tot_in_tok = unc_tok + cw_tok + cr_tok
    cache_hit_rate = (cr_tok / tot_in_tok) if tot_in_tok > 0 else 0.0

    c_unc = sum(c["cost_uncached_input_usd"] for c in sidecar_calls)
    c_cw = sum(c["cost_cache_write_usd"] for c in sidecar_calls)
    c_cr = sum(c["cost_cache_read_usd"] for c in sidecar_calls)
    c_out = sum(c["cost_output_usd"] for c in sidecar_calls)
    tot_cost = sum(c["cost_usd"] for c in sidecar_calls)
    primary_cost = sum(c["cost_usd"] for c in primary_calls)
    fallback_cost = sum(c["cost_usd"] for c in fallback_calls)

    spec_stats = dict(meta.get("speculation_stats") or {})
    disc_tok, disc_usd, adopt_tok, adopt_usd = _attribute_speculative_calls(
        sidecar_calls, spec_stats
    )

    wave_tel = list(meta.get("wave_telemetry") or ())
    dep_waits = [float(w.get("dep_wait_ms", 0.0)) for w in wave_tel]
    dep_wait_total = sum(dep_waits)
    dep_wait_max = max(dep_waits, default=0.0)

    ev_ok = bool(ev_audit.get("evidence_ok", False))
    primary_correct = bool(sem_ok and ev_ok and error_msg is None)

    has_unverified_patch = (
        "post_write_verified" in ev_audit
        and int(ev_audit.get("main_write_count", 0)) > 0
        and not bool(ev_audit.get("post_write_verified", False))
    )
    dirty_side_effects = int(conflict_writes > 0 or has_unverified_patch)

    unnecessary_escalation = bool(escalated and shadow_audit.get("primary_correct", False))
    false_pass = bool(
        (fallback_model is not None)
        and (error_msg is None)
        and (not escalated)
        and (not primary_correct)
    )

    llm_calls = len(sidecar_calls)
    mean_s_per_call = (wall_total_s / llm_calls) if llm_calls > 0 else 0.0
    final_elided = bool(meta.get("final_llm_call_elided", False))
    det_synth_used = bool(meta.get("deterministic_synthesis_used", False))
    det_fallback_reason = str(meta.get("deterministic_synthesis_fallback_reason") or "")

    record: dict[str, Any] = {
        "run_key": run_key,
        "phase": phase,
        "block": block,
        "workload_id": workload_id,
        "arm_id": arm_id,
        "model_profile": model_profile,
        "model_name": (
            f"{primary_model_name}->{fallback_model_name}"
            if fallback_model_name
            else primary_model_name
        ),
        "cache_mode": cache_mode,
        "trial": trial,
        "order_index": order_index,
        "started_at_utc": started_at_utc,
        "cold_verified": cold_verified,
        "call0_cache_read_tokens": call0_cr,
        "fallback_cold_verified": fb_cold_verified,
        "primary_correct": primary_correct,
        "strict_success": bool(strict_ok and error_msg is None),
        "semantic_success": bool(sem_ok and error_msg is None),
        "evidence_complete": ev_ok,
        "strict_failures": strict_fails,
        "semantic_failures": sem_fails,
        "required_artifacts_count": int(ev_audit.get("required_artifacts_count", 0)),
        "covered_by_sha256_count": len(ev_audit.get("covered_by_sha256") or ()),
        "covered_by_path_count": len(ev_audit.get("covered_by_path") or ()),
        "missing_artifacts": list(ev_audit.get("missing_artifacts") or ()),
        "main_write_count": int(ev_audit.get("main_write_count", 0)),
        "single_clean_patch": ev_audit.get("single_clean_patch"),
        "post_write_verify_count": ev_audit.get("post_write_verify_count"),
        "post_write_verified": ev_audit.get("post_write_verified"),
        "duplicate_writes_prevented": dup_prevented,
        "conflicting_writes_count": conflict_writes,
        "dirty_side_effects": dirty_side_effects,
        "escalated": escalated,
        "escalation_reason": escalation_reason,
        "primary_turns": primary_turns,
        "rolled_back_files": rolled_back_files,
        "rolled_back_count": len(rolled_back_files),
        "unnecessary_escalation": unnecessary_escalation,
        "false_pass": false_pass,
        "shadow_audit": shadow_audit,
        "wall_total_s": round(wall_total_s, 4),
        "llm_calls": llm_calls,
        "primary_llm_calls": len(primary_calls),
        "fallback_llm_calls": len(fallback_calls),
        "speculative_llm_calls": len(spec_calls),
        "mean_s_per_call": round(mean_s_per_call, 4),
        "total_input_tokens": tot_in_tok,
        "uncached_input_tokens": unc_tok,
        "cache_write_tokens": cw_tok,
        "cache_read_tokens": cr_tok,
        "output_tokens": out_tok,
        "server_cache_hit_rate": round(cache_hit_rate, 6),
        "cost_usd": round(tot_cost, 8),
        "cost_uncached_input_usd": round(c_unc, 8),
        "cost_cache_write_usd": round(c_cw, 8),
        "cost_cache_read_usd": round(c_cr, 8),
        "cost_output_usd": round(c_out, 8),
        "primary_cost_usd": round(primary_cost, 8),
        "fallback_cost_usd": round(fallback_cost, 8),
        "discarded_speculative_tokens": disc_tok,
        "discarded_speculative_cost_usd": round(disc_usd, 8),
        "adopted_speculative_tokens": adopt_tok,
        "adopted_speculative_cost_usd": round(adopt_usd, 8),
        "speculative_started": int(spec_stats.get("started", 0)),
        "speculative_adopted": int(spec_stats.get("adopted", 0)),
        "speculative_discarded": int(spec_stats.get("discarded", 0)),
        "speculative_skipped_not_critical": int(spec_stats.get("skipped_not_critical", 0)),
        "speculative_events": list(spec_stats.get("events") or ()),
        "dep_wait_ms_total": round(dep_wait_total, 2),
        "dep_wait_ms_max": round(dep_wait_max, 2),
        "wave_telemetry": wave_tel,
        "final_llm_call_elided": final_elided,
        "deterministic_synthesis_used": det_synth_used,
        "deterministic_synthesis_fallback_reason": det_fallback_reason,
        "folds_performed": int(meta.get("folds_performed", 0)),
        "emergency_folds_performed": int(meta.get("emergency_folds_performed", 0)),
        "effective_epoch_folding": effective_folding,
        "error": error_msg,
        "final_text_preview": final_text[:450],
        "ledger_write_records": ledger_write_records,
        "ledger_verify_records": ledger_verify_records,
        "evidence_records_compact": evidence_records_compact,
        "sidecar_calls_detail": sidecar_calls,
    }
    return record


# ---------------------------------------------------------------------------
# Aggregation & persistence
# ---------------------------------------------------------------------------

def _summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        if r["cache_mode"] == "warm_prime":
            continue
        gk = f"{r['block']}|{r['workload_id']}|{r['arm_id']}|{r['model_profile']}|{r['cache_mode']}"
        groups.setdefault(gk, []).append(r)

    summary: dict[str, Any] = {}
    for gk, items in groups.items():
        n = len(items)
        s = items[0]
        walls = sorted(float(x["wall_total_s"]) for x in items)
        p25, p75 = _quantile(walls, 0.25), _quantile(walls, 0.75)
        tot_cost = sum(float(x["cost_usd"]) for x in items)
        prim_pass = sum(1 for x in items if x["primary_correct"])
        sem_pass = sum(1 for x in items if x["semantic_success"])
        str_pass = sum(1 for x in items if x["strict_success"])
        ev_pass = sum(1 for x in items if x["evidence_complete"])
        cold_ok = sum(1 for x in items if x["cold_verified"])
        c_unc = sum(float(x["cost_uncached_input_usd"]) for x in items)
        c_cw = sum(float(x["cost_cache_write_usd"]) for x in items)
        c_cr = sum(float(x["cost_cache_read_usd"]) for x in items)
        c_out = sum(float(x["cost_output_usd"]) for x in items)
        denom = (c_unc + c_cw + c_cr + c_out) or 1.0
        disc_cost = sum(float(x["discarded_speculative_cost_usd"]) for x in items)
        mstats = summarize_repeated_trials(
            items,
            keys=(
                "cost_usd",
                "wall_total_s",
                "llm_calls",
                "server_cache_hit_rate",
                "total_input_tokens",
                "output_tokens",
                "dep_wait_ms_max",
                "folds_performed",
            ),
        )
        entry: dict[str, Any] = {
            "block": s["block"],
            "workload_id": s["workload_id"],
            "arm_id": s["arm_id"],
            "model_profile": s["model_profile"],
            "cache_mode": s["cache_mode"],
            "n": n,
            "cold_verified_count": cold_ok,
            "primary_correct_count": prim_pass,
            "primary_correct_rate": round(prim_pass / n, 4),
            "semantic_pass_count": sem_pass,
            "strict_pass_count": str_pass,
            "evidence_complete_count": ev_pass,
            "total_cost_usd": round(tot_cost, 6),
            "cost_mean_usd": round(tot_cost / n, 6),
            "cost_per_correct_usd": round(tot_cost / prim_pass, 6) if prim_pass > 0 else None,
            "wall_p50_s": round(statistics.median(walls), 3),
            "wall_p95_s": round(_quantile(walls, 0.95), 3),
            "wall_mean_s": round(statistics.fmean(walls), 3),
            "wall_iqr_s": round(p75 - p25, 3),
            "llm_calls_mean": round(statistics.fmean(float(x["llm_calls"]) for x in items), 2),
            "elided_count": sum(1 for x in items if x["final_llm_call_elided"]),
            "escalated_count": sum(1 for x in items if x["escalated"]),
            "unnecessary_escalation_count": sum(1 for x in items if x["unnecessary_escalation"]),
            "false_pass_count": sum(1 for x in items if x["false_pass"]),
            "dirty_side_effects_count": sum(1 for x in items if x["dirty_side_effects"]),
            "duplicate_writes_prevented_sum": sum(int(x["duplicate_writes_prevented"]) for x in items),
            "folds_sum": sum(int(x["folds_performed"]) for x in items),
            "emergency_folds_sum": sum(int(x["emergency_folds_performed"]) for x in items),
            "spec_started_sum": sum(int(x["speculative_started"]) for x in items),
            "spec_adopted_sum": sum(int(x["speculative_adopted"]) for x in items),
            "spec_discarded_sum": sum(int(x["speculative_discarded"]) for x in items),
            "spec_skipped_sum": sum(int(x["speculative_skipped_not_critical"]) for x in items),
            "discarded_spec_cost_usd": round(disc_cost, 6),
            "cost_4way_shares": {
                "uncached_input": round(c_unc / denom, 4),
                "cache_write": round(c_cw / denom, 4),
                "cache_read": round(c_cr / denom, 4),
                "output": round(c_out / denom, 4),
                "discarded_spec_share": round(disc_cost / denom, 4),
            },
            "metric_stats": {
                k: {fk: (round(fv, 6) if isinstance(fv, float) else fv) for fk, fv in v.to_dict().items()}
                for k, v in mstats.items()
            },
        }
        # Attach bootstrap CIs against the natural block reference arm.
        ref_arm_map = {
            "B1a_T1_terra_cold": "B0_v04_baseline",
            "B1b_T1_luna_cold": "B0_v04_baseline",
            "B1c_T1_terra_warm": "B0_v04_baseline",
            "B3_T3_terra_spec": "A236_spec_off",
            "B6_T2_luna_fold": "fold_on_explicit",
            "C2_B1_T1_terra_cold": "B0_v04_baseline",
            "C2_B1b_T1_luna_cold": "B0_v04_baseline",
            "C2_B2_T3_terra_spec": "A236_spec_off",
            "H3_VH1_warm": "v04_terra",
        }
        ref_prof_map = {
            "B2_T2_escalation": "terra",
            "B4_T3_escalation": "luna",
            "C2_B4_T5_escalation": "terra",
        }
        ref_key = None
        if s["block"] in ref_arm_map and s["arm_id"] != ref_arm_map[s["block"]]:
            ref_key = f"{s['block']}|{s['workload_id']}|{ref_arm_map[s['block']]}|{s['model_profile']}|{s['cache_mode']}"
        elif s["block"] in ref_prof_map and s["model_profile"] != ref_prof_map[s["block"]]:
            ref_key = f"{s['block']}|{s['workload_id']}|{s['arm_id']}|{ref_prof_map[s['block']]}|{s['cache_mode']}"
        elif s["block"] in {"H3_VH1_cold", "H3_VH2_cold", "H3_VH3_cold"}:
            if s["arm_id"] == "v05_luna":
                ref_key = f"{s['block']}|{s['workload_id']}|v04_luna|luna|{s['cache_mode']}"
            elif s["arm_id"] in {"v05_terra", "v05_luna_to_terra"}:
                ref_key = f"{s['block']}|{s['workload_id']}|v04_terra|terra|{s['cache_mode']}"
        if ref_key and ref_key in groups:
            entry["vs_ref_bootstrap"] = _bootstrap_rel_delta(items, groups[ref_key])
        summary[gk] = entry
    return summary


def _write_csv(csv_path: Path, runs: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in runs:
            row = {k: r.get(k, "") for k in CSV_COLUMNS}
            writer.writerow(row)


def _save_phase_json(
    json_path: Path,
    csv_path: Path | None,
    *,
    phase: str,
    runs: list[dict[str, Any]],
    budget_stopped: bool = False,
) -> None:
    ledger = _load_spend_ledger()
    phase_spend = sum(float(r["cost_usd"]) for r in runs)
    cold_runs = [r for r in runs if r["cache_mode"] == "cold"]
    payload = {
        "phase": phase,
        "updated_at_utc": _utc_now_iso(),
        "total_runs": len(runs),
        "cold_runs": len(cold_runs),
        "cold_verified_runs": sum(1 for r in cold_runs if r["cold_verified"]),
        "phase_spend_usd": round(phase_spend, 6),
        "cumulative_v05_spend_usd": round(float(ledger.get("cumulative_spend_usd", 0.0)), 6),
        "hard_stop_usd": HARD_STOP_USD,
        "budget_stopped": budget_stopped,
        "holdout_module_imported": "benchmarks.v05_holdout_workloads" in sys.modules,
        "groups": _summarize_runs(runs),
        "runs": runs,
    }
    if phase == "cycle3_holdout" and FROZEN_CANDIDATE_PATH.is_file():
        frozen = json.loads(FROZEN_CANDIDATE_PATH.read_text(encoding="utf-8"))
        locked_at = str(frozen.get("locked_at_utc") or "")
        started_list = [str(r.get("started_at_utc") or "") for r in runs if r.get("started_at_utc")]
        min_started = min(started_list) if started_list else ""
        payload["frozen_locked_at_utc"] = locked_at
        payload["min_holdout_started_at_utc"] = min_started
        payload["holdout_lock_verified"] = bool(locked_at and min_started and locked_at < min_started)
    _atomic_write_json(json_path, payload)
    if csv_path is not None:
        _write_csv(csv_path, runs)


def _run_plan(
    plan: list[dict[str, Any]],
    *,
    phase: str,
    json_path: Path,
    csv_path: Path | None,
    resume: bool,
) -> None:
    _assert_holdout_sealed(phase)
    existing_runs: list[dict[str, Any]] = []
    if resume and json_path.is_file():
        existing_runs = list(json.loads(json_path.read_text(encoding="utf-8")).get("runs") or ())
    done_keys = {r["run_key"] for r in existing_runs}
    runs = list(existing_runs)
    budget_stopped = False

    print(
        f"[v05:{phase}] planned={len(plan)} already_done={len(done_keys)} "
        f"cum_spend=${float(_load_spend_ledger().get('cumulative_spend_usd', 0.0)):.4f} "
        f"cap=${HARD_STOP_USD:.2f}",
        flush=True,
    )

    for idx, item in enumerate(plan, start=1):
        run_key = (
            f"{phase}|{item['block']}|{item['workload_id']}|{item['arm_id']}|"
            f"{item['model_profile']}|{item['cache_mode']}|t{int(item['trial'])}"
        )
        if run_key in done_keys:
            continue

        cur_spend = float(_load_spend_ledger().get("cumulative_spend_usd", 0.0))
        est = EST_COST_USD[item["model_profile"]]
        if cur_spend + est > HARD_STOP_USD:
            print(
                f"[v05:{phase}] BUDGET STOP before {run_key}: "
                f"cur=${cur_spend:.4f} + est=${est:.3f} > cap=${HARD_STOP_USD:.2f}",
                flush=True,
            )
            budget_stopped = True
            break

        rec = execute_v05_run(item, phase=phase)
        runs.append(rec)
        done_keys.add(rec["run_key"])
        new_cum = _record_spend_ledger(rec)
        _save_phase_json(json_path, csv_path, phase=phase, runs=runs, budget_stopped=budget_stopped)

        print(
            f"[{idx}/{len(plan)}] {rec['block']} {rec['arm_id']} {rec['model_profile']} "
            f"{rec['cache_mode']} t{rec['trial']} | ok={rec['primary_correct']} "
            f"(sem={rec['semantic_success']} ev={rec['evidence_complete']}) "
            f"cold={rec['cold_verified']} wall={rec['wall_total_s']:.2f}s "
            f"calls={rec['llm_calls']} elided={rec['final_llm_call_elided']} "
            f"esc={rec['escalated']} spec={rec['speculative_started']}/{rec['speculative_adopted']}/{rec['speculative_discarded']} "
            f"cost=${rec['cost_usd']:.5f} (disc=${rec['discarded_speculative_cost_usd']:.5f}) "
            f"cum=${new_cum:.4f}"
            + (f" ERR={rec['error']}" if rec["error"] else ""),
            flush=True,
        )

    _save_phase_json(json_path, csv_path, phase=phase, runs=runs, budget_stopped=budget_stopped)
    _assert_holdout_sealed(phase)
    print(
        f"[v05:{phase}] DONE runs={len(runs)} "
        f"cum_spend=${float(_load_spend_ledger().get('cumulative_spend_usd', 0.0)):.6f} "
        f"budget_stopped={budget_stopped}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="STRATA-ReAct v0.5 Live Experiment Runner")
    parser.add_argument(
        "--phase",
        choices=("cycle1", "cycle2", "cycle3_holdout"),
        required=True,
    )
    parser.add_argument("--sanity", action="store_true", help="Run 4-trial live sanity check only.")
    parser.add_argument("--resume", action="store_true", help="Resume from saved phase JSON.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan & verify holdout seal.")
    parser.add_argument("--report", action="store_true", help="Recompute summary from saved JSON.")
    args = parser.parse_args(argv)

    if args.phase == "cycle1":
        _assert_holdout_sealed("cycle1")
        plan = build_cycle1_sanity_plan() if args.sanity else build_cycle1_plan()
        jpath = CYCLE1_SANITY_JSON_PATH if args.sanity else CYCLE1_JSON_PATH
        cpath = None if args.sanity else CYCLE1_CSV_PATH

        if args.dry_run:
            # Verify speculative factories & OutputContract builders without calling any LLM.
            with tempfile.TemporaryDirectory(prefix="strata_v05_dry_") as td:
                seen: set[str] = set()
                for it in plan:
                    wid = it["workload_id"]
                    if wid not in seen:
                        spec = build_v05_workload(wid, Path(td))
                        _ = _arm_kwargs_for(it["arm_id"], spec)
                        seen.add(wid)
            _assert_holdout_sealed("cycle1")
            blocks: dict[str, int] = {}
            for it in plan:
                blocks[it["block"]] = blocks.get(it["block"], 0) + 1
            print(f"[dry-run] phase=cycle1 sanity={args.sanity} total_runs={len(plan)}")
            for blk, cnt in blocks.items():
                print(f"  {blk}: {cnt}")
            print(f"  holdout_imported={('benchmarks.v05_holdout_workloads' in sys.modules)}")
            return 0

        if args.report:
            data = json.loads(jpath.read_text(encoding="utf-8"))
            _save_phase_json(
                jpath,
                cpath,
                phase="cycle1_sanity" if args.sanity else "cycle1",
                runs=list(data.get("runs") or ()),
                budget_stopped=bool(data.get("budget_stopped", False)),
            )
            print(f"[report] refreshed {jpath} ({len(data.get('runs') or ())} runs)")
            return 0

        _run_plan(
            plan,
            phase="cycle1_sanity" if args.sanity else "cycle1",
            json_path=jpath,
            csv_path=cpath,
            resume=args.resume,
        )
        return 0

    if args.phase == "cycle2":
        _assert_holdout_sealed("cycle2")
        plan = build_cycle2_t5_sanity_plan() if args.sanity else build_cycle2_plan()
        jpath = CYCLE2_T5_SANITY_JSON_PATH if args.sanity else CYCLE2_JSON_PATH
        cpath = None if args.sanity else CYCLE2_CSV_PATH

        if args.dry_run:
            with tempfile.TemporaryDirectory(prefix="strata_v05_c2dry_") as td:
                seen: set[str] = set()
                for it in plan:
                    wid = it["workload_id"]
                    if wid not in seen:
                        spec = build_v05_workload(wid, Path(td))
                        _ = _arm_kwargs_for(it["arm_id"], spec)
                        seen.add(wid)
            _assert_holdout_sealed("cycle2")
            blocks: dict[str, int] = {}
            for it in plan:
                blocks[it["block"]] = blocks.get(it["block"], 0) + 1
            print(f"[dry-run] phase=cycle2 sanity={args.sanity} total_runs={len(plan)}")
            for blk, cnt in blocks.items():
                print(f"  {blk}: {cnt}")
            print(f"  holdout_imported={('benchmarks.v05_holdout_workloads' in sys.modules)}")
            return 0

        if args.report:
            data = json.loads(jpath.read_text(encoding="utf-8"))
            _save_phase_json(
                jpath,
                cpath,
                phase="cycle2_sanity" if args.sanity else "cycle2",
                runs=list(data.get("runs") or ()),
                budget_stopped=bool(data.get("budget_stopped", False)),
            )
            print(f"[report] refreshed {jpath} ({len(data.get('runs') or ())} runs)")
            return 0

        _run_plan(
            plan,
            phase="cycle2_sanity" if args.sanity else "cycle2",
            json_path=jpath,
            csv_path=cpath,
            resume=args.resume,
        )
        return 0

    if args.phase == "cycle3_holdout":
        if not FROZEN_CANDIDATE_PATH.is_file():
            raise RuntimeError(
                f"HOLDOUT SEAL: {FROZEN_CANDIDATE_PATH} must exist before cycle3_holdout."
            )
        frozen = _verify_frozen_src_hashes()
        # Lazy import ONLY inside cycle3_holdout branch (after freeze verification):
        from benchmarks.v05_holdout_workloads import build_v05_holdout_workload

        plan = build_cycle3_holdout_plan()
        jpath = CYCLE3_JSON_PATH
        cpath = CYCLE3_CSV_PATH

        if args.dry_run:
            with tempfile.TemporaryDirectory(prefix="strata_v05_h3dry_") as td:
                seen: set[str] = set()
                for it in plan:
                    wid = it["workload_id"]
                    if wid not in seen:
                        spec = build_v05_holdout_workload(wid, Path(td))
                        _ = _arm_kwargs_for(it["arm_id"], spec)
                        seen.add(wid)
            blocks: dict[str, int] = {}
            for it in plan:
                blocks[it["block"]] = blocks.get(it["block"], 0) + 1
            print(f"[dry-run] phase=cycle3_holdout total_runs={len(plan)} locked_at={frozen['locked_at_utc']}")
            for blk, cnt in blocks.items():
                print(f"  {blk}: {cnt}")
            print("  src_sha256_verified=True")
            return 0

        if args.report:
            data = json.loads(jpath.read_text(encoding="utf-8"))
            _save_phase_json(
                jpath,
                cpath,
                phase="cycle3_holdout",
                runs=list(data.get("runs") or ()),
                budget_stopped=bool(data.get("budget_stopped", False)),
            )
            print(f"[report] refreshed {jpath} ({len(data.get('runs') or ())} runs)")
            return 0

        _run_plan(
            plan,
            phase="cycle3_holdout",
            json_path=jpath,
            csv_path=cpath,
            resume=args.resume,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
