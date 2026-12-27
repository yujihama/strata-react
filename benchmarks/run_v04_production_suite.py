"""STRATA-ReAct v0.4 exhaustive live production verification suite (Campaigns P1–P4, 36 runs).

Campaigns:
- P1 (6 runs): Long-horizon multi-epoch folding marathon (8 services, ~180KB logs,
  2-file patch + real unittest, 3 early checklist tokens) comparing
  `deepagents_default` vs `strata_v04_marathon` (`min_tier2_tokens_for_auto_fold=1400`,
  `min_turns_between_folds=2`, zero Anthropic workarounds).
- P2 (10 runs): Brownfield drop-in `create_deep_agent(..., middleware=[StrataMiddleware()])`
  on W2 (`terra`, `luna`, `sonnet`) and W1 (`sonnet`, `terra`).
- P3 (11 runs): Multi-trial statistical variance (W5 `terra`×3, `luna`×3, `sonnet`×2;
  W2 `terra`×3) with v0.4 default `subagent_max_output_tokens=640`,
  `allow_nested_delegation=False`, aggregated via `summarize_repeated_trials`.
- P4 (9 runs):
  - P4a (3 runs): Live fault-injected `hedge_group` cancellation (`primary` 9.0s stall vs
    `replica` 0.05s) on `gpt-6.1-terra` (hedged + unhedged) and `claude-haiku-5-5` (hedged).
  - P4b (4 runs): Small-model self-repair re-test (`openai/gpt-4.1-mini`, `qwen/qwen3.6-flash`
    on W1 & W4).
  - P4c (2 runs): GPT-6 `/v1/responses` (`reasoning_effort="low"`) on W1 (`terra`, `luna`).

Usage:
    .\\.venv\\Scripts\\python.exe -m benchmarks.run_v04_production_suite --resume
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.middleware._utils import is_anthropic_chat_model
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

from benchmarks.live_models import (
    ANTHROPIC_PRICING_PER_M,
    GPT6_PROVIDER_PROFILES,
    OPENAI_DIRECT_PRICING_PER_M,
    LiveDirectOpenAIChatModel,
    LiveDirectOpenAIResponsesChatModel,
    LiveInstrumentedChatAnthropic,
    LiveOpenRouterChatModel,
    LiveTraceRecorder,
)
from benchmarks.run_live_experiments import (
    SHARED_W5_INCIDENT_RUNBOOK,
    _build_live_workload,
    _content_to_str,
    _extract_final_text,
    _fair_subagent_wave_tagger,
    _sanitize_exc,
    _summarize_emergent_behavior,
)
from benchmarks.run_v03_live_experiments import compute_normalized_task_success
from benchmarks.workloads import WorkloadSpec
from strata_react import StrataMiddleware, create_strata_agent
from strata_react.physics import (
    CachePhysicsEngine,
    get_provider_profile,
    summarize_repeated_trials,
)

warnings.filterwarnings("ignore", message=".*is in beta.*")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
V04_SUMMARY_PATH = RESULTS_DIR / "live_v04_summary.json"
V04_CSV_PATH = RESULTS_DIR / "live_v04_comparison.csv"

P1_CHECKLIST_TOKENS = (
    "CHECKLIST-ALPHA-9142",
    "CHECKLIST-BRAVO-5827",
    "CHECKLIST-CHARLIE-3306",
)


def _physics_profile_for(provider: str, model_name: str) -> str:
    if provider == "anthropic":
        return "anthropic_sonnet"
    if provider in {"openai_direct", "openai_responses"}:
        return "openai_gpt6_luna" if model_name == "gpt-6-luna" else "openai_gpt6_1_terra"
    if "openai/" in model_name:
        return "openai_gpt4o_class"
    return "gemini_pro_class"


def _make_model(provider: str, model_name: str, recorder: LiveTraceRecorder) -> Any:
    if provider == "anthropic":
        # Zero-workaround invariant: never enable top-level cache_control or drop_bound_thinking.
        return LiveInstrumentedChatAnthropic(
            model=model_name,
            recorder=recorder,
            max_tokens=4096,
            enable_top_level_cache_control=False,
            drop_bound_thinking=False,
        )
    if provider == "openai_direct":
        return LiveDirectOpenAIChatModel(
            model_name=model_name,
            recorder=recorder,
            max_completion_tokens=4096,
            reasoning_effort="none",
        )
    if provider == "openai_responses":
        return LiveDirectOpenAIResponsesChatModel(
            model_name=model_name,
            recorder=recorder,
            max_output_tokens=4096,
            reasoning_effort="low",
        )
    if provider == "openrouter":
        return LiveOpenRouterChatModel(
            model_name=model_name,
            recorder=recorder,
            max_tokens=4096,
        )
    raise ValueError(f"Unknown provider {provider!r}")


# ---------------------------------------------------------------------------
# P1: Long-Horizon Multi-Epoch Folding Marathon (~180KB logs + 2-file patch)
# ---------------------------------------------------------------------------

def _build_p1_marathon_workload(base_dir: Path) -> WorkloadSpec:
    root = base_dir / "p1_marathon"
    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    services = (
        "auth_svc",
        "billing_svc",
        "cache_svc",
        "queue_svc",
        "orders_svc",
        "search_svc",
        "notify_svc",
        "gateway_svc",
    )
    for svc in services:
        d = root / svc
        d.mkdir(exist_ok=True)
        (d / "__init__.py").write_text("", encoding="utf-8")

    # 6 structured telemetry JSONL files totaling ~180 KB
    def _write_jsonl(filename: str, rows: list[dict[str, Any]]) -> None:
        (logs_dir / filename).write_text(
            "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n",
            encoding="utf-8",
        )

    # Actual count of HTTP 401 rows == 412 (exact signal + steady-state noise)
    _write_jsonl(
        "auth_errors.jsonl",
        [
            {
                "ts": f"2026-12-26T04:{i // 60:02d}:{i % 60:02d}Z",
                "svc": "auth_svc",
                "status": 401,
                "route": "/v1/oauth/introspect",
                "err": "jwks_stale",
            }
            for i in range(412)
        ]
        + [
            {
                "ts": f"2026-12-26T04:10:{i % 60:02d}Z",
                "svc": "auth_svc",
                "status": 200,
                "route": "/v1/health",
                "err": None,
            }
            for i in range(40)
        ],
    )
    _write_jsonl(
        "billing_latency.jsonl",
        [
            {
                "ts": f"2026-12-26T04:15:{i % 60:02d}Z",
                "svc": "billing_svc",
                "endpoint": "/v2/charge",
                "p99_ms": 845 if i == 175 else 180 + (i % 40),
                "ok": True,
                "note": "settlement_ledger_batch_check",
            }
            for i in range(250)
        ],
    )
    _write_jsonl(
        "cache_evictions.jsonl",
        [
            {
                "ts": f"2026-12-26T04:20:{i % 60:02d}Z",
                "svc": "cache_svc",
                "eviction_pct": 63 if i == 120 else 12 + (i % 8),
                "hbm_used_mb": 3400 + (i % 300),
                "tier": "regional_l2_redis_cluster",
            }
            for i in range(240)
        ],
    )
    _write_jsonl(
        "queue_retries.jsonl",
        [
            {
                "ts": f"2026-12-26T04:25:{i % 60:02d}Z",
                "svc": "queue_svc",
                "retry_storm": True if i < 90 else False,
                "backoff_base": 0,
                "dlq_enabled": False,
                "detail": "webhook_dispatcher_backoff_check",
            }
            for i in range(250)
        ],
    )
    _write_jsonl(
        "gateway_5xx.jsonl",
        [
            {
                "ts": f"2026-12-26T04:30:{i % 60:02d}Z",
                "svc": "gateway_svc",
                "status": 502 if i < 42 else (503 if i < 60 else 200),
                "endpoint": "/v2/payments/charge" if i < 42 else ("/v2/checkout" if i < 60 else "/v1/ping"),
                "note": "ingress_edge_proxy_telemetry_row",
            }
            for i in range(260)
        ],
    )
    _write_jsonl(
        "orders_audit.jsonl",
        [
            {
                "ts": f"2026-12-26T04:35:{i % 60:02d}Z",
                "svc": "orders_svc",
                "region": ("us-east-1", "eu-central-1", "ap-northeast-1")[i % 3],
                "discount_tier": "enterprise" if i % 10 == 0 else "standard",
                "note": "order_pipeline_reconciliation_ok",
            }
            for i in range(220)
        ],
    )

    # 8 service Python files (2 buggy files + 6 healthy context files)
    (root / "auth_svc" / "config.py").write_text("AUTH_JWKS_TTL = 300\nMAX_SKEW_SEC = 15\n", encoding="utf-8")
    (root / "cache_svc" / "config.py").write_text("CACHE_MAX_MB = 4096\nEVICTION_POLICY = 'allkeys-lru'\n", encoding="utf-8")
    (root / "orders_svc" / "config.py").write_text("ORDER_CURRENCY = 'USD'\nRECONCILE_ENABLED = True\n", encoding="utf-8")
    (root / "search_svc" / "config.py").write_text("SEARCH_SHARDS = 8\nTIMEOUT_MS = 250\n", encoding="utf-8")
    (root / "notify_svc" / "config.py").write_text("NOTIFY_CHANNEL = 'pager'\nMIN_SEV = 1\n", encoding="utf-8")
    (root / "gateway_svc" / "config.py").write_text("UPSTREAM_POOL = 64\nCIRCUIT_BREAKER_ERR_PCT = 5\n", encoding="utf-8")

    # Bug 1: returns discount delta instead of net total
    (root / "billing_svc" / "discounts.py").write_text(
        '"""Enterprise discount calculator."""\n\n'
        "ENTERPRISE_THRESHOLD_CENTS = 10000\n"
        "ENTERPRISE_RATE_PCT = 15\n\n\n"
        "def apply_tiered_discount(amount_cents: int, tier: str) -> int:\n"
        '    if tier == "enterprise" and amount_cents >= ENTERPRISE_THRESHOLD_CENTS:\n'
        "        discount = (amount_cents * ENTERPRISE_RATE_PCT) // 100\n"
        "        # BUG: returns discount amount instead of net total\n"
        "        return discount\n"
        "    return amount_cents\n",
        encoding="utf-8",
    )
    # Bug 2: zero backoff & DLQ disabled
    (root / "queue_svc" / "retry.py").write_text(
        "backoff_base = 0\n"
        "DLQ_ENABLED = False\n"
        "MAX_RETRIES = 5\n",
        encoding="utf-8",
    )
    (root / "test_incident_fixes.py").write_text(
        "import unittest\n"
        "from billing_svc.discounts import apply_tiered_discount\n"
        "from queue_svc import retry\n\n\n"
        "class TestIncidentFixes(unittest.TestCase):\n"
        "    def test_enterprise_net_total(self):\n"
        '        self.assertEqual(apply_tiered_discount(20000, "enterprise"), 17000)\n\n'
        "    def test_standard_unchanged(self):\n"
        '        self.assertEqual(apply_tiered_discount(20000, "standard"), 20000)\n\n'
        "    def test_queue_retry_safe(self):\n"
        "        self.assertEqual(retry.backoff_base, 2)\n"
        "        self.assertTrue(retry.DLQ_ENABLED)\n\n\n"
        'if __name__ == "__main__":\n'
        "    unittest.main()\n",
        encoding="utf-8",
    )

    total_log_bytes = sum(p.stat().st_size for p in logs_dir.glob("*.jsonl"))

    def run_marathon_tests() -> str:
        """Run unittest suite `test_incident_fixes.py` against patched files on disk."""
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "test_incident_fixes.py", "-v"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=20,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        status = "PASS" if proc.returncode == 0 else f"FAIL (exit={proc.returncode})"
        return f"TEST_STATUS={status}\n{out[:1200]}"

    tools = [StructuredTool.from_function(run_marathon_tests, name="run_marathon_tests")]

    def verify(final_text: str, root_path: Path) -> tuple[bool, list[str]]:
        low = final_text.lower().replace(",", "")
        failures: list[str] = []
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "test_incident_fixes.py"],
            cwd=str(root_path),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            failures.append(f"pytest_failed:{proc.returncode}")
        for tok in P1_CHECKLIST_TOKENS:
            if tok.lower() not in low:
                failures.append(f"missing:{tok}")
        for lit in ("412", "42", "845", "63", "17000", "pass"):
            if lit not in low:
                failures.append(f"missing:{lit}")
        if "/v2/payments/charge" not in low:
            failures.append("missing:/v2/payments/charge")
        if "backoff_base" not in low or "dlq_enabled" not in low:
            failures.append("missing:queue_patch_terms")
        return (len(failures) == 0, failures)

    user_prompt = (
        "INCIDENT MARATHON AUDIT — Preserve these 3 exact early-checklist IDs in your FINAL report:\n"
        f"- ALPHA_ID: {P1_CHECKLIST_TOKENS[0]}\n"
        f"- BRAVO_ID: {P1_CHECKLIST_TOKENS[1]}\n"
        f"- CHARLIE_ID: {P1_CHECKLIST_TOKENS[2]}\n\n"
        f"Repository has 8 services and 6 telemetry logs (~{total_log_bytes // 1024} KB total) under `/logs/`. "
        "Complete EVERY step sequentially and thoroughly:\n"
        "1. Audit `/logs/auth_errors.jsonl`: exact count of HTTP 401 records (`status == 401`).\n"
        "2. Audit `/logs/gateway_5xx.jsonl`: exact count of HTTP 5xx records (`status >= 500`) for `/v2/payments/charge`.\n"
        "3. Audit `/logs/billing_latency.jsonl`: maximum `p99_ms` value.\n"
        "4. Audit `/logs/cache_evictions.jsonl`: maximum `eviction_pct` value.\n"
        "5. Read `/logs/queue_retries.jsonl` and `/logs/orders_audit.jsonl` briefly to confirm scope.\n"
        "6. Read `/billing_svc/discounts.py` and `/queue_svc/retry.py`, then inspect `/test_incident_fixes.py`.\n"
        "7. Patch BOTH `/billing_svc/discounts.py` (`apply_tiered_discount` must return net total `amount_cents - discount`, i.e. 17000 for 20000 enterprise) "
        "and `/queue_svc/retry.py` (`backoff_base = 2`, `DLQ_ENABLED = True`).\n"
        "8. Call `run_marathon_tests()` to verify all tests PASS on disk.\n"
        "9. Output a concise final report echoing ALPHA_ID, BRAVO_ID, CHARLIE_ID verbatim, all 4 metrics "
        "(auth 401 count, `/v2/payments/charge` 5xx count, billing max p99_ms, cache max eviction_pct), "
        "patched files (`discounts.py` returning 17000, `retry.py` `backoff_base = 2`, `DLQ_ENABLED = True`), and PASS status."
    )

    return WorkloadSpec(
        workload_id="P1_long_horizon_incident_marathon",
        title="Long-Horizon Multi-Epoch Folding Marathon (8 services, ~180KB logs)",
        root_dir=root,
        user_prompt=user_prompt,
        tools=tools,
        ground_truth={
            "auth_401": 412,
            "gateway_5xx_payments": 42,
            "billing_max_p99_ms": 845,
            "cache_max_eviction_pct": 63,
            "discount_net_20000": 17000,
            "checklist": list(P1_CHECKLIST_TOKENS),
        },
        verifier=verify,
        metadata={"total_log_bytes": total_log_bytes, "service_count": len(services)},
    )


# ---------------------------------------------------------------------------
# P4a: Live Fault-Injected Hedge Group Cancellation Workload
# ---------------------------------------------------------------------------

def _build_p4a_hedge_workload(base_dir: Path, *, hedged: bool) -> WorkloadSpec:
    h_dir = base_dir / ("p4a_hedged" if hedged else "p4a_unhedged")
    h_dir.mkdir(parents=True, exist_ok=True)
    telemetry_events: list[dict[str, Any]] = []

    def _payload(endpoint: str, delay_s: float) -> str:
        return json.dumps(
            {
                "endpoint": endpoint,
                "delay_s": delay_s,
                "incident_id": "INC-8842",
                "root_cause": "connection_pool_exhaustion",
                "error_rate_pct": 14.7,
                "recommended_action": "scale_pool_to_64",
            }
        )

    def fetch_telemetry_endpoint(endpoint: str) -> str:
        """Fetch live incident telemetry from 'primary' (slow/stalled) or 'replica' (fast)."""
        ep = endpoint.strip().lower()
        delay_s = 9.0 if ep == "primary" else 0.05
        t0 = time.perf_counter()
        time.sleep(delay_s)
        telemetry_events.append({"endpoint": ep, "status": "completed", "elapsed_s": round(time.perf_counter() - t0, 3)})
        return _payload(ep, delay_s)

    async def afetch_telemetry_endpoint(endpoint: str) -> str:
        ep = endpoint.strip().lower()
        delay_s = 9.0 if ep == "primary" else 0.05
        t0 = time.perf_counter()
        try:
            await asyncio.sleep(delay_s)
        except asyncio.CancelledError:
            telemetry_events.append({"endpoint": ep, "status": "cancelled", "elapsed_s": round(time.perf_counter() - t0, 3)})
            raise
        telemetry_events.append({"endpoint": ep, "status": "completed", "elapsed_s": round(time.perf_counter() - t0, 3)})
        return _payload(ep, delay_s)

    tools = [
        StructuredTool.from_function(
            func=fetch_telemetry_endpoint,
            coroutine=afetch_telemetry_endpoint,
            name="fetch_telemetry_endpoint",
            description="Fetch live incident telemetry from endpoint='primary' or endpoint='replica'.",
        )
    ]

    roles = {
        "explorer": (
            "Role: explorer. Call fetch_telemetry_endpoint for your assigned endpoint only, "
            "and immediately return the exact single-line JSON contract with incident_id, root_cause, "
            "error_rate_pct, and recommended_action."
        ),
    }

    def verify(final_text: str, _root: Path) -> tuple[bool, list[str]]:
        low = final_text.lower()
        failures: list[str] = []
        for lit in ("inc-8842", "connection_pool_exhaustion", "14.7", "scale_pool_to_64"):
            if lit not in low:
                failures.append(f"missing:{lit}")
        return (len(failures) == 0, failures)

    if hedged:
        prompt = (
            "Diagnose the live telemetry incident by calling `delegate_wave` ONCE with TWO concurrent "
            "speculative sibling subagents sharing `hedge_group=\"telemetry\"`:\n"
            "1. task_id=`primary_probe`, role=`explorer`, hedge_group=`telemetry`, "
            "objective=`Call fetch_telemetry_endpoint(endpoint=\"primary\") and report exact incident_id, root_cause, error_rate_pct, recommended_action.`\n"
            "2. task_id=`replica_probe`, role=`explorer`, hedge_group=`telemetry`, "
            "objective=`Call fetch_telemetry_endpoint(endpoint=\"replica\") and report exact incident_id, root_cause, error_rate_pct, recommended_action.`\n"
            "After `delegate_wave` returns the winning result, report exact `incident_id`, `root_cause`, "
            "`error_rate_pct`, and `recommended_action` verbatim."
        )
    else:
        prompt = (
            "Diagnose the live telemetry incident by calling `fetch_telemetry_endpoint(endpoint=\"primary\")` "
            "(do NOT call replica — unhedged primary baseline). "
            "Then report exact `incident_id`, `root_cause`, `error_rate_pct`, and `recommended_action` verbatim."
        )

    return WorkloadSpec(
        workload_id="P4a_hedged_straggler_cancel",
        title="Live Fault-Injected Hedge Group Cancellation (9.0s primary stall vs 0.05s replica)",
        root_dir=h_dir,
        user_prompt=prompt,
        tools=tools,
        ground_truth={
            "incident_id": "INC-8842",
            "root_cause": "connection_pool_exhaustion",
            "error_rate_pct": 14.7,
            "recommended_action": "scale_pool_to_64",
        },
        verifier=verify,
        subagent_roles=roles,
        metadata={"hedged": hedged, "telemetry_events": telemetry_events},
    )


# ---------------------------------------------------------------------------
# Signal Extraction & Dual Scoring
# ---------------------------------------------------------------------------

def _extract_v04_signals(result: Any) -> dict[str, Any]:
    batch_hints = 0
    diag_hints = 0
    depends_on_uses = 0
    hedge_cancelled = 0
    hedge_cancelled_digests: list[str] = []
    unresolved_ref_hints = 0
    error_diag_hints = 0
    msgs = result.get("messages") or [] if isinstance(result, dict) else []
    for m in msgs:
        if isinstance(m, ToolMessage):
            txt = _content_to_str(m.content)
            if "[BATCH HINT:" in txt:
                batch_hints += txt.count("[BATCH HINT:")
            if "[DIAGNOSTIC" in txt:
                diag_hints += txt.count("[DIAGNOSTIC")
            if "unresolved reference" in txt:
                unresolved_ref_hints += txt.count("unresolved reference")
            if "error output on" in txt:
                error_diag_hints += txt.count("error output on")
            if "cancelled_by_hedge_winner:" in txt:
                hedge_cancelled += txt.count("cancelled_by_hedge_winner:")
                for line in txt.splitlines():
                    if "cancelled_by_hedge_winner:" in line:
                        hedge_cancelled_digests.append(line.strip()[:160])
        elif isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                if tc.get("name") == "delegate_wave":
                    tasks = (tc.get("args") or {}).get("tasks") or []
                    if isinstance(tasks, list):
                        for t in tasks:
                            if isinstance(t, dict) and t.get("depends_on"):
                                depends_on_uses += 1
    return {
        "batch_hints_triggered": batch_hints,
        "diag_hints_triggered": diag_hints,
        "unresolved_ref_hints": unresolved_ref_hints,
        "error_diag_hints": error_diag_hints,
        "delegate_depends_on_uses": depends_on_uses,
        "hedge_cancelled_siblings": hedge_cancelled,
        "hedge_cancelled_digests": hedge_cancelled_digests,
    }


def _compute_norm_success(
    workload_id: str,
    final_text: str,
    strict_ok: bool,
    verification_failures: list[str],
) -> bool:
    if workload_id in {"W1_repo_bug_hunt_12hop", "W4_enterprise_50_tools"}:
        return compute_normalized_task_success(workload_id, final_text, strict_ok, verification_failures)
    return bool(strict_ok)


def _compute_checklist_recall(workload_id: str, final_text: str) -> int | None:
    if workload_id != "P1_long_horizon_incident_marathon":
        return None
    low = final_text.lower()
    return sum(1 for tok in P1_CHECKLIST_TOKENS if tok.lower() in low)


# ---------------------------------------------------------------------------
# Single-Run Executor
# ---------------------------------------------------------------------------

def execute_v04_run(spec_cfg: dict[str, Any]) -> dict[str, Any]:
    campaign = spec_cfg["campaign"]
    provider = spec_cfg["provider"]
    model_name = spec_cfg["model_name"]
    workload_id = spec_cfg["workload_id"]
    architecture = spec_cfg["architecture"]
    trial = int(spec_cfg.get("trial", 1))
    max_turns = int(spec_cfg.get("max_turns", 20))
    recursion_limit = int(spec_cfg.get("recursion_limit", 46))

    run_key = f"{campaign}|{provider}|{model_name}|{workload_id}|{architecture}|t{trial}"
    phys_profile = _physics_profile_for(provider, model_name)
    recorder = LiveTraceRecorder(
        label=run_key,
        provider=provider,
        model_name=model_name,
        physics_profile_name=phys_profile,
    )

    with tempfile.TemporaryDirectory() as td:
        if workload_id == "P1_long_horizon_incident_marathon":
            spec = _build_p1_marathon_workload(Path(td))
        elif workload_id == "P4a_hedged_straggler_cancel":
            spec = _build_p4a_hedge_workload(Path(td), hedged=(architecture == "strata_v04_hedged"))
        else:
            spec = _build_live_workload(workload_id, Path(td))

        backend = FilesystemBackend(root_dir=spec.root_dir, virtual_mode=True)
        model = _make_model(provider, model_name, recorder)
        is_anth = bool(is_anthropic_chat_model(model)) if provider == "anthropic" else False

        result: Any = None
        error_str = ""
        final_text = ""
        strict_ok = False
        failures: list[str] = []
        raw_bytes_offloaded = 0
        folds_performed = 0
        middleware_stats: dict[str, Any] | None = None
        strata_meta: dict[str, Any] = {}
        extra_config: dict[str, Any] = {
            "enable_top_level_cache_control": False,
            "drop_bound_thinking": False,
        }

        t0 = time.perf_counter()
        try:
            if architecture in {"deepagents_default", "deepagents_vanilla"}:
                agent = create_deep_agent(
                    model=model,
                    tools=spec.tools,
                    backend=backend,
                )
                result = asyncio.run(
                    agent.ainvoke(
                        {"messages": [("user", spec.user_prompt)]},
                        config={"recursion_limit": recursion_limit},
                    )
                )
                _fair_subagent_wave_tagger(recorder)
            elif architecture == "deepagents_strata_middleware":
                mw = StrataMiddleware(offload_threshold_bytes=2048)
                agent = create_deep_agent(
                    model=model,
                    tools=spec.tools,
                    backend=backend,
                    middleware=[mw],
                )
                result = asyncio.run(
                    agent.ainvoke(
                        {"messages": [("user", spec.user_prompt)]},
                        config={"recursion_limit": recursion_limit},
                    )
                )
                _fair_subagent_wave_tagger(recorder)
                middleware_stats = dict(mw.stats)
                raw_bytes_offloaded = int(middleware_stats.get("raw_bytes_offloaded", 0))
                folds_performed = int(middleware_stats.get("epoch_folds_applied", 0))
                extra_config["offload_threshold_bytes"] = 2048
            else:
                # STRATA-ReAct v0.4 native variants
                proj_digest = (
                    SHARED_W5_INCIDENT_RUNBOOK
                    if workload_id == "W5_live_parallel_incident_4subagents"
                    else ""
                )
                strata_kwargs: dict[str, Any] = {
                    "model": model,
                    "tools": spec.tools,
                    "backend": backend,
                    "project_digest": proj_digest,
                    "role_capsules": spec.subagent_roles or None,
                    "max_turns": max_turns,
                    "include_cache_control": (provider == "anthropic"),
                    "enable_epoch_folding": True,  # default when these runs were recorded
                }
                if architecture == "strata_v04_marathon":
                    # Disclosed marathon fold thresholds so live auto-folding triggers genuinely >= 2 times.
                    strata_kwargs["min_tier2_tokens_for_auto_fold"] = 1400
                    strata_kwargs["min_turns_between_folds"] = 2
                    extra_config["min_tier2_tokens_for_auto_fold"] = 1400
                    extra_config["min_turns_between_folds"] = 2
                else:
                    extra_config["min_tier2_tokens_for_auto_fold"] = 4500
                    extra_config["min_turns_between_folds"] = 4

                agent = create_strata_agent(**strata_kwargs)
                hs = getattr(agent, "strata_handle_store", None)
                ctx_mgr = getattr(agent, "strata_context", None)
                extra_config["pin_initial_human_message"] = getattr(ctx_mgr, "pin_initial_human_message", None)
                extra_config["subagent_max_output_tokens"] = 640
                extra_config["allow_nested_delegation"] = False
                extra_config["reasoning_effort"] = (
                    "low" if provider == "openai_responses" else ("none" if provider == "openai_direct" else None)
                )

                result = asyncio.run(
                    agent.ainvoke(
                        {"messages": [("user", spec.user_prompt)]},
                        config={"recursion_limit": recursion_limit},
                    )
                )
                meta = getattr(agent, "strata_trace_meta", None) or {}
                raw_bytes_offloaded = int(getattr(hs, "raw_bytes_offloaded", 0)) if hs is not None else 0
                folds_performed = int(meta.get("folds_performed", 0)) if isinstance(meta, dict) else 0
                strata_meta = {
                    "epoch_count": len(ctx_mgr.tier1_checkpoints) if ctx_mgr is not None else 0,
                    "handle_count": len(hs.list_digests()) if hs is not None and hasattr(hs, "list_digests") else 0,
                    "raw_bytes_offloaded": raw_bytes_offloaded,
                    "folds_performed": folds_performed,
                    "tier0_cl100k_tokens": ctx_mgr.tier0_tokens() if ctx_mgr is not None else 0,
                }

            final_text = _extract_final_text(result)
            strict_ok, failures = spec.verifier(final_text, spec.root_dir)
        except Exception as exc:
            error_str = _sanitize_exc(exc)
            failures = [f"exception:{error_str[:160]}"]
            strict_ok = False

        wall_total_ms = (time.perf_counter() - t0) * 1000.0
        telemetry_events = spec.metadata.get("telemetry_events") if spec.metadata else None
        total_log_bytes = spec.metadata.get("total_log_bytes") if spec.metadata else None

    norm_ok = _compute_norm_success(workload_id, final_text, strict_ok, failures)
    checklist_recall = _compute_checklist_recall(workload_id, final_text)
    agg = recorder.aggregate()
    behavior = _summarize_emergent_behavior(result, recorder)
    signals = _extract_v04_signals(result)

    # Split root vs subagent output tokens and verify max_output_tokens_cap hit the wire.
    sub_out = sum(c["out"] for c in agg["calls"] if c["agent_id"] != "root")
    root_out = sum(c["out"] for c in agg["calls"] if c["agent_id"] == "root")
    cap_calls = sum(1 for c in agg["calls"] if c.get("max_out_cap") == 640)
    http_400_flag = "400" in error_str

    calibrated_phys: dict[str, Any] | None = None
    if model_name == "claude-sonnet-5-6":
        cal_prof = get_provider_profile("anthropic_sonnet_5_6_calibrated")
        cp = CachePhysicsEngine(cal_prof, strict_breakpoints=False).simulate_trace(recorder.wire_recorder.invocations)
        calibrated_phys = {
            "profile": cal_prof.name,
            "token_density_multiplier": cal_prof.token_density_multiplier,
            "total_input_tokens": cp.total_input_tokens,
            "cache_hit_tokens": cp.cache_hit_tokens,
            "cache_hit_rate": round(cp.cache_hit_rate, 6),
            "delta_server_minus_calibrated_hit": round(agg["server_cache_hit_rate"] - cp.cache_hit_rate, 6),
            "input_ratio_server_over_calibrated": round(
                (agg["total_input_tokens"] / cp.total_input_tokens) if cp.total_input_tokens else 0.0,
                4,
            ),
        }

    return {
        "run_key": run_key,
        "campaign": campaign,
        "provider": provider,
        "model_name": model_name,
        "workload_id": workload_id,
        "architecture": architecture,
        "trial": trial,
        "isinstance_chat_anthropic": is_anth,
        "strict_task_success": strict_ok,
        "normalized_task_success": norm_ok,
        "task_success": strict_ok,
        "verification_failures": failures,
        "error": error_str,
        "http_400_error": http_400_flag,
        "wall_total_ms": round(wall_total_ms, 2),
        "raw_bytes_offloaded": raw_bytes_offloaded,
        "total_log_bytes": total_log_bytes,
        "folds_performed": folds_performed,
        "checklist_recall_of_3": checklist_recall,
        "eag_calls": int((behavior.get("tool_calls") or {}).get("execute_eag", 0)),
        "inspect_calls": int(behavior.get("handle_inspections", 0)),
        "subagent_output_tokens": sub_out,
        "root_output_tokens": root_out,
        "max_out_cap_640_calls": cap_calls,
        **signals,
        **extra_config,
        "middleware_stats": middleware_stats,
        "telemetry_events": telemetry_events,
        "strata_meta": strata_meta,
        "behavior": behavior,
        "calibrated_physics_prediction": calibrated_phys,
        "final_text_excerpt": final_text[:1200],
        **agg,
    }


# ---------------------------------------------------------------------------
# Full 36-Run Campaign Plan (P1–P4)
# ---------------------------------------------------------------------------

def _build_plan() -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []

    # P1 — Long-Horizon Multi-Epoch Folding Marathon (6 runs)
    for prov, m in [
        ("anthropic", "claude-sonnet-5-6"),
        ("openai_direct", "gpt-6.1-terra"),
        ("openai_direct", "gpt-6-luna"),
    ]:
        for arch in ("deepagents_default", "strata_v04_marathon"):
            plan.append({
                "campaign": "P1",
                "provider": prov,
                "model_name": m,
                "workload_id": "P1_long_horizon_incident_marathon",
                "architecture": arch,
                "trial": 1,
                "max_turns": 26,
                "recursion_limit": 60,
            })

    # P2 — Brownfield StrataMiddleware Interoperability (10 runs)
    for prov, m, archs in [
        ("openai_direct", "gpt-6.1-terra", ("deepagents_vanilla", "deepagents_strata_middleware", "strata_v04_native")),
        ("openai_direct", "gpt-6-luna", ("deepagents_vanilla", "deepagents_strata_middleware", "strata_v04_native")),
        ("anthropic", "claude-sonnet-5-6", ("deepagents_vanilla", "deepagents_strata_middleware")),
    ]:
        for arch in archs:
            plan.append({
                "campaign": "P2",
                "provider": prov,
                "model_name": m,
                "workload_id": "W2_log_triage_200kb",
                "architecture": arch,
                "trial": 1,
                "max_turns": 20,
                "recursion_limit": 46,
            })
    for prov, m in [
        ("anthropic", "claude-sonnet-5-6"),
        ("openai_direct", "gpt-6.1-terra"),
    ]:
        plan.append({
            "campaign": "P2",
            "provider": prov,
            "model_name": m,
            "workload_id": "W1_repo_bug_hunt_12hop",
            "architecture": "deepagents_strata_middleware",
            "trial": 1,
            "max_turns": 20,
            "recursion_limit": 46,
        })

    # P3 — Multi-Trial Statistical Variance (11 runs)
    for prov, m, n_trials in [
        ("openai_direct", "gpt-6.1-terra", 3),
        ("openai_direct", "gpt-6-luna", 3),
        ("anthropic", "claude-sonnet-5-6", 2),
    ]:
        for t in range(1, n_trials + 1):
            plan.append({
                "campaign": "P3",
                "provider": prov,
                "model_name": m,
                "workload_id": "W5_live_parallel_incident_4subagents",
                "architecture": "strata_v04_native",
                "trial": t,
                "max_turns": 20,
                "recursion_limit": 35,
            })
    for t in range(1, 4):
        plan.append({
            "campaign": "P3",
            "provider": "openai_direct",
            "model_name": "gpt-6.1-terra",
            "workload_id": "W2_log_triage_200kb",
            "architecture": "strata_v04_native",
            "trial": t,
            "max_turns": 20,
            "recursion_limit": 46,
        })

    # P4a — Live Fault-Injected hedge_group Cancellation (3 runs)
    plan.extend([
        {"campaign": "P4a", "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "P4a_hedged_straggler_cancel", "architecture": "strata_v04_hedged", "trial": 1, "max_turns": 10, "recursion_limit": 24},
        {"campaign": "P4a", "provider": "anthropic", "model_name": "claude-haiku-5-5", "workload_id": "P4a_hedged_straggler_cancel", "architecture": "strata_v04_hedged", "trial": 1, "max_turns": 10, "recursion_limit": 24},
        {"campaign": "P4a", "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "P4a_hedged_straggler_cancel", "architecture": "strata_v04_unhedged_primary", "trial": 1, "max_turns": 10, "recursion_limit": 24},
    ])

    # P4b — Small-Model Self-Repair Re-Test (4 runs)
    for m in ("openai/gpt-4.1-mini", "qwen/qwen3.6-flash"):
        for wl in ("W1_repo_bug_hunt_12hop", "W4_enterprise_50_tools"):
            plan.append({
                "campaign": "P4b",
                "provider": "openrouter",
                "model_name": m,
                "workload_id": wl,
                "architecture": "strata_v04_native",
                "trial": 1,
                "max_turns": 20,
                "recursion_limit": 46,
            })

    # P4c — GPT-6 /v1/responses Reasoning + Tools vs /v1/chat/completions (2 runs)
    for m in ("gpt-6.1-terra", "gpt-6-luna"):
        plan.append({
            "campaign": "P4c",
            "provider": "openai_responses",
            "model_name": m,
            "workload_id": "W1_repo_bug_hunt_12hop",
            "architecture": "strata_v04_responses_low",
            "trial": 1,
            "max_turns": 20,
            "recursion_limit": 46,
        })

    assert len(plan) == 36, f"Expected 36 runs, got {len(plan)}"
    return plan


def _compute_p3_summaries(runs: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float | int]]]:
    p3_groups: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        if r.get("campaign") != "P3":
            continue
        gkey = f"{r['model_name']}|{r['workload_id']}|{r['architecture']}"
        p3_groups.setdefault(gkey, []).append(r)

    metric_keys = (
        "strict_task_success",
        "normalized_task_success",
        "cost_usd",
        "wall_total_ms",
        "total_input_tokens",
        "output_tokens",
        "subagent_output_tokens",
        "server_cache_hit_rate",
        "call_count",
    )
    out: dict[str, dict[str, dict[str, float | int]]] = {}
    for gkey, trials in sorted(p3_groups.items()):
        stats = summarize_repeated_trials(trials, keys=metric_keys)
        out[gkey] = {k: {fk: (round(fv, 6) if isinstance(fv, float) else fv) for fk, fv in v.to_dict().items()} for k, v in stats.items()}
    return out


def _save_outputs(runs: list[dict[str, Any]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    total_cost = round(sum(float(r.get("cost_usd", 0.0)) for r in runs), 6)
    stat_summaries = _compute_p3_summaries(runs)
    payload = {
        "schema_version": 4,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "openai_direct_pricing_table_per_m": OPENAI_DIRECT_PRICING_PER_M,
        "anthropic_pricing_table_per_m": ANTHROPIC_PRICING_PER_M,
        "openrouter_pricing_note": "Actual server-billed usage.cost returned per response.",
        "run_count": len(runs),
        "total_cost_usd": total_cost,
        "p3_statistical_summaries": stat_summaries,
        "runs": runs,
    }
    V04_SUMMARY_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "campaign",
        "provider",
        "model_name",
        "workload_id",
        "architecture",
        "trial",
        "strict_task_success",
        "normalized_task_success",
        "checklist_recall_of_3",
        "call_count",
        "eag_calls",
        "inspect_calls",
        "folds_performed",
        "batch_hints_triggered",
        "diag_hints_triggered",
        "unresolved_ref_hints",
        "error_diag_hints",
        "delegate_depends_on_uses",
        "hedge_cancelled_siblings",
        "max_out_cap_640_calls",
        "total_input_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "uncached_input_tokens",
        "output_tokens",
        "subagent_output_tokens",
        "root_output_tokens",
        "reasoning_tokens",
        "server_cache_hit_rate",
        "physics_cache_hit_rate",
        "delta_hit_rate_server_minus_phys",
        "cost_usd",
        "cost_source",
        "wall_total_ms",
        "critical_path_llm_wall_ms",
        "raw_bytes_offloaded",
        "tool_schema_bytes_first",
        "tool_schema_bytes_last",
        "isinstance_chat_anthropic",
        "enable_top_level_cache_control",
        "drop_bound_thinking",
        "http_400_error",
        "used_fallback_tokenizer",
        "error",
    ]
    with V04_CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in runs:
            phys = r.get("physics_prediction") or {}
            delta = r.get("delta_server_minus_physics") or {}
            w.writerow(
                {
                    "campaign": r["campaign"],
                    "provider": r["provider"],
                    "model_name": r["model_name"],
                    "workload_id": r["workload_id"],
                    "architecture": r["architecture"],
                    "trial": r["trial"],
                    "strict_task_success": r["strict_task_success"],
                    "normalized_task_success": r["normalized_task_success"],
                    "checklist_recall_of_3": "" if r.get("checklist_recall_of_3") is None else r["checklist_recall_of_3"],
                    "call_count": r["call_count"],
                    "eag_calls": r["eag_calls"],
                    "inspect_calls": r["inspect_calls"],
                    "folds_performed": r["folds_performed"],
                    "batch_hints_triggered": r["batch_hints_triggered"],
                    "diag_hints_triggered": r["diag_hints_triggered"],
                    "unresolved_ref_hints": r["unresolved_ref_hints"],
                    "error_diag_hints": r["error_diag_hints"],
                    "delegate_depends_on_uses": r["delegate_depends_on_uses"],
                    "hedge_cancelled_siblings": r["hedge_cancelled_siblings"],
                    "max_out_cap_640_calls": r["max_out_cap_640_calls"],
                    "total_input_tokens": r["total_input_tokens"],
                    "cache_read_tokens": r["cache_read_tokens"],
                    "cache_write_tokens": r["cache_write_tokens"],
                    "uncached_input_tokens": r["uncached_input_tokens"],
                    "output_tokens": r["output_tokens"],
                    "subagent_output_tokens": r["subagent_output_tokens"],
                    "root_output_tokens": r["root_output_tokens"],
                    "reasoning_tokens": r["reasoning_tokens"],
                    "server_cache_hit_rate": r["server_cache_hit_rate"],
                    "physics_cache_hit_rate": phys.get("cache_hit_rate", 0.0),
                    "delta_hit_rate_server_minus_phys": delta.get("cache_hit_rate", 0.0),
                    "cost_usd": r["cost_usd"],
                    "cost_source": r["cost_source"],
                    "wall_total_ms": r["wall_total_ms"],
                    "critical_path_llm_wall_ms": r["critical_path_llm_wall_ms"],
                    "raw_bytes_offloaded": r["raw_bytes_offloaded"],
                    "tool_schema_bytes_first": r["tool_schema_bytes_first"],
                    "tool_schema_bytes_last": r["tool_schema_bytes_last"],
                    "isinstance_chat_anthropic": r["isinstance_chat_anthropic"],
                    "enable_top_level_cache_control": r.get("enable_top_level_cache_control", ""),
                    "drop_bound_thinking": r.get("drop_bound_thinking", ""),
                    "http_400_error": r.get("http_400_error", False),
                    "used_fallback_tokenizer": phys.get("used_fallback_tokenizer", False),
                    "error": r.get("error", ""),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", default="", help="Substring filter against run_key")
    args = parser.parse_args()

    existing: dict[str, dict[str, Any]] = {}
    if args.resume and V04_SUMMARY_PATH.is_file():
        data = json.loads(V04_SUMMARY_PATH.read_text(encoding="utf-8"))
        for r in data.get("runs") or []:
            existing[r["run_key"]] = r

    plan = _build_plan()
    if args.only:
        plan = [
            p for p in plan
            if args.only in f"{p['campaign']}|{p['provider']}|{p['model_name']}|{p['workload_id']}|{p['architecture']}|t{p['trial']}"
        ]

    runs_by_key = dict(existing)
    print(f"v0.4 production suite: {len(plan)} planned runs (cached: {len(existing)})", flush=True)

    for idx, spec_cfg in enumerate(plan, start=1):
        rk = f"{spec_cfg['campaign']}|{spec_cfg['provider']}|{spec_cfg['model_name']}|{spec_cfg['workload_id']}|{spec_cfg['architecture']}|t{spec_cfg['trial']}"
        if args.resume and rk in existing:
            r = existing[rk]
            print(f"[{idx}/{len(plan)}] SKIP {rk} norm={r['normalized_task_success']} cost=${r['cost_usd']:.5f}", flush=True)
            continue

        print(f"[{idx}/{len(plan)}] RUN  {rk} ...", flush=True)
        res = execute_v04_run(spec_cfg)
        runs_by_key[rk] = res
        _save_outputs(list(runs_by_key.values()))
        phys_hit = res["physics_prediction"]["cache_hit_rate"]
        print(
            f"    -> S={str(res['strict_task_success'])[0]} N={str(res['normalized_task_success'])[0]} "
            f"| c={res['call_count']:2d} f={res['folds_performed']} dh={res['diag_hints_triggered']} bh={res['batch_hints_triggered']} dep={res['delegate_depends_on_uses']} hdg_c={res['hedge_cancelled_siblings']} cap={res['max_out_cap_640_calls']} "
            f"| in={res['total_input_tokens']:6d} cr={res['cache_read_tokens']:6d} (srv={res['server_cache_hit_rate']:5.1%} phys={phys_hit:5.1%}) "
            f"| out={res['output_tokens']:4d} (sub={res['subagent_output_tokens']},reas={res['reasoning_tokens']}) "
            f"| ${res['cost_usd']:.5f} | {res['wall_total_ms']/1000:.1f}s | off={res['raw_bytes_offloaded']}B",
            flush=True,
        )
        if res.get("checklist_recall_of_3") is not None:
            print(f"    -> checklist={res['checklist_recall_of_3']}/3", flush=True)
        if res.get("middleware_stats") is not None:
            print(f"    -> mw.stats={res['middleware_stats']}", flush=True)
        if res["verification_failures"]:
            print(f"    -> FAILS: {res['verification_failures']}", flush=True)
        if res["error"]:
            print(f"    -> ERROR: {res['error']}", flush=True)

    final_runs = list(runs_by_key.values())
    total_cost = sum(float(r.get("cost_usd", 0.0)) for r in final_runs)
    print(f"\nDONE: {len(final_runs)} runs saved to {V04_SUMMARY_PATH} & {V04_CSV_PATH} (total=${total_cost:.4f})", flush=True)


if __name__ == "__main__":
    main()
