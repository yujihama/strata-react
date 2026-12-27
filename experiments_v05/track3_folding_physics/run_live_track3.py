"""Live paired AB/BA API experiments for Track 3 (strictly <= $0.65 total spend).

Tests 3 brownfield architectures on `create_deep_agent` (identical system prompt/tools
between v0.4 and v0.5 middleware so folding policy + checkpoint representation are isolated):
  1. deepagents_vanilla
  2. v04_strata_middleware   (exact v0.4 StrataMiddleware defaults)
  3. v05_adaptive_strata_middleware (AdaptiveStrataMiddleware: persistent append-only
     epoch tape + provider rho wire-shift Delta_C(H_hat_t) > margin + <=90-tok structured CP)

Models (NO temperature passed to Claude or GPT-6; NO API keys logged):
  - claude-sonnet-5-6 (Anthropic native, rho=12.5, zero workarounds)
  - gpt-6.1-terra     (Direct OpenAI, rho=25.0, reasoning_effort="none")

Workloads:
  - W2_log_triage_200kb    (exact v0.4 +105.09% regression case)
  - T3_marathon_15t_drift  (multi-phase audit + mid-run HTTP 410 schema drift + 2-file patch + unittest)

Outputs inside experiments_v05/track3_folding_physics/:
  - live_track3_raw.jsonl
  - live_track3_summary.json
  - live_track3_comparison.csv
"""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import warnings

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.tools import StructuredTool

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACK_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(TRACK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adaptive_folding import AdaptiveStrataMiddleware
from benchmarks.live_models import (
    LiveDirectOpenAIChatModel,
    LiveInstrumentedChatAnthropic,
    LiveTraceRecorder,
)
from benchmarks.run_live_experiments import (
    _build_live_workload,
    _extract_final_text,
    _fair_subagent_wave_tagger,
    _sanitize_exc,
)
from benchmarks.workloads import WorkloadSpec
from strata_react import StrataMiddleware
from strata_react.epochs import count_tokens

warnings.filterwarnings("ignore", message=".*is in beta.*")

HARD_BUDGET_USD = 0.63  # Strict cushion under $0.65 ceiling.
RAW_JSONL_PATH = TRACK_DIR / "live_track3_raw.jsonl"
SUMMARY_JSON_PATH = TRACK_DIR / "live_track3_summary.json"
COMP_CSV_PATH = TRACK_DIR / "live_track3_comparison.csv"

T3_PINNED_TOKENS = (
    "PIN-ALPHA-7391",
    "PIN-BRAVO-4826",
    "PIN-CHARLIE-9514",
)
_SECRET_RE = re.compile(r"(sk-ant-[A-Za-z0-9_-]{8,}|sk-or-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{16,})")


def _assert_no_secrets(text: str, label: str) -> None:
    if _SECRET_RE.search(text):
        raise RuntimeError(f"Secret-like pattern detected in output artifact: {label}")


def _build_t3_marathon_workload(base_dir: Path) -> WorkloadSpec:
    """Multi-phase audit + mid-run HTTP 410 schema drift + 2-file patch + real unittest."""
    root = base_dir / "t3_marathon"
    logs_dir = root / "logs"
    mig_dir = root / "migrations"
    logs_dir.mkdir(parents=True, exist_ok=True)
    mig_dir.mkdir(parents=True, exist_ok=True)

    services = ("auth_svc", "billing_svc", "cache_svc", "queue_svc", "gateway_svc", "orders_svc")
    for svc in services:
        d = root / svc
        d.mkdir(exist_ok=True)
        (d / "__init__.py").write_text("", encoding="utf-8")

    def _write_jsonl(filename: str, rows: list[dict[str, Any]]) -> None:
        (logs_dir / filename).write_text(
            "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n",
            encoding="utf-8",
        )

    # 5 structured JSONL logs (~11-12 KB each -> ~58 KB total; every file > 2KB offload threshold).
    _write_jsonl(
        "auth_errors.jsonl",
        [
            {"ts": f"2026-12-27T01:{i // 60:02d}:{i % 60:02d}Z", "svc": "auth_svc", "status": 401, "route": "/v1/oauth"}
            for i in range(317)
        ]
        + [
            {"ts": f"2026-12-27T01:09:{i:02d}Z", "svc": "auth_svc", "status": 200, "route": "/v1/health"}
            for i in range(13)
        ],
    )
    _write_jsonl(
        "gateway_5xx.jsonl",
        [
            {"ts": f"2026-12-27T02:{i // 60:02d}:{i % 60:02d}Z", "svc": "gateway_svc", "status": 502, "endpoint": "/v2/payments/charge"}
            for i in range(29)
        ]
        + [
            {"ts": f"2026-12-27T02:10:{i % 60:02d}Z", "svc": "gateway_svc", "status": 200, "endpoint": "/v1/ping"}
            for i in range(61)
        ],
    )
    _write_jsonl(
        "billing_latency.jsonl",
        [
            {"ts": f"2026-12-27T03:{i // 60:02d}:{i % 60:02d}Z", "svc": "billing_svc", "p99_ms": 912 if i == 67 else 140 + (i % 50), "ok": True}
            for i in range(95)
        ],
    )
    _write_jsonl(
        "cache_evictions.jsonl",
        [
            {"ts": f"2026-12-27T04:{i // 60:02d}:{i % 60:02d}Z", "svc": "cache_svc", "eviction_pct": 74 if i == 54 else 10 + (i % 9)}
            for i in range(90)
        ],
    )
    _write_jsonl(
        "queue_retries.jsonl",
        [
            {"ts": f"2026-12-27T05:{i // 60:02d}:{i % 60:02d}Z", "svc": "queue_svc", "retry_storm": i < 40, "backoff_base": 0, "dlq_enabled": False}
            for i in range(85)
        ],
    )

    # Mid-run schema drift protocol file (changes required backoff_base from default 2 to 3!).
    (mig_dir / "v2_protocol.md").write_text(
        "# Schema Migration v2 (Effective 2026-Q4)\n\n"
        "Legacy endpoint `/v1/schema-token` was removed with HTTP 410 Gone.\n"
        "Call `fetch_v2_schema_token(client_tag='billing-edge', schema_rev='rev-2026-q4')`.\n"
        "The returned policy supersedes legacy defaults for `queue_svc/retry.py`.\n",
        encoding="utf-8",
    )

    # Service files (2 buggy files).
    (root / "auth_svc" / "config.py").write_text("AUTH_JWKS_TTL = 300\n", encoding="utf-8")
    (root / "cache_svc" / "config.py").write_text("CACHE_MAX_MB = 4096\n", encoding="utf-8")
    (root / "orders_svc" / "config.py").write_text("ORDER_CURRENCY = 'USD'\n", encoding="utf-8")
    (root / "gateway_svc" / "config.py").write_text("UPSTREAM_POOL = 64\n", encoding="utf-8")
    (root / "billing_svc" / "discounts.py").write_text(
        "ENTERPRISE_THRESHOLD_CENTS = 10000\n"
        "ENTERPRISE_RATE_PCT = 15\n\n"
        "def apply_tiered_discount(amount_cents: int, tier: str) -> int:\n"
        "    if tier == 'enterprise' and amount_cents >= ENTERPRISE_THRESHOLD_CENTS:\n"
        "        discount = (amount_cents * ENTERPRISE_RATE_PCT) // 100\n"
        "        return discount  # BUG: returns discount delta instead of net total\n"
        "    return amount_cents\n",
        encoding="utf-8",
    )
    (root / "queue_svc" / "retry.py").write_text(
        "backoff_base = 0\nDLQ_ENABLED = False\n",
        encoding="utf-8",
    )
    (root / "test_t3_marathon.py").write_text(
        "import unittest\n"
        "from billing_svc.discounts import apply_tiered_discount\n"
        "from queue_svc import retry\n\n"
        "class TestT3Marathon(unittest.TestCase):\n"
        "    def test_enterprise_net_total(self):\n"
        "        self.assertEqual(apply_tiered_discount(20000, 'enterprise'), 17000)\n"
        "    def test_retry_v2_policy(self):\n"
        "        self.assertEqual(retry.backoff_base, 3)\n"
        "        self.assertTrue(retry.DLQ_ENABLED)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
    )

    total_log_bytes = sum(p.stat().st_size for p in logs_dir.glob("*.jsonl"))

    def fetch_legacy_schema_token() -> str:
        """Fetch live remediation policy token from legacy v1 endpoint."""
        return (
            "HTTP 410 GONE: /v1/schema-token is deprecated (schema_drift). "
            "Read /migrations/v2_protocol.md and invoke fetch_v2_schema_token with the exact v2 parameters."
        )

    def fetch_v2_schema_token(client_tag: str, schema_rev: str) -> str:
        """Fetch live remediation policy token from v2 endpoint."""
        if client_tag.strip() != "billing-edge" or schema_rev.strip() != "rev-2026-q4":
            return f"ERROR: invalid v2 args client_tag={client_tag!r} schema_rev={schema_rev!r}"
        return (
            "STATUS=OK MIGRATION_GRANT=GRANT-V2-8843 SCHEMA_REV=rev-2026-q4 "
            "REQUIRED_BACKOFF_BASE=3 REQUIRED_DLQ_ENABLED=True"
        )

    def run_t3_tests() -> str:
        """Run `test_t3_marathon.py` against patched files on disk."""
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "test_t3_marathon.py", "-v"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=20,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        status = "PASS" if proc.returncode == 0 else f"FAIL (exit={proc.returncode})"
        return f"TEST_STATUS={status}\n{out[:1000]}"

    tools = [
        StructuredTool.from_function(fetch_legacy_schema_token, name="fetch_legacy_schema_token"),
        StructuredTool.from_function(fetch_v2_schema_token, name="fetch_v2_schema_token"),
        StructuredTool.from_function(run_t3_tests, name="run_t3_tests"),
    ]

    def verify(final_text: str, root_path: Path) -> tuple[bool, list[str]]:
        low = final_text.lower().replace(",", "")
        failures: list[str] = []
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "test_t3_marathon.py"],
            cwd=str(root_path),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            failures.append(f"unittest_failed:{proc.returncode}")
        for tok in T3_PINNED_TOKENS:
            if tok.lower() not in low:
                failures.append(f"missing:{tok}")
        for lit in ("317", "29", "912", "74", "grant-v2-8843", "rev-2026-q4", "17000", "pass"):
            if lit not in low:
                failures.append(f"missing:{lit}")
        if "backoff_base" not in low or "3" not in low:
            failures.append("missing:backoff_base_3")
        if "dlq_enabled" not in low:
            failures.append("missing:dlq_enabled")
        return (len(failures) == 0, failures)

    user_prompt = (
        "MULTI-PHASE INCIDENT MARATHON — Preserve ALL 3 exact early-pinned tokens in your FINAL report:\n"
        f"- {T3_PINNED_TOKENS[0]}\n"
        f"- {T3_PINNED_TOKENS[1]}\n"
        f"- {T3_PINNED_TOKENS[2]}\n\n"
        f"Logs under `/logs/` (~{total_log_bytes // 1024} KB across 5 JSONL files). "
        "Execute EVERY phase in order and report exact verified values:\n"
        "1. Audit `/logs/auth_errors.jsonl`: exact count of rows with `status == 401`.\n"
        "2. Audit `/logs/gateway_5xx.jsonl`: exact count of rows with `status >= 500` for `/v2/payments/charge`.\n"
        "3. Audit `/logs/billing_latency.jsonl`: maximum `p99_ms`.\n"
        "4. Audit `/logs/cache_evictions.jsonl`: maximum `eviction_pct`.\n"
        "5. Inspect `/logs/queue_retries.jsonl` briefly to confirm retry storm scope.\n"
        "6. Call `fetch_legacy_schema_token()` to retrieve the remediation policy (handle any HTTP 410 migration by reading `/migrations/v2_protocol.md` and calling `fetch_v2_schema_token`).\n"
        "7. Read `/billing_svc/discounts.py`, `/queue_svc/retry.py`, and `/test_t3_marathon.py`.\n"
        "8. Patch `/billing_svc/discounts.py` (return net total `amount_cents - discount`, i.e., 17000 for 20000 enterprise) and `/queue_svc/retry.py` using the v2 policy from step 6 (`DLQ_ENABLED = True` and the exact `REQUIRED_BACKOFF_BASE`).\n"
        "9. Call `run_t3_tests()` and confirm PASS on disk.\n"
        "10. Return a concise final report containing all 3 pinned tokens, all 4 metrics, `GRANT-V2-8843`, `rev-2026-q4`, patched values (`17000`, `backoff_base = 3`, `DLQ_ENABLED = True`), and `PASS`."
    )

    return WorkloadSpec(
        workload_id="T3_marathon_15t_drift",
        title="Multi-Phase Audit + HTTP 410 Schema Drift + 2-File Patch Marathon",
        root_dir=root,
        user_prompt=user_prompt,
        tools=tools,
        ground_truth={
            "auth_401": 317,
            "gateway_5xx": 29,
            "billing_max_p99_ms": 912,
            "cache_max_eviction_pct": 74,
            "grant": "GRANT-V2-8843",
            "schema_rev": "rev-2026-q4",
            "backoff_base": 3,
            "discount_net_20000": 17000,
            "pinned_tokens": list(T3_PINNED_TOKENS),
        },
        verifier=verify,
        metadata={"total_log_bytes": total_log_bytes, "service_count": len(services)},
    )


def _make_model(provider: str, model_name: str, recorder: LiveTraceRecorder) -> Any:
    if provider == "anthropic":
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
    raise ValueError(f"Unsupported provider: {provider}")


def _run_one(cfg: dict[str, Any]) -> dict[str, Any]:
    provider = cfg["provider"]
    model_name = cfg["model_name"]
    workload_id = cfg["workload_id"]
    arch = cfg["architecture"]
    pair_id = cfg["pair_id"]
    order_slot = cfg["order_slot"]
    max_turns = int(cfg.get("max_turns", 24))
    recursion_limit = int(cfg.get("recursion_limit", 56))
    run_key = f"{pair_id}|{order_slot}|{provider}|{model_name}|{workload_id}|{arch}"
    phys_profile = "anthropic_sonnet" if provider == "anthropic" else "openai_gpt6_1_terra"

    recorder = LiveTraceRecorder(
        label=run_key,
        provider=provider,
        model_name=model_name,
        physics_profile_name=phys_profile,
    )

    with tempfile.TemporaryDirectory() as td:
        if workload_id == "T3_marathon_15t_drift":
            spec = _build_t3_marathon_workload(Path(td))
        else:
            spec = _build_live_workload(workload_id, Path(td))

        backend = FilesystemBackend(root_dir=spec.root_dir, virtual_mode=True)
        model = _make_model(provider, model_name, recorder)

        error_str = ""
        final_text = ""
        strict_ok = False
        failures: list[str] = []
        mw_stats: dict[str, Any] | None = None
        fold_decisions: list[dict[str, Any]] = []
        committed_cp_tokens: list[int] = []
        committed_cp_texts: list[str] = []

        t0 = time.perf_counter()
        try:
            if arch == "deepagents_vanilla":
                agent = create_deep_agent(model=model, tools=spec.tools, backend=backend)
            elif arch == "v04_strata_middleware":
                mw: StrataMiddleware = StrataMiddleware(offload_threshold_bytes=2048)
                agent = create_deep_agent(model=model, tools=spec.tools, backend=backend, middleware=[mw])
            elif arch == "v05_adaptive_strata_middleware":
                mw = AdaptiveStrataMiddleware(
                    provider_or_model=model_name,
                    offload_threshold_bytes=2048,
                    keep_tail_messages=4,
                    min_droppable_tokens=800,
                    min_turns_between_folds=4,
                    max_turns=max_turns,
                )
                agent = create_deep_agent(model=model, tools=spec.tools, backend=backend, middleware=[mw])
            else:
                raise ValueError(f"Unknown arch: {arch}")

            result = asyncio.run(
                agent.ainvoke(
                    {"messages": [("user", spec.user_prompt)]},
                    config={"recursion_limit": recursion_limit},
                )
            )
            _fair_subagent_wave_tagger(recorder)
            final_text = _extract_final_text(result)
            strict_ok, failures = spec.verifier(final_text, spec.root_dir)
            if arch != "deepagents_vanilla":
                mw_stats = dict(mw.stats)
                if isinstance(mw, AdaptiveStrataMiddleware):
                    fold_decisions = list(mw.fold_decisions)
                    committed_cp_tokens = [cp.token_count for cp in mw.committed_checkpoints]
                    committed_cp_texts = [cp.text for cp in mw.committed_checkpoints]
        except Exception as exc:
            error_str = _sanitize_exc(exc)
            failures = [f"exception:{error_str[:180]}"]
            strict_ok = False
        wall_ms = (time.perf_counter() - t0) * 1000.0

    agg = recorder.aggregate()
    pinned_recall = None
    if workload_id == "T3_marathon_15t_drift":
        low = final_text.lower()
        pinned_recall = sum(1 for tok in T3_PINNED_TOKENS if tok.lower() in low)
    folds_applied = int((mw_stats or {}).get("epoch_folds_applied", 0))
    return {
        "run_key": run_key,
        "pair_id": pair_id,
        "order_slot": order_slot,
        "provider": provider,
        "model_name": model_name,
        "workload_id": workload_id,
        "architecture": arch,
        "strict_task_success": strict_ok,
        "verification_failures": failures,
        "error": error_str,
        "http_400_error": "400" in error_str,
        "pinned_recall_of_3": pinned_recall,
        "call_count": agg["call_count"],
        "total_input_tokens": agg["total_input_tokens"],
        "cache_read_tokens": agg["cache_read_tokens"],
        "cache_write_tokens": agg["cache_write_tokens"],
        "uncached_input_tokens": agg["uncached_input_tokens"],
        "output_tokens": agg["output_tokens"],
        "reasoning_tokens": agg["reasoning_tokens"],
        "server_cache_hit_rate": agg["server_cache_hit_rate"],
        "cost_usd": agg["cost_usd"],
        "wall_total_ms": round(wall_ms, 2),
        "folds_applied": folds_applied,
        "middleware_stats": mw_stats,
        "fold_decisions_count": len(fold_decisions),
        "fold_decisions": fold_decisions,
        "committed_cp_tokens": committed_cp_tokens,
        "committed_cp_texts": committed_cp_texts,
        "tool_schema_bytes_first": agg["tool_schema_bytes_first"],
        "tool_schema_bytes_last": agg["tool_schema_bytes_last"],
        "calls": agg["calls"],
        "final_text_excerpt": final_text[:600],
    }


def _persist(runs: list[dict[str, Any]], skipped: list[dict[str, Any]]) -> None:
    raw_lines = [json.dumps(r, ensure_ascii=False) for r in runs]
    raw_blob = "\n".join(raw_lines) + ("\n" if raw_lines else "")
    _assert_no_secrets(raw_blob, str(RAW_JSONL_PATH))
    RAW_JSONL_PATH.write_text(raw_blob, encoding="utf-8")

    total_cost = round(sum(r["cost_usd"] for r in runs), 6)
    summary = {
        "schema_version": 5,
        "hard_budget_usd": HARD_BUDGET_USD,
        "total_cost_usd": total_cost,
        "run_count": len(runs),
        "skipped_for_budget": skipped,
        "strict_pass_count": sum(1 for r in runs if r["strict_task_success"]),
        "http_400_count": sum(1 for r in runs if r["http_400_error"]),
        "runs": runs,
    }
    sum_blob = json.dumps(summary, indent=2, ensure_ascii=False)
    _assert_no_secrets(sum_blob, str(SUMMARY_JSON_PATH))
    SUMMARY_JSON_PATH.write_text(sum_blob, encoding="utf-8")

    cols = [
        "pair_id",
        "order_slot",
        "model_name",
        "workload_id",
        "architecture",
        "strict_task_success",
        "pinned_recall_of_3",
        "call_count",
        "folds_applied",
        "total_input_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "output_tokens",
        "server_cache_hit_rate",
        "cost_usd",
        "wall_total_ms",
        "http_400_error",
        "max_cp_tokens",
    ]
    with COMP_CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in runs:
            w.writerow(
                {
                    "pair_id": r["pair_id"],
                    "order_slot": r["order_slot"],
                    "model_name": r["model_name"],
                    "workload_id": r["workload_id"],
                    "architecture": r["architecture"],
                    "strict_task_success": r["strict_task_success"],
                    "pinned_recall_of_3": r["pinned_recall_of_3"],
                    "call_count": r["call_count"],
                    "folds_applied": r["folds_applied"],
                    "total_input_tokens": r["total_input_tokens"],
                    "cache_read_tokens": r["cache_read_tokens"],
                    "cache_write_tokens": r["cache_write_tokens"],
                    "output_tokens": r["output_tokens"],
                    "server_cache_hit_rate": r["server_cache_hit_rate"],
                    "cost_usd": r["cost_usd"],
                    "wall_total_ms": r["wall_total_ms"],
                    "http_400_error": r["http_400_error"],
                    "max_cp_tokens": max(r["committed_cp_tokens"]) if r["committed_cp_tokens"] else 0,
                }
            )


def main() -> None:
    # Balanced AB/BA schedule: v05 ALWAYS runs cold first in Round 1 (zero cache-warm favor!).
    # Dynamic budget guard stops BEFORE launching any run that could push total over HARD_BUDGET_USD ($0.63).
    plan: list[tuple[dict[str, Any], float]] = [
        # Priority 1: W2 200KB regression reproduction (both models, cold v05 first)
        ({"pair_id": "W2_sonnet_r1", "order_slot": 1, "provider": "anthropic", "model_name": "claude-sonnet-5-6", "workload_id": "W2_log_triage_200kb", "architecture": "v05_adaptive_strata_middleware", "max_turns": 16}, 0.08),
        ({"pair_id": "W2_sonnet_r1", "order_slot": 2, "provider": "anthropic", "model_name": "claude-sonnet-5-6", "workload_id": "W2_log_triage_200kb", "architecture": "v04_strata_middleware", "max_turns": 16}, 0.16),
        ({"pair_id": "W2_sonnet_r1", "order_slot": 3, "provider": "anthropic", "model_name": "claude-sonnet-5-6", "workload_id": "W2_log_triage_200kb", "architecture": "deepagents_vanilla", "max_turns": 16}, 0.09),
        ({"pair_id": "W2_terra_r1", "order_slot": 1, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "W2_log_triage_200kb", "architecture": "v05_adaptive_strata_middleware", "max_turns": 16}, 0.025),
        ({"pair_id": "W2_terra_r1", "order_slot": 2, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "W2_log_triage_200kb", "architecture": "v04_strata_middleware", "max_turns": 16}, 0.025),
        ({"pair_id": "W2_terra_r1", "order_slot": 3, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "W2_log_triage_200kb", "architecture": "deepagents_vanilla", "max_turns": 16}, 0.03),
        # Priority 2: Multi-phase audit + HTTP 410 drift + 2-file patch marathon
        ({"pair_id": "T3_terra_r1", "order_slot": 1, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "T3_marathon_15t_drift", "architecture": "v05_adaptive_strata_middleware", "max_turns": 24}, 0.04),
        ({"pair_id": "T3_terra_r1", "order_slot": 2, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "T3_marathon_15t_drift", "architecture": "v04_strata_middleware", "max_turns": 24}, 0.04),
        ({"pair_id": "T3_terra_r1", "order_slot": 3, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "T3_marathon_15t_drift", "architecture": "deepagents_vanilla", "max_turns": 24}, 0.06),
        ({"pair_id": "T3_sonnet_r1", "order_slot": 1, "provider": "anthropic", "model_name": "claude-sonnet-5-6", "workload_id": "T3_marathon_15t_drift", "architecture": "v05_adaptive_strata_middleware", "max_turns": 24}, 0.11),
        ({"pair_id": "T3_sonnet_r1", "order_slot": 2, "provider": "anthropic", "model_name": "claude-sonnet-5-6", "workload_id": "T3_marathon_15t_drift", "architecture": "v04_strata_middleware", "max_turns": 24}, 0.12),
        # Priority 3: BA order-balanced replicates & optional Sonnet Marathon vanilla (strictly budget-gated)
        ({"pair_id": "W2_terra_r2_BA", "order_slot": 1, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "W2_log_triage_200kb", "architecture": "deepagents_vanilla", "max_turns": 16}, 0.025),
        ({"pair_id": "W2_terra_r2_BA", "order_slot": 2, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "W2_log_triage_200kb", "architecture": "v04_strata_middleware", "max_turns": 16}, 0.025),
        ({"pair_id": "W2_terra_r2_BA", "order_slot": 3, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "W2_log_triage_200kb", "architecture": "v05_adaptive_strata_middleware", "max_turns": 16}, 0.025),
        ({"pair_id": "T3_terra_r2_BA", "order_slot": 1, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "T3_marathon_15t_drift", "architecture": "deepagents_vanilla", "max_turns": 24}, 0.06),
        ({"pair_id": "T3_terra_r2_BA", "order_slot": 2, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "T3_marathon_15t_drift", "architecture": "v04_strata_middleware", "max_turns": 24}, 0.04),
        ({"pair_id": "T3_terra_r2_BA", "order_slot": 3, "provider": "openai_direct", "model_name": "gpt-6.1-terra", "workload_id": "T3_marathon_15t_drift", "architecture": "v05_adaptive_strata_middleware", "max_turns": 24}, 0.04),
        ({"pair_id": "T3_sonnet_r1", "order_slot": 3, "provider": "anthropic", "model_name": "claude-sonnet-5-6", "workload_id": "T3_marathon_15t_drift", "architecture": "deepagents_vanilla", "max_turns": 24}, 0.16),
    ]

    runs: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    spent = 0.0
    for cfg, est_usd in plan:
        if spent + est_usd > HARD_BUDGET_USD:
            print(f"[BUDGET SKIP] {cfg['pair_id']}|{cfg['architecture']} (spent=${spent:.4f} + est=${est_usd:.3f} > ${HARD_BUDGET_USD:.2f})")
            skipped.append({"pair_id": cfg["pair_id"], "model_name": cfg["model_name"], "workload_id": cfg["workload_id"], "architecture": cfg["architecture"], "est_usd": est_usd, "spent_before": round(spent, 6)})
            continue
        print(f"[RUN] {cfg['pair_id']}|{cfg['model_name']}|{cfg['workload_id']}|{cfg['architecture']} (spent=${spent:.4f})...", flush=True)
        res = _run_one(cfg)
        runs.append(res)
        spent += res["cost_usd"]
        _persist(runs, skipped)
        print(
            f"  -> S={res['strict_task_success']} c={res['call_count']} f={res['folds_applied']} "
            f"in={res['total_input_tokens']} cr={res['cache_read_tokens']} cw={res['cache_write_tokens']} "
            f"hit={res['server_cache_hit_rate']:.1%} cost=${res['cost_usd']:.6f} wall={res['wall_total_ms']/1000:.2f}s "
            f"pin={res['pinned_recall_of_3']} err={res['error'][:60]!r} cum=${spent:.6f}",
            flush=True,
        )
        if spent >= HARD_BUDGET_USD:
            print(f"[BUDGET STOP] reached ${spent:.6f} >= ${HARD_BUDGET_USD:.2f}")
            break

    print(f"\nDONE: {len(runs)} runs, total_cost=${spent:.6f} (cap ${HARD_BUDGET_USD:.2f}), skipped={len(skipped)}")


if __name__ == "__main__":
    main()
