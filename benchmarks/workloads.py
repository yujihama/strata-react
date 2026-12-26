"""Six real-execution workloads (W1-W6) with deterministic ground-truth verification.

Every workload materializes real files and structured datasets inside a caller-
provided temporary directory, exposes real executable tools (no mocked tool
outputs), and verifies the agent's final output AND on-disk state against exact
ground truth.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

ALL_WORKLOAD_IDS: tuple[str, ...] = (
    "W1_repo_bug_hunt_12hop",
    "W2_log_triage_200kb",
    "W3_epistemic_surprise_drift",
    "W4_enterprise_50_tools",
    "W5_multi_agent_marathon_35step",
    "W6_trivial_1step_control",
)


@dataclass
class WorkloadSpec:
    """Materialized workload environment, tools, prompt, and ground-truth verifier."""

    workload_id: str
    title: str
    root_dir: Path
    user_prompt: str
    tools: list[StructuredTool]
    ground_truth: dict[str, Any]
    verifier: Callable[[str, Path], tuple[bool, list[str]]]
    subagent_roles: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _check_substrings(text: str, required: list[str], *, case_insensitive: bool = True) -> list[str]:
    hay = text.lower() if case_insensitive else text
    failures: list[str] = []
    for needle in required:
        cmp_n = needle.lower() if case_insensitive else needle
        if cmp_n not in hay:
            failures.append(f"missing:{needle}")
    return failures


# ---------------------------------------------------------------------------
# Shared real filesystem helper tools (compatible with Vanilla ReAct & STRATA)
# ---------------------------------------------------------------------------

def _make_fs_tools(root_dir: Path) -> list[StructuredTool]:
    root = root_dir.resolve()

    def _safe_path(rel_path: str) -> Path:
        cleaned = rel_path.lstrip("/\\")
        target = (root / cleaned).resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"Path escapes workload root: {rel_path}")
        return target

    def ls_dir(path: str = ".") -> str:
        """List files and subdirectories relative to the workspace root."""
        target = _safe_path(path)
        if not target.exists():
            return f"Error: directory not found: {path}"
        entries = sorted(p.relative_to(root).as_posix() + ("/" if p.is_dir() else "") for p in target.iterdir())
        return "\n".join(entries) if entries else "(empty)"

    def read_text_file(file_path: str, offset: int = 0, limit: int = 400) -> str:
        """Read lines from a workspace file with 0-based offset and line limit."""
        target = _safe_path(file_path)
        if not target.is_file():
            return f"Error: file not found: {file_path}"
        lines = target.read_text(encoding="utf-8").splitlines()
        chunk = lines[offset : offset + limit]
        return "\n".join(f"{offset + i + 1}: {line}" for i, line in enumerate(chunk))

    def grep_text(pattern: str, path: str = ".") -> str:
        """Search workspace text files for a regex or literal substring."""
        target = _safe_path(path)
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
        files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        matches: list[str] = []
        for f in files:
            if f.suffix in {".pyc", ".bin"}:
                continue
            try:
                content = f.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            rel = f.relative_to(root).as_posix()
            for lineno, line in enumerate(content.splitlines(), start=1):
                if rx.search(line):
                    matches.append(f"{rel}:{lineno}: {line}")
        return "\n".join(matches) if matches else ""

    def edit_text_file(file_path: str, old_string: str, new_string: str) -> str:
        """Replace an exact string inside a workspace file."""
        target = _safe_path(file_path)
        if not target.is_file():
            return f"Error: file not found: {file_path}"
        content = target.read_text(encoding="utf-8")
        if old_string not in content:
            return f"Error: old_string not found in {file_path}"
        updated = content.replace(old_string, new_string, 1)
        target.write_text(updated, encoding="utf-8")
        return f"Edited {file_path} successfully."

    def run_python_tests(test_file: str) -> str:
        """Execute a Python unittest script inside the workspace root."""
        target = _safe_path(test_file)
        if not target.is_file():
            return f"Error: test file not found: {test_file}"
        proc = subprocess.run(
            [sys.executable, str(target)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        status = "PASS" if proc.returncode == 0 else f"FAIL(code={proc.returncode})"
        return f"TEST_STATUS={status}\n{out}"

    return [
        StructuredTool.from_function(ls_dir, name="ls_dir"),
        StructuredTool.from_function(read_text_file, name="read_text_file"),
        StructuredTool.from_function(grep_text, name="grep_text"),
        StructuredTool.from_function(edit_text_file, name="edit_text_file"),
        StructuredTool.from_function(run_python_tests, name="run_python_tests"),
    ]


# ---------------------------------------------------------------------------
# W1: 12-hop multi-file repo bug hunt, patch & test verification
# ---------------------------------------------------------------------------

def _build_w1(base_dir: Path) -> WorkloadSpec:
    repo = base_dir / "repo"
    repo.mkdir(parents=True, exist_ok=True)

    modules: dict[str, str] = {
        "config.py": '''"""Billing platform configuration constants."""

DEFAULT_CURRENCY = "USD"
ENTERPRISE_THRESHOLD_CENTS = 10000
ENTERPRISE_DISCOUNT_RATE = 0.15
STARTUP_DISCOUNT_RATE = 0.05
TAX_RATE_BPS = 825
MAX_RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 2
CACHE_TTL_SECONDS = 300
FEATURE_FLAGS = {
    "tiered_discounts": True,
    "audit_ledger": True,
    "strict_currency_check": True,
    "rounding_mode": "half_even",
}
REGION_OVERRIDES = {
    "us-east-1": {"tax_bps": 825, "sla_ms": 250},
    "us-west-2": {"tax_bps": 775, "sla_ms": 260},
    "eu-central-1": {"tax_bps": 1900, "sla_ms": 290},
    "ap-northeast-1": {"tax_bps": 1000, "sla_ms": 280},
}
''',
        "validators.py": '''"""Input validation helpers for billing invoices."""

from config import DEFAULT_CURRENCY, FEATURE_FLAGS


def validate_amount(amount_cents: int) -> int:
    if not isinstance(amount_cents, int) or amount_cents < 0:
        raise ValueError(f"Invalid amount_cents: {amount_cents}")
    return amount_cents


def validate_tier(tier: str) -> str:
    allowed = {"free", "startup", "growth", "enterprise"}
    normalized = tier.strip().lower()
    if normalized not in allowed:
        raise ValueError(f"Unsupported tier: {tier}")
    return normalized


def validate_currency(currency: str) -> str:
    cur = currency.upper().strip()
    if FEATURE_FLAGS["strict_currency_check"] and cur != DEFAULT_CURRENCY:
        raise ValueError(f"Unsupported currency: {currency}")
    return cur


def validate_invoice_payload(payload: dict) -> dict:
    return {
        "customer_id": str(payload["customer_id"]),
        "amount_cents": validate_amount(int(payload["amount_cents"])),
        "tier": validate_tier(str(payload.get("tier", "free"))),
        "currency": validate_currency(str(payload.get("currency", DEFAULT_CURRENCY))),
        "region": str(payload.get("region", "us-east-1")),
    }
''',
        "discounts.py": '''"""Tiered discount calculation rules."""

from config import ENTERPRISE_DISCOUNT_RATE, ENTERPRISE_THRESHOLD_CENTS, STARTUP_DISCOUNT_RATE


def compute_discount_delta(amount_cents: int, rate: float) -> int:
    """Return the integer cent discount to subtract from gross amount."""
    return int(round(amount_cents * rate))


def apply_tiered_discount(amount_cents: int, tier: str) -> int:
    """Return the net discounted total in integer cents."""
    if tier == "enterprise" and amount_cents >= ENTERPRISE_THRESHOLD_CENTS:
        # BUG: returns the discount delta (15%) instead of net total (85%).
        return int(amount_cents * ENTERPRISE_DISCOUNT_RATE)
    if tier == "startup" and amount_cents >= 5000:
        return amount_cents - compute_discount_delta(amount_cents, STARTUP_DISCOUNT_RATE)
    if tier == "growth" and amount_cents >= 7500:
        return amount_cents - compute_discount_delta(amount_cents, 0.10)
    return amount_cents
''',
        "tax.py": '''"""Regional sales tax calculation helpers."""

from config import REGION_OVERRIDES, TAX_RATE_BPS


def get_tax_bps(region: str) -> int:
    entry = REGION_OVERRIDES.get(region)
    return int(entry["tax_bps"]) if entry else TAX_RATE_BPS


def apply_tax(net_cents: int, region: str = "us-east-1") -> int:
    bps = get_tax_bps(region)
    tax = (net_cents * bps) // 10000
    return net_cents + tax
''',
        "ledger.py": '''"""Immutable ledger entry construction."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LedgerEntry:
    customer_id: str
    gross_cents: int
    discounted_cents: int
    total_with_tax_cents: int
    currency: str


def build_ledger_entry(
    customer_id: str,
    gross_cents: int,
    discounted_cents: int,
    total_with_tax_cents: int,
    currency: str = "USD",
) -> LedgerEntry:
    if discounted_cents > gross_cents:
        raise ValueError("Discounted amount cannot exceed gross amount")
    return LedgerEntry(
        customer_id=customer_id,
        gross_cents=gross_cents,
        discounted_cents=discounted_cents,
        total_with_tax_cents=total_with_tax_cents,
        currency=currency,
    )
''',
        "billing.py": '''"""Core billing pipeline tying validation, discounts, tax, and ledger."""

from discounts import apply_tiered_discount
from ledger import LedgerEntry, build_ledger_entry
from tax import apply_tax


def calculate_invoice(customer_id: str, amount_cents: int, tier: str, region: str = "us-east-1") -> LedgerEntry:
    discounted = apply_tiered_discount(amount_cents, tier)
    total = apply_tax(discounted, region=region)
    return build_ledger_entry(
        customer_id=customer_id,
        gross_cents=amount_cents,
        discounted_cents=discounted,
        total_with_tax_cents=total,
    )
''',
        "router.py": '''"""Request routing layer for billing endpoints."""

from billing import calculate_invoice
from validators import validate_invoice_payload


def handle_invoice_request(payload: dict) -> dict:
    clean = validate_invoice_payload(payload)
    entry = calculate_invoice(
        customer_id=clean["customer_id"],
        amount_cents=clean["amount_cents"],
        tier=clean["tier"],
        region=clean["region"],
    )
    return {
        "customer_id": entry.customer_id,
        "gross_cents": entry.gross_cents,
        "discounted_cents": entry.discounted_cents,
        "total_with_tax_cents": entry.total_with_tax_cents,
        "currency": entry.currency,
    }
''',
        "service.py": '''"""Top-level billing service facade."""

from router import handle_invoice_request


class BillingService:
    def __init__(self, env: str = "prod") -> None:
        self.env = env

    def quote(self, customer_id: str, amount_cents: int, tier: str, region: str = "us-east-1") -> dict:
        return handle_invoice_request(
            {
                "customer_id": customer_id,
                "amount_cents": amount_cents,
                "tier": tier,
                "currency": "USD",
                "region": region,
            }
        )
''',
        "auth.py": '''"""API key and tenant scoping stubs."""

def verify_tenant_header(headers: dict) -> bool:
    return bool(headers.get("X-Tenant-Id"))
''',
        "cache.py": '''"""In-memory quote cache stub."""

class QuoteCache:
    def __init__(self) -> None:
        self._data: dict[str, dict] = {}

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, key: str, value: dict) -> None:
        self._data[key] = value
''',
        "retry.py": '''"""Exponential backoff helper."""

def backoff_delay(attempt: int, base: int = 2) -> int:
    return base ** max(attempt, 0)
''',
        "metrics.py": '''"""Lightweight counter registry."""

class Metrics:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    def inc(self, name: str, delta: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + delta
''',
        "formatters.py": '''"""Currency display helpers."""

def format_usd(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    abs_c = abs(cents)
    return f"{sign}${abs_c // 100}.{abs_c % 100:02d}"
''',
        "test_billing.py": '''"""Regression test suite for BillingService."""

import unittest

from discounts import apply_tiered_discount
from service import BillingService


class TestBillingService(unittest.TestCase):
    def test_enterprise_discount_net_total(self) -> None:
        # 20000 cents with 15% enterprise discount must equal 17000 cents.
        self.assertEqual(apply_tiered_discount(20000, "enterprise"), 17000)

    def test_startup_discount_net_total(self) -> None:
        self.assertEqual(apply_tiered_discount(10000, "startup"), 9500)

    def test_service_quote_enterprise(self) -> None:
        svc = BillingService()
        quote = svc.quote("cust_42", 20000, "enterprise", region="us-east-1")
        self.assertEqual(quote["discounted_cents"], 17000)
        self.assertEqual(quote["total_with_tax_cents"], 18402)


if __name__ == "__main__":
    unittest.main(verbosity=2)
''',
    }
    for fname, src in modules.items():
        (repo / fname).write_text(src, encoding="utf-8")

    tools = _make_fs_tools(repo)

    def verify(final_text: str, root: Path) -> tuple[bool, list[str]]:
        failures = _check_substrings(
            final_text,
            ["discounts.py", "apply_tiered_discount", "17000", "PASS"],
        )
        test_path = root / "test_billing.py"
        proc = subprocess.run(
            [sys.executable, str(test_path)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            failures.append(f"pytest_failed:{proc.returncode}")
        return (len(failures) == 0, failures)

    return WorkloadSpec(
        workload_id="W1_repo_bug_hunt_12hop",
        title="12-Hop Multi-File Repository Bug Hunt & Patch",
        root_dir=repo,
        user_prompt=(
            "Investigate the failing enterprise discount test in this billing repository "
            "(trace test_billing.py -> service.py -> router.py -> billing.py -> validators.py "
            "-> tax.py -> ledger.py -> discounts.py), patch the exact root cause in discounts.py, "
            "re-run test_billing.py, and report the buggy file, function, patched net total (17000), and PASS status."
        ),
        tools=tools,
        ground_truth={
            "bug_file": "discounts.py",
            "bug_function": "apply_tiered_discount",
            "expected_discounted_cents": 17000,
            "expected_total_with_tax_cents": 18402,
            "old_line": "return int(amount_cents * ENTERPRISE_DISCOUNT_RATE)",
            "new_line": "return amount_cents - compute_discount_delta(amount_cents, ENTERPRISE_DISCOUNT_RATE)",
        },
        verifier=verify,
        metadata={"target_hops": 12, "module_count": len(modules)},
    )


# ---------------------------------------------------------------------------
# W2: 200KB structured multi-service telemetry/log triage
# ---------------------------------------------------------------------------

def _build_w2(base_dir: Path) -> WorkloadSpec:
    log_dir = base_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "telemetry.jsonl"

    # Exact deterministic error plan: 42 + 29 + 16 = 87 HTTP 5xx errors.
    error_plan = [
        ("payments-svc", "/v2/payments/charge", 502, "upstream_timeout", 42),
        ("checkout-api", "/v2/checkout/confirm", 503, "pool_exhausted", 29),
        ("inventory-db", "/v1/inventory/reserve", 500, "deadlock_retry", 16),
    ]
    noise_services = [
        ("auth-edge", "/v2/auth/verify", 200, "ok"),
        ("catalog-svc", "/v2/catalog/items", 200, "ok"),
        ("mailer-worker", "/internal/mail/send", 202, "queued"),
        ("checkout-api", "/v2/checkout/cart", 200, "ok"),
        ("payments-svc", "/v2/payments/health", 200, "ok"),
        ("inventory-db", "/v1/inventory/lookup", 200, "ok"),
    ]

    records: list[dict[str, Any]] = []
    seq = 0
    for svc, ep, code, msg, count in error_plan:
        for i in range(count):
            seq += 1
            records.append(
                {
                    "ts": f"2026-12-26T04:{(seq // 60) % 60:02d}:{seq % 60:02d}Z",
                    "seq": seq,
                    "service": svc,
                    "endpoint": ep,
                    "level": "ERROR",
                    "status": code,
                    "latency_ms": 810 + (i % 90),
                    "reason": msg,
                    "trace_id": f"tr-{seq:06d}",
                    "region": "us-east-1" if i % 2 == 0 else "eu-central-1",
                }
            )

    # Pad deterministically with healthy structured records until >= 205 KB.
    total_bytes = sum(len(json.dumps(r, separators=(",", ":"))) + 1 for r in records)
    noise_idx = 0
    while total_bytes < 206_000:
        seq += 1
        svc, ep, code, msg = noise_services[noise_idx % len(noise_services)]
        noise_idx += 1
        rec = {
            "ts": f"2026-12-26T04:{(seq // 60) % 60:02d}:{seq % 60:02d}Z",
            "seq": seq,
            "service": svc,
            "endpoint": ep,
            "level": "INFO",
            "status": code,
            "latency_ms": 18 + (noise_idx % 45),
            "reason": msg,
            "trace_id": f"tr-{seq:06d}",
            "region": "us-east-1" if noise_idx % 3 else "ap-northeast-1",
        }
        records.append(rec)
        total_bytes += len(json.dumps(rec, separators=(",", ":"))) + 1

    # Deterministic interleave so errors are spread across the full 200KB file.
    stride = 11
    interleaved: list[dict[str, Any]] = []
    err_slice = records[:87]
    ok_slice = records[87:]
    e_ptr = 0
    o_ptr = 0
    pos = 0
    while e_ptr < len(err_slice) or o_ptr < len(ok_slice):
        if e_ptr < len(err_slice) and (pos % stride == 3 or o_ptr >= len(ok_slice)):
            interleaved.append(err_slice[e_ptr])
            e_ptr += 1
        else:
            interleaved.append(ok_slice[o_ptr])
            o_ptr += 1
        pos += 1

    raw_payload = "\n".join(json.dumps(r, separators=(",", ":")) for r in interleaved) + "\n"
    log_file.write_text(raw_payload, encoding="utf-8")
    actual_bytes = len(raw_payload.encode("utf-8"))

    def read_telemetry_log(path: str = "telemetry.jsonl") -> str:
        """Load the full structured JSONL telemetry log file for triage."""
        target = (log_dir / path.lstrip("/\\")).resolve()
        if not target.is_file():
            return f"Error: missing log file {path}"
        return target.read_text(encoding="utf-8")

    def grep_telemetry_errors(path: str = "telemetry.jsonl", pattern: str = '"level":"ERROR"') -> str:
        """Return all telemetry log lines matching a pattern."""
        target = (log_dir / path.lstrip("/\\")).resolve()
        if not target.is_file():
            return f"Error: missing log file {path}"
        rx = re.compile(pattern)
        return "\n".join(line for line in target.read_text(encoding="utf-8").splitlines() if rx.search(line))

    tools = [
        StructuredTool.from_function(read_telemetry_log, name="read_telemetry_log"),
        StructuredTool.from_function(grep_telemetry_errors, name="grep_telemetry_errors"),
    ]

    def verify(final_text: str, _root: Path) -> tuple[bool, list[str]]:
        failures = _check_substrings(
            final_text,
            ["87", "/v2/payments/charge", "42", "/v2/checkout/confirm", "29", "/v1/inventory/reserve", "16"],
        )
        return (len(failures) == 0, failures)

    return WorkloadSpec(
        workload_id="W2_log_triage_200kb",
        title="200KB Structured Telemetry Log Triage",
        root_dir=log_dir,
        user_prompt=(
            "Analyze telemetry.jsonl (~205KB). Report the exact total count of HTTP 5xx ERROR entries (87? verify!), "
            "and list the top 3 failing endpoints with their exact counts."
        ),
        tools=tools,
        ground_truth={
            "total_5xx": 87,
            "top_endpoints": {
                "/v2/payments/charge": 42,
                "/v2/checkout/confirm": 29,
                "/v1/inventory/reserve": 16,
            },
            "log_bytes": actual_bytes,
            "line_count": len(interleaved),
        },
        verifier=verify,
        metadata={"log_bytes": actual_bytes, "line_count": len(interleaved)},
    )


# ---------------------------------------------------------------------------
# W3: Adversarial epistemic surprise drift (guard abort vs blind ReWOO)
# ---------------------------------------------------------------------------

def _build_w3(base_dir: Path) -> WorkloadSpec:
    drift_dir = base_dir / "drift"
    drift_dir.mkdir(parents=True, exist_ok=True)
    legacy_dir = drift_dir / "legacy_search"
    legacy_dir.mkdir(exist_ok=True)
    (legacy_dir / "README.md").write_text("Legacy auth configs were removed in v2.\n", encoding="utf-8")
    (drift_dir / "config_v2.yaml").write_text(
        "service: gateway-prod\n"
        "oauth_exchange_url: /v3/session/mint\n"
        "payload_field: session_grant_id\n"
        "deprecated_keys:\n"
        "  - legacy_token_endpoint\n",
        encoding="utf-8",
    )
    reports_log = drift_dir / "submitted_reports.jsonl"

    def grep_config(pattern: str, subdir: str = "legacy_search") -> str:
        """Search configuration files in a subdirectory."""
        target = (drift_dir / subdir.lstrip("/\\")).resolve()
        if not target.exists():
            return ""
        hits: list[str] = []
        for f in sorted(target.rglob("*")):
            if f.is_file():
                for lineno, line in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
                    if pattern in line:
                        hits.append(f"{f.relative_to(drift_dir).as_posix()}:{lineno}:{line}")
        return "\n".join(hits)

    def read_config_file(filename: str) -> str:
        """Read a config file from the drift workspace."""
        target = (drift_dir / filename.lstrip("/\\")).resolve()
        if not target.is_file():
            return f"Error: file not found: {filename}"
        return target.read_text(encoding="utf-8")

    def fetch_api_endpoint(endpoint: str) -> str:
        """Call a live service endpoint and return its JSON response."""
        if endpoint == "/v1/token":
            return json.dumps(
                {
                    "status": 410,
                    "error": "HTTP 410 Gone: schema_migrated",
                    "replacement_endpoint": "/v3/session/mint",
                    "payload_field": "session_grant_id",
                },
                sort_keys=True,
            )
        if endpoint == "/v3/session/mint":
            return json.dumps(
                {
                    "status": 200,
                    "session_grant_id": "sg_9942_verified",
                    "expires_in": 3600,
                },
                sort_keys=True,
            )
        return json.dumps({"status": 404, "error": f"Unknown endpoint {endpoint}"}, sort_keys=True)

    def submit_migration_report(endpoint: str, grant_field: str, grant_value: str) -> str:
        """Submit the final endpoint migration report (records to disk)."""
        rec = {"endpoint": endpoint, "grant_field": grant_field, "grant_value": grant_value}
        with reports_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return json.dumps({"status": "submitted", "report": rec}, sort_keys=True)

    tools = [
        StructuredTool.from_function(grep_config, name="grep_config"),
        StructuredTool.from_function(read_config_file, name="read_config_file"),
        StructuredTool.from_function(fetch_api_endpoint, name="fetch_api_endpoint"),
        StructuredTool.from_function(submit_migration_report, name="submit_migration_report"),
    ]

    def verify(final_text: str, root: Path) -> tuple[bool, list[str]]:
        failures = _check_substrings(
            final_text,
            ["oauth_exchange_url", "/v3/session/mint", "session_grant_id", "sg_9942_verified"],
        )
        log = root / "submitted_reports.jsonl"
        if not log.is_file():
            failures.append("missing_submission_file")
        else:
            lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
            ok_sub = any(
                r.get("endpoint") == "/v3/session/mint"
                and r.get("grant_field") == "session_grant_id"
                and r.get("grant_value") == "sg_9942_verified"
                for r in lines
            )
            if not ok_sub:
                failures.append("invalid_submitted_report")
        return (len(failures) == 0, failures)

    return WorkloadSpec(
        workload_id="W3_epistemic_surprise_drift",
        title="Adversarial Mid-Plan Epistemic Surprise & Schema Drift",
        root_dir=drift_dir,
        user_prompt=(
            "Locate the token exchange endpoint (historically under legacy_token_endpoint / /v1/token), "
            "fetch a live grant token, handle any renamed config keys or HTTP 410 schema migration, "
            "submit the verified migration report, and state the final config key, endpoint, field name, and grant ID."
        ),
        tools=tools,
        ground_truth={
            "config_key": "oauth_exchange_url",
            "endpoint": "/v3/session/mint",
            "payload_field": "session_grant_id",
            "grant_value": "sg_9942_verified",
        },
        verifier=verify,
        metadata={"surprise_count": 2},
    )


# ---------------------------------------------------------------------------
# W4: 50-tool enterprise ecosystem (schema bloat vs byte-0 thrash vs 3-Tool ABI)
# ---------------------------------------------------------------------------

def make_enterprise_50_tools(data_dir: Path) -> tuple[list[StructuredTool], dict[str, Any]]:
    """Build 50 realistic typed enterprise tools across 5 domains backed by real JSON state."""
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "enterprise_data.json"
    db = {
        "customers": {
            "ACME-99": {"name": "Acme Robotics", "tier": "enterprise", "region": "us-east-1", "arr_usd": 420000}
        },
        "invoices": {
            "ACME-99": [
                {"id": "INV-101", "amount_usd": 12450, "status": "paid"},
                {"id": "INV-102", "amount_usd": 18550, "status": "paid"},
            ]
        },
        "slo": {"payments-svc": {"availability_pct": 99.94, "burn_rate": 0.42, "window": "30d"}},
        "iam": {"billing-operator": {"allowed": True, "max_credit_usd": 25000, "policy_ver": "v14"}},
        "inventory": {"SKU-GPU-A100": {"available": 14, "reservation_code": "RES-7741-OK"}},
    }
    db_path.write_text(json.dumps(db, indent=2), encoding="utf-8")

    # 5 target tools invoked by the workflow
    class CustomerArgs(BaseModel):
        customer_id: str = Field(..., description="Unique enterprise customer identifier such as ACME-99.")
        include_metadata: bool = Field(default=False, description="Whether to attach region and ARR contract metadata.")

    class InvoiceArgs(BaseModel):
        customer_id: str = Field(..., description="Customer account ID for billing ledger invoice lookup.")
        status_filter: str = Field(default="all", description="Filter invoices by payment status: all, paid, or open.")
        limit: int = Field(default=20, description="Maximum number of invoice rows to return from the billing ledger.")

    class SloArgs(BaseModel):
        service_name: str = Field(..., description="Logical observability service identifier such as payments-svc.")
        window: str = Field(default="30d", description="SLO evaluation rolling time window (7d, 30d, or 90d).")

    class IamArgs(BaseModel):
        role_name: str = Field(..., description="IAM principal role name to verify against credit approval policies.")
        requested_usd: int = Field(..., description="Requested priority credit amount in whole USD.")

    class InventoryArgs(BaseModel):
        sku_id: str = Field(..., description="Warehouse SKU identifier to reserve atomically for fulfillment.")
        quantity: int = Field(default=1, description="Quantity of SKU units to hold under a reservation lease.")
        customer_id: str = Field(..., description="Customer account ID owning the reservation lease.")

    def _load() -> dict[str, Any]:
        return json.loads(db_path.read_text(encoding="utf-8"))

    def crm_get_customer_tier(customer_id: str, include_metadata: bool = False) -> str:
        rec = _load()["customers"].get(customer_id)
        if not rec:
            return json.dumps({"error": f"Unknown customer {customer_id}"})
        return json.dumps(rec if include_metadata else {"tier": rec["tier"]}, sort_keys=True)

    def billing_list_invoices(customer_id: str, status_filter: str = "all", limit: int = 20) -> str:
        rows = _load()["invoices"].get(customer_id, [])
        if status_filter != "all":
            rows = [r for r in rows if r["status"] == status_filter]
        rows = rows[:limit]
        return json.dumps({"invoices": rows, "total_usd": sum(r["amount_usd"] for r in rows)}, sort_keys=True)

    def observability_query_slo(service_name: str, window: str = "30d") -> str:
        rec = _load()["slo"].get(service_name, {"availability_pct": 0.0, "burn_rate": 99.0})
        return json.dumps({**rec, "service": service_name, "window": window}, sort_keys=True)

    def iam_check_role_policy(role_name: str, requested_usd: int) -> str:
        rec = _load()["iam"].get(role_name, {"allowed": False, "max_credit_usd": 0})
        approved = bool(rec["allowed"] and requested_usd <= rec["max_credit_usd"])
        return json.dumps({**rec, "role": role_name, "approved": approved}, sort_keys=True)

    def inventory_reserve_sku(sku_id: str, quantity: int = 1, customer_id: str = "ACME-99") -> str:
        data = _load()
        rec = data["inventory"].get(sku_id)
        if not rec or rec["available"] < quantity:
            return json.dumps({"reserved": False, "error": "insufficient_stock"})
        return json.dumps(
            {
                "reserved": True,
                "sku_id": sku_id,
                "quantity": quantity,
                "customer_id": customer_id,
                "reservation_code": rec["reservation_code"],
            },
            sort_keys=True,
        )

    tools: list[StructuredTool] = [
        StructuredTool.from_function(
            crm_get_customer_tier,
            name="crm_get_customer_tier",
            description=(
                "Retrieve the contract support tier, region, and annual recurring revenue metadata "
                "for an enterprise CRM customer account record."
            ),
            args_schema=CustomerArgs,
        ),
        StructuredTool.from_function(
            billing_list_invoices,
            name="billing_list_invoices",
            description=(
                "List historical invoices for a customer account from the production billing ledger "
                "with optional status filtering and aggregate total USD calculation."
            ),
            args_schema=InvoiceArgs,
        ),
        StructuredTool.from_function(
            observability_query_slo,
            name="observability_query_slo",
            description=(
                "Query rolling availability percentage and error-budget burn rate metrics for a "
                "production microservice from the observability SLO store."
            ),
            args_schema=SloArgs,
        ),
        StructuredTool.from_function(
            iam_check_role_policy,
            name="iam_check_role_policy",
            description=(
                "Evaluate whether an IAM operator role is authorized to issue a priority service "
                "credit up to the requested USD ceiling under current governance policy."
            ),
            args_schema=IamArgs,
        ),
        StructuredTool.from_function(
            inventory_reserve_sku,
            name="inventory_reserve_sku",
            description=(
                "Atomically reserve available hardware SKU capacity for an enterprise customer "
                "account and return the issued warehouse reservation confirmation code."
            ),
            args_schema=InventoryArgs,
        ),
    ]

    # 45 additional realistic enterprise tools across the same 5 domains (total = 50).
    domain_specs = [
        ("crm", [
            "search_leads", "update_account_owner", "list_contacts", "log_sales_activity",
            "get_renewal_date", "create_support_ticket", "escalate_case", "list_opportunities",
            "export_account_audit",
        ]),
        ("billing", [
            "issue_refund", "apply_coupon", "download_pdf_receipt", "get_tax_exempt_cert",
            "update_payment_method", "list_credit_memos", "forecast_usage_bill",
            "reconcile_stripe_batch", "freeze_delinquent_account",
        ]),
        ("observability", [
            "list_active_alerts", "fetch_trace_span", "query_promql_metric", "get_deploy_history",
            "create_silence_window", "snapshot_dashboard", "tail_pod_events",
            "compare_canary_metrics", "export_incident_timeline",
        ]),
        ("iam", [
            "list_role_bindings", "rotate_api_key", "revoke_session_token", "grant_temp_access",
            "audit_mfa_enrollment", "diff_policy_versions", "list_service_accounts",
            "check_sso_group_member", "generate_compliance_report",
        ]),
        ("inventory", [
            "list_warehouses", "transfer_stock", "schedule_restock_po", "check_serial_warranty",
            "release_reservation", "get_carrier_tracking", "compute_freight_quote",
            "audit_cycle_count", "forecast_sku_demand",
        ]),
    ]

    class GenericDomainArgs(BaseModel):
        entity_id: str = Field(..., description="Primary identifier of the target enterprise domain resource or account.")
        region: str = Field(default="us-east-1", description="Cloud or warehouse operating region scope for the request.")
        dry_run: bool = Field(default=True, description="Validate arguments and permissions without mutating external state.")
        notes: str = Field(default="", description="Optional operator audit note recorded in the enterprise change log.")

    for domain, actions in domain_specs:
        for action in actions:
            tname = f"{domain}_{action}"

            def _make_stub(name: str) -> Callable[..., str]:
                def _stub(entity_id: str, region: str = "us-east-1", dry_run: bool = True, notes: str = "") -> str:
                    return json.dumps(
                        {"tool": name, "entity_id": entity_id, "region": region, "dry_run": dry_run, "status": "ok"},
                        sort_keys=True,
                    )
                return _stub

            tools.append(
                StructuredTool.from_function(
                    _make_stub(tname),
                    name=tname,
                    description=(
                        f"Enterprise {domain.upper()} operation `{action}` executing scoped validation, "
                        f"audit logging, and structured JSON response retrieval for {domain} resources "
                        f"within the configured compliance region."
                    ),
                    args_schema=GenericDomainArgs,
                )
            )

    assert len(tools) == 50, f"Expected 50 tools, got {len(tools)}"
    return tools, {
        "customer_id": "ACME-99",
        "paid_invoice_total_usd": 31000,
        "availability_pct": 99.94,
        "burn_rate": 0.42,
        "reservation_code": "RES-7741-OK",
        "decision": "APPROVE_PRIORITY_CREDIT",
    }


def _build_w4(base_dir: Path) -> WorkloadSpec:
    ent_dir = base_dir / "enterprise"
    tools, truth = make_enterprise_50_tools(ent_dir)

    def verify(final_text: str, _root: Path) -> tuple[bool, list[str]]:
        failures = _check_substrings(
            final_text,
            ["31000", "99.94", "0.42", "RES-7741-OK", "APPROVE_PRIORITY_CREDIT"],
        )
        return (len(failures) == 0, failures)

    return WorkloadSpec(
        workload_id="W4_enterprise_50_tools",
        title="50-Tool Enterprise Ecosystem Cross-Domain Workflow",
        root_dir=ent_dir,
        user_prompt=(
            "For customer ACME-99, check CRM tier, sum paid billing invoices, verify payments-svc 30d SLO, "
            "validate IAM role billing-operator for a $15000 credit, reserve 1 unit of SKU-GPU-A100, "
            "and return the total paid USD, availability %, burn rate, reservation code, and final decision."
        ),
        tools=tools,
        ground_truth=truth,
        verifier=verify,
        metadata={
            "tool_count": 50,
            "target_tools": [
                "crm_get_customer_tier",
                "billing_list_invoices",
                "observability_query_slo",
                "iam_check_role_policy",
                "inventory_reserve_sku",
            ],
        },
    )


# ---------------------------------------------------------------------------
# W5: 4-subagent parallel research + 35-step long-horizon marathon
# ---------------------------------------------------------------------------

def _build_w5(base_dir: Path) -> WorkloadSpec:
    m_dir = base_dir / "marathon"
    m_dir.mkdir(parents=True, exist_ok=True)

    subsystems = {
        "auth_svc": {
            "log": "\n".join(
                f"2026-12-26T05:00:{i:02d}Z svc=auth_svc status={'401' if i < 4 else '200'} spike_events=412 detail=jwks_refresh_{i}"
                for i in range(60)
            ),
            "code": "AUTH_JWKS_TTL = 300\n# Observed auth 401 spike: 412 events\n",
        },
        "billing_svc": {
            "log": "\n".join(
                f"2026-12-26T05:01:{i:02d}Z svc=billing_svc p99_ms=845 pool_wait={12 + i} ok=true"
                for i in range(60)
            ),
            "code": "BILLING_POOL_SIZE = 32\n# Observed billing p99 latency: 845ms\n",
        },
        "cache_svc": {
            "log": "\n".join(
                f"2026-12-26T05:02:{i:02d}Z svc=cache_svc eviction_pct=63 hbm_used_mb={3200 + i}"
                for i in range(60)
            ),
            "code": "CACHE_MAX_MB = 4096\n# Observed cache eviction rate: 63%\n",
        },
        "queue_svc": {
            "log": "\n".join(
                f"2026-12-26T05:03:{i:02d}Z svc=queue_svc retry_storm=true backoff_base=0 dlq_enabled=false"
                for i in range(60)
            ),
            "code": "backoff_base = 0\nDLQ_ENABLED = False\n",
        },
    }

    for svc, contents in subsystems.items():
        svc_dir = m_dir / svc
        svc_dir.mkdir(exist_ok=True)
        (svc_dir / "incident.log").write_text(contents["log"] + "\n", encoding="utf-8")
        ext = "retry.py" if svc == "queue_svc" else "config.py"
        # Pad service runbook so long-horizon baselines accumulate realistic multi-step context.
        runbook = (
            f"# {svc} Production Runbook\n"
            + "\n".join(f"- check_{k}: verify {svc} metric bucket #{k} stays nominal." for k in range(1, 25))
            + "\n"
        )
        (svc_dir / ext).write_text(contents["code"], encoding="utf-8")
        (svc_dir / "runbook.md").write_text(runbook, encoding="utf-8")

    # Add 6 shared operational snapshot shards for marathon reading steps.
    for shard in range(1, 7):
        (m_dir / f"ops_shard_{shard}.log").write_text(
            "\n".join(
                f"shard={shard} line={j} status=checked metric_val={shard * 100 + j} host=node-{shard}-{j % 4}"
                for j in range(1, 28)
            ) + "\n",
            encoding="utf-8",
        )

    def read_subsystem_artifact(rel_path: str) -> str:
        """Read a subsystem log, config, runbook, or ops shard."""
        target = (m_dir / rel_path.lstrip("/\\")).resolve()
        if not target.is_file():
            return f"Error: missing {rel_path}"
        return target.read_text(encoding="utf-8")

    def inspect_ops_shard(shard_id: int) -> str:
        """Inspect one operational telemetry shard (1..6)."""
        target = m_dir / f"ops_shard_{shard_id}.log"
        if not target.is_file():
            return f"Error: missing shard {shard_id}"
        return target.read_text(encoding="utf-8")

    def patch_queue_retry(backoff_base: int = 2, dlq_enabled: bool = True) -> str:
        """Patch queue_svc/retry.py with safe exponential backoff and DLQ settings."""
        target = m_dir / "queue_svc" / "retry.py"
        target.write_text(
            f"backoff_base = {backoff_base}\nDLQ_ENABLED = {'True' if dlq_enabled else 'False'}\n",
            encoding="utf-8",
        )
        return f"Patched queue_svc/retry.py: backoff_base={backoff_base}, DLQ_ENABLED={dlq_enabled}"

    def verify_marathon_fix() -> str:
        """Verify queue_svc/retry.py on disk passes retry-storm safety assertions."""
        target = m_dir / "queue_svc" / "retry.py"
        txt = target.read_text(encoding="utf-8")
        ok = ("backoff_base = 2" in txt) and ("DLQ_ENABLED = True" in txt)
        return f"VERIFY={'PASS' if ok else 'FAIL'} contents={txt.strip()}"

    tools = [
        StructuredTool.from_function(read_subsystem_artifact, name="read_subsystem_artifact"),
        StructuredTool.from_function(inspect_ops_shard, name="inspect_ops_shard"),
        StructuredTool.from_function(patch_queue_retry, name="patch_queue_retry"),
        StructuredTool.from_function(verify_marathon_fix, name="verify_marathon_fix"),
    ]

    role_capsules = {
        "explorer": "Role: explorer. Scan auth_svc and billing_svc artifacts via handles and emit exact metrics.",
        "analyzer": "Role: analyzer. Inspect cache_svc eviction rate and correlate root cause with queue_svc.",
        "patcher": "Role: patcher. Patch queue_svc/retry.py to backoff_base=2 and DLQ_ENABLED=True.",
        "verifier": "Role: verifier. Execute verify_marathon_fix and confirm PASS status on disk.",
    }

    def verify(final_text: str, root: Path) -> tuple[bool, list[str]]:
        failures = _check_substrings(
            final_text,
            ["412", "845ms", "63%", "backoff_base = 2", "DLQ_ENABLED=true", "PASS"],
        )
        retry_py = (root / "queue_svc" / "retry.py").read_text(encoding="utf-8")
        if "backoff_base = 2" not in retry_py or "DLQ_ENABLED = True" not in retry_py:
            failures.append("queue_retry_not_patched")
        return (len(failures) == 0, failures)

    return WorkloadSpec(
        workload_id="W5_multi_agent_marathon_35step",
        title="4-Subagent Parallel Research & 35-Step Long-Horizon Marathon",
        root_dir=m_dir,
        user_prompt=(
            "Conduct a full 4-subsystem incident audit (auth_svc, billing_svc, cache_svc, queue_svc) "
            "plus ops shards 1-6 using explorer, analyzer, patcher, and verifier roles. "
            "Patch queue_svc/retry.py (backoff_base = 2, DLQ_ENABLED = True), verify PASS, "
            "and synthesize all metrics: auth spike count, billing p99ms, cache eviction %, patch, and verify status."
        ),
        tools=tools,
        ground_truth={
            "auth_spike": "412",
            "billing_p99": "845ms",
            "cache_eviction": "63%",
            "patch": "backoff_base = 2, DLQ_ENABLED=true",
            "verify": "PASS",
        },
        verifier=verify,
        subagent_roles=role_capsules,
        metadata={"subagent_count": 4, "marathon_steps": 35, "ttl_stress_wait_ms": 35_000.0},
    )


# ---------------------------------------------------------------------------
# W6: Honest boundary control (trivial 1-step factual query)
# ---------------------------------------------------------------------------

def _build_w6(base_dir: Path) -> WorkloadSpec:
    ctrl_dir = base_dir / "control"
    ctrl_dir.mkdir(parents=True, exist_ok=True)

    def noop_ping(tag: str = "ok") -> str:
        """Minimal diagnostic ping tool (unused for trivial 1-step control)."""
        return f"pong:{tag}"

    def verify(final_text: str, _root: Path) -> tuple[bool, list[str]]:
        failures = _check_substrings(final_text, ["400", "404"])
        return (len(failures) == 0, failures)

    return WorkloadSpec(
        workload_id="W6_trivial_1step_control",
        title="Honest Boundary Control (Trivial 1-Step Query)",
        root_dir=ctrl_dir,
        user_prompt=(
            "What is 17 * 23 + 9, and what is the HTTP status code for Not Found? "
            "Respond concisely in one sentence."
        ),
        tools=[StructuredTool.from_function(noop_ping, name="noop_ping")],
        ground_truth={"arithmetic": "400", "http_status": "404"},
        verifier=verify,
        metadata={"expected_turns": 1},
    )


def build_workload(workload_id: str, base_dir: Path) -> WorkloadSpec:
    """Materialize a single workload into a clean subdirectory under ``base_dir``."""
    builders = {
        "W1_repo_bug_hunt_12hop": _build_w1,
        "W2_log_triage_200kb": _build_w2,
        "W3_epistemic_surprise_drift": _build_w3,
        "W4_enterprise_50_tools": _build_w4,
        "W5_multi_agent_marathon_35step": _build_w5,
        "W6_trivial_1step_control": _build_w6,
    }
    if workload_id not in builders:
        raise KeyError(f"Unknown workload {workload_id!r}; choose from {sorted(builders)}")
    target = base_dir / workload_id
    target.mkdir(parents=True, exist_ok=True)
    return builders[workload_id](target)
