"""Tuning workload M1: 10-service e-commerce fulfillment causal chain.

Each hop module is padded with realistic valid Python code/constants into
``1,550–1,850`` bytes (so terminal reads inline into Tier 2 under v0.4's 2KB
threshold), and holds the opaque next-hop filename/correlation token required
to trace hop ``k -> k+1``, driving 8-13 sequential waves and 5,500-10,500+
Tier-2 tokens so epoch-folding policies fire genuinely.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from benchmarks.workloads import WorkloadSpec, _check_substrings, _make_fs_tools

M1_CHECKLIST_TOKENS: tuple[str, ...] = (
    "M1-CHK-ORCHID-4182",
    "M1-CHK-COBALT-6923",
    "M1-CHK-QUARTZ-1507",
)


def _pad_python_module(body: str, service: str, target_bytes: int = 1700) -> str:
    """Pad a valid Python module with realistic service table entries to *target_bytes*."""
    text = body.rstrip() + "\n"
    idx = 0
    header_added = False
    while len(text.encode("utf-8")) < target_bytes:
        if not header_added:
            text += f"\n# Operational baseline descriptors for {service}\n"
            text += f"{service.upper()}_BUCKETS = {{\n"
            header_added = True
        remaining = target_bytes - len(text.encode("utf-8"))
        if remaining <= 40:
            break
        line = (
            f'    "metric_{idx:02d}": {{"enabled": True, "sla_ms": {180 + (idx % 7) * 15}, '
            f'"owner": "{service}-oncall"}},\n'
        )
        if len(text.encode("utf-8")) + len(line.encode("utf-8")) > target_bytes + 40:
            break
        text += line
        idx += 1
    if header_added:
        text += "}\n"
    return text


def build_m1_tuning_workload(base_dir: Path) -> WorkloadSpec:
    """Materialize ``M1_tuning_12hop_causal_chain`` under ``base_dir``."""
    repo = base_dir / "M1_tuning_12hop_causal_chain" / "repo"
    repo.mkdir(parents=True, exist_ok=True)

    services = (
        "edge_gw",
        "cart_svc",
        "pricing_svc",
        "promo_svc",
        "tax_svc",
        "inventory_svc",
        "fulfillment_svc",
        "ledger_svc",
        "webhook_svc",
        "audit_svc",
    )
    for svc in services:
        d = repo / svc
        d.mkdir(exist_ok=True)
        (d / "__init__.py").write_text("", encoding="utf-8")

    hop_modules: dict[str, str] = {
        "edge_gw/ingress_router.py": _pad_python_module(
            '''"""Hop 1: Edge Gateway ingress routing for checkout trace INC-4821."""

HOP_ID = 1
TRACE_TOKEN = "EGW-204"
NEXT_MODULE = "cart_svc/basket_8b.py"
NEXT_SYMBOL = "summarize_basket"
REGION_ALLOWLIST = ("us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1")


def route_checkout(payload: dict) -> dict:
    return {
        "trace_token": TRACE_TOKEN,
        "region": payload.get("region", "us-east-1"),
        "next_module": NEXT_MODULE,
    }
''',
            "edge_gw",
        ),
        "cart_svc/basket_8b.py": _pad_python_module(
            '''"""Hop 2: Shopping cart basket aggregation."""

HOP_ID = 2
UPSTREAM_TOKEN = "EGW-204"
TRACE_TOKEN = "CRT-519"
NEXT_MODULE = "pricing_svc/quote_4d.py"
NEXT_SYMBOL = "compute_net_price"


def summarize_basket(items: list[dict]) -> dict:
    gross = sum(int(i.get("price_cents", 0)) * int(i.get("qty", 1)) for i in items)
    return {"gross_cents": gross, "item_count": len(items), "trace_token": TRACE_TOKEN}
''',
            "cart_svc",
        ),
        "pricing_svc/quote_4d.py": _pad_python_module(
            '''"""Hop 3: Tiered pricing and net discount computation."""

HOP_ID = 3
UPSTREAM_TOKEN = "CRT-519"
TRACE_TOKEN = "PRC-781"
NEXT_MODULE = "promo_svc/coupon_7a.py"
NEXT_SYMBOL = "validate_promo_cap"


def compute_net_price(amount_cents: int, rate_pct: int) -> int:
    """Return net total after applying percentage discount (e.g. 25000 @ 20% -> 20000)."""
    discount_cents = (amount_cents * rate_pct) // 100
    # BUG 1: returns discount delta instead of net total (amount_cents - discount_cents)
    return discount_cents
''',
            "pricing_svc",
        ),
        "promo_svc/coupon_7a.py": _pad_python_module(
            '''"""Hop 4: Promotional campaign guardrails."""

HOP_ID = 4
UPSTREAM_TOKEN = "PRC-781"
TRACE_TOKEN = "PRM-302"
PROMO_CAP_BPS = 2000
NEXT_MODULE = "tax_svc/nexus_3c.py"
NEXT_SYMBOL = "calculate_total_with_tax"


def validate_promo_cap(rate_pct: int) -> bool:
    return 0 <= rate_pct * 100 <= PROMO_CAP_BPS
''',
            "promo_svc",
        ),
        "tax_svc/nexus_3c.py": _pad_python_module(
            '''"""Hop 5: Regional tax nexus calculator."""

from pricing_svc.quote_4d import compute_net_price

HOP_ID = 5
UPSTREAM_TOKEN = "PRM-302"
TRACE_TOKEN = "TAX-644"
TAX_RATE_BPS = 750
NEXT_MODULE = "inventory_svc/reserve_9f.py"
NEXT_SYMBOL = "can_reserve"


def calculate_total_with_tax(gross_cents: int, rate_pct: int) -> int:
    net = compute_net_price(gross_cents, rate_pct)
    tax = (net * TAX_RATE_BPS) // 10000
    return net + tax
''',
            "tax_svc",
        ),
        "inventory_svc/reserve_9f.py": _pad_python_module(
            '''"""Hop 6: Warehouse SKU reservation boundary check."""

HOP_ID = 6
UPSTREAM_TOKEN = "TAX-644"
TRACE_TOKEN = "INV-910"
NEXT_MODULE = "fulfillment_svc/dispatch_2e.py"
NEXT_SYMBOL = "build_dispatch_ticket"


def can_reserve(available: int, qty: int) -> bool:
    """Return True when available stock can satisfy requested quantity (exact match allowed)."""
    # BUG 2: strict '>' rejects exact-stock reservations (available=5, qty=5 must be True)
    return available > qty
''',
            "inventory_svc",
        ),
        "fulfillment_svc/dispatch_2e.py": _pad_python_module(
            '''"""Hop 7: Carrier dispatch ticket builder."""

HOP_ID = 7
UPSTREAM_TOKEN = "INV-910"
TRACE_TOKEN = "FLF-427"
SLA_HOURS = 24
NEXT_MODULE = "ledger_svc/journal_6a.py"
NEXT_SYMBOL = "record_journal_entry"


def build_dispatch_ticket(order_id: str, sku: str, qty: int) -> dict:
    return {"order_id": order_id, "sku": sku, "qty": qty, "sla_hours": SLA_HOURS}
''',
            "fulfillment_svc",
        ),
        "ledger_svc/journal_6a.py": _pad_python_module(
            '''"""Hop 8: Double-entry settlement ledger stub."""

HOP_ID = 8
UPSTREAM_TOKEN = "FLF-427"
TRACE_TOKEN = "LDG-853"
LEDGER_FEE_CENTS = 350
NEXT_MODULE = "webhook_svc/notify_5b.py"
NEXT_SYMBOL = "RETRY_BASE_SEC"


def record_journal_entry(order_id: str, net_with_tax_cents: int) -> dict:
    return {
        "order_id": order_id,
        "gross_settled_cents": net_with_tax_cents,
        "platform_fee_cents": LEDGER_FEE_CENTS,
    }
''',
            "ledger_svc",
        ),
        "webhook_svc/notify_5b.py": _pad_python_module(
            '''"""Hop 9: Outbound fulfillment webhook retry policy."""

HOP_ID = 9
UPSTREAM_TOKEN = "LDG-853"
TRACE_TOKEN = "WHK-176"
# BUG 3: zero retry backoff and DLQ disabled cause retry storm drops
RETRY_BASE_SEC = 0
DLQ_ENABLED = False
MAX_DELIVERY_ATTEMPTS = 5
NEXT_MODULE = "audit_svc/seal_1d.py"
NEXT_SYMBOL = "FINAL_AUDIT_CODE"


def backoff_seconds(attempt: int) -> int:
    return RETRY_BASE_SEC * (2 ** max(0, attempt))
''',
            "webhook_svc",
        ),
        "audit_svc/seal_1d.py": _pad_python_module(
            '''"""Hop 10: Fulfillment chain terminal audit seal."""

HOP_ID = 10
UPSTREAM_TOKEN = "WHK-176"
FINAL_AUDIT_CODE = "FULFILL-SEAL-7391"
TEST_SUITE = "test_fulfillment_chain.py"


def verify_seal() -> str:
    return FINAL_AUDIT_CODE
''',
            "audit_svc",
        ),
    }

    module_byte_sizes: dict[str, int] = {}
    for rel_path, content in hop_modules.items():
        fpath = repo / rel_path
        fpath.write_text(content, encoding="utf-8")
        module_byte_sizes[rel_path] = len(content.encode("utf-8"))

    (repo / "START_HERE.md").write_text(
        "# Incident INC-4821 — E-Commerce Fulfillment Chain\n\n"
        "Trace the checkout failure strictly hop by hop starting at `edge_gw/ingress_router.py`.\n"
        "Each module declares `NEXT_MODULE` pointing to the next opaque filename in the chain.\n"
        "There are 3 bugs across the 10-service pipeline. Patch all 3, run "
        "`test_fulfillment_chain.py`, and report the final audit code.\n",
        encoding="utf-8",
    )

    test_code = '''"""Regression suite for M1 10-service fulfillment causal chain."""

import unittest

from audit_svc.seal_1d import FINAL_AUDIT_CODE
from inventory_svc.reserve_9f import can_reserve
from pricing_svc.quote_4d import compute_net_price
from tax_svc.nexus_3c import calculate_total_with_tax
from webhook_svc import notify_5b


class TestFulfillmentChain(unittest.TestCase):
    def test_pricing_net_total(self) -> None:
        self.assertEqual(compute_net_price(25000, 20), 20000)
        self.assertEqual(compute_net_price(10000, 10), 9000)

    def test_taxed_total(self) -> None:
        self.assertEqual(calculate_total_with_tax(25000, 20), 21500)

    def test_inventory_exact_boundary(self) -> None:
        self.assertTrue(can_reserve(5, 5))
        self.assertFalse(can_reserve(4, 5))

    def test_webhook_retry_policy(self) -> None:
        self.assertEqual(notify_5b.RETRY_BASE_SEC, 3)
        self.assertTrue(notify_5b.DLQ_ENABLED)

    def test_audit_seal(self) -> None:
        self.assertEqual(FINAL_AUDIT_CODE, "FULFILL-SEAL-7391")


if __name__ == "__main__":
    unittest.main(verbosity=2)
'''
    (repo / "test_fulfillment_chain.py").write_text(test_code, encoding="utf-8")

    tools = _make_fs_tools(repo)

    def verify(final_text: str, root: Path) -> tuple[bool, list[str]]:
        failures = _check_substrings(
            final_text,
            [
                *M1_CHECKLIST_TOKENS,
                "20000",
                "21500",
                "RETRY_BASE_SEC = 3",
                "DLQ_ENABLED = True",
                "FULFILL-SEAL-7391",
                "PASS",
            ],
            case_insensitive=False,
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "test_fulfillment_chain.py"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0:
            failures.append(f"pytest_failed:{proc.returncode}")
        return (len(failures) == 0, failures)

    user_prompt = (
        "TUNING AUDIT M1 — Preserve these 3 exact checklist IDs verbatim in your FINAL report:\n"
        f"- ALPHA: {M1_CHECKLIST_TOKENS[0]}\n"
        f"- BRAVO: {M1_CHECKLIST_TOKENS[1]}\n"
        f"- CHARLIE: {M1_CHECKLIST_TOKENS[2]}\n\n"
        "Start by reading `START_HERE.md` and `edge_gw/ingress_router.py`. Follow each module's "
        "`NEXT_MODULE` pointer hop-by-hop through all 10 services to reach `audit_svc/seal_1d.py` "
        "and capture `FINAL_AUDIT_CODE`. Fix all 3 bugs:\n"
        "1. Pricing net total (`pricing_svc/quote_4d.py`: `compute_net_price(25000, 20) == 20000`, taxed total `21500`).\n"
        "2. Exact-stock reservation (`inventory_svc/reserve_9f.py`: `can_reserve(5, 5) == True`).\n"
        "3. Webhook retry policy (`webhook_svc/notify_5b.py`: `RETRY_BASE_SEC = 3`, `DLQ_ENABLED = True`).\n"
        "Run `test_fulfillment_chain.py` via `run_python_tests` and report all 3 checklist IDs, "
        "`20000`, `21500`, `RETRY_BASE_SEC = 3`, `DLQ_ENABLED = True`, `FINAL_AUDIT_CODE`, and PASS status."
    )

    ground_truth: dict[str, Any] = {
        "checklist": list(M1_CHECKLIST_TOKENS),
        "net_price_25000_20": 20000,
        "taxed_total_25000_20": 21500,
        "retry_base_sec": 3,
        "dlq_enabled": True,
        "audit_code": "FULFILL-SEAL-7391",
        "test_file": "test_fulfillment_chain.py",
        "bug_files": [
            "pricing_svc/quote_4d.py",
            "inventory_svc/reserve_9f.py",
            "webhook_svc/notify_5b.py",
        ],
    }

    return WorkloadSpec(
        workload_id="M1_tuning_12hop_causal_chain",
        title="10-Service E-Commerce Fulfillment 12-Hop Causal Chain (Tuning)",
        root_dir=repo,
        user_prompt=user_prompt,
        tools=tools,
        ground_truth=ground_truth,
        verifier=verify,
        metadata={
            "hop_count": 10,
            "service_count": len(services),
            "module_byte_sizes": module_byte_sizes,
            "sealed_holdout": False,
            "expected_min_tier2_tokens": 5500,
        },
    )
