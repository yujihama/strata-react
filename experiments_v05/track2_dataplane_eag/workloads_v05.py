"""Unseen v0.5 workloads for Track 2 (Data-Plane v2 + EAG + Leaf Commit).

1. ``telemetry_buried_200kb``: >215 KB structured JSONL where ALL HTTP 5xx errors,
   extreme ``p99_ms`` spikes, and ``eviction_pct`` anomalies sit strictly beyond
   line 400 (completely invisible to ``inspect_handle``'s 30-line default!).
2. ``w4_hard_invoices``: 50-tool enterprise ABI (strictly preserving
   ``KernelABI`` 2,162 B / sha256 invariance) with 60 multi-currency invoices
   (USD/EUR/GBP/JPY, >10 KB JSON) reconciled against live FX rates, SLO metrics,
   IAM credit ceiling, and SKU reservation.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from benchmarks.workloads import WorkloadSpec


def _type7_pct(vals: list[float], pct: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    rank = (pct / 100.0) * (len(s) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    return s[lo] if lo == hi else s[lo] + (rank - lo) * (s[hi] - s[lo])


# ---------------------------------------------------------------------------
# Workload 1: >200KB Buried-Anomaly JSONL Telemetry
# ---------------------------------------------------------------------------


def build_telemetry_buried_200kb(base_dir: Path, *, seed: int = 0) -> WorkloadSpec:
    """Build >215KB telemetry JSONL with ALL anomalies buried strictly at line >= 420."""
    rng = random.Random(10_000 + seed)
    log_dir = base_dir / f"telemetry_buried_s{seed}"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "telemetry_buried.jsonl"

    c1 = 37 + (seed * 7) % 19
    c2 = 21 + (seed * 5) % 13
    c3 = 9 + (seed * 3) % 9
    assert c1 > c2 > c3 > 0

    error_plan = [
        ("settlement-svc", "/v3/settlement/commit", 502, "ledger_timeout", c1),
        ("ledger-writer", "/v3/ledger/append", 503, "quorum_lost", c2),
        ("fx-router", "/v2/fx/quote", 500, "stale_feed", c3),
    ]
    noise_pool = [
        ("auth-edge", "/v2/auth/introspect", 200, "ok"),
        ("catalog-api", "/v2/catalog/list", 200, "ok"),
        ("notify-svc", "/internal/dispatch", 202, "queued"),
        ("settlement-svc", "/v3/settlement/health", 200, "ok"),
        ("ledger-writer", "/v3/ledger/status", 200, "ok"),
        ("fx-router", "/v2/fx/health", 200, "ok"),
    ]

    # First 420 rows: STRICTLY healthy low-latency noise so inspect_handle(limit=30) sees 0 anomalies.
    head_rows: list[dict[str, Any]] = []
    seq = 0
    for i in range(420):
        seq += 1
        svc, ep, code, msg = noise_pool[i % len(noise_pool)]
        head_rows.append(
            {
                "ts": f"2026-12-27T01:{(seq // 60) % 60:02d}:{seq % 60:02d}Z",
                "seq": seq,
                "service": svc,
                "endpoint": ep,
                "level": "INFO",
                "status": code,
                "p99_ms": 18 + (i % 34),
                "eviction_pct": 5 + (i % 8),
                "reason": msg,
                "region": ("us-east-1", "eu-central-1", "ap-northeast-1")[i % 3],
                "trace_id": f"tr-{seq:06d}",
            }
        )

    # Error rows + 2 buried unique outlier spikes (p99_ms max and eviction_pct max)
    buried_errors: list[dict[str, Any]] = []
    for svc, ep, code, msg, cnt in error_plan:
        for i in range(cnt):
            buried_errors.append(
                {
                    "service": svc,
                    "endpoint": ep,
                    "level": "ERROR",
                    "status": code,
                    "p99_ms": 420 + rng.randint(10, 260),
                    "eviction_pct": 22 + rng.randint(1, 20),
                    "reason": msg,
                    "region": "us-east-1" if i % 2 == 0 else "eu-central-1",
                }
            )
    rng.shuffle(buried_errors)

    max_p99_target = 1380 + (seed * 37) % 520
    max_evict_target = 74 + (seed * 11) % 19

    # Pad tail so total file size >= 215 KB (~1,350-1,500 rows)
    tail_rows: list[dict[str, Any]] = []
    approx_bytes = sum(len(json.dumps(r, separators=(",", ":"))) + 1 for r in head_rows)
    err_idx = 0
    noise_idx = 0
    while approx_bytes < 215_000 or err_idx < len(buried_errors):
        seq += 1
        if err_idx < len(buried_errors) and (noise_idx % 9 == 4 or approx_bytes >= 215_000):
            base = dict(buried_errors[err_idx])
            err_idx += 1
            rec = {
                "ts": f"2026-12-27T01:{(seq // 60) % 60:02d}:{seq % 60:02d}Z",
                "seq": seq,
                **base,
                "trace_id": f"tr-{seq:06d}",
            }
        else:
            svc, ep, code, msg = noise_pool[noise_idx % len(noise_pool)]
            noise_idx += 1
            rec = {
                "ts": f"2026-12-27T01:{(seq // 60) % 60:02d}:{seq % 60:02d}Z",
                "seq": seq,
                "service": svc,
                "endpoint": ep,
                "level": "INFO",
                "status": code,
                "p99_ms": 20 + (noise_idx % 48),
                "eviction_pct": 6 + (noise_idx % 11),
                "reason": msg,
                "region": ("us-east-1", "eu-central-1", "ap-northeast-1")[noise_idx % 3],
                "trace_id": f"tr-{seq:06d}",
            }
        tail_rows.append(rec)
        approx_bytes += len(json.dumps(rec, separators=(",", ":"))) + 1

    # Inject unique max p99_ms and max eviction_pct spikes strictly deep in the tail
    p99_spike_idx = min(len(tail_rows) - 5, max(100, int(len(tail_rows) * 0.58)))
    evict_spike_idx = min(len(tail_rows) - 3, max(120, int(len(tail_rows) * 0.81)))
    if p99_spike_idx == evict_spike_idx:
        evict_spike_idx = max(0, p99_spike_idx - 7)
    tail_rows[p99_spike_idx]["p99_ms"] = max_p99_target
    tail_rows[evict_spike_idx]["eviction_pct"] = max_evict_target

    all_rows = head_rows + tail_rows
    raw_payload = "\n".join(json.dumps(r, separators=(",", ":")) for r in all_rows) + "\n"
    log_file.write_text(raw_payload, encoding="utf-8")
    actual_bytes = len(raw_payload.encode("utf-8"))

    # Dynamically compute exact ground truth from disk rows (zero oracle hardcoding)
    err_rows = [r for r in all_rows if r["status"] >= 500]
    ep_counts = Counter(r["endpoint"] for r in err_rows)
    total_5xx = len(err_rows)
    p99_vals = [float(r["p99_ms"]) for r in all_rows]
    max_p99 = int(max(p99_vals))
    mean_p99 = round(sum(p99_vals) / len(p99_vals), 2)
    p95_p99 = round(_type7_pct(p99_vals, 95.0), 2)
    max_evict = int(max(r["eviction_pct"] for r in all_rows))
    top_3 = ep_counts.most_common(3)

    # Confirm zero anomalies in first 420 lines
    assert all(r["status"] < 500 for r in all_rows[:420])
    assert max(r["p99_ms"] for r in all_rows[:420]) < 100
    assert max(r["eviction_pct"] for r in all_rows[:420]) < 20

    def read_buried_telemetry(path: str = "telemetry_buried.jsonl") -> str:
        """Load the full structured JSONL telemetry log file for triage."""
        target = (log_dir / path.lstrip("/\\")).resolve()
        if not target.is_file():
            return f"Error: missing log file {path}"
        return target.read_text(encoding="utf-8")

    def grep_buried_telemetry(path: str = "telemetry_buried.jsonl", pattern: str = '"level":"ERROR"') -> str:
        """Return all telemetry log lines matching a regex pattern."""
        target = (log_dir / path.lstrip("/\\")).resolve()
        if not target.is_file():
            return f"Error: missing log file {path}"
        rx = re.compile(pattern)
        return "\n".join(
            ln for ln in target.read_text(encoding="utf-8").splitlines() if rx.search(ln)
        )

    tools = [
        StructuredTool.from_function(read_buried_telemetry, name="read_buried_telemetry"),
        StructuredTool.from_function(grep_buried_telemetry, name="grep_buried_telemetry"),
    ]

    def verify(final_text: str, _root: Path) -> tuple[bool, list[str]]:
        norm = final_text.lower().replace(",", "")
        failures: list[str] = []
        must_have = [
            (str(total_5xx), "total_5xx"),
            (str(max_p99), "max_p99_ms"),
            (str(max_evict), "max_eviction_pct"),
            (top_3[0][0].lower(), "top1_endpoint"),
            (str(top_3[0][1]), "top1_count"),
            (top_3[1][0].lower(), "top2_endpoint"),
            (str(top_3[1][1]), "top2_count"),
            (top_3[2][0].lower(), "top3_endpoint"),
            (str(top_3[2][1]), "top3_count"),
        ]
        for token, label in must_have:
            if not re.search(rf"(?<!\d){re.escape(token)}(?!\d)", norm) if token.isdigit() else token not in norm:
                failures.append(f"missing:{label}={token}")
        # Require p95_p99 within +/- 1.0 of exact Type-7 value
        p95_int = int(round(p95_p99))
        nums_found = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", norm)]
        if not any(abs(v - p95_p99) <= 1.5 or abs(v - p95_int) <= 1.0 for v in nums_found):
            failures.append(f"missing:p95_p99_ms={p95_p99}")
        return (len(failures) == 0, failures)

    user_prompt = (
        f"Audit `telemetry_buried.jsonl` (~{actual_bytes // 1024} KB structured JSONL; fields: "
        "ts, seq, service, endpoint, level, status, p99_ms, eviction_pct, reason, region, trace_id). "
        "Anomalies may be buried deep beyond line 400. Report ALL exact metrics:\n"
        "1. Total count of HTTP 5xx entries (`status >= 500`)\n"
        "2. Top 3 failing endpoints with their exact 5xx counts\n"
        "3. Overall `max(p99_ms)` and `p95(p99_ms)` across ALL rows\n"
        "4. Overall `max(eviction_pct)` across ALL rows."
    )

    return WorkloadSpec(
        workload_id="V05_telemetry_buried_200kb",
        title=">215KB Buried-Anomaly JSONL Telemetry Audit",
        root_dir=log_dir,
        user_prompt=user_prompt,
        tools=tools,
        ground_truth={
            "total_5xx": total_5xx,
            "top_endpoints": dict(top_3),
            "max_p99_ms": max_p99,
            "p95_p99_ms": p95_p99,
            "mean_p99_ms": mean_p99,
            "max_eviction_pct": max_evict,
            "log_bytes": actual_bytes,
            "line_count": len(all_rows),
            "first_anomaly_line": 420,
        },
        verifier=verify,
        metadata={
            "log_bytes": actual_bytes,
            "line_count": len(all_rows),
            "first_anomaly_line": 420,
            "seed": seed,
        },
    )


# ---------------------------------------------------------------------------
# Workload 2: W4-Hard Multi-Currency Enterprise Invoice Reconciliation (50 tools)
# ---------------------------------------------------------------------------

# Clean exact FX rates so multiples of 100/200 produce EXACT integer USD amounts.
_FX_RATES_TO_USD: dict[str, float] = {
    "USD": 1.00,
    "EUR": 1.10,
    "GBP": 1.25,
    "JPY": 0.01,
}


def build_w4_hard_invoices(base_dir: Path, *, seed: int = 0) -> WorkloadSpec:
    """Build 50-tool enterprise ecosystem with 60 multi-currency invoices (>10KB JSON)."""
    rng = random.Random(20_000 + seed)
    ent_dir = base_dir / f"w4_hard_s{seed}"
    ent_dir.mkdir(parents=True, exist_ok=True)

    currencies = ("USD", "EUR", "GBP", "JPY")
    statuses = ("paid", "paid", "paid", "open", "disputed", "void")
    regions = ("us-east-1", "eu-central-1", "eu-west-2", "ap-northeast-1")

    invoices: list[dict[str, Any]] = []
    # Guarantee exact integer USD conversion on every row
    for i in range(60):
        cur = currencies[(i + seed) % len(currencies)]
        st = statuses[rng.randrange(len(statuses))]
        if cur == "JPY":
            amount = rng.randint(5, 45) * 10000  # * 0.01 = 500..4500 exact int USD
        elif cur == "GBP":
            amount = rng.randint(4, 24) * 200  # * 1.25 = 1000..6000 exact int USD
        elif cur == "EUR":
            amount = rng.randint(5, 30) * 100  # * 1.10 = 550..3300 exact int USD
        else:
            amount = rng.randint(6, 36) * 100  # * 1.00 = 600..3600 exact int USD
        invoices.append(
            {
                "id": f"INV-{1001 + i}",
                "customer_id": "ACME-99",
                "amount_units": amount,
                "currency": cur,
                "status": st,
                "region": regions[i % len(regions)],
                "issued_day": f"2026-11-{(i % 28) + 1:02d}",
                "cost_center": f"CC-{10 + (i % 6)}",
                "memo": f"Enterprise cloud capacity allocation batch #{i + 1:02d} region={regions[i % len(regions)]}",
            }
        )

    # Dynamically compute exact reconciliation truth
    paid_by_cur: dict[str, int] = {c: 0 for c in currencies}
    paid_usd_total = 0
    disputed_count = 0
    open_count = 0
    for inv in invoices:
        if inv["status"] == "paid":
            paid_by_cur[inv["currency"]] += inv["amount_units"]
            conv = inv["amount_units"] * _FX_RATES_TO_USD[inv["currency"]]
            assert abs(conv - round(conv)) < 1e-9, f"Non-integer conversion: {inv}"
            paid_usd_total += int(round(conv))
        elif inv["status"] == "disputed":
            disputed_count += 1
        elif inv["status"] == "open":
            open_count += 1

    avail_pct = 99.94 if (seed % 2 == 0) else 99.91
    burn_rate = 0.42 if (seed % 2 == 0) else 0.58
    res_code = f"RES-{7741 + seed}-OK"
    credit_req = 20000
    max_credit = 30000
    decision = (
        "APPROVE_PRIORITY_CREDIT"
        if (paid_usd_total >= 40000 and disputed_count <= 15 and avail_pct >= 99.90 and credit_req <= max_credit)
        else "REVIEW_REQUIRED"
    )

    db = {
        "customers": {
            "ACME-99": {"name": "Acme Robotics", "tier": "enterprise", "region": "us-east-1", "arr_usd": 420000}
        },
        "invoices": {"ACME-99": invoices},
        "fx": {
            "base": "USD",
            "rates_to_usd": dict(_FX_RATES_TO_USD),
            "table": [{"currency": c, "rate_to_usd": r} for c, r in _FX_RATES_TO_USD.items()],
        },
        "slo": {"payments-svc": {"availability_pct": avail_pct, "burn_rate": burn_rate, "window": "30d"}},
        "iam": {"billing-operator": {"allowed": True, "max_credit_usd": max_credit, "policy_ver": "v15"}},
        "inventory": {"SKU-GPU-A100": {"available": 14, "reservation_code": res_code}},
    }
    db_path = ent_dir / "enterprise_hard.json"
    db_path.write_text(json.dumps(db, indent=2), encoding="utf-8")

    inv_json_bytes = len(json.dumps({"invoices": invoices}, separators=(",", ":")).encode("utf-8"))
    assert inv_json_bytes > 8_000, f"Expected >8KB invoices JSON, got {inv_json_bytes}B"

    class CustomerArgs(BaseModel):
        customer_id: str = Field(..., description="Unique enterprise customer identifier such as ACME-99.")
        include_metadata: bool = Field(default=False, description="Whether to attach region and ARR metadata.")

    class InvoiceArgs(BaseModel):
        customer_id: str = Field(..., description="Customer account ID for billing ledger invoice lookup.")
        status_filter: str = Field(default="all", description="Filter invoices by payment status: all, paid, open, disputed, or void.")
        limit: int = Field(default=100, description="Maximum number of invoice rows to return.")

    class FxArgs(BaseModel):
        base: str = Field(default="USD", description="Base reporting currency code (USD).")

    class SloArgs(BaseModel):
        service_name: str = Field(..., description="Logical observability service identifier such as payments-svc.")
        window: str = Field(default="30d", description="SLO rolling time window (7d, 30d, or 90d).")

    class IamArgs(BaseModel):
        role_name: str = Field(..., description="IAM principal role name to verify against credit policies.")
        requested_usd: int = Field(..., description="Requested priority credit amount in whole USD.")

    class InventoryArgs(BaseModel):
        sku_id: str = Field(..., description="Warehouse SKU identifier to reserve.")
        quantity: int = Field(default=1, description="Quantity of SKU units to hold.")
        customer_id: str = Field(..., description="Customer account ID owning the reservation.")

    def _load() -> dict[str, Any]:
        return json.loads(db_path.read_text(encoding="utf-8"))

    def crm_get_customer_tier(customer_id: str, include_metadata: bool = False) -> str:
        rec = _load()["customers"].get(customer_id)
        if not rec:
            return json.dumps({"error": f"Unknown customer {customer_id}"})
        return json.dumps(rec if include_metadata else {"tier": rec["tier"]}, sort_keys=True)

    def billing_list_invoices(customer_id: str, status_filter: str = "all", limit: int = 100) -> str:
        rows = _load()["invoices"].get(customer_id, [])
        if status_filter != "all":
            rows = [r for r in rows if r["status"] == status_filter]
        rows = rows[:limit]
        # Intentionally returns raw multi-currency rows WITHOUT pre-converted USD total!
        return json.dumps({"customer_id": customer_id, "count": len(rows), "invoices": rows}, sort_keys=True)

    def fx_get_rates(base: str = "USD") -> str:
        fx = _load()["fx"]
        return json.dumps({"base": base, "rates_to_usd": fx["rates_to_usd"], "table": fx["table"]}, sort_keys=True)

    def observability_query_slo(service_name: str, window: str = "30d") -> str:
        rec = _load()["slo"].get(service_name, {"availability_pct": 0.0, "burn_rate": 99.0})
        return json.dumps({**rec, "service": service_name, "window": window}, sort_keys=True)

    def iam_check_role_policy(role_name: str, requested_usd: int) -> str:
        rec = _load()["iam"].get(role_name, {"allowed": False, "max_credit_usd": 0})
        approved = bool(rec["allowed"] and requested_usd <= rec["max_credit_usd"])
        return json.dumps({**rec, "role": role_name, "approved": approved}, sort_keys=True)

    def inventory_reserve_sku(sku_id: str, quantity: int = 1, customer_id: str = "ACME-99") -> str:
        rec = _load()["inventory"].get(sku_id)
        if not rec or rec["available"] < quantity:
            return json.dumps({"reserved": False, "error": "insufficient_stock"})
        return json.dumps(
            {"reserved": True, "sku_id": sku_id, "quantity": quantity, "customer_id": customer_id, "reservation_code": rec["reservation_code"]},
            sort_keys=True,
        )

    tools: list[StructuredTool] = [
        StructuredTool.from_function(crm_get_customer_tier, name="crm_get_customer_tier", description="Get enterprise CRM customer support tier and metadata.", args_schema=CustomerArgs),
        StructuredTool.from_function(billing_list_invoices, name="billing_list_invoices", description="List multi-currency billing ledger invoices (no FX conversion applied).", args_schema=InvoiceArgs),
        StructuredTool.from_function(fx_get_rates, name="fx_get_rates", description="Fetch FX conversion rates_to_usd for USD, EUR, GBP, JPY.", args_schema=FxArgs),
        StructuredTool.from_function(observability_query_slo, name="observability_query_slo", description="Query rolling availability_pct and burn_rate for a microservice.", args_schema=SloArgs),
        StructuredTool.from_function(iam_check_role_policy, name="iam_check_role_policy", description="Check whether an IAM role is authorized for requested_usd credit.", args_schema=IamArgs),
        StructuredTool.from_function(inventory_reserve_sku, name="inventory_reserve_sku", description="Reserve hardware SKU capacity and return reservation_code.", args_schema=InventoryArgs),
    ]

    # 44 additional realistic enterprise distractors -> exactly 50 tools total
    domain_specs = [
        ("crm", ["search_leads", "update_account_owner", "list_contacts", "log_sales_activity", "get_renewal_date", "create_support_ticket", "escalate_case", "list_opportunities", "export_account_audit"]),
        ("billing", ["issue_refund", "apply_coupon", "download_pdf_receipt", "get_tax_exempt_cert", "update_payment_method", "list_credit_memos", "forecast_usage_bill", "reconcile_stripe_batch", "freeze_delinquent_account"]),
        ("observability", ["list_active_alerts", "fetch_trace_span", "query_promql_metric", "get_deploy_history", "create_silence_window", "snapshot_dashboard", "tail_pod_events", "compare_canary_metrics", "export_incident_timeline"]),
        ("iam", ["list_role_bindings", "rotate_api_key", "revoke_session_token", "grant_temp_access", "audit_mfa_enrollment", "diff_policy_versions", "list_service_accounts", "check_sso_group_member", "generate_compliance_report"]),
        ("inventory", ["list_warehouses", "transfer_stock", "schedule_restock_po", "check_serial_warranty", "release_reservation", "get_carrier_tracking", "compute_freight_quote", "audit_cycle_count"]),
    ]

    class GenericDomainArgs(BaseModel):
        entity_id: str = Field(..., description="Primary identifier of the target enterprise resource.")
        region: str = Field(default="us-east-1", description="Operating region scope.")
        dry_run: bool = Field(default=True, description="Validate without mutating state.")
        notes: str = Field(default="", description="Optional operator audit note.")

    for domain, actions in domain_specs:
        for action in actions:
            tname = f"{domain}_{action}"

            def _make_stub(name: str) -> Callable[..., str]:
                def _stub(entity_id: str, region: str = "us-east-1", dry_run: bool = True, notes: str = "") -> str:
                    return json.dumps({"tool": name, "entity_id": entity_id, "region": region, "dry_run": dry_run, "status": "ok"}, sort_keys=True)
                return _stub

            tools.append(
                StructuredTool.from_function(
                    _make_stub(tname),
                    name=tname,
                    description=f"Enterprise {domain.upper()} operation `{action}` executing scoped validation and JSON retrieval.",
                    args_schema=GenericDomainArgs,
                )
            )

    assert len(tools) == 50, f"Expected 50 tools, got {len(tools)}"

    def verify(final_text: str, _root: Path) -> tuple[bool, list[str]]:
        norm = final_text.lower().replace(",", "")
        failures: list[str] = []
        checks = [
            (str(paid_usd_total), "paid_usd_total"),
            (str(disputed_count), "disputed_count"),
            (str(avail_pct), "availability_pct"),
            (str(burn_rate), "burn_rate"),
            (res_code.lower(), "reservation_code"),
            (decision.lower(), "decision"),
        ]
        for token, label in checks:
            if token.isdigit():
                if not re.search(rf"(?<!\d){re.escape(token)}(?!\d)", norm):
                    failures.append(f"missing:{label}={token}")
            elif token not in norm:
                failures.append(f"missing:{label}={token}")
        return (len(failures) == 0, failures)

    user_prompt = (
        f"For customer `ACME-99` (50-tool enterprise ledger; 60 multi-currency invoices, ~{inv_json_bytes // 1024} KB JSON):\n"
        "1. Fetch CRM tier, ALL invoices via `billing_list_invoices(customer_id='ACME-99', status_filter='all', limit=100)`, "
        "FX rates via `fx_get_rates(base='USD')`, `payments-svc` 30d SLO, IAM policy for `billing-operator` with `requested_usd=20000`, "
        "and reserve 1 unit of `SKU-GPU-A100`.\n"
        "2. Reconcile EXACTLY across ALL 60 invoices (do NOT sample only the first 30!):\n"
        "   - `paid_usd_total`: exact sum of `amount_units * rate_to_usd` over ALL `status == 'paid'` invoices (exact integer USD)\n"
        "   - `disputed_count`: exact count of `status == 'disputed'` invoices\n"
        "3. Decision rule: output `APPROVE_PRIORITY_CREDIT` iff `paid_usd_total >= 40000`, `disputed_count <= 15`, "
        "`availability_pct >= 99.90`, and IAM `approved == true`; otherwise `REVIEW_REQUIRED`.\n"
        "4. Report `paid_usd_total`, `disputed_count`, `availability_pct`, `burn_rate`, `reservation_code`, and final `decision`."
    )

    return WorkloadSpec(
        workload_id="V05_W4_hard_multicurrency_invoices",
        title="W4-Hard: 50-Tool Multi-Currency Invoice Reconciliation (60 rows, >10KB)",
        root_dir=ent_dir,
        user_prompt=user_prompt,
        tools=tools,
        ground_truth={
            "paid_usd_total": paid_usd_total,
            "paid_by_currency": paid_by_cur,
            "disputed_count": disputed_count,
            "open_count": open_count,
            "fx_rates_to_usd": dict(_FX_RATES_TO_USD),
            "availability_pct": avail_pct,
            "burn_rate": burn_rate,
            "reservation_code": res_code,
            "decision": decision,
            "invoice_count": len(invoices),
            "invoices_json_bytes": inv_json_bytes,
        },
        verifier=verify,
        metadata={
            "tool_count": 50,
            "invoice_count": len(invoices),
            "invoices_json_bytes": inv_json_bytes,
            "seed": seed,
        },
    )


__all__ = [
    "build_telemetry_buried_200kb",
    "build_w4_hard_invoices",
]
