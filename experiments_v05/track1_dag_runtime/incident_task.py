"""Brand-new unseen multi-service zero-day credential-leak & cascade incident DAG task (INC-9421).

Completely distinct from W5 (uses edge_gateway, token_broker, checkout_api, audit_sink,
and policy_bundle). Every trial seed generates fresh unique principals, leaked signing
key IDs, IAM rule IDs, checkout burst counts, and audit drop counters so zero
memorization or oracle leakage is possible.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from strata_react.types import SubagentTaskSpec
from strata_react.swarm_runtime import parse_subagent_tasks


class _EmptyArgs(BaseModel):
    scope: str = Field(default="incident", description="Optional scope label.")


class _ServiceArgs(BaseModel):
    service: str = Field(default="checkout_api", description="Service name.")


@dataclass(frozen=True)
class IncidentGroundTruth:
    incident_id: str
    compromised_principal: str
    leaked_kid: str
    disable_rule_id: str
    checkout_burst_count: int
    audit_dropped_count: int
    severity: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "compromised_principal": self.compromised_principal,
            "leaked_kid": self.leaked_kid,
            "disable_rule_id": self.disable_rule_id,
            "checkout_burst_count": self.checkout_burst_count,
            "audit_dropped_count": self.audit_dropped_count,
            "severity": self.severity,
        }


@dataclass
class IncidentFixture:
    incident_id: str
    tools: list[StructuredTool]
    tasks: list[SubagentTaskSpec]
    ground_truth: IncidentGroundTruth
    shared_project_digest: str


def build_incident_fixture(seed: int) -> IncidentFixture:
    """Generate a deterministic unseen 5-service credential-leak incident DAG."""
    rng = random.Random(seed)
    inc_num = 9400 + (seed % 500)
    incident_id = f"INC-{inc_num}-{seed % 97:02d}"
    names = ["relay", "sync", "mirror", "proxy", "export", "batch", "worker"]
    principal = f"svc-acct-{rng.choice(names)}-{rng.randint(10, 99)}"
    leaked_kid = f"KID-{rng.randint(0x1000, 0xFFFF):04X}"
    other_kid_1 = f"KID-{rng.randint(0x1000, 0xFFFF):04X}"
    other_kid_2 = f"KID-{rng.randint(0x1000, 0xFFFF):04X}"
    disable_rule_id = f"IAM-RULE-{rng.randint(200, 899)}"
    decoy_rule_1 = f"IAM-RULE-{rng.randint(100, 199)}"
    decoy_rule_2 = f"IAM-RULE-{rng.randint(900, 999)}"
    checkout_burst_count = rng.randint(14, 43)
    audit_dropped_count = rng.randint(5, 95)
    severity = "P1" if audit_dropped_count >= 50 else "P2"

    # 1. edge_gateway log (fast small payload — triggers fast branch).
    edge_lines = [
        f"2026-12-27T00:0{i}:12Z edge_gateway status=200 caller=svc-acct-web-01 kid={other_kid_1} path=/v2/health"
        for i in range(6)
    ]
    edge_lines.insert(
        3,
        f"2026-12-27T00:03:44Z edge_gateway status=403 ALERT=CRED_LEAK_EXFIL caller={principal} kid={leaked_kid} path=/internal/token/mint",
    )
    edge_lines.append(
        f"2026-12-27T00:06:19Z edge_gateway status=403 ALERT=CRED_LEAK_EXFIL caller={principal} kid={leaked_kid} path=/internal/export/dump"
    )
    edge_log = "\n".join(edge_lines)

    # 2. token_broker signing-key ledger.
    token_ledger = json.dumps(
        {
            "active_kids": [
                {"kid": other_kid_1, "state": "active", "owner": "svc-acct-web-01"},
                {"kid": leaked_kid, "state": "unrevoked_stale", "owner": principal, "rotated": False},
                {"kid": other_kid_2, "state": "revoked", "owner": "svc-acct-legacy-04"},
            ]
        },
        indent=2,
    )

    # 3. policy_bundle IAM & egress rules.
    policy_bundle = json.dumps(
        {
            "rules": [
                {"rule_id": decoy_rule_1, "principal": "svc-acct-web-01", "kid": other_kid_1, "action": "allow", "scope": "public"},
                {"rule_id": disable_rule_id, "principal": principal, "kid": leaked_kid, "action": "allow", "scope": "internal_admin"},
                {"rule_id": decoy_rule_2, "principal": "svc-acct-legacy-04", "kid": other_kid_2, "action": "deny", "scope": "none"},
            ]
        },
        indent=2,
    )

    # 4. checkout_api noisy JSONL trace (~180 records; anomalies spread throughout so aggregation is needed).
    anomaly_positions = set(rng.sample(range(180), checkout_burst_count))
    checkout_rows = []
    for i in range(180):
        is_anom = i in anomaly_positions
        checkout_rows.append(
            json.dumps(
                {
                    "seq": i,
                    "service": "checkout_api",
                    "http_status": 503 if is_anom else 200,
                    "error_code": "TOKEN_VERIFY_TIMEOUT" if is_anom else "OK",
                    "latency_ms": rng.randint(1800, 3400) if is_anom else rng.randint(18, 95),
                    "req_id": f"chk-{inc_num}-{i:04d}",
                }
            )
        )
    checkout_jsonl = "\n".join(checkout_rows)

    # 5. audit_sink summary.
    audit_report = json.dumps(
        {
            "window": "2026-12-27T00:00Z/00:15Z",
            "events_received": 12450,
            "events_dropped": audit_dropped_count,
            "severity_policy": "P1 if events_dropped >= 50 else P2",
        },
        indent=2,
    )

    # Build domain tools (no artificial sleep on edge tools; checkout_api does realistic I/O wait
    # ONLY for deterministic service latency symmetry — WAIT! To keep live API runs 100% honest
    # with zero artificial timers, make ALL tools pure 0ms in-memory reads! Natural LLM latency
    # + 2-turn checkout aggregation creates real asymmetry!).
    def _read_edge_gateway_log(scope: str = "incident") -> str:
        return edge_log

    def _read_token_broker_ledger(scope: str = "incident") -> str:
        return token_ledger

    def _read_policy_bundle(scope: str = "incident") -> str:
        return policy_bundle

    def _query_checkout_trace(service: str = "checkout_api") -> str:
        return checkout_jsonl

    def _read_audit_sink_metrics(scope: str = "incident") -> str:
        return audit_report

    tools = [
        StructuredTool.from_function(
            func=_read_edge_gateway_log,
            name="read_edge_gateway_log",
            description="Read edge_gateway access logs for credential leak alerts.",
            args_schema=_EmptyArgs,
        ),
        StructuredTool.from_function(
            func=_read_token_broker_ledger,
            name="read_token_broker_ledger",
            description="Read token_broker JWT signing key rotation & revocation ledger.",
            args_schema=_EmptyArgs,
        ),
        StructuredTool.from_function(
            func=_read_policy_bundle,
            name="read_policy_bundle",
            description="Read policy_bundle IAM and egress rules JSON.",
            args_schema=_EmptyArgs,
        ),
        StructuredTool.from_function(
            func=_query_checkout_trace,
            name="query_checkout_trace",
            description="Fetch checkout_api JSONL trace events (180 lines with 503 TOKEN_VERIFY_TIMEOUT bursts).",
            args_schema=_ServiceArgs,
        ),
        StructuredTool.from_function(
            func=_read_audit_sink_metrics,
            name="read_audit_sink_metrics",
            description="Read audit_sink dropped-event counters and severity threshold rule.",
            args_schema=_EmptyArgs,
        ),
    ]

    # 6-task asymmetric hedged incident DAG.
    raw_tasks = [
        {
            "task_id": "edge_recon_a",
            "role": "explorer",
            "hedge_group": "edge_scan",
            "max_turns": 3,
            "objective": (
                f"[{incident_id}] Call read_edge_gateway_log via execute_eag. "
                "Identify the exact compromised_principal (caller=...) and leaked_kid (kid=...) "
                "from the ALERT=CRED_LEAK_EXFIL lines. Return single-line JSON envelope."
            ),
        },
        {
            "task_id": "edge_recon_b",
            "role": "explorer",
            "hedge_group": "edge_scan",
            "max_turns": 3,
            "objective": (
                f"[{incident_id}] Call read_edge_gateway_log AND read_token_broker_ledger in one execute_eag wave. "
                "Identify the exact compromised_principal and unrevoked leaked_kid. Return single-line JSON envelope."
            ),
        },
        {
            "task_id": "iam_correlate",
            "role": "analyzer",
            "depends_on": ["edge_recon_a"],
            "max_turns": 3,
            "objective": (
                f"[{incident_id}] Using upstream compromised_principal and leaked_kid, call read_policy_bundle "
                "(and read_token_broker_ledger if needed) via execute_eag. Find the exact matching IAM rule_id "
                "to disable (disable_rule_id) and confirm key state. Return single-line JSON envelope."
            ),
        },
        {
            "task_id": "remediation_spec",
            "role": "patcher",
            "depends_on": ["iam_correlate"],
            "max_turns": 2,
            "objective": (
                f"[{incident_id}] Based strictly on upstream facts, emit a concise remediation directive JSON "
                "inside digest citing compromised_principal, leaked_kid, and disable_rule_id. "
                "Do not invent extra tool calls unless needed."
            ),
        },
        {
            "task_id": "checkout_blast",
            "role": "explorer",
            "max_turns": 4,
            "objective": (
                f"[{incident_id}] In execute_eag, call query_checkout_trace, pipe it into "
                "dp.filter_lines(source='$n1', pattern='TOKEN_VERIFY_TIMEOUT') or dp.aggregate to count "
                "EXACTLY how many 503 TOKEN_VERIFY_TIMEOUT rows exist (checkout_burst_count), AND call "
                "read_audit_sink_metrics to get events_dropped (audit_dropped_count) and severity "
                "(P1 if events_dropped >= 50 else P2). Note: inspect_handle may show only 30 lines, so use "
                "dp.filter_lines + dp.aggregate(op='count') for the exact count! Return single-line JSON envelope."
            ),
        },
        {
            "task_id": "incident_verify",
            "role": "verifier",
            "depends_on": ["remediation_spec", "checkout_blast"],
            "max_turns": 2,
            "objective": (
                f"[{incident_id}] Synthesize upstream verified facts ONLY. Your digest field MUST be exact "
                "compact key=value pairs: "
                "principal=<compromised_principal> kid=<leaked_kid> rule=<disable_rule_id> "
                "burst=<checkout_burst_count> dropped=<audit_dropped_count> severity=<P1|P2>. "
                "Return single-line JSON envelope with status='ok'."
            ),
        },
    ]

    shared_digest = (
        f"Incident={incident_id}; Services=[edge_gateway,token_broker,checkout_api,audit_sink,policy_bundle]. "
        "Severity rule: P1 if events_dropped >= 50 else P2. Use exact literal IDs and exact counts from tool outputs."
    )
    gt = IncidentGroundTruth(
        incident_id=incident_id,
        compromised_principal=principal,
        leaked_kid=leaked_kid,
        disable_rule_id=disable_rule_id,
        checkout_burst_count=checkout_burst_count,
        audit_dropped_count=audit_dropped_count,
        severity=severity,
    )
    return IncidentFixture(
        incident_id=incident_id,
        tools=tools,
        tasks=parse_subagent_tasks(raw_tasks),
        ground_truth=gt,
        shared_project_digest=shared_digest,
    )


def grade_incident_digest(final_digest: str, gt: IncidentGroundTruth) -> dict[str, Any]:
    """Deterministically grade the 6 incident fields against ground truth."""
    text = final_digest or ""
    checks = {
        "principal": gt.compromised_principal in text,
        "kid": gt.leaked_kid in text,
        "rule": gt.disable_rule_id in text,
        "burst": bool(re.search(rf"(?:burst\s*[=:]\s*|\b){gt.checkout_burst_count}\b", text)),
        "dropped": bool(re.search(rf"(?:dropped\s*[=:]\s*|\b){gt.audit_dropped_count}\b", text)),
        "severity": bool(re.search(rf"\b{gt.severity}\b", text)),
    }
    # Disambiguate if both numbers appear identically? Also check explicit key=val if present.
    m_burst = re.search(r"burst\s*[=:]\s*(\d+)", text, re.IGNORECASE)
    if m_burst:
        checks["burst"] = int(m_burst.group(1)) == gt.checkout_burst_count
    m_drop = re.search(r"dropped\s*[=:]\s*(\d+)", text, re.IGNORECASE)
    if m_drop:
        checks["dropped"] = int(m_drop.group(1)) == gt.audit_dropped_count
    m_sev = re.search(r"severity\s*[=:]\s*(P[12])", text, re.IGNORECASE)
    if m_sev:
        checks["severity"] = m_sev.group(1).upper() == gt.severity

    passed = sum(1 for v in checks.values() if v)
    return {
        "checks": checks,
        "score": passed / 6.0,
        "exact_all_6": passed == 6,
    }
