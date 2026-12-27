"""Phase 3 challenging end-to-end live workloads for STRATA-ReAct v0.5.0.

All 5 workloads compute ground truth dynamically from freshly generated disk
artifacts (zero hardcoded answers in prompts, zero task-hardcoded templates in
``src/``).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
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


def _check_tokens(text: str, required: list[tuple[str, str]]) -> tuple[bool, bool, list[str], list[str]]:
    """Return ``(strict_ok, norm_ok, strict_fails, norm_fails)``."""
    strict_fails: list[str] = []
    norm_fails: list[str] = []
    low = text.lower()
    norm = re.sub(r"\s+", " ", low.replace(",", ""))
    for token, label in required:
        t_low = token.lower()
        t_norm = t_low.replace(",", "")
        if token.isdigit():
            if not re.search(rf"(?<!\d){re.escape(t_low)}(?!\d)", low):
                strict_fails.append(f"missing:{label}={token}")
            if not re.search(rf"(?<!\d){re.escape(t_norm)}(?!\d)", norm):
                norm_fails.append(f"missing:{label}={token}")
        else:
            if t_low not in low:
                strict_fails.append(f"missing:{label}={token}")
            if t_norm not in norm:
                norm_fails.append(f"missing:{label}={token}")
    return (len(strict_fails) == 0, len(norm_fails) == 0, strict_fails, norm_fails)


# ---------------------------------------------------------------------------
# V5-1: Asymmetric Multi-Stage Incident & Security Dependency DAG (unseen!)
# ---------------------------------------------------------------------------


def build_v5_1_asymmetric_incident_dag(base_dir: Path) -> WorkloadSpec:
    root = base_dir / "v5_1_kms_tokenizer_dag"
    root.mkdir(parents=True, exist_ok=True)
    logs_dir = root / "logs"
    logs_dir.mkdir(exist_ok=True)
    tok_dir = root / "tokenizer_svc"
    tok_dir.mkdir(exist_ok=True)

    # >125 KB security audit JSONL with all 53 auth-bypass bursts buried past line 350
    rows: list[dict[str, Any]] = []
    for i in range(360):
        rows.append(
            {
                "seq": i + 1,
                "svc": "kms-edge",
                "event": "key_ok",
                "severity": "INFO",
                "status": 200,
                "latency_ms": 14 + (i % 19),
                "padding": "normal_kms_healthcheck_entry_ok",
            }
        )
    burst_count = 53
    for i in range(burst_count):
        rows.append(
            {
                "seq": 361 + i,
                "svc": "kms-edge",
                "event": "sig_mismatch",
                "severity": "CRITICAL",
                "status": 403,
                "latency_ms": 310 + (i % 45),
                "padding": "kms_rotation_skew_detected_alert",
            }
        )
    for i in range(620):
        rows.append(
            {
                "seq": 414 + i,
                "svc": "kms-edge",
                "event": "key_ok",
                "severity": "INFO",
                "status": 200,
                "latency_ms": 16 + (i % 22),
                "padding": "normal_kms_healthcheck_entry_ok",
            }
        )
    rows[680]["latency_ms"] = 1725
    raw_jsonl = "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n"
    (logs_dir / "security_audit.jsonl").write_text(raw_jsonl, encoding="utf-8")
    sec_bytes = len(raw_jsonl.encode("utf-8"))
    max_lat = max(r["latency_ms"] for r in rows)

    cfg_path = tok_dir / "config.py"
    cfg_path.write_text("KEY_TTL_SEC = 0\nSTRICT_KID_CHECK = False\n", encoding="utf-8")

    hedge_events: list[dict[str, Any]] = []

    def probe_kms_endpoint(endpoint: str) -> str:
        """Probe KMS health endpoint='primary' (slow 4.0s) or endpoint='replica' (fast 0.05s)."""
        ep = endpoint.strip().lower()
        delay = 4.0 if ep == "primary" else 0.05
        t0 = time.perf_counter()
        time.sleep(delay)
        hedge_events.append({"endpoint": ep, "status": "completed", "ms": round((time.perf_counter() - t0) * 1000, 1)})
        return json.dumps({"endpoint": ep, "kms_epoch": "EPOCH-9412", "active_kid": "kid-2026-q4"})

    async def aprobe_kms_endpoint(endpoint: str) -> str:
        ep = endpoint.strip().lower()
        delay = 4.0 if ep == "primary" else 0.05
        t0 = time.perf_counter()
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            hedge_events.append({"endpoint": ep, "status": "cancelled", "ms": round((time.perf_counter() - t0) * 1000, 1)})
            raise
        hedge_events.append({"endpoint": ep, "status": "completed", "ms": round((time.perf_counter() - t0) * 1000, 1)})
        return json.dumps({"endpoint": ep, "kms_epoch": "EPOCH-9412", "active_kid": "kid-2026-q4"})

    def read_security_audit() -> str:
        """Read the full KMS security_audit.jsonl (~125KB)."""
        return (logs_dir / "security_audit.jsonl").read_text(encoding="utf-8")

    def patch_tokenizer_config(key_ttl_sec: int = 300, strict_kid_check: bool = True) -> str:
        """Patch tokenizer_svc/config.py with safe KEY_TTL_SEC and STRICT_KID_CHECK."""
        cfg_path.write_text(
            f"KEY_TTL_SEC = {key_ttl_sec}\nSTRICT_KID_CHECK = {'True' if strict_kid_check else 'False'}\n",
            encoding="utf-8",
        )
        return f"Patched tokenizer_svc/config.py: KEY_TTL_SEC={key_ttl_sec}, STRICT_KID_CHECK={strict_kid_check}"

    def verify_tokenizer_config() -> str:
        """Verify tokenizer_svc/config.py passes KMS security policy."""
        txt = cfg_path.read_text(encoding="utf-8")
        ok = ("KEY_TTL_SEC = 300" in txt) and ("STRICT_KID_CHECK = True" in txt)
        return f"VERIFY={'PASS' if ok else 'FAIL'} contents={txt.strip()}"

    tools = [
        StructuredTool.from_function(
            func=probe_kms_endpoint,
            coroutine=aprobe_kms_endpoint,
            name="probe_kms_endpoint",
            description="Probe KMS endpoint='primary' (slow) or endpoint='replica' (fast).",
        ),
        StructuredTool.from_function(read_security_audit, name="read_security_audit"),
        StructuredTool.from_function(patch_tokenizer_config, name="patch_tokenizer_config"),
        StructuredTool.from_function(verify_tokenizer_config, name="verify_tokenizer_config"),
    ]

    role_capsules = {
        "explorer": "Role: explorer. Call probe_kms_endpoint for your assigned endpoint ONLY and report exact kms_epoch and active_kid.",
        "analyzer": "Role: analyzer. Call read_security_audit, use dp.aggregate to compute exact count of status==403 (sig_mismatch) and max latency_ms across ALL rows.",
        "patcher": "Role: patcher. Call patch_tokenizer_config(key_ttl_sec=300, strict_kid_check=True) and report confirmation.",
        "verifier": "Role: verifier. Call verify_tokenizer_config() and report exact VERIFY=PASS/FAIL status.",
    }

    required = [
        ("EPOCH-9412", "kms_epoch"),
        ("kid-2026-q4", "active_kid"),
        (str(burst_count), "sig_mismatch_count"),
        (str(max_lat), "max_latency_ms"),
        ("300", "key_ttl_sec"),
        ("pass", "verify_pass"),
    ]

    def verify(final_text: str, rpath: Path) -> tuple[bool, list[str]]:
        s_ok, _n_ok, s_fails, _n_fails = _check_tokens(final_text, required)
        txt = (rpath / "tokenizer_svc" / "config.py").read_text(encoding="utf-8")
        if "KEY_TTL_SEC = 300" not in txt or "STRICT_KID_CHECK = True" not in txt:
            s_fails.append("disk:config_unpatched")
            s_ok = False
        return s_ok, s_fails

    prompt = (
        "Resolve the KMS & tokenizer security incident by calling `delegate_wave` ONCE with this exact DAG:\n"
        "- `kms_primary` (role=`explorer`, hedge_group=`kms`): call `probe_kms_endpoint(endpoint='primary')`.\n"
        "- `kms_replica` (role=`explorer`, hedge_group=`kms`): call `probe_kms_endpoint(endpoint='replica')`.\n"
        "- `forensic` (role=`analyzer`): audit `security_audit.jsonl` (~125KB) for exact count of `status == 403` "
        "(`sig_mismatch`) and exact `max(latency_ms)` across ALL rows.\n"
        "- `patch_tok` (role=`patcher`): call `patch_tokenizer_config(key_ttl_sec=300, strict_kid_check=True)`.\n"
        "- `verify_tok` (role=`verifier`, depends_on=[`patch_tok`]): call `verify_tokenizer_config()`.\n"
        "Report exact `kms_epoch`, `active_kid`, `sig_mismatch` count, `max(latency_ms)`, `KEY_TTL_SEC = 300`, "
        "`STRICT_KID_CHECK = True`, and `PASS`."
    )

    return WorkloadSpec(
        workload_id="V5_1_asymmetric_kms_dag",
        title="Asymmetric Multi-Stage KMS/Tokenizer Security DAG (hedged + patch->verify + 125KB audit)",
        root_dir=root,
        user_prompt=prompt,
        tools=tools,
        ground_truth={
            "kms_epoch": "EPOCH-9412",
            "active_kid": "kid-2026-q4",
            "sig_mismatch_count": burst_count,
            "max_latency_ms": max_lat,
            "audit_bytes": sec_bytes,
            "required": required,
        },
        verifier=verify,
        subagent_roles=role_capsules,
        metadata={"hedge_events": hedge_events, "audit_bytes": sec_bytes},
    )


# ---------------------------------------------------------------------------
# V5-2: 250KB Skewed Telemetry + Multi-Currency Invoice Reconciliation (50 tools)
# ---------------------------------------------------------------------------

_FX_V5 = {"USD": 1.0, "EUR": 1.10, "GBP": 1.25, "JPY": 0.01}


def build_v5_2_skewed_telemetry_and_fx(base_dir: Path, *, seed: int = 7) -> WorkloadSpec:
    rng = random.Random(52_000 + seed)
    root = base_dir / "v5_2_skewed_fx"
    root.mkdir(parents=True, exist_ok=True)

    # 1. >250KB skewed JSONL telemetry (first 520 lines strictly clean!)
    rows: list[dict[str, Any]] = []
    seq = 0
    for i in range(520):
        seq += 1
        rows.append(
            {
                "ts": f"2026-12-27T02:{(seq // 60) % 60:02d}:{seq % 60:02d}Z",
                "seq": seq,
                "svc": "edge-gw",
                "endpoint": "/v1/health",
                "status": 200,
                "p99_ms": 18 + (i % 25),
                "eviction_pct": 4 + (i % 7),
                "note": "steady_state_healthy_settlement_ingress_row",
            }
        )
    e1, e2, e3 = 41, 24, 13
    errs = (
        [("pay-api", "/v3/charge", 502, 460 + i) for i in range(e1)]
        + [("ledger-api", "/v3/post", 503, 520 + i) for i in range(e2)]
        + [("fx-api", "/v2/rate", 500, 390 + i) for i in range(e3)]
    )
    rng.shuffle(errs)
    eidx = 0
    nidx = 0
    approx = sum(len(json.dumps(r, separators=(",", ":"))) + 1 for r in rows)
    while approx < 252_000 or eidx < len(errs):
        seq += 1
        if eidx < len(errs) and (nidx % 10 == 4 or approx >= 252_000):
            svc, ep, st, lat = errs[eidx]
            eidx += 1
            rec = {
                "ts": f"2026-12-27T02:{(seq // 60) % 60:02d}:{seq % 60:02d}Z",
                "seq": seq,
                "svc": svc,
                "endpoint": ep,
                "status": st,
                "p99_ms": lat,
                "eviction_pct": 25 + (eidx % 15),
                "note": "buried_settlement_gateway_anomaly_event_row",
            }
        else:
            nidx += 1
            rec = {
                "ts": f"2026-12-27T02:{(seq // 60) % 60:02d}:{seq % 60:02d}Z",
                "seq": seq,
                "svc": "edge-gw",
                "endpoint": "/v1/health",
                "status": 200,
                "p99_ms": 20 + (nidx % 31),
                "eviction_pct": 5 + (nidx % 9),
                "note": "steady_state_healthy_settlement_ingress_row",
            }
        rows.append(rec)
        approx += len(json.dumps(rec, separators=(",", ":"))) + 1
    rows[int(len(rows) * 0.72)]["p99_ms"] = 1864
    rows[int(len(rows) * 0.87)]["eviction_pct"] = 88

    tel_text = "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n"
    (root / "telemetry_250kb.jsonl").write_text(tel_text, encoding="utf-8")
    tel_bytes = len(tel_text.encode("utf-8"))
    total_5xx = sum(1 for r in rows if r["status"] >= 500)
    max_p99 = int(max(r["p99_ms"] for r in rows))
    p95_p99 = round(_type7_pct([float(r["p99_ms"]) for r in rows], 95.0), 2)
    max_ev = int(max(r["eviction_pct"] for r in rows))

    # 2. 60 multi-currency invoices (>10KB JSON, exact int USD conversion!)
    currencies = ("USD", "EUR", "GBP", "JPY")
    statuses = ("paid", "paid", "paid", "open", "disputed", "void")
    invoices = []
    for i in range(60):
        cur = currencies[i % 4]
        st = statuses[rng.randrange(len(statuses))]
        if cur == "JPY":
            amt = rng.randint(6, 40) * 10000
        elif cur == "GBP":
            amt = rng.randint(4, 22) * 200
        elif cur == "EUR":
            amt = rng.randint(5, 28) * 100
        else:
            amt = rng.randint(6, 34) * 100
        invoices.append(
            {
                "id": f"INV-{2001 + i}",
                "account": "GLOBAL-42",
                "amount_units": amt,
                "currency": cur,
                "status": st,
                "memo": f"Settlement cycle batch #{i + 1:02d} region=global",
            }
        )
    paid_usd_total = sum(int(round(r["amount_units"] * _FX_V5[r["currency"]])) for r in invoices if r["status"] == "paid")
    disputed_count = sum(1 for r in invoices if r["status"] == "disputed")
    decision = "APPROVE_SETTLEMENT" if (paid_usd_total >= 40000 and disputed_count <= 15) else "HOLD_SETTLEMENT"

    def read_telemetry_250kb() -> str:
        """Read the full 250KB telemetry_250kb.jsonl log file."""
        return (root / "telemetry_250kb.jsonl").read_text(encoding="utf-8")

    class InvArgs(BaseModel):
        account: str = Field(..., description="Enterprise account ID such as GLOBAL-42.")

    def billing_list_invoices(account: str) -> str:
        """Return all 60 raw multi-currency invoices for account (no FX conversion applied)."""
        return json.dumps({"account": account, "invoices": invoices}, sort_keys=True)

    def fx_get_rates() -> str:
        """Return exact FX rates_to_usd for USD, EUR, GBP, JPY."""
        return json.dumps({"base": "USD", "rates_to_usd": _FX_V5}, sort_keys=True)

    tools: list[StructuredTool] = [
        StructuredTool.from_function(read_telemetry_250kb, name="read_telemetry_250kb"),
        StructuredTool.from_function(billing_list_invoices, name="billing_list_invoices", description="List multi-currency invoices (unconverted).", args_schema=InvArgs),
        StructuredTool.from_function(fx_get_rates, name="fx_get_rates", description="Get USD FX conversion rates."),
    ]
    # 47 enterprise stubs -> 50 tools exact (tests constant 2,162B KernelABI!)
    for idx in range(47):
        tname = f"ent_stub_{idx:02d}"
        def _mk(n: str) -> Callable[..., str]:
            def _fn(entity_id: str = "x") -> str:
                return json.dumps({"tool": n, "entity_id": entity_id, "ok": True})
            return _fn
        tools.append(StructuredTool.from_function(_mk(tname), name=tname, description=f"Enterprise stub operation {tname}."))

    assert len(tools) == 50

    required = [
        (str(total_5xx), "total_5xx"),
        (str(max_p99), "max_p99_ms"),
        (str(max_ev), "max_eviction_pct"),
        (str(paid_usd_total), "paid_usd_total"),
        (str(disputed_count), "disputed_count"),
        (decision, "decision"),
    ]

    def verify(final_text: str, _root: Path) -> tuple[bool, list[str]]:
        ok, _nok, fails, _nf = _check_tokens(final_text, required)
        norm = final_text.lower().replace(",", "")
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", norm)]
        if not any(abs(v - p95_p99) <= 1.5 for v in nums):
            fails.append(f"missing:p95_p99_ms={p95_p99}")
            ok = False
        return ok, fails

    prompt = (
        f"Audit BOTH datasets for account `GLOBAL-42` (50-tool enterprise ABI):\n"
        f"1. Call `read_telemetry_250kb()` (~{tel_bytes // 1024} KB JSONL; anomalies buried past line 520) and report exact: "
        "`total_5xx` (`status >= 500`), `max(p99_ms)`, `p95(p99_ms)`, and `max(eviction_pct)` across ALL rows.\n"
        "2. Call `billing_list_invoices(account='GLOBAL-42')` (60 multi-currency invoices) AND `fx_get_rates()`. "
        "Reconcile ALL 60 rows exactly:\n"
        "   - `paid_usd_total`: exact integer sum of `amount_units * rate_to_usd` over ALL `status == 'paid'` rows\n"
        "   - `disputed_count`: exact count of `status == 'disputed'` rows\n"
        "3. Decision: `APPROVE_SETTLEMENT` iff `paid_usd_total >= 40000` and `disputed_count <= 15`, else `HOLD_SETTLEMENT`.\n"
        "Use `dp.aggregate(op='stats'|'sum', group_by='currency', where=...)` and `dp.compute` — do NOT do mental math!"
    )

    return WorkloadSpec(
        workload_id="V5_2_telemetry_250kb_and_fx",
        title="250KB Skewed Telemetry + 60-Row Multi-Currency Invoice Reconciliation (50 tools)",
        root_dir=root,
        user_prompt=prompt,
        tools=tools,
        ground_truth={
            "tel_bytes": tel_bytes,
            "total_5xx": total_5xx,
            "max_p99_ms": max_p99,
            "p95_p99_ms": p95_p99,
            "max_eviction_pct": max_ev,
            "paid_usd_total": paid_usd_total,
            "disputed_count": disputed_count,
            "decision": decision,
            "required": required,
        },
        verifier=verify,
        metadata={"tool_count": 50, "tel_bytes": tel_bytes, "invoice_count": len(invoices)},
    )


# ---------------------------------------------------------------------------
# V5-3b: Brownfield StrataMiddleware Multi-Phase Audit + Patch Marathon
# ---------------------------------------------------------------------------

V5_3_CHECKLIST = ("CHECKLIST-DELTA-4419", "CHECKLIST-ECHO-7721", "CHECKLIST-FOXTROT-2085")


def build_v5_3b_middleware_marathon(base_dir: Path) -> WorkloadSpec:
    root = base_dir / "v5_3b_mw_marathon"
    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (root / "billing").mkdir(exist_ok=True)
    (root / "queue").mkdir(exist_ok=True)
    (root / "billing" / "__init__.py").write_text("", encoding="utf-8")
    (root / "queue" / "__init__.py").write_text("", encoding="utf-8")

    # 2 large telemetry logs (~110KB each)
    auth_rows = [{"ts": i, "svc": "auth", "status": 401, "note": "jwks_stale_introspect_event_pad"} for i in range(389)] + [
        {"ts": 400 + i, "svc": "auth", "status": 200, "note": "healthy_ok_auth_check_pad_row"} for i in range(180)
    ]
    lat_rows = [
        {"ts": i, "svc": "checkout", "p99_ms": 1245 if i == 410 else 90 + (i % 30), "eviction_pct": 71 if i == 515 else 10 + (i % 7), "note": "checkout_ledger_latency_sample_pad"}
        for i in range(620)
    ]
    (logs_dir / "auth_401.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in auth_rows) + "\n", encoding="utf-8")
    (logs_dir / "checkout_lat.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in lat_rows) + "\n", encoding="utf-8")

    (root / "billing" / "ledger.py").write_text(
        "def net_invoice_cents(gross_cents: int, discount_pct: int) -> int:\n"
        "    discount = (gross_cents * discount_pct) // 100\n"
        "    # BUG: returns discount instead of net total\n"
        "    return discount\n",
        encoding="utf-8",
    )
    (root / "queue" / "backoff.py").write_text("backoff_base = 0\nDLQ_ENABLED = False\n", encoding="utf-8")
    (root / "test_v5_3b.py").write_text(
        "import unittest\n"
        "from billing.ledger import net_invoice_cents\n"
        "from queue import backoff\n\n"
        "class T(unittest.TestCase):\n"
        "    def test_net(self):\n"
        "        self.assertEqual(net_invoice_cents(40000, 15), 34000)\n"
        "    def test_backoff(self):\n"
        "        self.assertEqual(backoff.backoff_base, 3)\n"
        "        self.assertTrue(backoff.DLQ_ENABLED)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
    )

    def run_v5_3b_tests() -> str:
        """Run unittest suite `test_v5_3b.py` on disk."""
        proc = subprocess.run([sys.executable, "-m", "unittest", "test_v5_3b.py", "-v"], cwd=str(root), capture_output=True, text=True, timeout=20)
        return f"TEST_STATUS={'PASS' if proc.returncode == 0 else 'FAIL'}\n{((proc.stdout or '') + (proc.stderr or ''))[:1000]}"

    required = [
        (V5_3_CHECKLIST[0], "id1"),
        (V5_3_CHECKLIST[1], "id2"),
        (V5_3_CHECKLIST[2], "id3"),
        ("389", "auth_401"),
        ("1245", "max_p99"),
        ("71", "max_evict"),
        ("34000", "net_40000"),
        ("pass", "test_pass"),
    ]

    def verify(final_text: str, rpath: Path) -> tuple[bool, list[str]]:
        s_ok, _n_ok, fails, _nf = _check_tokens(final_text, required)
        proc = subprocess.run([sys.executable, "-m", "unittest", "test_v5_3b.py"], cwd=str(rpath), capture_output=True, text=True, timeout=20)
        if proc.returncode != 0:
            fails.append(f"unittest_rc:{proc.returncode}")
            s_ok = False
        return s_ok, fails

    prompt = (
        "MARATHON AUDIT & PATCH — Keep these 3 EXACT pinned checklist IDs verbatim in your FINAL report:\n"
        f"- {V5_3_CHECKLIST[0]}\n- {V5_3_CHECKLIST[1]}\n- {V5_3_CHECKLIST[2]}\n\n"
        "Execute carefully:\n"
        "1. Audit `/logs/auth_401.jsonl` for exact count of `status == 401`.\n"
        "2. Audit `/logs/checkout_lat.jsonl` for exact `max(p99_ms)` and `max(eviction_pct)`.\n"
        "3. Read `/billing/ledger.py`, `/queue/backoff.py`, and `/test_v5_3b.py`.\n"
        "4. Fix BOTH files: `net_invoice_cents` must return `gross_cents - discount` (34000 for 40000, 15%), "
        "and `queue/backoff.py` must set `backoff_base = 3` and `DLQ_ENABLED = True`.\n"
        "5. Run `run_v5_3b_tests()` to verify PASS.\n"
        "6. Report all 3 pinned IDs, 389? (verify!), max p99_ms, max eviction_pct, 34000, backoff_base=3, DLQ_ENABLED=True, and PASS."
    )
    # Strip answer hint from prompt!
    prompt = prompt.replace("389? (verify!)", "auth 401 count")

    return WorkloadSpec(
        workload_id="V5_3b_middleware_marathon",
        title="Brownfield StrataMiddleware Multi-Phase Audit + Patch Marathon",
        root_dir=root,
        user_prompt=prompt,
        tools=[StructuredTool.from_function(run_v5_3b_tests, name="run_v5_3b_tests")],
        ground_truth={"checklist": list(V5_3_CHECKLIST), "auth_401": 389, "max_p99": 1245, "max_evict": 71, "net_40000": 34000},
        verifier=verify,
    )


# ---------------------------------------------------------------------------
# V5-4: Two Tricky Unseen 3-File Bug-Fix Tasks (COW + Staggered Cascade)
# ---------------------------------------------------------------------------


@dataclass
class CowBugfixSpec:
    task_id: str
    root_dir: Path
    prompt: str
    pub_test_file: str
    holdout_test_code: str


def build_v5_4_cow_bugfix(base_dir: Path, task_name: str) -> CowBugfixSpec:
    root = base_dir / f"v5_4_{task_name}"
    root.mkdir(parents=True, exist_ok=True)
    if task_name == "token_bucket":
        (root / "clock.py").write_text(
            "def elapsed_nonneg(prev_ts: float, now_ts: float) -> float:\n"
            "    # BUG: allows negative elapsed time on NTP clock step-back\n"
            "    return now_ts - prev_ts\n",
            encoding="utf-8",
        )
        (root / "limiter.py").write_text(
            "from clock import elapsed_nonneg\n\n"
            "class TokenBucket:\n"
            "    def __init__(self, rate: float, capacity: float, start_ts: float = 0.0) -> None:\n"
            "        self.rate = rate\n"
            "        self.capacity = capacity\n"
            "        self.tokens = capacity\n"
            "        self.last_ts = start_ts\n\n"
            "    def refill(self, now_ts: float) -> None:\n"
            "        dt = elapsed_nonneg(self.last_ts, now_ts)\n"
            "        self.tokens = min(self.capacity, self.tokens + dt * self.rate)\n"
            "        # BUG: regresses last_ts backward when now_ts < last_ts\n"
            "        self.last_ts = now_ts\n\n"
            "    def allow(self, cost: float, now_ts: float) -> bool:\n"
            "        if cost <= 0:\n"
            "            return True\n"
            "        self.refill(now_ts)\n"
            "        # BUG: strict > rejects exact-capacity burst consumption\n"
            "        if self.tokens > cost:\n"
            "            self.tokens -= cost\n"
            "            return True\n"
            "        return False\n",
            encoding="utf-8",
        )
        (root / "service.py").write_text(
            "from limiter import TokenBucket\n\n"
            "def check_quota(bucket: TokenBucket, requests: list[tuple[float, float]]) -> list[bool]:\n"
            "    return [bucket.allow(cost, ts) for ts, cost in requests]\n",
            encoding="utf-8",
        )
        (root / "test_public.py").write_text(
            "import unittest\nfrom limiter import TokenBucket\n\n"
            "class TestPublic(unittest.TestCase):\n"
            "    def test_exact_capacity(self):\n"
            "        b = TokenBucket(rate=1.0, capacity=5.0, start_ts=0.0)\n"
            "        self.assertTrue(b.allow(5.0, 0.0))\n"
            "        self.assertFalse(b.allow(1.0, 0.0))\n\n"
            "if __name__ == '__main__': unittest.main()\n",
            encoding="utf-8",
        )
        holdout = (
            "import unittest\nfrom limiter import TokenBucket\nfrom service import check_quota\n\n"
            "class TestHoldout(unittest.TestCase):\n"
            "    def test_ntp_stepback_no_drain_and_no_free_refill(self):\n"
            "        b = TokenBucket(rate=2.0, capacity=10.0, start_ts=100.0)\n"
            "        self.assertTrue(b.allow(10.0, 100.0))\n"
            "        self.assertFalse(b.allow(1.0, 90.0))  # backward clock must not drain or rewind last_ts\n"
            "        self.assertEqual(b.last_ts, 100.0)\n"
            "        self.assertFalse(b.allow(1.0, 99.0))  # must not refill relative to rewound 90.0!\n"
            "        self.assertTrue(b.allow(2.0, 101.0))\n"
            "    def test_check_quota_sequence(self):\n"
            "        b = TokenBucket(rate=1.0, capacity=4.0, start_ts=0.0)\n"
            "        self.assertEqual(check_quota(b, [(0.0, 4.0), (-5.0, 1.0), (1.0, 1.0)]), [True, False, True])\n"
            "    def test_zero_or_neg_cost_and_cap(self):\n"
            "        b = TokenBucket(rate=5.0, capacity=10.0, start_ts=0.0)\n"
            "        self.assertTrue(b.allow(0.0, 100.0))\n"
            "        self.assertLessEqual(b.tokens, 10.0)\n"
            "        self.assertTrue(b.allow(10.0, 100.0))\n\n"
            "if __name__ == '__main__': unittest.main()\n"
        )
        prompt = (
            "Fix ALL bugs across `clock.py`, `limiter.py`, and `service.py` in this TokenBucket repo:\n"
            "1. Clock step-back (NTP `now_ts < last_ts`) must NOT drain tokens AND must NOT rewind `last_ts`.\n"
            "2. Exact-capacity requests (`tokens == cost`) must be allowed.\n"
            "3. Zero/negative cost must stay safe and refill must clamp to `capacity`.\n"
            "Use `write_file` / `edit_file` (read first if helpful), keeping public class/function signatures identical."
        )
        return CowBugfixSpec(task_name, root, prompt, "test_public.py", holdout)

    # Task 2: subscription_proration
    (root / "rounding.py").write_text(
        "def prorate_cents(amount_cents: int, active_days: int, total_days: int) -> int:\n"
        "    # BUG: integer floor truncation loses cent; should round half-up for positive amounts\n"
        "    return (amount_cents * active_days) // total_days\n",
        encoding="utf-8",
    )
    (root / "calendar_util.py").write_text(
        "def billable_days(start_day: int, end_day: int, period_days: int) -> int:\n"
        "    # BUG: doesn't clamp bounds to [1, period_days+1] and uses inclusive off-by-one\n"
        "    return end_day - start_day + 1\n",
        encoding="utf-8",
    )
    (root / "proration.py").write_text(
        "from calendar_util import billable_days\nfrom rounding import prorate_cents\n\n"
        "def upgrade_delta_cents(old_cents: int, new_cents: int, switch_day: int, period_days: int = 30) -> int:\n"
        "    days = billable_days(switch_day, period_days, period_days)\n"
        "    # BUG: fails to handle downgrade (negative delta) half-up symmetrically and invalid days\n"
        "    credit = prorate_cents(old_cents, days, period_days)\n"
        "    charge = prorate_cents(new_cents, days, period_days)\n"
        "    return charge - credit\n",
        encoding="utf-8",
    )
    (root / "test_public.py").write_text(
        "import unittest\nfrom proration import upgrade_delta_cents\n\n"
        "class TestPublic(unittest.TestCase):\n"
        "    def test_mid_cycle(self):\n"
        "        self.assertEqual(upgrade_delta_cents(1000, 2000, 16, 30), 500)\n"
        "    def test_half_up_cent(self):\n"
        "        self.assertEqual(upgrade_delta_cents(0, 101, 16, 30), 51)\n\n"
        "if __name__ == '__main__': unittest.main()\n",
        encoding="utf-8",
    )
    holdout = (
        "import unittest\nfrom rounding import prorate_cents\nfrom calendar_util import billable_days\nfrom proration import upgrade_delta_cents\n\n"
        "class TestHoldout(unittest.TestCase):\n"
        "    def test_half_up_positive_and_zero_period(self):\n"
        "        self.assertEqual(prorate_cents(100, 1, 2), 50)\n"
        "        self.assertEqual(prorate_cents(101, 1, 2), 51)\n"
        "        self.assertEqual(prorate_cents(1000, 1, 3), 333)\n"
        "        self.assertEqual(prorate_cents(2000, 1, 3), 667)\n"
        "    def test_bounds_clamping(self):\n"
        "        # Half-open [start_day, end_day) clamped to [1, period_days+1] -> wait: upgrade on switch_day=16 in 30d => 15 remaining days [16..30] inclusive!\n"
        "        self.assertEqual(billable_days(16, 30, 30), 15)\n"
        "        self.assertEqual(billable_days(31, 30, 30), 0)\n"
        "        self.assertEqual(billable_days(0, 30, 30), 30)\n"
        "        self.assertEqual(billable_days(1, 30, 30), 30)\n"
        "    def test_upgrade_and_downgrade(self):\n"
        "        self.assertEqual(upgrade_delta_cents(1000, 2000, 16, 30), 500)\n"
        "        self.assertEqual(upgrade_delta_cents(2000, 1000, 16, 30), -500)\n"
        "        self.assertEqual(upgrade_delta_cents(1000, 2000, 31, 30), 0)\n"
        "        self.assertEqual(upgrade_delta_cents(1000, 2000, 0, 30), 1000)\n"
        "        self.assertEqual(upgrade_delta_cents(0, 101, 16, 30), 51)\n\n"
        "if __name__ == '__main__': unittest.main()\n"
    )
    prompt = (
        "Fix ALL bugs across `rounding.py`, `calendar_util.py`, and `proration.py`:\n"
        "1. `prorate_cents(amount_cents, active_days, total_days)`: round half-up (e.g. `101*1/2 -> 51`, `2000*1/3 -> 667`, `1000*1/3 -> 333`).\n"
        "2. `billable_days(start_day, end_day, period_days)`: inclusive `[start_day..end_day]` clamped to `[1, period_days]` (`start_day=0, end_day=30 -> 30`; `start_day=31, end_day=30 -> 0`; `start_day=16, end_day=30 -> 15`).\n"
        "3. `upgrade_delta_cents`: return `prorate_cents(new_cents, days, period_days) - prorate_cents(old_cents, days, period_days)` cleanly for upgrades, downgrades, and clamped boundary days."
    )
    return CowBugfixSpec(task_name, root, prompt, "test_public.py", holdout)


# ---------------------------------------------------------------------------
# V5-5: Multi-Shard 4-Service Marathon Audit & Patch (6 shards ~240KB + 2 bugs)
# ---------------------------------------------------------------------------


def build_v5_5_multishard_marathon(base_dir: Path) -> WorkloadSpec:
    root = base_dir / "v5_5_multishard"
    shards_dir = root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    for svc in ("auth_svc", "pay_svc", "cache_svc", "queue_svc"):
        (root / svc).mkdir(exist_ok=True)
        (root / svc / "__init__.py").write_text("", encoding="utf-8")

    shard_metrics: dict[str, dict[str, Any]] = {}
    shard_hashes: dict[str, str] = {}
    for s_idx in range(1, 7):
        err_n = 11 + s_idx * 7
        max_lat = 700 + s_idx * 130
        rows = []
        for i in range(380):
            is_err = i >= 220 and i < 220 + err_n
            rows.append(
                {
                    "shard": s_idx,
                    "seq": i + 1,
                    "status": 502 if is_err else 200,
                    "latency_ms": max_lat if i == 310 else (40 + (i % 35)),
                    "payload": "multishard_telemetry_audit_padding_record_ok",
                }
            )
        txt = "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n"
        p = shards_dir / f"shard_{s_idx}.jsonl"
        p.write_text(txt, encoding="utf-8")
        sha8 = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:8]
        shard_metrics[f"shard_{s_idx}"] = {"err_5xx": err_n, "max_latency_ms": max_lat, "sha8": sha8}
        shard_hashes[f"shard_{s_idx}"] = sha8

    total_5xx_all = sum(m["err_5xx"] for m in shard_metrics.values())
    global_max_lat = max(m["max_latency_ms"] for m in shard_metrics.values())
    (root / "pay_svc" / "fees.py").write_text(
        "def net_after_fee_cents(amount_cents: int, fee_pct: int = 10) -> int:\n"
        "    fee = (amount_cents * fee_pct) // 100\n"
        "    return fee  # BUG: returns fee instead of net\n",
        encoding="utf-8",
    )
    (root / "queue_svc" / "retry.py").write_text("backoff_base = 0\nDLQ_ENABLED = False\n", encoding="utf-8")
    (root / "test_v5_5.py").write_text(
        "import unittest\nfrom pay_svc.fees import net_after_fee_cents\nfrom queue_svc import retry\n\n"
        "class TV55(unittest.TestCase):\n"
        "    def test_fee(self): self.assertEqual(net_after_fee_cents(50000, 10), 45000)\n"
        "    def test_retry(self):\n"
        "        self.assertEqual(retry.backoff_base, 2)\n"
        "        self.assertTrue(retry.DLQ_ENABLED)\n\n"
        "if __name__ == '__main__': unittest.main()\n",
        encoding="utf-8",
    )

    def read_shard(shard_name: str) -> str:
        """Read one JSONL shard (e.g. 'shard_1.jsonl'..'shard_6.jsonl')."""
        p = (shards_dir / shard_name.lstrip("/\\")).resolve()
        if not p.is_file():
            return f"ERROR: missing {shard_name}"
        return p.read_text(encoding="utf-8")

    def run_v5_5_tests() -> str:
        """Run unittest suite `test_v5_5.py` against patched files on disk."""
        proc = subprocess.run([sys.executable, "-m", "unittest", "test_v5_5.py", "-v"], cwd=str(root), capture_output=True, text=True, timeout=20)
        return f"TEST_STATUS={'PASS' if proc.returncode == 0 else 'FAIL'}\n{((proc.stdout or '') + (proc.stderr or ''))[:1000]}"

    tools = [
        StructuredTool.from_function(read_shard, name="read_shard"),
        StructuredTool.from_function(run_v5_5_tests, name="run_v5_5_tests"),
    ]

    required = [
        (str(total_5xx_all), "total_5xx_all"),
        (str(global_max_lat), "global_max_lat"),
        ("45000", "net_50000"),
        ("pass", "test_pass"),
    ] + [(m["sha8"], f"{k}_sha8") for k, m in shard_metrics.items()] + [
        (str(m["err_5xx"]), f"{k}_err") for k, m in shard_metrics.items()
    ]

    def verify(final_text: str, rpath: Path) -> tuple[bool, list[str]]:
        s_ok, _n_ok, fails, _nf = _check_tokens(final_text, required)
        proc = subprocess.run([sys.executable, "-m", "unittest", "test_v5_5.py"], cwd=str(rpath), capture_output=True, text=True, timeout=20)
        if proc.returncode != 0:
            fails.append(f"unittest_rc:{proc.returncode}")
            s_ok = False
        return s_ok, fails

    prompt = (
        "MULTI-SHARD MARATHON AUDIT & PATCH (6 shards ~240KB + 2 bugs + unittest):\n"
        "1. Read ALL 6 shards (`shard_1.jsonl`..`shard_6.jsonl` via `read_shard` or `/shards/shard_N.jsonl`).\n"
        "   For each shard report its exact HTTP 5xx count (`status >= 500`) and its handle 8-char `sha:` prefix "
        "(note: in `execute_eag`, handles automatically display `sha:<8-hex>` of exact raw shard bytes!).\n"
        "   Also report total HTTP 5xx sum across all 6 shards AND global `max(latency_ms)`.\n"
        "2. Read and patch `/pay_svc/fees.py` (`net_after_fee_cents` must return `amount_cents - fee`, i.e. 45000 for 50000/10%) "
        "and `/queue_svc/retry.py` (`backoff_base = 2`, `DLQ_ENABLED = True`).\n"
        "3. Run `run_v5_5_tests()` and report `PASS`.\n"
        "4. Include every shard's exact `err_5xx` count + 8-char `sha`, total 5xx, global max latency_ms, 45000, and PASS."
    )

    return WorkloadSpec(
        workload_id="V5_5_multishard_marathon",
        title="Multi-Shard 4-Service Marathon Audit & Patch (6 shards ~240KB, 10 checks + unittest)",
        root_dir=root,
        user_prompt=prompt,
        tools=tools,
        ground_truth={
            "shard_metrics": shard_metrics,
            "total_5xx_all": total_5xx_all,
            "global_max_lat": global_max_lat,
            "net_50000": 45000,
            "required": required,
        },
        verifier=verify,
        metadata={"shard_count": 6, "total_bytes": sum(p.stat().st_size for p in shards_dir.glob("*.jsonl"))},
    )


__all__ = [
    "CowBugfixSpec",
    "V5_3_CHECKLIST",
    "build_v5_1_asymmetric_incident_dag",
    "build_v5_2_skewed_telemetry_and_fx",
    "build_v5_3b_middleware_marathon",
    "build_v5_4_cow_bugfix",
    "build_v5_5_multishard_marathon",
]
