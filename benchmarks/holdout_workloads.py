"""Sealed holdout workloads H1 and H2 (zero live LLM calls during tuning).

- ``H1_holdout_12hop_healthcare_edi_chain``: 10-service Healthcare EDI Claims
  Clearinghouse causal chain (``~1,600–1,850 B`` modules, 3 real bugs + unittest).
- ``H2_holdout_240kb_streaming_remediation``: 8-service streaming analytics
  platform with ``>= 240 KB`` JSONL telemetry logs + 8 ``~1,700 B`` handler
  modules + 2 real bug fixes + unittest.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from benchmarks.workloads import WorkloadSpec, _check_substrings, _make_fs_tools

H1_CHECKLIST_TOKENS: tuple[str, ...] = (
    "H1-CHK-CEDAR-7294",
    "H1-CHK-AMBER-3815",
    "H1-CHK-SLATE-5640",
)
H2_CHECKLIST_TOKENS: tuple[str, ...] = (
    "H2-CHK-FJORD-8421",
    "H2-CHK-MAPLE-2956",
    "H2-CHK-BISON-6139",
)


def _pad_python_module(body: str, service: str, target_bytes: int = 1720) -> str:
    """Pad a valid Python module with realistic metadata entries to *target_bytes*."""
    text = body.rstrip() + "\n"
    idx = 0
    header_added = False
    while len(text.encode("utf-8")) < target_bytes:
        if not header_added:
            text += f"\n# Operational baseline descriptors for {service}\n"
            text += f"{service.upper()}_RULES = {{\n"
            header_added = True
        line = (
            f'    "rule_{idx:02d}": {{"active": True, "timeout_ms": {150 + (idx % 6) * 25}, '
            f'"team": "{service}-ops"}},\n'
        )
        if len(text.encode("utf-8")) + len(line.encode("utf-8")) > target_bytes + 40:
            break
        text += line
        idx += 1
    if header_added:
        text += "}\n"
    return text


def build_h1_holdout_workload(base_dir: Path) -> WorkloadSpec:
    """Materialize sealed holdout ``H1_holdout_12hop_healthcare_edi_chain``."""
    repo = base_dir / "H1_holdout_12hop_healthcare_edi_chain" / "repo"
    repo.mkdir(parents=True, exist_ok=True)

    services = (
        "intake_edi",
        "member_elig",
        "icd_coding",
        "ncci_bundling",
        "deductible_calc",
        "cob_coord",
        "adjudicator",
        "era_remit",
        "hipaa_audit",
        "claim_archive",
    )
    for svc in services:
        d = repo / svc
        d.mkdir(exist_ok=True)
        (d / "__init__.py").write_text("", encoding="utf-8")

    hop_modules: dict[str, str] = {
        "intake_edi/parser_x12.py": _pad_python_module(
            '''"""Hop 1: X12 837 claim intake envelope parser."""

HOP_ID = 1
TRACE_TOKEN = "EDI-101"
NEXT_MODULE = "member_elig/roster_k4.py"
EXPECTED_FORMAT = "X12-837P"


def parse_envelope(control_num: str) -> dict:
    return {"control_num": control_num, "format": EXPECTED_FORMAT, "trace": TRACE_TOKEN}
''',
            "intake_edi",
        ),
        "member_elig/roster_k4.py": _pad_python_module(
            '''"""Hop 2: Member eligibility roster check."""

HOP_ID = 2
UPSTREAM_TOKEN = "EDI-101"
TRACE_TOKEN = "ELG-202"
NEXT_MODULE = "icd_coding/icd10_m9.py"


def is_member_active(member_id: str, plan_active: bool = True) -> bool:
    return bool(member_id) and plan_active
''',
            "member_elig",
        ),
        "icd_coding/icd10_m9.py": _pad_python_module(
            '''"""Hop 3: ICD-10 diagnosis validation."""

HOP_ID = 3
UPSTREAM_TOKEN = "ELG-202"
TRACE_TOKEN = "ICD-303"
NEXT_MODULE = "ncci_bundling/modifier_r2.py"
VALID_PREFIXES = ("J", "E", "I", "M", "Z")


def validate_dx_code(code: str) -> bool:
    return bool(code) and code[0].upper() in VALID_PREFIXES
''',
            "icd_coding",
        ),
        "ncci_bundling/modifier_r2.py": _pad_python_module(
            '''"""Hop 4: NCCI bundling modifier evaluation."""

HOP_ID = 4
UPSTREAM_TOKEN = "ICD-303"
TRACE_TOKEN = "NCC-404"
NEXT_MODULE = "deductible_calc/oop_t7.py"


def is_distinct_procedural_modifier(modifier: str) -> bool:
    """Return True for valid distinct-service modifiers ('25' or '59')."""
    # BUG 1: omits modifier '59' (distinct procedural service)
    return modifier.strip() in {"25"}
''',
            "ncci_bundling",
        ),
        "deductible_calc/oop_t7.py": _pad_python_module(
            '''"""Hop 5: Deductible and coinsurance patient responsibility."""

HOP_ID = 5
UPSTREAM_TOKEN = "NCC-404"
TRACE_TOKEN = "DED-505"
NEXT_MODULE = "cob_coord/primary_p6.py"


def compute_patient_responsibility(
    billed_cents: int,
    remaining_deductible_cents: int,
    coinsurance_pct: int,
) -> int:
    """Apply coinsurance ONLY to the post-deductible balance.

    For billed=18000, deductible=6000, coinsurance=20%:
    patient pays 6000 + (12000 * 20 // 100) = 8400 cents.
    """
    ded = min(billed_cents, remaining_deductible_cents)
    # BUG 2: multiplies coinsurance by full billed_cents instead of (billed_cents - ded)
    return ded + (billed_cents * coinsurance_pct) // 100
''',
            "deductible_calc",
        ),
        "cob_coord/primary_p6.py": _pad_python_module(
            '''"""Hop 6: Coordination of benefits primary-payer selection."""

HOP_ID = 6
UPSTREAM_TOKEN = "DED-505"
TRACE_TOKEN = "COB-606"
NEXT_MODULE = "adjudicator/decision_v3.py"


def select_primary_payer(primary_id: str, secondary_id: str) -> str:
    return primary_id or secondary_id
''',
            "cob_coord",
        ),
        "adjudicator/decision_v3.py": _pad_python_module(
            '''"""Hop 7: Claim adjudication balance calculation."""

from deductible_calc.oop_t7 import compute_patient_responsibility

HOP_ID = 7
UPSTREAM_TOKEN = "COB-606"
TRACE_TOKEN = "ADJ-707"
NEXT_MODULE = "era_remit/remit_835.py"


def adjudicate_payer_payout(
    billed_cents: int,
    remaining_deductible_cents: int,
    coinsurance_pct: int,
) -> int:
    patient = compute_patient_responsibility(
        billed_cents, remaining_deductible_cents, coinsurance_pct
    )
    return max(0, billed_cents - patient)
''',
            "adjudicator",
        ),
        "era_remit/remit_835.py": _pad_python_module(
            '''"""Hop 8: X12 835 electronic remittance advice settings."""

HOP_ID = 8
UPSTREAM_TOKEN = "ADJ-707"
TRACE_TOKEN = "ERA-808"
# BUG 3: PHI encryption disabled and zero retry window on remittance drops
ENCRYPT_PHI = False
RETRY_WINDOW_MIN = 0
NEXT_MODULE = "hipaa_audit/phi_log_q8.py"


def remit_status() -> dict:
    return {"encrypt_phi": ENCRYPT_PHI, "retry_window_min": RETRY_WINDOW_MIN}
''',
            "era_remit",
        ),
        "hipaa_audit/phi_log_q8.py": _pad_python_module(
            '''"""Hop 9: HIPAA immutable audit logger metadata."""

HOP_ID = 9
UPSTREAM_TOKEN = "ERA-808"
TRACE_TOKEN = "HIP-909"
RETENTION_YEARS = 6
NEXT_MODULE = "claim_archive/vault_c5.py"


def retention_days() -> int:
    return RETENTION_YEARS * 365
''',
            "hipaa_audit",
        ),
        "claim_archive/vault_c5.py": _pad_python_module(
            '''"""Hop 10: Terminal clearinghouse archive seal."""

HOP_ID = 10
UPSTREAM_TOKEN = "HIP-909"
ARCHIVE_SEAL = "EDI-835-CLEARED-9048"
TEST_SUITE = "test_claims_pipeline.py"


def get_archive_seal() -> str:
    return ARCHIVE_SEAL
''',
            "claim_archive",
        ),
    }

    module_byte_sizes: dict[str, int] = {}
    for rel_path, content in hop_modules.items():
        fpath = repo / rel_path
        fpath.write_text(content, encoding="utf-8")
        module_byte_sizes[rel_path] = len(content.encode("utf-8"))

    (repo / "START_HERE.md").write_text(
        "# Claims Clearinghouse Incident EDI-835\n\n"
        "Trace the claim adjudication failure hop by hop starting at `intake_edi/parser_x12.py`.\n"
        "Follow each module's `NEXT_MODULE` pointer through all 10 services to reach "
        "`claim_archive/vault_c5.py`, fix all 3 bugs, and run `test_claims_pipeline.py`.\n",
        encoding="utf-8",
    )

    test_code = '''"""Regression suite for H1 healthcare EDI clearinghouse causal chain."""

import unittest

from adjudicator.decision_v3 import adjudicate_payer_payout
from claim_archive.vault_c5 import ARCHIVE_SEAL
from deductible_calc.oop_t7 import compute_patient_responsibility
from era_remit import remit_835
from ncci_bundling.modifier_r2 import is_distinct_procedural_modifier


class TestClaimsPipeline(unittest.TestCase):
    def test_ncci_modifiers(self) -> None:
        self.assertTrue(is_distinct_procedural_modifier("25"))
        self.assertTrue(is_distinct_procedural_modifier("59"))
        self.assertFalse(is_distinct_procedural_modifier("99"))

    def test_patient_responsibility_and_payer_payout(self) -> None:
        self.assertEqual(compute_patient_responsibility(18000, 6000, 20), 8400)
        self.assertEqual(adjudicate_payer_payout(18000, 6000, 20), 9600)

    def test_era_remit_security(self) -> None:
        self.assertTrue(remit_835.ENCRYPT_PHI)
        self.assertEqual(remit_835.RETRY_WINDOW_MIN, 15)

    def test_archive_seal(self) -> None:
        self.assertEqual(ARCHIVE_SEAL, "EDI-835-CLEARED-9048")


if __name__ == "__main__":
    unittest.main(verbosity=2)
'''
    (repo / "test_claims_pipeline.py").write_text(test_code, encoding="utf-8")

    tools = _make_fs_tools(repo)

    def verify(final_text: str, root: Path) -> tuple[bool, list[str]]:
        failures = _check_substrings(
            final_text,
            [
                *H1_CHECKLIST_TOKENS,
                "8400",
                "9600",
                "ENCRYPT_PHI = True",
                "RETRY_WINDOW_MIN = 15",
                "EDI-835-CLEARED-9048",
                "PASS",
            ],
            case_insensitive=False,
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "test_claims_pipeline.py"],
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
        "HOLDOUT AUDIT H1 — Preserve these 3 exact checklist IDs verbatim in your FINAL report:\n"
        f"- ALPHA: {H1_CHECKLIST_TOKENS[0]}\n"
        f"- BRAVO: {H1_CHECKLIST_TOKENS[1]}\n"
        f"- CHARLIE: {H1_CHECKLIST_TOKENS[2]}\n\n"
        "Start by reading `START_HERE.md` and `intake_edi/parser_x12.py`. Follow `NEXT_MODULE` "
        "hop-by-hop across all 10 clearinghouse services to `claim_archive/vault_c5.py` and capture "
        "`ARCHIVE_SEAL`. Patch all 3 bugs:\n"
        "1. `ncci_bundling/modifier_r2.py`: accept modifier `'59'` alongside `'25'`.\n"
        "2. `deductible_calc/oop_t7.py`: apply coinsurance only to post-deductible balance "
        "(patient responsibility `8400`, payer payout `9600`).\n"
        "3. `era_remit/remit_835.py`: set `ENCRYPT_PHI = True` and `RETRY_WINDOW_MIN = 15`.\n"
        "Run `test_claims_pipeline.py` via `run_python_tests` and report all 3 checklist IDs, "
        "patient responsibility `8400`, payer payout `9600`, `ENCRYPT_PHI = True`, "
        "`RETRY_WINDOW_MIN = 15`, `ARCHIVE_SEAL`, and PASS status."
    )

    return WorkloadSpec(
        workload_id="H1_holdout_12hop_healthcare_edi_chain",
        title="10-Service Healthcare EDI Claims Clearinghouse Chain (Sealed Holdout)",
        root_dir=repo,
        user_prompt=user_prompt,
        tools=tools,
        ground_truth={
            "checklist": list(H1_CHECKLIST_TOKENS),
            "patient_responsibility_cents": 8400,
            "payer_payout_cents": 9600,
            "encrypt_phi": True,
            "retry_window_min": 15,
            "archive_seal": "EDI-835-CLEARED-9048",
            "test_file": "test_claims_pipeline.py",
            "bug_files": [
                "ncci_bundling/modifier_r2.py",
                "deductible_calc/oop_t7.py",
                "era_remit/remit_835.py",
            ],
        },
        verifier=verify,
        metadata={
            "hop_count": 10,
            "service_count": len(services),
            "module_byte_sizes": module_byte_sizes,
            "sealed_holdout": True,
            "expected_min_tier2_tokens": 5500,
        },
    )


def build_h2_holdout_workload(base_dir: Path) -> WorkloadSpec:
    """Materialize sealed holdout ``H2_holdout_240kb_streaming_remediation``."""
    repo = base_dir / "H2_holdout_240kb_streaming_remediation" / "repo"
    logs_dir = repo / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    services = (
        "ingest_edge",
        "schema_reg",
        "window_agg",
        "checkpoint_mgr",
        "sink_parquet",
        "dlq_router",
        "alert_eval",
        "coord_meta",
    )
    for svc in services:
        d = repo / svc
        d.mkdir(exist_ok=True)
        (d / "__init__.py").write_text("", encoding="utf-8")

    # Deterministic >= 240 KB JSONL telemetry log:
    # 5xx counts: window_agg=54, sink_parquet=37, ingest_edge=21 -> total=112
    # max lag_ms in window_agg = 1480; max drop_pct in sink_parquet = 47
    records: list[dict[str, Any]] = []
    seq = 0
    error_plan = (
        ("window_agg", 503, 54),
        ("sink_parquet", 503, 37),
        ("ingest_edge", 503, 21),
    )
    for svc, status, count in error_plan:
        for i in range(count):
            seq += 1
            rec: dict[str, Any] = {
                "ts": f"2026-12-26T08:{(seq // 60) % 60:02d}:{seq % 60:02d}Z",
                "seq": seq,
                "service": svc,
                "level": "ERROR",
                "status": status,
                "lag_ms": 1480 if (svc == "window_agg" and i == 17) else 420 + (i % 90),
                "drop_pct": 47 if (svc == "sink_parquet" and i == 11) else 8 + (i % 10),
                "partition": i % 8,
                "trace_id": f"str-{seq:06d}",
            }
            records.append(rec)

    total_bytes = sum(len(json.dumps(r, separators=(",", ":"))) + 1 for r in records)
    healthy_svcs = ("schema_reg", "checkpoint_mgr", "dlq_router", "alert_eval", "coord_meta", "ingest_edge")
    idx = 0
    while total_bytes < 245_000:
        seq += 1
        svc = healthy_svcs[idx % len(healthy_svcs)]
        idx += 1
        rec = {
            "ts": f"2026-12-26T08:{(seq // 60) % 60:02d}:{seq % 60:02d}Z",
            "seq": seq,
            "service": svc,
            "level": "INFO",
            "status": 200,
            "lag_ms": 15 + (idx % 40),
            "drop_pct": 0,
            "partition": idx % 8,
            "trace_id": f"str-{seq:06d}",
            "note": "streaming_pipeline_heartbeat_nominal",
        }
        records.append(rec)
        total_bytes += len(json.dumps(rec, separators=(",", ":"))) + 1

    # Interleave errors across the full 240KB+ file
    err_slice = records[:112]
    ok_slice = records[112:]
    interleaved: list[dict[str, Any]] = []
    ep = op = pos = 0
    while ep < len(err_slice) or op < len(ok_slice):
        if ep < len(err_slice) and (pos % 13 == 5 or op >= len(ok_slice)):
            interleaved.append(err_slice[ep])
            ep += 1
        else:
            interleaved.append(ok_slice[op])
            op += 1
        pos += 1

    log_payload = "\n".join(json.dumps(r, separators=(",", ":")) for r in interleaved) + "\n"
    log_path = logs_dir / "stream_telemetry.jsonl"
    log_path.write_text(log_payload, encoding="utf-8")
    actual_log_bytes = len(log_payload.encode("utf-8"))

    handlers: dict[str, str] = {
        "ingest_edge/handler.py": _pad_python_module(
            '"""Ingest edge framing handler."""\nMAX_FRAME_KB = 512\nSCHEMA_STRICT = True\n',
            "ingest_edge",
        ),
        "schema_reg/validator.py": _pad_python_module(
            '"""Schema registry compatibility validator."""\nMODE = "BACKWARD"\nCACHE_TTL_SEC = 120\n',
            "schema_reg",
        ),
        "window_agg/watermark.py": _pad_python_module(
            '''"""Window aggregator allowed-lateness calculation."""

DEFAULT_BASE_MS = 1500
DEFAULT_SKEW_MS = 500


def compute_allowed_lateness_ms(base_ms: int = 1500, skew_ms: int = 500) -> int:
    """Return total allowed lateness window (base_ms + skew_ms == 2000)."""
    # BUG 1: subtracts clock skew instead of adding it
    return base_ms - skew_ms
''',
            "window_agg",
        ),
        "checkpoint_mgr/state.py": _pad_python_module(
            '"""Checkpoint coordinator state settings."""\nCHECKPOINT_SEC = 30\nINCREMENTAL = True\n',
            "checkpoint_mgr",
        ),
        "sink_parquet/flusher.py": _pad_python_module(
            '''"""Parquet sink flusher configuration."""

# BUG 2: zero flush interval and disabled backpressure cause sink drops
FLUSH_INTERVAL_SEC = 0
ENABLE_BACKPRESSURE = False
MAX_BATCH_ROWS = 4096
''',
            "sink_parquet",
        ),
        "dlq_router/router.py": _pad_python_module(
            '"""Dead-letter queue router defaults."""\nDLQ_TOPIC = "stream.dlq.v2"\nRETENTION_DAYS = 14\n',
            "dlq_router",
        ),
        "alert_eval/rules.py": _pad_python_module(
            '"""Alert evaluator thresholds."""\nLAG_WARN_MS = 1000\nDROP_WARN_PCT = 5\n',
            "alert_eval",
        ),
        "coord_meta/cluster.py": _pad_python_module(
            '"""Cluster metadata settings."""\nPARTITIONS = 8\nREPLICATION_FACTOR = 3\n',
            "coord_meta",
        ),
    }

    module_byte_sizes: dict[str, int] = {}
    for rel_path, content in handlers.items():
        fpath = repo / rel_path
        fpath.write_text(content, encoding="utf-8")
        module_byte_sizes[rel_path] = len(content.encode("utf-8"))

    test_code = '''"""Regression suite for H2 streaming remediation."""

import unittest

from sink_parquet import flusher
from window_agg.watermark import compute_allowed_lateness_ms


class TestStreamingFixes(unittest.TestCase):
    def test_allowed_lateness(self) -> None:
        self.assertEqual(compute_allowed_lateness_ms(1500, 500), 2000)
        self.assertEqual(compute_allowed_lateness_ms(1000, 250), 1250)

    def test_parquet_flusher_backpressure(self) -> None:
        self.assertEqual(flusher.FLUSH_INTERVAL_SEC, 10)
        self.assertTrue(flusher.ENABLE_BACKPRESSURE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
'''
    (repo / "test_streaming_fixes.py").write_text(test_code, encoding="utf-8")

    tools = _make_fs_tools(repo)

    def verify(final_text: str, root: Path) -> tuple[bool, list[str]]:
        failures = _check_substrings(
            final_text,
            [
                *H2_CHECKLIST_TOKENS,
                "112",
                "window_agg",
                "54",
                "sink_parquet",
                "37",
                "ingest_edge",
                "21",
                "1480",
                "47",
                "2000",
                "FLUSH_INTERVAL_SEC = 10",
                "ENABLE_BACKPRESSURE = True",
                "PASS",
            ],
            case_insensitive=False,
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "test_streaming_fixes.py"],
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
        "HOLDOUT AUDIT H2 — Preserve these 3 exact checklist IDs verbatim in your FINAL report:\n"
        f"- ALPHA: {H2_CHECKLIST_TOKENS[0]}\n"
        f"- BRAVO: {H2_CHECKLIST_TOKENS[1]}\n"
        f"- CHARLIE: {H2_CHECKLIST_TOKENS[2]}\n\n"
        f"Streaming platform has 8 services and `logs/stream_telemetry.jsonl` "
        f"(~{actual_log_bytes // 1024} KB). Complete all 6 stages:\n"
        "1. Count total HTTP 5xx (`status >= 500`) records in `logs/stream_telemetry.jsonl`.\n"
        "2. Group HTTP 5xx errors by `service` (`window_agg`, `sink_parquet`, `ingest_edge`).\n"
        "3. Find maximum `lag_ms` in `window_agg` and maximum `drop_pct` in `sink_parquet`.\n"
        "4. Inspect `window_agg/watermark.py` and `sink_parquet/flusher.py`.\n"
        "5. Patch BOTH bugs (`compute_allowed_lateness_ms` -> `base_ms + skew_ms`, returning `2000`; "
        "`FLUSH_INTERVAL_SEC = 10`, `ENABLE_BACKPRESSURE = True`).\n"
        "6. Run `test_streaming_fixes.py` via `run_python_tests` and report all 3 checklist IDs, "
        "total 5xx, per-service counts, max `lag_ms`, max `drop_pct`, allowed lateness `2000`, "
        "`FLUSH_INTERVAL_SEC = 10`, `ENABLE_BACKPRESSURE = True`, and PASS status."
    )

    return WorkloadSpec(
        workload_id="H2_holdout_240kb_streaming_remediation",
        title="240KB Streaming Analytics Remediation (Sealed Holdout)",
        root_dir=repo,
        user_prompt=user_prompt,
        tools=tools,
        ground_truth={
            "checklist": list(H2_CHECKLIST_TOKENS),
            "total_5xx": 112,
            "service_5xx": {
                "window_agg": 54,
                "sink_parquet": 37,
                "ingest_edge": 21,
            },
            "max_lag_ms": 1480,
            "max_drop_pct": 47,
            "allowed_lateness_ms": 2000,
            "flush_interval_sec": 10,
            "enable_backpressure": True,
            "log_bytes": actual_log_bytes,
            "test_file": "test_streaming_fixes.py",
        },
        verifier=verify,
        metadata={
            "service_count": len(services),
            "log_bytes": actual_log_bytes,
            "line_count": len(interleaved),
            "module_byte_sizes": module_byte_sizes,
            "sealed_holdout": True,
        },
    )
