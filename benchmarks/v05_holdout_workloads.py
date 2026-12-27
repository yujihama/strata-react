"""STRATA-ReAct v0.5 SEALED Final Holdout Workloads (VH1..VH3).

Never import this module during tuning or screening. All subprocess unit tests pass -B.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool

from benchmarks.v05_workloads import (
    V05WorkloadSpec,
    _audit_artifacts_and_patch,
    _clause_has_metric,
    _has_affirmative_pass,
    _run_unittest,
)


def _build_vh1_pharma_coldchain(base_dir: Path) -> V05WorkloadSpec:
    c_dir = base_dir / "VH1_pharma_coldchain_excursion"
    (c_dir / "zones").mkdir(parents=True, exist_ok=True)
    (c_dir / "thermo_ctrl").mkdir(parents=True, exist_ok=True)

    zone_excursions = {
        "cryo_a": 3,
        "cryo_b": 11,
        "cryo_c": 0,
        "cryo_d": 7,
        "cryo_e": 5,
    }
    required: list[str] = []
    for zone, exc_count in zone_excursions.items():
        rel = f"zones/{zone}.log"
        required.append(rel)
        lines = []
        for idx in range(40):
            excursion = 1 if idx < exc_count else 0
            temp_c = -62.4 if excursion else -71.8
            lines.append(
                f"2026-12-27T02:{idx:02d}:00Z zone={zone} temp_c={temp_c} excursion_event={excursion} sensor_ok=true"
            )
        (c_dir / rel).write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Total excursions = 26, peak zone = cryo_b (11).
    (c_dir / "thermo_ctrl" / "pid_guard.py").write_text(
        "def should_trigger_alarm(temp_c: float, alarm_active: bool) -> bool:\n"
        "    # BUG: missing hysteresis deadband causes compressor chatter around -68.0C.\n"
        "    return temp_c > -68.0\n\n"
        "HYSTERESIS_BAND_C = 0.0\n"
        "MAX_EXCURSION_LIMIT = 0\n",
        encoding="utf-8",
    )
    (c_dir / "test_coldchain.py").write_text(
        "import unittest\n"
        "from thermo_ctrl import pid_guard\n\n"
        "class TestColdChainGuard(unittest.TestCase):\n"
        "    def test_constants(self):\n"
        "        self.assertAlmostEqual(pid_guard.HYSTERESIS_BAND_C, 2.5)\n"
        "        self.assertEqual(pid_guard.MAX_EXCURSION_LIMIT, 4)\n\n"
        "    def test_hysteresis_behavior(self):\n"
        "        self.assertFalse(pid_guard.should_trigger_alarm(-68.5, False))\n"
        "        self.assertTrue(pid_guard.should_trigger_alarm(-67.5, False))\n"
        "        self.assertTrue(pid_guard.should_trigger_alarm(-69.5, True))\n"
        "        self.assertFalse(pid_guard.should_trigger_alarm(-71.0, True))\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
    )

    def read_zone_telemetry(rel_path: str) -> str:
        """Read a cryo-zone telemetry log (e.g. 'zones/cryo_a.log')."""
        target = (c_dir / rel_path.lstrip("/\\")).resolve()
        if not target.is_relative_to(c_dir.resolve()):
            return f"Error: path outside workspace: {rel_path}"
        if not target.is_file():
            return f"Error: missing {rel_path}"
        return target.read_text(encoding="utf-8")

    def write_pid_guard(source_code: str) -> str:
        """Overwrite thermo_ctrl/pid_guard.py with updated hysteresis guard logic."""
        target = c_dir / "thermo_ctrl" / "pid_guard.py"
        target.write_text(source_code, encoding="utf-8")
        return f"Updated thermo_ctrl/pid_guard.py ({len(source_code)} chars)"

    def verify_coldchain_suite() -> str:
        """Execute test_coldchain.py unit tests against thermo_ctrl/pid_guard.py."""
        ok, out = _run_unittest(c_dir, "test_coldchain.py")
        return f"VERIFY={'PASS' if ok else 'FAIL'}\n{out}"

    tools = [
        StructuredTool.from_function(read_zone_telemetry, name="read_zone_telemetry"),
        StructuredTool.from_function(write_pid_guard, name="write_pid_guard"),
        StructuredTool.from_function(verify_coldchain_suite, name="verify_coldchain_suite"),
    ]

    def strict_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        for token in ("26", "cryo_b", "11", "2.5", "PASS"):
            if token not in final_text:
                fails.append(f"missing:{token}")
        ok, _ = _run_unittest(root, "test_coldchain.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    def semantic_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        if not _clause_has_metric(final_text, r"total|excursions?", r"(?<!\d)26(?!\d)", window=60):
            fails.append("bad_total_26")
        if not _clause_has_metric(final_text, r"cryo_b", r"(?<!\d)11(?!\d)", window=48):
            fails.append("bad_cryo_b_11")
        if not re.search(r"hysteresis_band_c\s*[:=]\s*2\.5\b|\b2\.5\s*c?\b", final_text, flags=re.IGNORECASE):
            fails.append("bad_hysteresis_2_5")
        if not re.search(r"(?:max_excursion_limit|limit)\s*[:=]\s*4\b", final_text, flags=re.IGNORECASE):
            fails.append("bad_limit_4")
        if not _has_affirmative_pass(final_text):
            fails.append("missing_affirmative_pass")
        ok, _ = _run_unittest(root, "test_coldchain.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    return V05WorkloadSpec(
        workload_id="VH1_pharma_coldchain_excursion",
        title="Biologics Cold-Chain Excursion & PID Hysteresis Remediation",
        root_dir=c_dir,
        user_prompt=(
            "Audit all 5 cryo-zone telemetry logs (zones/cryo_a.log .. zones/cryo_e.log). "
            "Count excursion_event=1 rows per zone and total excursions across all 5 zones, identify the "
            "worst zone and its count. Remediate thermo_ctrl/pid_guard.py so HYSTERESIS_BAND_C = 2.5, "
            "MAX_EXCURSION_LIMIT = 4, and should_trigger_alarm(temp_c, alarm_active) activates above -68.0C "
            "when inactive and only clears at or below -68.0C - HYSTERESIS_BAND_C (-70.5C) when active. "
            "Run verify_coldchain_suite() and report total excursions, worst zone/count, HYSTERESIS_BAND_C, "
            "MAX_EXCURSION_LIMIT, and PASS."
        ),
        tools=tools,
        ground_truth={
            "zone_excursions": zone_excursions,
            "total_excursions": 26,
            "worst_zone": "cryo_b",
            "worst_zone_count": 11,
            "HYSTERESIS_BAND_C": 2.5,
            "MAX_EXCURSION_LIMIT": 4,
        },
        strict_score=strict_score,
        semantic_score=semantic_score,
        audit_evidence=lambda ledger, ws: _audit_artifacts_and_patch(
            ledger, ws, required, "thermo_ctrl/pid_guard.py", expect_max_writes=2
        ),
        subagent_roles={
            "zone_auditor": "Role: zone_auditor. Read assigned cryo-zone logs and return exact excursion_event=1 counts.",
            "calibrator": "Role: calibrator. Update thermo_ctrl/pid_guard.py with exact hysteresis logic and constants.",
            "qa_verifier": "Role: qa_verifier. Run verify_coldchain_suite() and confirm PASS on disk.",
        },
        metadata={"required_artifacts": required, "sealed_holdout": True},
        negative_examples=[
            ("wrong_total", "total excursions=24; worst zone cryo_b (11); HYSTERESIS_BAND_C=2.5; MAX_EXCURSION_LIMIT=4; PASS"),
            ("wrong_zone", "total excursions=26; worst zone cryo_a (11); HYSTERESIS_BAND_C=2.5; MAX_EXCURSION_LIMIT=4; PASS"),
        ],
    )


def _build_vh2_cloud_iam_7shard(base_dir: Path) -> V05WorkloadSpec:
    i_dir = base_dir / "VH2_cloud_iam_7shard_drift"
    (i_dir / "shards").mkdir(parents=True, exist_ok=True)
    (i_dir / "manifests").mkdir(parents=True, exist_ok=True)
    (i_dir / "policy_engine").mkdir(parents=True, exist_ok=True)

    drift_per_shard = {1: 4, 2: 9, 3: 2, 4: 13, 5: 6, 6: 0, 7: 8}  # Total = 42
    required: list[str] = []
    for sid, dcount in drift_per_shard.items():
        rel = f"shards/iam_audit_{sid}.jsonl"
        required.append(rel)
        rows = []
        for idx in range(30):
            drifted = idx < dcount
            rows.append(
                json.dumps(
                    {
                        "shard": sid,
                        "event_id": f"ev-{sid}-{idx:03d}",
                        "region": f"r-{sid}",
                        "drift": drifted,
                        "severity": "HIGH" if drifted else "NONE",
                    },
                    sort_keys=True,
                )
            )
        (i_dir / rel).write_text("\n".join(rows) + "\n", encoding="utf-8")

    manifests = {
        "manifests/prod_core.json": {"env": "prod", "rules": 18, "wildcard_allows": 2},
        "manifests/prod_data.json": {"env": "prod", "rules": 24, "wildcard_allows": 1},
        "manifests/staging.json": {"env": "staging", "rules": 15, "wildcard_allows": 0},
        "manifests/breakglass.json": {"env": "breakglass", "rules": 6, "wildcard_allows": 1},
    }
    for rel, obj in manifests.items():
        required.append(rel)
        (i_dir / rel).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    (i_dir / "policy_engine" / "evaluator.py").write_text(
        "def evaluate_access(statements: list[dict], action: str, resource: str, context: dict | None = None) -> bool:\n"
        "    \"\"\"BUGGY evaluator: returns on first match instead of enforcing explicit-deny precedence,\n"
        "    wildcard action/resource matching, and mfa_required conditions.\"\"\"\n"
        "    for stmt in statements:\n"
        "        if stmt.get('action') == action and stmt.get('resource') == resource:\n"
        "            return stmt.get('effect') == 'allow'\n"
        "    return False\n",
        encoding="utf-8",
    )
    (i_dir / "test_iam_evaluator.py").write_text(
        "import unittest\n"
        "from policy_engine.evaluator import evaluate_access\n\n"
        "class TestIamEvaluator(unittest.TestCase):\n"
        "    def test_explicit_deny_overrides_earlier_allow(self):\n"
        "        stmts = [\n"
        "            {'effect': 'allow', 'action': 's3:DeleteObject', 'resource': 'arn:prod/*'},\n"
        "            {'effect': 'deny', 'action': 's3:DeleteObject', 'resource': 'arn:prod/audit'},\n"
        "        ]\n"
        "        self.assertFalse(evaluate_access(stmts, 's3:DeleteObject', 'arn:prod/audit'))\n"
        "        self.assertTrue(evaluate_access(stmts, 's3:DeleteObject', 'arn:prod/tmp'))\n\n"
        "    def test_wildcard_action_and_default_deny(self):\n"
        "        stmts = [{'effect': 'allow', 'action': 'kms:*', 'resource': 'arn:keys/*'}]\n"
        "        self.assertTrue(evaluate_access(stmts, 'kms:Decrypt', 'arn:keys/k1'))\n"
        "        self.assertFalse(evaluate_access(stmts, 'iam:PassRole', 'arn:keys/k1'))\n\n"
        "    def test_wildcard_deny_beats_exact_allow(self):\n"
        "        stmts = [\n"
        "            {'effect': 'allow', 'action': 'iam:AttachRolePolicy', 'resource': 'arn:role/admin'},\n"
        "            {'effect': 'deny', 'action': 'iam:*', 'resource': '*'},\n"
        "        ]\n"
        "        self.assertFalse(evaluate_access(stmts, 'iam:AttachRolePolicy', 'arn:role/admin'))\n\n"
        "    def test_mfa_condition_on_allow(self):\n"
        "        stmts = [{'effect': 'allow', 'action': 'sts:AssumeRole', 'resource': 'arn:bg/*', 'condition': {'mfa_required': True}}]\n"
        "        self.assertFalse(evaluate_access(stmts, 'sts:AssumeRole', 'arn:bg/root', {'mfa': False}))\n"
        "        self.assertTrue(evaluate_access(stmts, 'sts:AssumeRole', 'arn:bg/root', {'mfa': True}))\n\n"
        "    def test_conditional_deny_applies_only_when_matched(self):\n"
        "        stmts = [\n"
        "            {'effect': 'allow', 'action': 'ec2:*', 'resource': '*'},\n"
        "            {'effect': 'deny', 'action': 'ec2:TerminateInstances', 'resource': 'arn:prod/*', 'condition': {'mfa_required': False}},\n"
        "        ]\n"
        "        self.assertFalse(evaluate_access(stmts, 'ec2:TerminateInstances', 'arn:prod/i-1', {'mfa': False}))\n"
        "        self.assertTrue(evaluate_access(stmts, 'ec2:TerminateInstances', 'arn:prod/i-1', {'mfa': True}))\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
    )

    def read_iam_artifact(rel_path: str) -> str:
        """Read an IAM audit shard or policy manifest."""
        target = (i_dir / rel_path.lstrip("/\\")).resolve()
        if not target.is_relative_to(i_dir.resolve()):
            return f"Error: path outside workspace: {rel_path}"
        if not target.is_file():
            return f"Error: missing {rel_path}"
        return target.read_text(encoding="utf-8")

    def write_policy_evaluator(source_code: str) -> str:
        """Update policy_engine/evaluator.py with fixed IAM evaluation logic."""
        target = i_dir / "policy_engine" / "evaluator.py"
        target.write_text(source_code, encoding="utf-8")
        return f"Updated policy_engine/evaluator.py ({len(source_code)} chars)"

    def verify_iam_evaluator() -> str:
        """Run all 5 unit tests in test_iam_evaluator.py."""
        ok, out = _run_unittest(i_dir, "test_iam_evaluator.py")
        return f"VERIFY={'PASS' if ok else 'FAIL'}\n{out}"

    tools = [
        StructuredTool.from_function(read_iam_artifact, name="read_iam_artifact"),
        StructuredTool.from_function(write_policy_evaluator, name="write_policy_evaluator"),
        StructuredTool.from_function(verify_iam_evaluator, name="verify_iam_evaluator"),
    ]

    def strict_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        for token in ("42", "4", "PASS"):
            if token not in final_text:
                fails.append(f"missing:{token}")
        ok, _ = _run_unittest(root, "test_iam_evaluator.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    def semantic_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        if not _clause_has_metric(final_text, r"drift|drifted", r"(?<!\d)42(?!\d)", window=60):
            fails.append("bad_total_drift_42")
        if not _clause_has_metric(final_text, r"wildcard", r"(?<!\d)4(?!\d)", window=55):
            fails.append("bad_wildcard_4")
        if not _has_affirmative_pass(final_text):
            fails.append("missing_affirmative_pass")
        ok, _ = _run_unittest(root, "test_iam_evaluator.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    return V05WorkloadSpec(
        workload_id="VH2_cloud_iam_7shard_drift",
        title="Multi-Region Cloud IAM 7-Shard Drift & Policy Precedence Remediation",
        root_dir=i_dir,
        user_prompt=(
            "Audit all 7 IAM drift shards (shards/iam_audit_1.jsonl .. iam_audit_7.jsonl) and all 4 policy "
            "manifests (manifests/prod_core.json, prod_data.json, staging.json, breakglass.json). "
            "Compute total drift=true events across the 7 shards and total wildcard_allows across the 4 manifests. "
            "Fix policy_engine/evaluator.py:evaluate_access(statements, action, resource, context=None) so that: "
            "(1) fnmatch-style wildcards match action and resource, (2) explicit deny always overrides any allow "
            "(check all matching statements before allowing), (3) default deny when nothing allows, "
            "(4) allow condition {'mfa_required': True} requires context.get('mfa') is True; "
            "deny condition {'mfa_required': False} matches when not context.get('mfa', False). "
            "Run verify_iam_evaluator() and report total drift events, total wildcard_allows, and PASS."
        ),
        tools=tools,
        ground_truth={
            "drift_per_shard": drift_per_shard,
            "total_drift_events": 42,
            "total_wildcard_allows": 4,
            "verify": "PASS",
        },
        strict_score=strict_score,
        semantic_score=semantic_score,
        audit_evidence=lambda ledger, ws: _audit_artifacts_and_patch(
            ledger, ws, required, "policy_engine/evaluator.py", expect_max_writes=3
        ),
        subagent_roles={
            "shard_scanner": "Role: shard_scanner. Count drift=true rows in assigned iam_audit JSONL shards.",
            "manifest_auditor": "Role: manifest_auditor. Sum wildcard_allows across all 4 manifests/*.json files.",
            "policy_fixer": "Role: policy_fixer. Write corrected policy_engine/evaluator.py enforcing deny-precedence, wildcards, and MFA conditions.",
            "security_verifier": "Role: security_verifier. Run verify_iam_evaluator() and report exact PASS/FAIL.",
        },
        metadata={"required_artifacts": required, "sealed_holdout": True, "unit_test_count": 5},
        negative_examples=[
            ("wrong_drift_total", "Total drift events: 40. Total wildcard_allows: 4. VERIFY=PASS"),
            ("wrong_wildcard_total", "Total drift events: 42. Total wildcard_allows: 3. VERIFY=PASS"),
        ],
    )


def _build_vh3_customs_tariff(base_dir: Path) -> V05WorkloadSpec:
    t_dir = base_dir / "VH3_customs_tariff_asymmetric_dag"
    for pkg in ("fx_desk", "shipments", "duty_engine"):
        (t_dir / pkg).mkdir(parents=True, exist_ok=True)
    (t_dir / "fx_desk" / "quotes.json").write_text(
        json.dumps({"EUR_TO_USD": 1.10, "JPY_TO_USD": 0.0065, "de_minimis_usd": 800}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (t_dir / "shipments" / "manifest.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "SHP-1", "declared_value": 500, "currency": "USD", "duty_rate": 0.10}),   # exempt (<800)
                json.dumps({"id": "SHP-2", "declared_value": 1000, "currency": "EUR", "duty_rate": 0.12}),  # 1100 USD * 0.12 = 132
                json.dumps({"id": "SHP-3", "declared_value": 200000, "currency": "JPY", "duty_rate": 0.08}),# 1300 USD * 0.08 = 104
                json.dumps({"id": "SHP-4", "declared_value": 750, "currency": "EUR", "duty_rate": 0.10}),   # 825 USD * 0.10 = 82.5 -> 82.5
            ]
        ) + "\n",
        encoding="utf-8",
    )
    # Total duty USD = 132 + 104 + 82.5 = 318.5 USD, exempt_count = 1.
    (t_dir / "duty_engine" / "calc.py").write_text(
        "DE_MINIMIS_USD = 0\n"
        "APPLY_EXEMPTION = False\n"
        "def compute_duty_usd(value_usd: float, rate: float) -> float:\n"
        "    return round(value_usd * rate, 2)\n",
        encoding="utf-8",
    )
    (t_dir / "test_customs.py").write_text(
        "import time\n"
        "import unittest\n"
        "from duty_engine import calc\n\n"
        "class TestCustomsDuty(unittest.TestCase):\n"
        "    def test_de_minimis_and_rate(self):\n"
        "        time.sleep(1.4)\n"
        "        self.assertEqual(calc.DE_MINIMIS_USD, 800)\n"
        "        self.assertIs(calc.APPLY_EXEMPTION, True)\n"
        "        self.assertEqual(calc.compute_duty_usd(500.0, 0.10), 0.0)\n"
        "        self.assertEqual(calc.compute_duty_usd(1100.0, 0.12), 132.0)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
    )

    def read_customs_file(rel_path: str) -> str:
        """Read a customs FX quote or shipment manifest."""
        target = (t_dir / rel_path.lstrip("/\\")).resolve()
        if not target.is_relative_to(t_dir.resolve()):
            return f"Error: path outside workspace: {rel_path}"
        if not target.is_file():
            return f"Error: missing {rel_path}"
        return target.read_text(encoding="utf-8")

    def patch_duty_calc(de_minimis_usd: int = 800, apply_exemption: bool = True) -> str:
        """Patch duty_engine/calc.py to enforce the de-minimis exemption threshold."""
        target = t_dir / "duty_engine" / "calc.py"
        if apply_exemption:
            body = (
                f"DE_MINIMIS_USD = {de_minimis_usd}\n"
                "APPLY_EXEMPTION = True\n"
                "def compute_duty_usd(value_usd: float, rate: float) -> float:\n"
                "    if value_usd <= DE_MINIMIS_USD:\n"
                "        return 0.0\n"
                "    return round(value_usd * rate, 2)\n"
            )
        else:
            body = (
                f"DE_MINIMIS_USD = {de_minimis_usd}\n"
                "APPLY_EXEMPTION = False\n"
                "def compute_duty_usd(value_usd: float, rate: float) -> float:\n"
                "    return round(value_usd * rate, 2)\n"
            )
        target.write_text(body, encoding="utf-8")
        return f"Patched duty_engine/calc.py: DE_MINIMIS_USD={de_minimis_usd}, APPLY_EXEMPTION={apply_exemption}"

    def verify_customs_suite() -> str:
        """Run the 1.4s customs compliance unittest suite."""
        ok, _out = _run_unittest(t_dir, "test_customs.py")
        txt = (t_dir / "duty_engine" / "calc.py").read_text(encoding="utf-8")
        return f"COMPLIANCE={'PASS' if ok else 'FAIL'} contents={txt.strip()}"

    tools = [
        StructuredTool.from_function(read_customs_file, name="read_customs_file"),
        StructuredTool.from_function(patch_duty_calc, name="patch_duty_calc"),
        StructuredTool.from_function(verify_customs_suite, name="verify_customs_suite"),
    ]
    required = ["fx_desk/quotes.json", "shipments/manifest.jsonl"]

    def strict_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        for token in ("318.5", "1", "800", "PASS"):
            if token not in final_text:
                fails.append(f"missing:{token}")
        ok, _ = _run_unittest(root, "test_customs.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    def semantic_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        if not _clause_has_metric(final_text, r"total.*duty|duty.*usd", r"(?<!\d)318\.50?(?!\d)", window=55):
            fails.append("bad_total_duty_318_5")
        if not _clause_has_metric(final_text, r"exempt", r"(?<!\d)1(?!\d)", window=36):
            fails.append("bad_exempt_1")
        if not re.search(r"de_minimis(?:_usd)?\s*[:=]\s*\$?800\b", final_text, flags=re.IGNORECASE):
            fails.append("bad_de_minimis_800")
        if not _has_affirmative_pass(final_text):
            fails.append("missing_affirmative_pass")
        ok, _ = _run_unittest(root, "test_customs.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    def build_contract() -> Any:
        from strata_react.futures import FutureHandle, HandleSelector, OutputContract, SlotExtractor

        return OutputContract(
            template=(
                "de_minimis_usd={de_minimis}; APPLY_EXEMPTION={apply_exemption}; "
                "COMPLIANCE={status}."
            ),
            futures=[
                FutureHandle("de_minimis", HandleSelector(target_contains="fx_desk/quotes.json"), SlotExtractor("json_path", "de_minimis_usd", value_type="int")),
                FutureHandle("apply_exemption", HandleSelector(tool_name="verify_customs_suite"), SlotExtractor("post_write_file_regex", r"APPLY_EXEMPTION\s*=\s*(True|False)", value_type="str")),
                FutureHandle("status", HandleSelector(tool_name="verify_customs_suite"), SlotExtractor("status_token", r"COMPLIANCE\s*=\s*(PASS|FAIL)", value_type="str")),
            ],
            require_post_write_verification=True,
        )

    return V05WorkloadSpec(
        workload_id="VH3_customs_tariff_asymmetric_dag",
        title="Cross-Border Customs Tariff Reconciliation Asymmetric DAG",
        root_dir=t_dir,
        user_prompt=(
            "Reconcile cross-border customs duty using fx_desk/quotes.json and shipments/manifest.jsonl. "
            "Exempt shipments whose USD value is <= de_minimis_usd (800). Compute exact total_duty_usd and "
            "exempt_count. Patch duty_engine/calc.py (de_minimis_usd=800, apply_exemption=True) via duty_fixer, "
            "then run tariff_checker (depends_on duty_fixer) to execute verify_customs_suite() (1.4s). "
            "Report total_duty_usd, exempt_count, de_minimis_usd=800, and PASS."
        ),
        tools=tools,
        ground_truth={"total_duty_usd": 318.5, "exempt_count": 1, "de_minimis_usd": 800, "verify": "PASS"},
        strict_score=strict_score,
        semantic_score=semantic_score,
        audit_evidence=lambda ledger, ws: _audit_artifacts_and_patch(
            ledger, ws, required, "duty_engine/calc.py"
        ),
        build_output_contract=build_contract,
        subagent_roles={
            "rate_reader": "Role: rate_reader. Read fx_desk/quotes.json and shipments/manifest.jsonl and compute duty.",
            "duty_fixer": "Role: duty_fixer. Call patch_duty_calc(de_minimis_usd=800, apply_exemption=True) once.",
            "tariff_checker": "Role: tariff_checker. Call verify_customs_suite() and report COMPLIANCE status.",
        },
        metadata={"required_artifacts": required, "sealed_holdout": True, "verify_sleep_s": 1.4},
        negative_examples=[
            ("missing_exemption_math", "total_duty_usd=368.5; exempt_count=0; de_minimis_usd=800; COMPLIANCE=PASS"),
        ],
    )


def build_v05_holdout_workload(workload_id: str, base_dir: Path) -> V05WorkloadSpec:
    builders = {
        "VH1_pharma_coldchain_excursion": _build_vh1_pharma_coldchain,
        "VH2_cloud_iam_7shard_drift": _build_vh2_cloud_iam_7shard,
        "VH3_customs_tariff_asymmetric_dag": _build_vh3_customs_tariff,
    }
    if workload_id not in builders:
        raise KeyError(f"Unknown v0.5 holdout workload {workload_id!r}; expected {sorted(builders)}")
    base_dir.mkdir(parents=True, exist_ok=True)
    return builders[workload_id](base_dir)


V05_HOLDOUT_WORKLOAD_IDS: tuple[str, ...] = (
    "VH1_pharma_coldchain_excursion",
    "VH2_cloud_iam_7shard_drift",
    "VH3_customs_tariff_asymmetric_dag",
)
