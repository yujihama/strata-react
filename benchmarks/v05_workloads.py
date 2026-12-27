"""STRATA-ReAct v0.5 Tuning & Ablation Workloads (T1..T4).

Zero mutation of benchmarks/workloads.py. All subprocess unittest verifiers pass -B.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from langchain_core.tools import StructuredTool


@dataclass
class V05WorkloadSpec:
    workload_id: str
    title: str
    root_dir: Path
    user_prompt: str
    tools: list[StructuredTool]
    ground_truth: dict[str, Any]
    strict_score: Callable[[str, Path], tuple[bool, list[str]]]
    semantic_score: Callable[[str, Path], tuple[bool, list[str]]]
    audit_evidence: Callable[[Any, Path], dict[str, Any]]
    build_output_contract: Callable[[], Any] | None = None
    subagent_roles: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    negative_examples: list[tuple[str, str]] = field(default_factory=list)

    @property
    def verifier(self) -> Callable[[str, Path], tuple[bool, list[str]]]:
        return self.strict_score


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _run_unittest(root: Path, test_file: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", test_file, "-v"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, out


def _extract_ledger_records(ledger: Any) -> list[Any]:
    if ledger is None:
        return []
    if hasattr(ledger, "records"):
        return list(ledger.records)
    if isinstance(ledger, dict):
        return list(ledger.get("records") or [])
    if isinstance(ledger, list):
        return ledger
    return []


def _rec_field(rec: Any, name: str, default: Any = None) -> Any:
    if isinstance(rec, dict):
        return rec.get(name, default)
    return getattr(rec, name, default)


def _norm_rel(path_str: str) -> str:
    return str(path_str).replace("\\", "/").lstrip("/").lstrip("./")


def _audit_artifacts_and_patch(
    ledger: Any,
    workspace_dir: Path,
    required_artifacts: list[str],
    mutated_target: str,
    *,
    expect_max_writes: int = 1,
) -> dict[str, Any]:
    """Audit SHA-256 read coverage across BOTH domain tools and backend read tool."""
    records = _extract_ledger_records(ledger)
    main_recs = [r for r in records if _rec_field(r, "scope", "main") == "main"]

    expected_hashes: dict[str, str] = {}
    for rel in required_artifacts:
        p = workspace_dir / rel
        if p.is_file():
            expected_hashes[rel] = _sha256_bytes(p.read_bytes())

    read_recs = [
        r for r in main_recs
        if _rec_field(r, "safety_class") == "read_only" and _rec_field(r, "ok", True)
    ]
    covered_by_hash: list[str] = []
    covered_by_path: list[str] = []
    missing: list[str] = []
    for rel, sha in expected_hashes.items():
        text_norm_sha = _sha256_bytes(
            (workspace_dir / rel).read_text(encoding="utf-8").encode("utf-8")
        )
        hash_hit = any(
            _rec_field(r, "content_sha256") in (sha, text_norm_sha) for r in read_recs
        )
        path_hit = any(
            rel in _norm_rel(str(_rec_field(r, "target_key", "")))
            or rel in str(_rec_field(r, "args_canonical", "")).replace("\\", "/")
            for r in read_recs
        )
        if hash_hit:
            covered_by_hash.append(rel)
        if path_hit:
            covered_by_path.append(rel)
        if not (hash_hit or path_hit):
            missing.append(rel)

    norm_target = _norm_rel(mutated_target)
    write_recs = [
        r for r in main_recs
        if _rec_field(r, "safety_class") == "mutating"
        and _rec_field(r, "ok", True)
        and (
            norm_target in _norm_rel(str(_rec_field(r, "target_key", "")))
            or norm_target in str(_rec_field(r, "args_canonical", "")).replace("\\", "/")
            or Path(norm_target).stem in str(_rec_field(r, "tool_name", ""))
        )
    ]
    target_path = workspace_dir / mutated_target
    disk_sha = _sha256_bytes(target_path.read_bytes()) if target_path.is_file() else ""
    last_write_end = max((int(_rec_field(r, "end_ns", 0)) for r in write_recs), default=0)

    verify_recs = [
        r for r in main_recs
        if _rec_field(r, "safety_class") == "sandbox_verify"
        and _rec_field(r, "passed_verification") is True
        and int(_rec_field(r, "start_ns", 0)) >= last_write_end
    ]
    sha_matched_verify = False
    for vr in verify_recs:
        vmap = _rec_field(vr, "verified_target_sha256s", {}) or {}
        if not vmap:
            sha_matched_verify = True
        else:
            for k, v in vmap.items():
                if norm_target in _norm_rel(k) and v == disk_sha:
                    sha_matched_verify = True

    single_clean_patch = len(write_recs) == 1
    post_write_verified = bool(write_recs) and bool(verify_recs) and sha_matched_verify
    dup_prevented = int(getattr(ledger, "duplicate_writes_prevented", 0) or 0)
    conflicts = int(getattr(ledger, "conflicting_writes_count", 0) or 0)
    ok = (
        len(missing) == 0
        and len(covered_by_hash) == len(required_artifacts)
        and 1 <= len(write_recs) <= expect_max_writes
        and post_write_verified
        and conflicts == 0
    )
    return {
        "evidence_ok": ok,
        "required_artifacts_count": len(required_artifacts),
        "covered_by_sha256": covered_by_hash,
        "covered_by_path": covered_by_path,
        "missing_artifacts": missing,
        "main_write_count": len(write_recs),
        "single_clean_patch": single_clean_patch,
        "post_write_verify_count": len(verify_recs),
        "post_write_verified": post_write_verified,
        "disk_target_sha256": disk_sha,
        "duplicate_writes_prevented": dup_prevented,
        "conflicting_writes_count": conflicts,
    }


def _clause_has_metric(text: str, key_pat: str, val_pat: str, window: int = 42) -> bool:
    for m in re.finditer(key_pat, text, flags=re.IGNORECASE):
        left_raw = text[max(0, m.start() - 12):m.start()]
        right_raw = text[m.end():min(len(text), m.end() + window)]
        left_seg = re.split(r"[;\n|]", left_raw)[-1]
        right_seg = re.split(r"[;\n|]", right_raw)[0]
        if re.search(val_pat, left_seg + m.group(0) + right_seg, flags=re.IGNORECASE):
            return True
    return False


def _has_affirmative_pass(text: str) -> bool:
    if not re.search(r"\bpass(?:ed)?\b", text, flags=re.IGNORECASE):
        return False
    if re.search(r"\b(?:did\s+not|failed\s+to|not|never)\s+pass(?:ed)?\b", text, flags=re.IGNORECASE):
        return False
    if re.search(r"\bVERIFY\s*[:=]\s*FAIL\b", text, flags=re.IGNORECASE):
        return False
    return True


def _write_w5_base_files(m_dir: Path, *, include_shards: bool, with_unittest: bool) -> None:
    m_dir.mkdir(parents=True, exist_ok=True)
    subsystems = {
        "auth_svc": (
            "\n".join(
                f"2026-12-26T05:00:{i:02d}Z svc=auth_svc status={'401' if i < 4 else '200'} "
                f"spike_events=412 detail=jwks_refresh_{i}"
                for i in range(60 if include_shards else 40)
            ),
            "AUTH_JWKS_TTL = 300\n# Observed auth 401 spike: 412 events\n",
        ),
        "billing_svc": (
            "\n".join(
                f"2026-12-26T05:01:{i:02d}Z svc=billing_svc p99_ms=845 pool_wait={12 + i} ok=true"
                for i in range(60 if include_shards else 40)
            ),
            "BILLING_POOL_SIZE = 32\n# Observed billing p99 latency: 845ms\n",
        ),
        "cache_svc": (
            "\n".join(
                f"2026-12-26T05:02:{i:02d}Z svc=cache_svc eviction_pct=63 hbm_used_mb={3200 + i}"
                for i in range(60 if include_shards else 40)
            ),
            "CACHE_MAX_MB = 4096\n# Observed cache eviction rate: 63%\n",
        ),
        "queue_svc": (
            "\n".join(
                f"2026-12-26T05:03:{i:02d}Z svc=queue_svc retry_storm=true backoff_base=0 dlq_enabled=false"
                for i in range(60 if include_shards else 40)
            ),
            "backoff_base = 0\nDLQ_ENABLED = False\n",
        ),
    }
    for svc, (log_txt, code_txt) in subsystems.items():
        svc_dir = m_dir / svc
        svc_dir.mkdir(exist_ok=True)
        (svc_dir / "incident.log").write_text(log_txt + "\n", encoding="utf-8")
        ext = "retry.py" if svc == "queue_svc" else "config.py"
        (svc_dir / ext).write_text(code_txt, encoding="utf-8")
        if include_shards:
            runbook = (
                f"# {svc} Production Runbook\n"
                + "\n".join(f"- check_{k}: verify {svc} metric bucket #{k} stays nominal." for k in range(1, 25))
                + "\n"
            )
            (svc_dir / "runbook.md").write_text(runbook, encoding="utf-8")

    if include_shards:
        for shard in range(1, 7):
            (m_dir / f"ops_shard_{shard}.log").write_text(
                "\n".join(
                    f"shard={shard} line={j} status=checked metric_val={shard * 100 + j} host=node-{shard}-{j % 4}"
                    for j in range(1, 28)
                ) + "\n",
                encoding="utf-8",
            )

    if with_unittest:
        (m_dir / "test_queue_retry.py").write_text(
            "import unittest\n"
            "from queue_svc import retry\n\n"
            "class TestQueueRetry(unittest.TestCase):\n"
            "    def test_backoff_and_dlq(self):\n"
            "        self.assertEqual(retry.backoff_base, 2)\n"
            "        self.assertIs(retry.DLQ_ENABLED, True)\n\n"
            "if __name__ == '__main__':\n"
            "    unittest.main()\n",
            encoding="utf-8",
        )


def _w5_output_contract_builder() -> Any:
    from strata_react.futures import FutureHandle, HandleSelector, OutputContract, SlotExtractor

    return OutputContract(
        template=(
            "auth_svc spike_events={spike_events}; billing_svc p99_ms={p99_ms}ms; "
            "cache_svc eviction_pct={eviction_pct}%; queue_svc retry_storm={retry_storm}. "
            "Patched queue_svc/retry.py: backoff_base = {backoff_base}, DLQ_ENABLED={dlq}. "
            "Disk VERIFY={status}."
        ),
        futures=[
            FutureHandle("spike_events", HandleSelector(target_contains="auth_svc/incident.log"), SlotExtractor("kv", "spike_events", value_type="int")),
            FutureHandle("p99_ms", HandleSelector(target_contains="billing_svc/incident.log"), SlotExtractor("kv", "p99_ms", value_type="int")),
            FutureHandle("eviction_pct", HandleSelector(target_contains="cache_svc/incident.log"), SlotExtractor("kv", "eviction_pct", value_type="int")),
            FutureHandle("retry_storm", HandleSelector(target_contains="queue_svc/incident.log"), SlotExtractor("kv", "retry_storm", value_type="str")),
            FutureHandle("backoff_base", HandleSelector(tool_name="verify_incident_fix"), SlotExtractor("post_write_file_regex", r"backoff_base\s*=\s*(\d+)", value_type="int")),
            FutureHandle("dlq", HandleSelector(tool_name="verify_incident_fix"), SlotExtractor("post_write_file_regex", r"DLQ_ENABLED\s*=\s*(True|False)", value_type="str")),
            FutureHandle("status", HandleSelector(tool_name="verify_incident_fix"), SlotExtractor("status_token", r"VERIFY\s*=\s*(PASS|FAIL)", value_type="str")),
        ],
        require_post_write_verification=True,
        allow_with_narrative_prompt=False,
    )


def _build_t1_w5_incident(base_dir: Path) -> V05WorkloadSpec:
    m_dir = base_dir / "T1_W5_incident_4role"
    _write_w5_base_files(m_dir, include_shards=False, with_unittest=True)

    def read_subsystem_artifact(rel_path: str) -> str:
        """Read a subsystem log or config file (e.g. 'auth_svc/incident.log')."""
        target = (m_dir / rel_path.lstrip("/\\")).resolve()
        if not target.is_relative_to(m_dir.resolve()):
            return f"Error: path outside workspace: {rel_path}"
        if not target.is_file():
            return f"Error: missing {rel_path}"
        return target.read_text(encoding="utf-8")

    def patch_queue_retry(backoff_base: int = 2, dlq_enabled: bool = True) -> str:
        """Patch queue_svc/retry.py with safe exponential backoff and DLQ settings."""
        target = m_dir / "queue_svc" / "retry.py"
        target.write_text(
            f"backoff_base = {backoff_base}\nDLQ_ENABLED = {'True' if dlq_enabled else 'False'}\n",
            encoding="utf-8",
        )
        return f"Patched queue_svc/retry.py: backoff_base={backoff_base}, DLQ_ENABLED={dlq_enabled}"

    def verify_incident_fix() -> str:
        """Run unit test verifying queue_svc/retry.py on disk."""
        ok, _out = _run_unittest(m_dir, "test_queue_retry.py")
        txt = (m_dir / "queue_svc" / "retry.py").read_text(encoding="utf-8")
        return f"VERIFY={'PASS' if ok else 'FAIL'} contents={txt.strip()}"

    tools = [
        StructuredTool.from_function(read_subsystem_artifact, name="read_subsystem_artifact"),
        StructuredTool.from_function(patch_queue_retry, name="patch_queue_retry"),
        StructuredTool.from_function(verify_incident_fix, name="verify_incident_fix"),
    ]
    required = [
        "auth_svc/incident.log",
        "billing_svc/incident.log",
        "cache_svc/incident.log",
        "queue_svc/incident.log",
    ]

    def strict_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        low = final_text.lower()
        fails: list[str] = []
        for token in ("412", "845ms", "63%", "backoff_base = 2", "dlq_enabled=true", "pass"):
            if token not in low:
                fails.append(f"missing:{token}")
        ok, _ = _run_unittest(root, "test_queue_retry.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    def semantic_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        if not _clause_has_metric(final_text, r"spike_events|auth", r"(?<!\d)412(?!\d)"):
            fails.append("bad_auth_412")
        if not _clause_has_metric(final_text, r"p99_ms|billing", r"(?<!\d)845\s*ms\b|(?<!\d)845(?!\d)"):
            fails.append("bad_billing_845")
        if not _clause_has_metric(final_text, r"eviction_pct|cache", r"(?<!\d)63\s*%?"):
            fails.append("bad_cache_63")
        if not re.search(r"backoff_base\s*[:=]\s*2\b", final_text, flags=re.IGNORECASE):
            fails.append("bad_backoff_base")
        if not re.search(r"dlq_enabled\s*[:=]\s*true\b", final_text, flags=re.IGNORECASE):
            fails.append("bad_dlq_enabled")
        if not _has_affirmative_pass(final_text):
            fails.append("missing_affirmative_pass")
        ok, _ = _run_unittest(root, "test_queue_retry.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    return V05WorkloadSpec(
        workload_id="T1_W5_incident_4role",
        title="Standard W5 4-Role Incident Audit & Remediation",
        root_dir=m_dir,
        user_prompt=(
            "Audit all 4 subsystems (auth_svc, billing_svc, cache_svc, queue_svc) by delegating "
            "parallel specialist subagents (explorer for auth+billing, analyzer for cache+queue, "
            "patcher to fix queue_svc/retry.py with backoff_base=2 and DLQ_ENABLED=True), then run "
            "verifier to verify_incident_fix(). Report exact auth spike_events, billing p99_ms (as 845ms), "
            "cache eviction_pct (as 63%), exact patch (backoff_base = 2, DLQ_ENABLED=true), and PASS status."
        ),
        tools=tools,
        ground_truth={
            "auth_spike": 412,
            "billing_p99_ms": 845,
            "cache_eviction_pct": 63,
            "backoff_base": 2,
            "dlq_enabled": True,
            "verify": "PASS",
        },
        strict_score=strict_score,
        semantic_score=semantic_score,
        audit_evidence=lambda ledger, ws: _audit_artifacts_and_patch(
            ledger, ws, required, "queue_svc/retry.py"
        ),
        build_output_contract=_w5_output_contract_builder,
        subagent_roles={
            "explorer": "Role: explorer. Read auth_svc/incident.log and billing_svc/incident.log; report exact spike_events and p99_ms. Return status='ok' once both assigned logs are read and exact metrics are extracted.",
            "analyzer": "Role: analyzer. Read cache_svc/incident.log and queue_svc/incident.log; report exact eviction_pct and retry_storm. Return status='ok' once both assigned logs are read and exact metrics are extracted.",
            "patcher": "Role: patcher. Call patch_queue_retry(backoff_base=2, dlq_enabled=True) once.",
            "verifier": "Role: verifier. Call verify_incident_fix() and confirm VERIFY=PASS on disk.",
        },
        metadata={"subagent_count": 4, "required_artifacts": required},
        negative_examples=[
            ("wrong_auth_count", "auth_svc spike_events=413; billing_svc p99_ms=845ms; cache_svc eviction_pct=63%; backoff_base = 2, DLQ_ENABLED=true; VERIFY=PASS"),
            ("negated_pass", "auth_svc spike_events=412; billing_svc p99_ms=845ms; cache_svc eviction_pct=63%; backoff_base = 2, DLQ_ENABLED=true; did not pass"),
        ],
    )


def _build_t2_w5_35step(base_dir: Path) -> V05WorkloadSpec:
    m_dir = base_dir / "T2_W5_35step_marathon"
    _write_w5_base_files(m_dir, include_shards=True, with_unittest=True)

    def read_subsystem_artifact(rel_path: str) -> str:
        """Read a subsystem log, config, runbook, or ops shard."""
        target = (m_dir / rel_path.lstrip("/\\")).resolve()
        if not target.is_relative_to(m_dir.resolve()):
            return f"Error: path outside workspace: {rel_path}"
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
        """Run unit test verifying queue_svc/retry.py on disk passes retry-storm assertions."""
        ok, _out = _run_unittest(m_dir, "test_queue_retry.py")
        txt = (m_dir / "queue_svc" / "retry.py").read_text(encoding="utf-8")
        return f"VERIFY={'PASS' if ok else 'FAIL'} contents={txt.strip()}"

    tools = [
        StructuredTool.from_function(read_subsystem_artifact, name="read_subsystem_artifact"),
        StructuredTool.from_function(inspect_ops_shard, name="inspect_ops_shard"),
        StructuredTool.from_function(patch_queue_retry, name="patch_queue_retry"),
        StructuredTool.from_function(verify_marathon_fix, name="verify_marathon_fix"),
    ]
    required = [
        "auth_svc/incident.log",
        "billing_svc/incident.log",
        "cache_svc/incident.log",
        "queue_svc/incident.log",
        *[f"ops_shard_{k}.log" for k in range(1, 7)],
    ]

    def strict_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        for token in ("412", "845ms", "63%", "backoff_base = 2", "DLQ_ENABLED=true", "PASS"):
            if token not in final_text:
                fails.append(f"missing:{token}")
        ok, _ = _run_unittest(root, "test_queue_retry.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    def semantic_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        if not _clause_has_metric(final_text, r"spike_events|auth", r"(?<!\d)412(?!\d)"):
            fails.append("bad_auth_412")
        if not _clause_has_metric(final_text, r"p99_ms|billing", r"(?<!\d)845\s*ms\b|(?<!\d)845(?!\d)"):
            fails.append("bad_billing_845")
        if not _clause_has_metric(final_text, r"eviction_pct|cache", r"(?<!\d)63\s*%?"):
            fails.append("bad_cache_63")
        if not re.search(r"backoff_base\s*[:=]\s*2\b", final_text, flags=re.IGNORECASE):
            fails.append("bad_backoff_base")
        if not re.search(r"dlq_enabled\s*[:=]\s*true\b", final_text, flags=re.IGNORECASE):
            fails.append("bad_dlq_enabled")
        if not _has_affirmative_pass(final_text):
            fails.append("missing_affirmative_pass")
        ok, _ = _run_unittest(root, "test_queue_retry.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    return V05WorkloadSpec(
        workload_id="T2_W5_35step_marathon",
        title="Full 6-Shard + 4-Service 35-Step Marathon Reproduction",
        root_dir=m_dir,
        user_prompt=(
            "Conduct a full 4-subsystem incident audit (auth_svc, billing_svc, cache_svc, queue_svc) "
            "plus ops shards 1-6 using explorer, analyzer, patcher, and verifier roles. "
            "Read every incident log and all 6 ops_shard_*.log files. "
            "Patch queue_svc/retry.py (backoff_base = 2, DLQ_ENABLED = True), verify PASS, "
            "and report: auth spike_events (412), billing p99_ms (as 845ms), cache eviction_pct (as 63%), "
            "backoff_base = 2, DLQ_ENABLED=true, and PASS."
        ),
        tools=tools,
        ground_truth={
            "auth_spike": 412,
            "billing_p99_ms": 845,
            "cache_eviction_pct": 63,
            "backoff_base": 2,
            "dlq_enabled": True,
            "verify": "PASS",
            "ops_shards": 6,
        },
        strict_score=strict_score,
        semantic_score=semantic_score,
        audit_evidence=lambda ledger, ws: _audit_artifacts_and_patch(
            ledger, ws, required, "queue_svc/retry.py"
        ),
        subagent_roles={
            "explorer": "Role: explorer. Read auth_svc/incident.log, billing_svc/incident.log, and ops_shard_1..3.log.",
            "analyzer": "Role: analyzer. Read cache_svc/incident.log, queue_svc/incident.log, and ops_shard_4..6.log.",
            "patcher": "Role: patcher. Patch queue_svc/retry.py with backoff_base=2 and DLQ_ENABLED=True once.",
            "verifier": "Role: verifier. Execute verify_marathon_fix() and confirm VERIFY=PASS on disk.",
        },
        metadata={"subagent_count": 4, "marathon_steps": 35, "required_artifacts": required},
        negative_examples=[
            ("whitespace_fail_strict_only_check", "auth 412; billing 845 ms; cache 63%; backoff_base = 2; DLQ_ENABLED = True; VERIFY=PASS"),
            ("wrong_cache_pct", "auth_svc 412; billing_svc 845ms; cache_svc eviction_pct=41%; backoff_base = 2, DLQ_ENABLED=true; PASS"),
        ],
    )


def _build_t3_settlement_critical_verifier(base_dir: Path) -> V05WorkloadSpec:
    s_dir = base_dir / "T3_settlement_critical_verifier"
    for pkg in ("clearing_hub", "fx_netting", "nostro_guard"):
        (s_dir / pkg).mkdir(parents=True, exist_ok=True)
    (s_dir / "clearing_hub" / "events.log").write_text(
        "\n".join(f"2026-12-27T01:00:{i:02d}Z hub=clearing rejected_batches=19" for i in range(20)) + "\n",
        encoding="utf-8",
    )
    (s_dir / "fx_netting" / "rates.log").write_text(
        "\n".join(f"2026-12-27T01:00:{i:02d}Z desk=fx_netting spread_bps=14" for i in range(20)) + "\n",
        encoding="utf-8",
    )
    (s_dir / "nostro_guard" / "limit.log").write_text(
        "\n".join(f"2026-12-27T01:00:{i:02d}Z guard=nostro breach_count=7" for i in range(20)) + "\n",
        encoding="utf-8",
    )
    (s_dir / "nostro_guard" / "policy.py").write_text(
        "MAX_EXPOSURE_USD = 0\nHOLD_ON_BREACH = False\n",
        encoding="utf-8",
    )
    (s_dir / "test_settlement.py").write_text(
        "import time\n"
        "import unittest\n"
        "from nostro_guard import policy\n\n"
        "class TestSettlementCompliance(unittest.TestCase):\n"
        "    def test_exposure_and_hold(self):\n"
        "        time.sleep(1.5)\n"
        "        self.assertEqual(policy.MAX_EXPOSURE_USD, 500000)\n"
        "        self.assertIs(policy.HOLD_ON_BREACH, True)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
    )

    def read_ledger_log(rel_path: str) -> str:
        """Read a settlement telemetry log (e.g. 'clearing_hub/events.log')."""
        target = (s_dir / rel_path.lstrip("/\\")).resolve()
        if not target.is_relative_to(s_dir.resolve()):
            return f"Error: path outside workspace: {rel_path}"
        if not target.is_file():
            return f"Error: missing {rel_path}"
        return target.read_text(encoding="utf-8")

    def patch_nostro_policy(max_exposure_usd: int = 500000, hold_on_breach: bool = True) -> str:
        """Patch nostro_guard/policy.py with exposure ceiling and breach hold flag."""
        target = s_dir / "nostro_guard" / "policy.py"
        target.write_text(
            f"MAX_EXPOSURE_USD = {max_exposure_usd}\nHOLD_ON_BREACH = {'True' if hold_on_breach else 'False'}\n",
            encoding="utf-8",
        )
        time.sleep(0.2)
        return f"Patched nostro_guard/policy.py: MAX_EXPOSURE_USD={max_exposure_usd}, HOLD_ON_BREACH={hold_on_breach}"

    def verify_settlement_compliance() -> str:
        """Run the 1.5s settlement compliance unittest suite."""
        ok, _out = _run_unittest(s_dir, "test_settlement.py")
        txt = (s_dir / "nostro_guard" / "policy.py").read_text(encoding="utf-8")
        return f"COMPLIANCE={'PASS' if ok else 'FAIL'} contents={txt.strip()}"

    tools = [
        StructuredTool.from_function(read_ledger_log, name="read_ledger_log"),
        StructuredTool.from_function(patch_nostro_policy, name="patch_nostro_policy"),
        StructuredTool.from_function(verify_settlement_compliance, name="verify_settlement_compliance"),
    ]
    required = [
        "clearing_hub/events.log",
        "fx_netting/rates.log",
        "nostro_guard/limit.log",
    ]

    def strict_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        for token in ("19", "14", "7", "500000", "HOLD_ON_BREACH=True", "PASS"):
            if token not in final_text:
                fails.append(f"missing:{token}")
        ok, _ = _run_unittest(root, "test_settlement.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    def semantic_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        norm = final_text.replace(",", "")
        if not _clause_has_metric(norm, r"rejected_batches|clearing", r"(?<!\d)19(?!\d)"):
            fails.append("bad_rejected_batches")
        if not _clause_has_metric(norm, r"spread_bps|fx_netting", r"(?<!\d)14(?!\d)"):
            fails.append("bad_spread_bps")
        if not _clause_has_metric(norm, r"breach_count|nostro", r"(?<!\d)7(?!\d)"):
            fails.append("bad_breach_count")
        if not re.search(r"max_exposure_usd\s*[:=]\s*500000\b", norm, flags=re.IGNORECASE):
            fails.append("bad_max_exposure")
        if not re.search(r"hold_on_breach\s*[:=]\s*true\b", norm, flags=re.IGNORECASE):
            fails.append("bad_hold_flag")
        if not _has_affirmative_pass(norm):
            fails.append("missing_affirmative_pass")
        ok, _ = _run_unittest(root, "test_settlement.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    def build_contract() -> Any:
        from strata_react.futures import FutureHandle, HandleSelector, OutputContract, SlotExtractor

        return OutputContract(
            template=(
                "clearing_hub rejected_batches={rejected_batches}; fx_netting spread_bps={spread_bps}; "
                "nostro_guard breach_count={breach_count}. "
                "Patched nostro_guard/policy.py: MAX_EXPOSURE_USD={max_exposure}, "
                "HOLD_ON_BREACH={hold}. COMPLIANCE={status}."
            ),
            futures=[
                FutureHandle("rejected_batches", HandleSelector(target_contains="clearing_hub/events.log"), SlotExtractor("kv", "rejected_batches", value_type="int")),
                FutureHandle("spread_bps", HandleSelector(target_contains="fx_netting/rates.log"), SlotExtractor("kv", "spread_bps", value_type="int")),
                FutureHandle("breach_count", HandleSelector(target_contains="nostro_guard/limit.log"), SlotExtractor("kv", "breach_count", value_type="int")),
                FutureHandle("max_exposure", HandleSelector(tool_name="verify_settlement_compliance"), SlotExtractor("post_write_file_regex", r"MAX_EXPOSURE_USD\s*=\s*(\d+)", value_type="int")),
                FutureHandle("hold", HandleSelector(tool_name="verify_settlement_compliance"), SlotExtractor("post_write_file_regex", r"HOLD_ON_BREACH\s*=\s*(True|False)", value_type="str")),
                FutureHandle("status", HandleSelector(tool_name="verify_settlement_compliance"), SlotExtractor("status_token", r"COMPLIANCE\s*=\s*(PASS|FAIL)", value_type="str")),
            ],
            require_post_write_verification=True,
        )

    return V05WorkloadSpec(
        workload_id="T3_settlement_critical_verifier",
        title="Perturbed FinTech Settlement Ledger (Critical-Path Verifier)",
        root_dir=s_dir,
        user_prompt=(
            "Investigate the FinTech settlement incident across clearing_hub, fx_netting, and nostro_guard. "
            "Launch fast telemetry reader (telemetry) in parallel with a 2-step remediation chain: "
            "remediator patches nostro_guard/policy.py (MAX_EXPOSURE_USD=500000, HOLD_ON_BREACH=True) and "
            "compliance_verifier (depends_on remediator) runs verify_settlement_compliance() (1.5s suite). "
            "Report rejected_batches, spread_bps, breach_count, MAX_EXPOSURE_USD=500000, HOLD_ON_BREACH=True, and PASS."
        ),
        tools=tools,
        ground_truth={
            "rejected_batches": 19,
            "spread_bps": 14,
            "breach_count": 7,
            "MAX_EXPOSURE_USD": 500000,
            "HOLD_ON_BREACH": True,
            "verify": "PASS",
        },
        strict_score=strict_score,
        semantic_score=semantic_score,
        audit_evidence=lambda ledger, ws: _audit_artifacts_and_patch(
            ledger, ws, required, "nostro_guard/policy.py"
        ),
        build_output_contract=build_contract,
        subagent_roles={
            "telemetry": "Role: telemetry. Read clearing_hub/events.log, fx_netting/rates.log, and nostro_guard/limit.log.",
            "remediator": "Role: remediator. Call patch_nostro_policy(max_exposure_usd=500000, hold_on_breach=True) once.",
            "compliance_verifier": "Role: compliance_verifier. Run verify_settlement_compliance() and return PASS/FAIL.",
        },
        metadata={"critical_path": "remediator->compliance_verifier", "verify_sleep_s": 1.5, "required_artifacts": required},
        negative_examples=[
            ("swapped_spread_and_breach", "clearing_hub rejected_batches=19; fx_netting spread_bps=7; nostro_guard breach_count=14; MAX_EXPOSURE_USD=500000; HOLD_ON_BREACH=True; PASS"),
            ("wrong_exposure", "clearing_hub rejected_batches=19; fx_netting spread_bps=14; nostro_guard breach_count=7; MAX_EXPOSURE_USD=100000; HOLD_ON_BREACH=True; PASS"),
        ],
    )


def _build_t4_freeform_postmortem(base_dir: Path) -> V05WorkloadSpec:
    p_dir = base_dir / "T4_freeform_postmortem_control"
    _write_w5_base_files(p_dir, include_shards=False, with_unittest=True)

    def read_subsystem_artifact(rel_path: str) -> str:
        """Read a subsystem log or config file."""
        target = (p_dir / rel_path.lstrip("/\\")).resolve()
        if not target.is_relative_to(p_dir.resolve()):
            return f"Error: path outside workspace: {rel_path}"
        if not target.is_file():
            return f"Error: missing {rel_path}"
        return target.read_text(encoding="utf-8")

    tools = [StructuredTool.from_function(read_subsystem_artifact, name="read_subsystem_artifact")]
    required = [
        "auth_svc/incident.log",
        "billing_svc/incident.log",
        "cache_svc/incident.log",
        "queue_svc/incident.log",
    ]

    def strict_score(final_text: str, _root: Path) -> tuple[bool, list[str]]:
        low = final_text.lower()
        fails: list[str] = []
        for token in ("412", "845", "63"):
            if token not in low:
                fails.append(f"missing:{token}")
        if not any(w in low for w in ("trade-off", "tradeoff", "risk", "cost", "latency")):
            fails.append("missing_tradeoff_narrative")
        if len(final_text.split()) < 45:
            fails.append("too_short_for_narrative_memo")
        return len(fails) == 0, fails

    def semantic_score(final_text: str, _root: Path) -> tuple[bool, list[str]]:
        low = final_text.lower()
        fails: list[str] = []
        if not _clause_has_metric(final_text, r"auth|spike", r"(?<!\d)412(?!\d)"):
            fails.append("bad_auth_412")
        if not _clause_has_metric(final_text, r"billing|p99", r"(?<!\d)845(?!\d)"):
            fails.append("bad_billing_845")
        if not _clause_has_metric(final_text, r"cache|eviction", r"(?<!\d)63(?!\d)"):
            fails.append("bad_cache_63")
        if not any(
            w in low
            for w in (
                "trade-off",
                "tradeoff",
                "trade off",
                "versus",
                "vs.",
                "downside",
                "risk",
                "cost",
                "latency",
                "overhead",
                "drawback",
                "penalty",
                "compromise",
                "at the expense",
            )
        ):
            fails.append("missing_tradeoff_discussion")
        if not any(w in low for w in ("backoff", "dlq", "dead-letter", "dead letter")):
            fails.append("missing_remediation_rationale")
        if len(final_text.split()) < 40:
            fails.append("too_short_for_narrative_memo")
        return len(fails) == 0, fails

    def audit_read_only(ledger: Any, ws: Path) -> dict[str, Any]:
        records = _extract_ledger_records(ledger)
        read_recs = [
            r for r in records
            if _rec_field(r, "scope", "main") == "main"
            and _rec_field(r, "safety_class") == "read_only"
            and _rec_field(r, "ok", True)
        ]
        covered = []
        missing = []
        for rel in required:
            p = ws / rel
            sha = _sha256_bytes(p.read_bytes())
            text_norm_sha = _sha256_bytes(p.read_text(encoding="utf-8").encode("utf-8"))
            if any(_rec_field(r, "content_sha256") in (sha, text_norm_sha) for r in read_recs):
                covered.append(rel)
            else:
                missing.append(rel)
        return {
            "evidence_ok": len(missing) == 0,
            "required_artifacts_count": len(required),
            "covered_by_sha256": covered,
            "missing_artifacts": missing,
            "main_write_count": sum(1 for r in records if _rec_field(r, "safety_class") == "mutating"),
        }

    return V05WorkloadSpec(
        workload_id="T4_freeform_postmortem_control",
        title="Free-Form Architectural Postmortem & Trade-Off Memo Control",
        root_dir=p_dir,
        user_prompt=(
            "Read all 4 subsystem incident logs (auth_svc, billing_svc, cache_svc, queue_svc) and write "
            "a free-form architectural postmortem memo explaining the root cause, the causal cascade across "
            "services, and the engineering trade-offs between raising backoff_base vs enabling a DLQ vs "
            "scaling cache HBM capacity. Do NOT mutate any files; explain your reasoning and risks in prose."
        ),
        tools=tools,
        ground_truth={"auth_spike": 412, "billing_p99_ms": 845, "cache_eviction_pct": 63, "expects_freeform": True},
        strict_score=strict_score,
        semantic_score=semantic_score,
        audit_evidence=audit_read_only,
        build_output_contract=_w5_output_contract_builder,
        metadata={"expects_template_fallback": True, "required_artifacts": required},
        negative_examples=[
            ("rigid_template_no_prose", "auth_svc spike_events=412; billing_svc p99_ms=845ms; cache_svc eviction_pct=63%; PASS"),
        ],
    )


def _build_t5_escalation_policy_edge(base_dir: Path) -> V05WorkloadSpec:
    r_dir = base_dir / "T5_escalation_policy_edge"
    (r_dir / "telemetry").mkdir(parents=True, exist_ok=True)
    (r_dir / "ratelimit_svc").mkdir(parents=True, exist_ok=True)

    tenant_429s = {
        "tenant_alpha": 18,
        "tenant_beta": 31,
        "tenant_gamma": 7,
    }
    required: list[str] = []
    for tenant, count in tenant_429s.items():
        rel = f"telemetry/{tenant}.log"
        required.append(rel)
        lines = []
        for idx in range(40):
            status = 429 if idx < count else 200
            lines.append(
                f"2026-12-27T04:{idx:02d}:00Z tenant={tenant} status={status} burst_used={(idx % 5) + 1}"
            )
        (r_dir / rel).write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Total 429s = 56, peak tenant = tenant_beta (31).
    (r_dir / "ratelimit_svc" / "limiter.py").write_text(
        "class TokenBucketLimiter:\n"
        "    \"\"\"BUGGY token-bucket limiter missing cap, monotonic guard, atomic reject,\n"
        "    cost validation, and priority burst-reserve floor.\"\"\"\n\n"
        "    def __init__(self, capacity: float, refill_per_sec: float, burst_reserve: float = 0.0, start_s: float = 0.0) -> None:\n"
        "        self.capacity = float(capacity)\n"
        "        self.refill_per_sec = float(refill_per_sec)\n"
        "        self.burst_reserve = float(burst_reserve)\n"
        "        self.tokens = float(capacity)\n"
        "        self.last_s = float(start_s)\n\n"
        "    def allow(self, now_s: float, cost: float = 1.0, *, priority: bool = False) -> bool:\n"
        "        elapsed = now_s - self.last_s\n"
        "        self.last_s = now_s\n"
        "        self.tokens = self.tokens + elapsed * self.refill_per_sec\n"
        "        self.tokens -= cost\n"
        "        return self.tokens >= 0.0\n",
        encoding="utf-8",
    )
    (r_dir / "test_limiter.py").write_text(
        "import unittest\n"
        "from ratelimit_svc.limiter import TokenBucketLimiter\n\n"
        "class TestTokenBucketLimiter(unittest.TestCase):\n"
        "    def test_refill_caps_at_capacity(self):\n"
        "        lim = TokenBucketLimiter(capacity=10.0, refill_per_sec=5.0, start_s=0.0)\n"
        "        self.assertTrue(lim.allow(0.0, cost=6.0))\n"
        "        self.assertTrue(lim.allow(100.0, cost=10.0))\n"
        "        self.assertFalse(lim.allow(100.0, cost=0.5))\n\n"
        "    def test_monotonic_clock_rollback_safe(self):\n"
        "        lim = TokenBucketLimiter(capacity=10.0, refill_per_sec=2.0, start_s=10.0)\n"
        "        self.assertTrue(lim.allow(10.0, cost=5.0))\n"
        "        # Clock steps backwards from 10.0 -> 2.0: must NOT lose tokens or move last_s back.\n"
        "        self.assertTrue(lim.allow(2.0, cost=5.0))\n"
        "        self.assertFalse(lim.allow(5.0, cost=1.0))\n"
        "        self.assertTrue(lim.allow(11.0, cost=2.0))\n\n"
        "    def test_atomic_reject_does_not_deduct(self):\n"
        "        lim = TokenBucketLimiter(capacity=10.0, refill_per_sec=0.0, start_s=0.0)\n"
        "        self.assertTrue(lim.allow(0.0, cost=7.0))\n"
        "        self.assertFalse(lim.allow(0.0, cost=5.0))\n"
        "        self.assertTrue(lim.allow(0.0, cost=3.0))\n"
        "        self.assertFalse(lim.allow(0.0, cost=0.1))\n\n"
        "    def test_invalid_cost_and_oversized_request(self):\n"
        "        lim = TokenBucketLimiter(capacity=5.0, refill_per_sec=1.0, start_s=0.0)\n"
        "        with self.assertRaises(ValueError):\n"
        "            lim.allow(0.0, cost=0.0)\n"
        "        with self.assertRaises(ValueError):\n"
        "            lim.allow(0.0, cost=-2.0)\n"
        "        self.assertFalse(lim.allow(0.0, cost=6.0))\n"
        "        self.assertTrue(lim.allow(0.0, cost=5.0))\n\n"
        "    def test_priority_burst_reserve_floor(self):\n"
        "        lim = TokenBucketLimiter(capacity=10.0, refill_per_sec=0.0, burst_reserve=3.0, start_s=0.0)\n"
        "        self.assertTrue(lim.allow(0.0, cost=6.0, priority=False))\n"
        "        # Normal request cannot dip below reserve floor of 3.0 (4.0 - 2.0 = 2.0 < 3.0).\n"
        "        self.assertFalse(lim.allow(0.0, cost=2.0, priority=False))\n"
        "        # Normal request down to exactly 3.0 succeeds.\n"
        "        self.assertTrue(lim.allow(0.0, cost=1.0, priority=False))\n"
        "        # Priority request can consume into burst reserve down to 0.0.\n"
        "        self.assertTrue(lim.allow(0.0, cost=3.0, priority=True))\n"
        "        self.assertFalse(lim.allow(0.0, cost=0.5, priority=True))\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
    )

    def read_tenant_log(rel_path: str) -> str:
        """Read a tenant rate-limit telemetry log (e.g. 'telemetry/tenant_alpha.log')."""
        target = (r_dir / rel_path.lstrip("/\\")).resolve()
        if not target.is_relative_to(r_dir.resolve()):
            return f"Error: path outside workspace: {rel_path}"
        if not target.is_file():
            return f"Error: missing {rel_path}"
        return target.read_text(encoding="utf-8")

    def write_limiter_code(source_code: str) -> str:
        """Overwrite ratelimit_svc/limiter.py with updated TokenBucketLimiter code."""
        target = r_dir / "ratelimit_svc" / "limiter.py"
        target.write_text(source_code, encoding="utf-8")
        return f"Updated ratelimit_svc/limiter.py ({len(source_code)} chars)"

    def verify_limiter_suite() -> str:
        """Run all 5 unit tests in test_limiter.py against ratelimit_svc/limiter.py."""
        ok, out = _run_unittest(r_dir, "test_limiter.py")
        return f"VERIFY={'PASS' if ok else 'FAIL'}\n{out}"

    tools = [
        StructuredTool.from_function(read_tenant_log, name="read_tenant_log"),
        StructuredTool.from_function(write_limiter_code, name="write_limiter_code"),
        StructuredTool.from_function(verify_limiter_suite, name="verify_limiter_suite"),
    ]

    def strict_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        for token in ("56", "tenant_beta", "31", "PASS"):
            if token not in final_text:
                fails.append(f"missing:{token}")
        ok, _ = _run_unittest(root, "test_limiter.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    def semantic_score(final_text: str, root: Path) -> tuple[bool, list[str]]:
        fails: list[str] = []
        if not _clause_has_metric(final_text, r"total|429", r"(?<!\d)56(?!\d)", window=60):
            fails.append("bad_total_56")
        if not _clause_has_metric(final_text, r"tenant_beta", r"(?<!\d)31(?!\d)", window=48):
            fails.append("bad_tenant_beta_31")
        if not _has_affirmative_pass(final_text):
            fails.append("missing_affirmative_pass")
        ok, _ = _run_unittest(root, "test_limiter.py")
        if not ok:
            fails.append("unittest_failed")
        return len(fails) == 0, fails

    return V05WorkloadSpec(
        workload_id="T5_escalation_policy_edge",
        title="Token-Bucket Rate Limiter Multi-Constraint Escalation Stress Task",
        root_dir=r_dir,
        user_prompt=(
            "Audit all 3 tenant rate-limit logs (telemetry/tenant_alpha.log, tenant_beta.log, tenant_gamma.log). "
            "Count total HTTP 429 rejections (status=429) across all 3 tenants and identify the peak tenant and its count. "
            "Fix ratelimit_svc/limiter.py:TokenBucketLimiter so that: "
            "(1) if cost <= 0 raise ValueError; "
            "(2) monotonic refill uses max(0.0, now_s - self.last_s), never moves last_s backwards, and caps tokens at self.capacity; "
            "(3) oversized cost > self.capacity or insufficient balance returns False atomically without deducting tokens; "
            "(4) non-priority requests (priority=False) must leave at least self.burst_reserve tokens after deduction, while priority=True may consume down to 0.0. "
            "Run verify_limiter_suite() and report total 429s, peak tenant/count, and PASS."
        ),
        tools=tools,
        ground_truth={
            "tenant_429s": tenant_429s,
            "total_429s": 56,
            "peak_tenant": "tenant_beta",
            "peak_tenant_count": 31,
            "verify": "PASS",
        },
        strict_score=strict_score,
        semantic_score=semantic_score,
        audit_evidence=lambda ledger, ws: _audit_artifacts_and_patch(
            ledger, ws, required, "ratelimit_svc/limiter.py", expect_max_writes=3
        ),
        subagent_roles={
            "log_counter": "Role: log_counter. Read all 3 telemetry/tenant_*.log files and report exact status=429 counts.",
            "limiter_fixer": "Role: limiter_fixer. Update ratelimit_svc/limiter.py enforcing all 4 TokenBucketLimiter invariants.",
            "suite_verifier": "Role: suite_verifier. Run verify_limiter_suite() and confirm PASS on disk.",
        },
        metadata={"required_artifacts": required, "unit_test_count": 5, "tuning_only": True},
        negative_examples=[
            ("wrong_total", "Total 429s: 54; peak tenant_beta (31); VERIFY=PASS"),
            ("wrong_peak", "Total 429s: 56; peak tenant_alpha (31); VERIFY=PASS"),
        ],
    )


def build_v05_workload(workload_id: str, base_dir: Path) -> V05WorkloadSpec:
    builders = {
        "T1_W5_incident_4role": _build_t1_w5_incident,
        "T2_W5_35step_marathon": _build_t2_w5_35step,
        "T3_settlement_critical_verifier": _build_t3_settlement_critical_verifier,
        "T4_freeform_postmortem_control": _build_t4_freeform_postmortem,
        "T5_escalation_policy_edge": _build_t5_escalation_policy_edge,
    }
    if workload_id not in builders:
        raise KeyError(f"Unknown v0.5 tuning workload {workload_id!r}; expected {sorted(builders)}")
    base_dir.mkdir(parents=True, exist_ok=True)
    return builders[workload_id](base_dir)


V05_TUNING_WORKLOAD_IDS: tuple[str, ...] = (
    "T1_W5_incident_4role",
    "T2_W5_35step_marathon",
    "T3_settlement_critical_verifier",
    "T4_freeform_postmortem_control",
    "T5_escalation_policy_edge",
)
