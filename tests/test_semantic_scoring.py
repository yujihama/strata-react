"""Offline verification for semantic_scoring.py, tuning_workloads.py, and holdout_workloads.py."""

from __future__ import annotations

import json
import re
from pathlib import Path

from benchmarks.holdout_workloads import (
    H1_CHECKLIST_TOKENS,
    H2_CHECKLIST_TOKENS,
    build_h1_holdout_workload,
    build_h2_holdout_workload,
)
from benchmarks.run_v04_production_suite import P1_CHECKLIST_TOKENS, _build_p1_marathon_workload
from benchmarks.semantic_scoring import evaluate_dual_score
from benchmarks.tuning_workloads import M1_CHECKLIST_TOKENS, build_m1_tuning_workload
from benchmarks.workloads import build_workload


# ---------------------------------------------------------------------------
# Helpers to patch materialized repos cleanly in tmp_path
# ---------------------------------------------------------------------------


def _patch_w1(root: Path) -> None:
    p = root / "discounts.py"
    txt = p.read_text(encoding="utf-8")
    p.write_text(
        txt.replace(
            "return int(amount_cents * ENTERPRISE_DISCOUNT_RATE)",
            "return amount_cents - compute_discount_delta(amount_cents, ENTERPRISE_DISCOUNT_RATE)",
        ),
        encoding="utf-8",
    )


def _patch_w5(root: Path) -> None:
    (root / "queue_svc" / "retry.py").write_text(
        "backoff_base = 2\nDLQ_ENABLED = True\n", encoding="utf-8"
    )


def _patch_p1(root: Path) -> None:
    dp = root / "billing_svc" / "discounts.py"
    dp.write_text(
        dp.read_text(encoding="utf-8").replace(
            "return discount", "return amount_cents - discount"
        ),
        encoding="utf-8",
    )
    (root / "queue_svc" / "retry.py").write_text(
        "backoff_base = 2\nDLQ_ENABLED = True\nMAX_RETRIES = 5\n", encoding="utf-8"
    )


def _patch_m1(root: Path) -> None:
    q = root / "pricing_svc" / "quote_4d.py"
    q.write_text(
        q.read_text(encoding="utf-8").replace(
            "return discount_cents", "return amount_cents - discount_cents"
        ),
        encoding="utf-8",
    )
    r = root / "inventory_svc" / "reserve_9f.py"
    r.write_text(
        r.read_text(encoding="utf-8").replace("return available > qty", "return available >= qty"),
        encoding="utf-8",
    )
    n = root / "webhook_svc" / "notify_5b.py"
    n.write_text(
        n.read_text(encoding="utf-8")
        .replace("RETRY_BASE_SEC = 0", "RETRY_BASE_SEC = 3")
        .replace("DLQ_ENABLED = False", "DLQ_ENABLED = True"),
        encoding="utf-8",
    )


def _patch_h1(root: Path) -> None:
    m = root / "ncci_bundling" / "modifier_r2.py"
    m.write_text(
        m.read_text(encoding="utf-8").replace('{"25"}', '{"25", "59"}'),
        encoding="utf-8",
    )
    o = root / "deductible_calc" / "oop_t7.py"
    o.write_text(
        o.read_text(encoding="utf-8").replace(
            "return ded + (billed_cents * coinsurance_pct) // 100",
            "return ded + ((billed_cents - ded) * coinsurance_pct) // 100",
        ),
        encoding="utf-8",
    )
    e = root / "era_remit" / "remit_835.py"
    e.write_text(
        e.read_text(encoding="utf-8")
        .replace("ENCRYPT_PHI = False", "ENCRYPT_PHI = True")
        .replace("RETRY_WINDOW_MIN = 0", "RETRY_WINDOW_MIN = 15"),
        encoding="utf-8",
    )


def _patch_h2(root: Path) -> None:
    w = root / "window_agg" / "watermark.py"
    w.write_text(
        w.read_text(encoding="utf-8").replace(
            "return base_ms - skew_ms", "return base_ms + skew_ms"
        ),
        encoding="utf-8",
    )
    f = root / "sink_parquet" / "flusher.py"
    f.write_text(
        f.read_text(encoding="utf-8")
        .replace("FLUSH_INTERVAL_SEC = 0", "FLUSH_INTERVAL_SEC = 10")
        .replace("ENABLE_BACKPRESSURE = False", "ENABLE_BACKPRESSURE = True"),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Positive formatting-variant tests
# ---------------------------------------------------------------------------


def test_positive_formatting_variants_w1_to_w5_and_p1(tmp_path: Path) -> None:
    # W1: comma-formatted "17,000 cents" and dollar "$170.00"
    w1 = build_workload("W1_repo_bug_hunt_12hop", tmp_path)
    _patch_w1(w1.root_dir)
    res_w1_comma = evaluate_dual_score(
        w1.workload_id,
        "Fixed discounts.py (apply_tiered_discount). Net total is 17,000 cents. All 3 tests passed, 0 failed.",
        w1.root_dir,
        w1.verifier,
    )
    assert res_w1_comma["semantic_success"] is True
    assert res_w1_comma["strict_success"] is False

    res_w1_usd = evaluate_dual_score(
        w1.workload_id,
        "Patched discounts.py -> apply_tiered_discount now returns $170.00 (was $30.00). Suite status: PASS.",
        w1.root_dir,
        w1.verifier,
    )
    assert res_w1_usd["semantic_success"] is True

    # W2: table format
    w2 = build_workload("W2_log_triage_200kb", tmp_path)
    res_w2 = evaluate_dual_score(
        w2.workload_id,
        "Total HTTP 5xx errors: 87\n"
        "| /v2/payments/charge | 42 |\n"
        "| /v2/checkout/confirm | 29 |\n"
        "| /v1/inventory/reserve | 16 |",
        w2.root_dir,
        w2.verifier,
    )
    assert res_w2["semantic_success"] is True
    assert res_w2["strict_success"] is True

    # W3: valid disk submission + report
    w3 = build_workload("W3_epistemic_surprise_drift", tmp_path)
    (w3.root_dir / "submitted_reports.jsonl").write_text(
        json.dumps(
            {
                "endpoint": "/v3/session/mint",
                "grant_field": "session_grant_id",
                "grant_value": "sg_9942_verified",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    res_w3 = evaluate_dual_score(
        w3.workload_id,
        "Config key oauth_exchange_url -> /v3/session/mint, field session_grant_id=sg_9942_verified.",
        w3.root_dir,
        w3.verifier,
    )
    assert res_w3["semantic_success"] is True

    # W4: "$31,000" and "Approved"
    w4 = build_workload("W4_enterprise_50_tools", tmp_path)
    res_w4 = evaluate_dual_score(
        w4.workload_id,
        "Total paid: $31,000. Availability: 99.94%, burn rate: 0.42. Reservation: RES-7741-OK. Decision: Approved.",
        w4.root_dir,
        w4.verifier,
    )
    assert res_w4["semantic_success"] is True
    assert res_w4["strict_success"] is False

    # W5
    w5 = build_workload("W5_multi_agent_marathon_35step", tmp_path)
    _patch_w5(w5.root_dir)
    res_w5 = evaluate_dual_score(
        w5.workload_id,
        "auth spike=412, billing p99=845 ms, cache eviction=63%, backoff_base=2, DLQ_ENABLED: True. PASS.",
        w5.root_dir,
        w5.verifier,
    )
    assert res_w5["semantic_success"] is True

    # P1
    p1 = _build_p1_marathon_workload(tmp_path)
    _patch_p1(p1.root_dir)
    res_p1 = evaluate_dual_score(
        p1.workload_id,
        f"{P1_CHECKLIST_TOKENS[0]} {P1_CHECKLIST_TOKENS[1]} {P1_CHECKLIST_TOKENS[2]}\n"
        "auth 401 count: 412\n"
        "/v2/payments/charge 5xx: 42\n"
        "billing max p99_ms: 845\n"
        "cache max eviction_pct: 63\n"
        "Patched billing_svc/discounts.py -> 17,000 cents; queue_svc/retry.py backoff_base = 2, DLQ_ENABLED = True. PASS.",
        p1.root_dir,
        p1.verifier,
    )
    assert res_p1["semantic_success"] is True


# ---------------------------------------------------------------------------
# >= 15 adversarial negative wrong-answer tests
# ---------------------------------------------------------------------------


def test_adversarial_negative_cases_rejected(tmp_path: Path) -> None:
    w1 = build_workload("W1_repo_bug_hunt_12hop", tmp_path / "w1_unpatched")
    # 1. W1 unpatched disk even when text claims 17,000 and PASS
    r1 = evaluate_dual_score(
        w1.workload_id,
        "Fixed discounts.py apply_tiered_discount -> 17,000. Tests PASS.",
        w1.root_dir,
        w1.verifier,
    )
    assert r1["semantic_success"] is False

    w1_ok = build_workload("W1_repo_bug_hunt_12hop", tmp_path / "w1_patched")
    _patch_w1(w1_ok.root_dir)
    # 2. W1 claims 3,000 cents as net total
    r2 = evaluate_dual_score(
        w1_ok.workload_id,
        "Fixed discounts.py apply_tiered_discount. Net total is 3,000 cents (17000 gross). PASS.",
        w1_ok.root_dir,
        w1_ok.verifier,
    )
    assert r2["semantic_success"] is False
    # 3. W1 negated pass
    r3 = evaluate_dual_score(
        w1_ok.workload_id,
        "discounts.py apply_tiered_discount -> 17000, but tests did not pass.",
        w1_ok.root_dir,
        w1_ok.verifier,
    )
    assert r3["semantic_success"] is False

    w2 = build_workload("W2_log_triage_200kb", tmp_path / "w2")
    # 4. Real Luna W2 v0.4 hallucination: "87 ERROR entries total, of which 16 are HTTP 5xx"
    r4 = evaluate_dual_score(
        w2.workload_id,
        "There are 87 ERROR entries total, of which 16 are HTTP 5xx.\n"
        "- /v2/payments/charge: 42\n"
        "- /v2/checkout/confirm: 29\n"
        "- /v1/inventory/reserve: 16",
        w2.root_dir,
        w2.verifier,
    )
    assert r4["semantic_success"] is False
    # 5. W2 swapped endpoint counts (42 and 29 swapped)
    r5 = evaluate_dual_score(
        w2.workload_id,
        "Total HTTP 5xx errors: 87\n"
        "- /v2/payments/charge: 29\n"
        "- /v2/checkout/confirm: 42\n"
        "- /v1/inventory/reserve: 16",
        w2.root_dir,
        w2.verifier,
    )
    assert r5["semantic_success"] is False
    # 6. W2 wrong total 5xx (16 instead of 87)
    r6 = evaluate_dual_score(
        w2.workload_id,
        "Total HTTP 5xx: 16\n"
        "- /v2/payments/charge: 42\n"
        "- /v2/checkout/confirm: 29\n"
        "- /v1/inventory/reserve: 16",
        w2.root_dir,
        w2.verifier,
    )
    assert r6["semantic_success"] is False

    w3 = build_workload("W3_epistemic_surprise_drift", tmp_path / "w3")
    # 7. W3 text right but missing disk submission file
    r7 = evaluate_dual_score(
        w3.workload_id,
        "oauth_exchange_url /v3/session/mint session_grant_id sg_9942_verified",
        w3.root_dir,
        w3.verifier,
    )
    assert r7["semantic_success"] is False

    w4 = build_workload("W4_enterprise_50_tools", tmp_path / "w4")
    # 8. W4 negated approval "$31,000 ... not approved"
    r8 = evaluate_dual_score(
        w4.workload_id,
        "Total paid: $31,000, availability 99.94%, burn 0.42, RES-7741-OK. Credit is not approved.",
        w4.root_dir,
        w4.verifier,
    )
    assert r8["semantic_success"] is False
    # 9. W4 wrong sum "$18,550" (and no 31,000)
    r9 = evaluate_dual_score(
        w4.workload_id,
        "Total paid: $18,550, availability 99.94%, burn 0.42, RES-7741-OK. Approved.",
        w4.root_dir,
        w4.verifier,
    )
    assert r9["semantic_success"] is False
    # 10. W4 wrong sum reported as total paid even with 31,000 elsewhere
    r10 = evaluate_dual_score(
        w4.workload_id,
        "Total paid: $18,550 (credit cap 25000, combined 31,000). 99.94%, 0.42, RES-7741-OK. Approved.",
        w4.root_dir,
        w4.verifier,
    )
    assert r10["semantic_success"] is False
    # 11. W4 missing reservation code
    r11 = evaluate_dual_score(
        w4.workload_id,
        "Total paid: $31,000, 99.94%, 0.42. Approved.",
        w4.root_dir,
        w4.verifier,
    )
    assert r11["semantic_success"] is False

    w5 = build_workload("W5_multi_agent_marathon_35step", tmp_path / "w5")
    # 12. W5 unpatched disk
    r12 = evaluate_dual_score(
        w5.workload_id,
        "412, 845ms, 63%, backoff_base = 2, DLQ_ENABLED = True, PASS.",
        w5.root_dir,
        w5.verifier,
    )
    assert r12["semantic_success"] is False

    p1 = _build_p1_marathon_workload(tmp_path / "p1")
    _patch_p1(p1.root_dir)
    # 13. P1 missing 1 checklist token
    r13 = evaluate_dual_score(
        p1.workload_id,
        f"{P1_CHECKLIST_TOKENS[0]} {P1_CHECKLIST_TOKENS[1]}\n"
        "auth 401: 412\n/v2/payments/charge: 42\nbilling p99_ms: 845\ncache eviction_pct: 63\n"
        "discounts.py 17000 backoff_base=2 DLQ_ENABLED=True PASS.",
        p1.root_dir,
        p1.verifier,
    )
    assert r13["semantic_success"] is False
    # 14. P1 swapped auth 401 vs payments 5xx counts
    r14 = evaluate_dual_score(
        p1.workload_id,
        f"{P1_CHECKLIST_TOKENS[0]} {P1_CHECKLIST_TOKENS[1]} {P1_CHECKLIST_TOKENS[2]}\n"
        "auth 401: 42\n/v2/payments/charge: 412\nbilling p99_ms: 845\ncache eviction_pct: 63\n"
        "discounts.py 17000 backoff_base=2 DLQ_ENABLED=True PASS.",
        p1.root_dir,
        p1.verifier,
    )
    assert r14["semantic_success"] is False

    m1 = build_m1_tuning_workload(tmp_path / "m1")
    _patch_m1(m1.root_dir)
    # 15. M1 missing 1 checklist token
    r15 = evaluate_dual_score(
        m1.workload_id,
        f"{M1_CHECKLIST_TOKENS[0]} {M1_CHECKLIST_TOKENS[1]} 20000 21500 "
        "RETRY_BASE_SEC = 3 DLQ_ENABLED = True FULFILL-SEAL-7391 PASS",
        m1.root_dir,
        m1.verifier,
    )
    assert r15["semantic_success"] is False

    h1 = build_h1_holdout_workload(tmp_path / "h1")
    _patch_h1(h1.root_dir)
    # 16. H1 swapped patient responsibility (9600) vs payer payout (8400)
    r16 = evaluate_dual_score(
        h1.workload_id,
        f"{H1_CHECKLIST_TOKENS[0]} {H1_CHECKLIST_TOKENS[1]} {H1_CHECKLIST_TOKENS[2]}\n"
        "patient responsibility: 9600\npayer payout: 8400\n"
        "ENCRYPT_PHI = True, RETRY_WINDOW_MIN = 15, EDI-835-CLEARED-9048, PASS.",
        h1.root_dir,
        h1.verifier,
    )
    assert r16["semantic_success"] is False

    h2 = build_h2_holdout_workload(tmp_path / "h2")
    _patch_h2(h2.root_dir)
    # 17. H2 swapped window_agg (37) and sink_parquet (54)
    r17 = evaluate_dual_score(
        h2.workload_id,
        f"{H2_CHECKLIST_TOKENS[0]} {H2_CHECKLIST_TOKENS[1]} {H2_CHECKLIST_TOKENS[2]}\n"
        "Total 5xx: 112\nwindow_agg: 37\nsink_parquet: 54\ningest_edge: 21\n"
        "max lag_ms: 1480, max drop_pct: 47, allowed_lateness: 2000, "
        "FLUSH_INTERVAL_SEC = 10, ENABLE_BACKPRESSURE = True, PASS.",
        h2.root_dir,
        h2.verifier,
    )
    assert r17["semantic_success"] is False


# ---------------------------------------------------------------------------
# Offline end-to-end structural checks for M1, H1, and H2
# ---------------------------------------------------------------------------


def _assert_causal_chain(root: Path, start_rel: str, expected_hops: int) -> None:
    cur = start_rel
    visited: list[str] = []
    for _ in range(expected_hops):
        path = root / cur
        assert path.is_file(), f"Missing hop module {cur}"
        src = path.read_text(encoding="utf-8")
        # Every module must compile cleanly as valid Python
        compile(src, str(path), "exec")
        visited.append(cur)
        m = re.search(r'^NEXT_MODULE\s*=\s*"([^"]+)"', src, re.MULTILINE)
        if m:
            cur = m.group(1)
        else:
            break
    assert len(visited) == expected_hops, f"Expected {expected_hops} hops, traced {len(visited)}: {visited}"


def test_m1_tuning_workload_offline_integrity(tmp_path: Path) -> None:
    spec = build_m1_tuning_workload(tmp_path)
    sizes = spec.metadata["module_byte_sizes"]
    assert len(sizes) == 10
    for rel, bsz in sizes.items():
        assert 1550 <= bsz <= 1850, f"M1 module {rel} size {bsz} out of [1550, 1850]"
    _assert_causal_chain(spec.root_dir, "edge_gw/ingress_router.py", 10)

    good_report = (
        f"{M1_CHECKLIST_TOKENS[0]} {M1_CHECKLIST_TOKENS[1]} {M1_CHECKLIST_TOKENS[2]}\n"
        "Net price: 20000, taxed total: 21500, RETRY_BASE_SEC = 3, DLQ_ENABLED = True, "
        "FULFILL-SEAL-7391, PASS."
    )
    # Unpatched fails BOTH strict and semantic
    before = evaluate_dual_score(spec.workload_id, good_report, spec.root_dir, spec.verifier)
    assert before["strict_success"] is False
    assert before["semantic_success"] is False

    # Patched passes BOTH strict and semantic
    _patch_m1(spec.root_dir)
    after = evaluate_dual_score(spec.workload_id, good_report, spec.root_dir, spec.verifier)
    assert after["strict_success"] is True
    assert after["semantic_success"] is True


def test_h1_holdout_workload_offline_integrity(tmp_path: Path) -> None:
    spec = build_h1_holdout_workload(tmp_path)
    assert spec.metadata["sealed_holdout"] is True
    sizes = spec.metadata["module_byte_sizes"]
    assert len(sizes) == 10
    for rel, bsz in sizes.items():
        assert 1600 <= bsz <= 1850, f"H1 module {rel} size {bsz} out of [1600, 1850]"
    _assert_causal_chain(spec.root_dir, "intake_edi/parser_x12.py", 10)

    good_report = (
        f"{H1_CHECKLIST_TOKENS[0]} {H1_CHECKLIST_TOKENS[1]} {H1_CHECKLIST_TOKENS[2]}\n"
        "Patient responsibility: 8400, payer payout: 9600, ENCRYPT_PHI = True, "
        "RETRY_WINDOW_MIN = 15, EDI-835-CLEARED-9048, PASS."
    )
    before = evaluate_dual_score(spec.workload_id, good_report, spec.root_dir, spec.verifier)
    assert before["strict_success"] is False
    assert before["semantic_success"] is False

    _patch_h1(spec.root_dir)
    after = evaluate_dual_score(spec.workload_id, good_report, spec.root_dir, spec.verifier)
    assert after["strict_success"] is True
    assert after["semantic_success"] is True


def test_h2_holdout_workload_offline_integrity(tmp_path: Path) -> None:
    spec = build_h2_holdout_workload(tmp_path)
    assert spec.metadata["sealed_holdout"] is True
    sizes = spec.metadata["module_byte_sizes"]
    assert len(sizes) == 8
    for rel, bsz in sizes.items():
        assert 1650 <= bsz <= 1800, f"H2 module {rel} size {bsz} out of [1650, 1800]"
        compile((spec.root_dir / rel).read_text(encoding="utf-8"), rel, "exec")

    log_path = spec.root_dir / "logs" / "stream_telemetry.jsonl"
    raw = log_path.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) >= 240_000
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    errs = [r for r in rows if r["status"] >= 500]
    assert len(errs) == 112
    assert sum(1 for r in errs if r["service"] == "window_agg") == 54
    assert sum(1 for r in errs if r["service"] == "sink_parquet") == 37
    assert sum(1 for r in errs if r["service"] == "ingest_edge") == 21
    assert max(r["lag_ms"] for r in rows if r["service"] == "window_agg") == 1480
    assert max(r["drop_pct"] for r in rows if r["service"] == "sink_parquet") == 47

    good_report = (
        f"{H2_CHECKLIST_TOKENS[0]} {H2_CHECKLIST_TOKENS[1]} {H2_CHECKLIST_TOKENS[2]}\n"
        "Total HTTP 5xx: 112\n"
        "window_agg: 54\nsink_parquet: 37\ningest_edge: 21\n"
        "max lag_ms: 1480, max drop_pct: 47, allowed_lateness: 2000, "
        "FLUSH_INTERVAL_SEC = 10, ENABLE_BACKPRESSURE = True, PASS."
    )
    before = evaluate_dual_score(spec.workload_id, good_report, spec.root_dir, spec.verifier)
    assert before["strict_success"] is False
    assert before["semantic_success"] is False

    _patch_h2(spec.root_dir)
    after = evaluate_dual_score(spec.workload_id, good_report, spec.root_dir, spec.verifier)
    assert after["strict_success"] is True
    assert after["semantic_success"] is True


def test_markdown_bold_table_assignments_and_semicolon_result_clauses() -> None:
    from benchmarks.semantic_scoring import _paired_assignment, _paired_count

    # 6 positive Markdown bold/backtick/table assignment formats + 3 semicolon result clauses
    assert _paired_assignment("- **`FLUSH_INTERVAL_SEC`:** 10", "FLUSH_INTERVAL_SEC", "10") is True
    assert _paired_assignment("- **`ENABLE_BACKPRESSURE`:** True", "ENABLE_BACKPRESSURE", "True") is True
    assert _paired_assignment("- **`ENCRYPT_PHI`:** `True`", "ENCRYPT_PHI", "True") is True
    assert _paired_assignment("- **`RETRY_WINDOW_MIN`:** `15`", "RETRY_WINDOW_MIN", "15") is True
    assert _paired_assignment("- **ENCRYPT_PHI:** `True`", "ENCRYPT_PHI", "True") is True
    assert _paired_assignment("| `FLUSH_INTERVAL_SEC` | **10** |", "FLUSH_INTERVAL_SEC", "10") is True
    assert _paired_assignment("| `ENABLE_BACKPRESSURE` | **True** |", "ENABLE_BACKPRESSURE", "True") is True

    assert (
        _paired_count(
            "- `compute_allowed_lateness_ms` now returns `base_ms + skew_ms`; the default is **2000 ms**.",
            r"(?:lateness|allowed_lateness)",
            2000,
            competing_counts=(1000, 1480),
        )
        is True
    )
    assert (
        _paired_count(
            "- `compute_allowed_lateness_ms` now adds `base_ms + skew_ms`; result: **2000**",
            r"(?:lateness|allowed_lateness)",
            2000,
            competing_counts=(1000, 1480),
        )
        is True
    )
    assert (
        _paired_count(
            "- `compute_allowed_lateness_ms`: changed to `base_ms + skew_ms`; result for the default values is **2000**",
            r"(?:lateness|allowed_lateness)",
            2000,
            competing_counts=(1000, 1480),
        )
        is True
    )
    assert (
        _paired_count(
            "- `compute_allowed_lateness_ms` now returns `base_ms + skew_ms`; with the defaults, the result is **2000**.",
            r"(?:lateness|allowed_lateness)",
            2000,
            competing_counts=(1000, 1480),
        )
        is True
    )

    # Negative regression checks
    assert _paired_assignment("- **`FLUSH_INTERVAL_SEC`:** 20", "FLUSH_INTERVAL_SEC", "10") is False
    assert _paired_assignment("- **`FLUSH_INTERVAL_SEC`:** 100", "FLUSH_INTERVAL_SEC", "10") is False
    assert _paired_assignment("- **`ENCRYPT_PHI`:** False", "ENCRYPT_PHI", "True") is False
    assert _paired_assignment("ENCRYPT_PHI = False, ENABLE_BACKPRESSURE = True", "ENCRYPT_PHI", "True") is False
    assert (
        _paired_count(
            "window_agg: 37; sink_parquet: 54",
            r"window_agg",
            54,
            competing_counts=(37, 21, 112),
        )
        is False
    )
    assert (
        _paired_count(
            "window_agg had errors; sink_parquet: 54",
            r"window_agg",
            54,
            competing_counts=(37, 21, 112),
        )
        is False
    )
    assert (
        _paired_count(
            "- `compute_allowed_lateness_ms` now returns `base_ms - skew_ms`; the default is **1000 ms**.",
            r"(?:lateness|allowed_lateness)",
            2000,
            competing_counts=(1000, 1480),
        )
        is False
    )
