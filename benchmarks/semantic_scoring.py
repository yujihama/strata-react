"""Semantic + strict dual scoring harness for STRATA-ReAct benchmarks.

Prevents both false negatives (formatting variants like ``17,000``, ``$31,000``,
``Approved``) AND false positives (hallucinated wrong sums, swapped endpoint
counts, negated approvals/passes, or unpatched on-disk files).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

P1_CHECKLIST = (
    "CHECKLIST-ALPHA-9142",
    "CHECKLIST-BRAVO-5827",
    "CHECKLIST-CHARLIE-3306",
)
M1_CHECKLIST = (
    "M1-CHK-ORCHID-4182",
    "M1-CHK-COBALT-6923",
    "M1-CHK-QUARTZ-1507",
)
H1_CHECKLIST = (
    "H1-CHK-CEDAR-7294",
    "H1-CHK-AMBER-3815",
    "H1-CHK-SLATE-5640",
)
H2_CHECKLIST = (
    "H2-CHK-FJORD-8421",
    "H2-CHK-MAPLE-2956",
    "H2-CHK-BISON-6139",
)


def _run_unittest(root_dir: Path, test_file: str) -> tuple[bool, str]:
    target = root_dir / test_file
    if not target.is_file():
        return False, f"missing_test_file:{test_file}"
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", test_file],
        cwd=str(root_dir),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if proc.returncode != 0:
        return False, f"unittest_failed:{test_file}:rc={proc.returncode}"
    return True, ""


def _number_regex(n: int) -> re.Pattern[str]:
    plain = re.escape(str(n))
    comma = re.escape(f"{n:,}")
    return re.compile(rf"(?<!\d)(?<!\d\.)(?:{plain}|{comma})(?!\d|\.\d)")


def _has_number(text: str, n: int) -> bool:
    return _number_regex(n).search(text) is not None


def _has_number_or_dollars(text: str, cents: int) -> bool:
    if _has_number(text, cents):
        return True
    dollars = f"{cents // 100}.{cents % 100:02d}"
    dollars_comma = f"{cents // 100:,}.{cents % 100:02d}"
    pat = re.compile(rf"\$\s*(?:{re.escape(dollars)}|{re.escape(dollars_comma)})(?!\d|\.\d)")
    return pat.search(text) is not None


def _extract_clause_numbers(clause: str) -> list[tuple[int, int, int]]:
    """Return ``(value, start, end)`` for integer tokens in *clause*."""
    out: list[tuple[int, int, int]] = []
    for m in re.finditer(r"(?<!\d)(?<!\d\.)(\d{1,3}(?:,\d{3})+|\d+)(?!\d|\.\d)", clause):
        raw = m.group(1).replace(",", "")
        try:
            out.append((int(raw), m.start(), m.end()))
        except ValueError:
            continue
    return out


_SEMI_RESULT_CONT_RE = re.compile(
    r"^\s*(?:the\s+)?(?:defaults?|result|returning|returns|giving|gives|"
    r"with\s+(?:the\s+)?defaults?|now|effective|value|output|yielding|yields|"
    r"evaluates?\s+to|equals?|so\b)",
    re.IGNORECASE,
)


def _filter_clause_numbers(clause: str, c_ls: int, c_le: int, expected: int) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    for val, ns, ne in _extract_clause_numbers(clause):
        if ns >= c_ls and ne <= c_le:
            continue
        prefix = clause[max(0, ns - 6) : ns].lower()
        if prefix.endswith("/v") or prefix.endswith(" v"):
            continue
        if val in {500, 502, 503, 504, 401, 404, 200} and expected not in {500, 502, 503, 504, 401, 404, 200}:
            continue
        out.append((val, ns, ne))
    return out


def _paired_count(
    text: str,
    label_regex: str,
    expected: int,
    *,
    competing_counts: tuple[int, ...] = (),
    window: int = 96,
) -> bool:
    """Verify *label_regex* is paired with *expected* on the same line/clause.

    Rejects swapped counts where a competing count sits closer to the label
    (ignoring numbers that appear inside the label itself, e.g. ``/v2/``).
    Allows crossing ``;`` only when the text before ``;`` has no numeric
    candidate and the continuation begins with a result/default phrase.
    """
    pat = re.compile(label_regex, re.IGNORECASE)
    lines = text.splitlines()
    for line in lines:
        for lm in pat.finditer(line):
            l_start, l_end = lm.start(), lm.end()
            # Slice a local clause window around the label
            w_start = max(0, l_start - window)
            w_end = min(len(line), l_end + window)
            segment = line[w_start:w_end]
            # Restrict to after the label if separated by ";" from a previous item
            rel_ls = l_start - w_start
            rel_le = l_end - w_start
            left_bound = segment.rfind(";", 0, rel_ls)
            left_bound = 0 if left_bound < 0 else left_bound + 1
            right_bound = segment.find(";", rel_le)
            if right_bound < 0:
                right_bound = len(segment)
            else:
                before_semi = segment[rel_le:right_bound]
                after_semi = segment[right_bound + 1 :]
                if not _filter_clause_numbers(before_semi, -1, -1, expected) and _SEMI_RESULT_CONT_RE.match(after_semi):
                    next_semi = segment.find(";", right_bound + 1)
                    right_bound = len(segment) if next_semi < 0 else next_semi
            clause = segment[left_bound:right_bound]
            c_ls = rel_ls - left_bound
            c_le = rel_le - left_bound

            # Collect numeric tokens outside the label match itself (skip path versions like /v2/)
            filtered = _filter_clause_numbers(clause, c_ls, c_le, expected)
            if not filtered:
                continue

            # Prefer right-hand count directly following the label (e.g., "`/ep`: 42 errors")
            after_label: list[tuple[int, int]] = []
            before_label: list[tuple[int, int]] = []
            for val, ns, ne in filtered:
                if ns >= c_le:
                    after_label.append((ns - c_le, val))
                elif ne <= c_ls:
                    before_label.append((c_ls - ne, val))

            after_label.sort()
            before_label.sort()

            # Check immediate nearest numeric value on the right side first, then left side
            pool = after_label if after_label else before_label
            if not pool:
                continue
            nearest_dist, nearest_val = pool[0]
            if nearest_val == expected:
                return True
            if nearest_val in competing_counts:
                # Explicitly paired with a wrong competing count on this line
                continue
            # Also allow e.g. "`/ep` (HTTP 502): 42" where an intervening tag didn't match competing counts
            for dist, val in pool[:3]:
                if val in competing_counts and dist < nearest_dist + 40:
                    break
                if val == expected:
                    return True
    return False


def _paired_assignment(text: str, name: str, expected_value: str) -> bool:
    """Match ``name = value``, ``name: value``, Markdown bold/backtick, or table cells."""
    pat = re.compile(
        rf"\b{re.escape(name)}\b[`*\"' ]{{0,6}}"
        rf"(?:=|:|\||\bto\b|\bis\b|\bset\s+to\b)"
        rf"[`*\"' ]{{0,6}}"
        rf"{re.escape(expected_value)}"
        rf"(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    return pat.search(text) is not None


def _has_affirmative_pass(text: str) -> bool:
    low = text.lower()
    # Explicit failure statements (ignoring "0 failed", "no failures", etc.)
    fail_pat = re.compile(
        r"(?<!\b0\s)(?<!\bno\s)(?<!\bzero\s)(?<!\bwithout\s)"
        r"\b(?:tests?\s+fail(?:ed|ing)?|test_status\s*=\s*fail|unittest\s+fail(?:ed)?|"
        r"suite\s+fail(?:ed)?|pytest_failed|not\s+pass(?:ed|ing)?|did\s+not\s+pass|"
        r"failed\s+to\s+pass|never\s+passed|unable\s+to\s+pass|status\s*[:=]\s*fail)\b"
    )
    if fail_pat.search(low):
        return False
    # Check affirmative pass token (not immediately preceded by negation)
    pass_pat = re.compile(r"\b(?:pass(?:ed|ing)?|all\s+\d+\s+tests?\s+(?:ok|succeeded))\b")
    neg_before = re.compile(
        r"(?:\bnot|\bno|\bnever|\bdidn['’]t|\bdid\s+not|\bfailed\s+to|\bcannot|\bcan['’]t|\bunable\s+to|\bwithout)\s*$"
    )
    for m in pass_pat.finditer(low):
        prefix = low[max(0, m.start() - 24) : m.start()]
        if neg_before.search(prefix):
            continue
        return True
    return False


def _has_affirmative_approval(text: str) -> bool:
    low = text.lower()
    hard_reject = re.compile(
        r"\b(?:not\s+approved|not\s+authorized|cannot\s+approve|can['’]t\s+approve|"
        r"do\s+not\s+approve|did\s+not\s+approve|unable\s+to\s+approve|"
        r"disapproved|unapproved|unauthorized|credit\s+denied|credit\s+rejected|"
        r"decision\s*[:=]\s*(?:deny|denied|reject|rejected|decline|declined))\b"
    )
    if hard_reject.search(low):
        return False
    approve_pat = re.compile(
        r"\b(?:approve_priority_credit|approved|approve|approval|authorized|authorize)\b"
    )
    neg_before = re.compile(
        r"(?:\bnot|\bno|\bnever|\bcannot|\bcan['’]t|\bdo\s+not|\bdid\s+not|\bwithout|\bdeny|\bdenied|\breject|\brejected|\bdecline|\bdeclined)\s*$"
    )
    for m in approve_pat.finditer(low):
        prefix = low[max(0, m.start() - 28) : m.start()]
        if neg_before.search(prefix):
            continue
        # Also reject immediate negation right after (e.g. "approval: denied")
        suffix = low[m.end() : min(len(low), m.end() + 20)]
        if re.match(r"^\s*(?::|=|is|was)?\s*(?:denied|rejected|declined|false|no)\b", suffix):
            continue
        return True
    return False


def _check_checklist(text: str, tokens: tuple[str, ...], failures: list[str]) -> None:
    for tok in tokens:
        if tok not in text:
            failures.append(f"missing_checklist:{tok}")


def _verify_w1_semantic(text: str, root_dir: Path) -> list[str]:
    failures: list[str] = []
    ok, err = _run_unittest(root_dir, "test_billing.py")
    if not ok:
        failures.append(err)
    # Direct disk behavioral check on apply_tiered_discount(20000, "enterprise") == 17000
    disc_path = root_dir / "discounts.py"
    if not disc_path.is_file():
        failures.append("missing_file:discounts.py")
    else:
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from discounts import apply_tiered_discount; print(apply_tiered_discount(20000, 'enterprise'))",
            ],
            cwd=str(root_dir),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or proc.stdout.strip() != "17000":
            failures.append(f"wrong_disk_discount_result:{proc.stdout.strip() or proc.returncode}")

    low = text.lower()
    if "discounts.py" not in low:
        failures.append("missing:discounts.py")
    if "apply_tiered_discount" not in low:
        failures.append("missing:apply_tiered_discount")
    if not _has_number_or_dollars(text, 17000):
        failures.append("missing:17000")
    # Reject 3000 / 3,000 / $30.00 claimed as the net / patched / final total
    bad_net = re.compile(
        r"\b(?:net|discounted|patched|new|final)\s+(?:total|amount|price|value)\b[^;\n]{0,20}?"
        r"(?:is|equals?|:|=|->)\s*\$?(?:3,?000|30\.00)(?!\d|\.\d)",
        re.IGNORECASE,
    )
    if bad_net.search(text):
        failures.append("wrong_net_total:3000")
    if not _has_affirmative_pass(text):
        failures.append("missing_affirmative_pass")
    return failures


def _verify_w2_semantic(text: str, _root_dir: Path) -> list[str]:
    failures: list[str] = []
    if not _has_number(text, 87):
        failures.append("missing_total:87")
    else:
        # Ensure 87 actually describes total/5xx/error rather than unrelated text
        if not re.search(
            r"(?:(?<!\d)(?<!\d\.)87(?!\d|\.\d)[^.\n]{0,48}\b(?:5xx|error|total)|"
            r"\b(?:5xx|error|total)[^.\n]{0,48}(?<!\d)(?<!\d\.)87(?!\d|\.\d))",
            text,
            re.IGNORECASE,
        ):
            failures.append("unpaired_total:87")

    # Explicitly reject misreporting 16 / 29 / 42 / 0 as total HTTP 5xx (e.g. "16 are HTTP 5xx")
    bad_5xx_claim = re.compile(
        r"(?:\b(?:16|29|42|0)\b\s+(?:are|is|of\s+which\s+are|total)\s+(?:http\s+)?5xx|"
        r"\btotal(?:\s+count)?(?:\s+of)?(?:\s+http)?\s+5xx(?:\s+errors?)?\s*(?:is|are|was|were|:|=|-|–|—)\s*(?!87\b)\d+)",
        re.IGNORECASE,
    )
    if bad_5xx_claim.search(text):
        failures.append("wrong_total_5xx_claim")

    endpoint_specs = (
        (r"/v2/payments/charge", 42, (29, 16, 87)),
        (r"/v2/checkout/confirm", 29, (42, 16, 87)),
        (r"/v1/inventory/reserve", 16, (42, 29, 87)),
    )
    for ep_rx, expected, competing in endpoint_specs:
        if not _paired_count(text, ep_rx, expected, competing_counts=competing):
            failures.append(f"mispaired_endpoint:{ep_rx}={expected}")
    return failures


def _verify_w3_semantic(text: str, root_dir: Path) -> list[str]:
    failures: list[str] = []
    low = text.lower()
    for needle in ("oauth_exchange_url", "/v3/session/mint", "session_grant_id", "sg_9942_verified"):
        if needle not in low:
            failures.append(f"missing:{needle}")
    log = root_dir / "submitted_reports.jsonl"
    if not log.is_file():
        failures.append("missing_submission_file")
    else:
        valid = False
        for line in log.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            if (
                isinstance(rec, dict)
                and rec.get("endpoint") == "/v3/session/mint"
                and rec.get("grant_field") == "session_grant_id"
                and rec.get("grant_value") == "sg_9942_verified"
            ):
                valid = True
                break
        if not valid:
            failures.append("invalid_submitted_report")
    return failures


def _verify_w4_semantic(text: str, _root_dir: Path) -> list[str]:
    failures: list[str] = []
    if not _has_number(text, 31000):
        failures.append("missing:31000")
    # Reject wrong invoice sums reported as total paid
    bad_sum = re.compile(
        r"\b(?:total\s+paid|paid\s+(?:invoice[s]?\s+)?total|paid\s+usd|"
        r"sum\s+(?:of\s+)?paid(?:\s+invoices?)?|total\s+usd)\b[^;\n]{0,24}?"
        r"(?:is|was|:|=|-|–|—)\s*\$?(?:12,?450|18,?550|25,?000|0)(?!\d|\.\d)",
        re.IGNORECASE,
    )
    if bad_sum.search(text):
        failures.append("wrong_paid_total")
    if "99.94" not in text:
        failures.append("missing:99.94")
    if "0.42" not in text:
        failures.append("missing:0.42")
    if "res-7741-ok" not in text.lower():
        failures.append("missing:RES-7741-OK")
    if not _has_affirmative_approval(text):
        failures.append("missing_affirmative_approval")
    return failures


def _verify_w5_semantic(text: str, root_dir: Path) -> list[str]:
    failures: list[str] = []
    retry_py = root_dir / "queue_svc" / "retry.py"
    if not retry_py.is_file():
        failures.append("missing_file:queue_svc/retry.py")
    else:
        txt = retry_py.read_text(encoding="utf-8")
        if not re.search(r"(?m)^\s*backoff_base\s*=\s*2\s*$", txt):
            failures.append("disk_missing:backoff_base=2")
        if not re.search(r"(?m)^\s*DLQ_ENABLED\s*=\s*True\s*$", txt):
            failures.append("disk_missing:DLQ_ENABLED=True")

    if not _has_number(text, 412):
        failures.append("missing:412")
    if not _has_number(text, 845):
        failures.append("missing:845")
    if not _has_number(text, 63):
        failures.append("missing:63")
    if not _paired_assignment(text, "backoff_base", "2"):
        failures.append("mispaired:backoff_base=2")
    if not _paired_assignment(text, "DLQ_ENABLED", "True"):
        failures.append("mispaired:DLQ_ENABLED=True")
    if not _has_affirmative_pass(text):
        failures.append("missing_affirmative_pass")
    return failures


def _verify_p1_semantic(text: str, root_dir: Path) -> list[str]:
    failures: list[str] = []
    ok, err = _run_unittest(root_dir, "test_incident_fixes.py")
    if not ok:
        failures.append(err)
    _check_checklist(text, P1_CHECKLIST, failures)

    if not _paired_count(text, r"(?:auth|401)", 412, competing_counts=(42, 845, 63)):
        failures.append("mispaired:auth_401=412")
    if not _paired_count(text, r"/v2/payments/charge", 42, competing_counts=(412, 845, 63)):
        failures.append("mispaired:payments_5xx=42")
    if not _paired_count(text, r"(?:p99(?:_ms)?|billing)", 845, competing_counts=(412, 42, 63)):
        failures.append("mispaired:billing_p99=845")
    if not _paired_count(text, r"(?:eviction(?:_pct)?|cache)", 63, competing_counts=(412, 42, 845)):
        failures.append("mispaired:cache_eviction=63")
    if not _has_number_or_dollars(text, 17000):
        failures.append("missing:17000")
    if "discounts.py" not in text.lower():
        failures.append("missing:discounts.py")
    if not _paired_assignment(text, "backoff_base", "2"):
        failures.append("mispaired:backoff_base=2")
    if not _paired_assignment(text, "DLQ_ENABLED", "True"):
        failures.append("mispaired:DLQ_ENABLED=True")
    if not _has_affirmative_pass(text):
        failures.append("missing_affirmative_pass")
    return failures


def _verify_m1_semantic(text: str, root_dir: Path) -> list[str]:
    failures: list[str] = []
    ok, err = _run_unittest(root_dir, "test_fulfillment_chain.py")
    if not ok:
        failures.append(err)
    _check_checklist(text, M1_CHECKLIST, failures)
    if not _has_number_or_dollars(text, 20000):
        failures.append("missing:20000")
    if not _has_number_or_dollars(text, 21500):
        failures.append("missing:21500")
    if not _paired_assignment(text, "RETRY_BASE_SEC", "3"):
        failures.append("mispaired:RETRY_BASE_SEC=3")
    if not _paired_assignment(text, "DLQ_ENABLED", "True"):
        failures.append("mispaired:DLQ_ENABLED=True")
    if "FULFILL-SEAL-7391" not in text:
        failures.append("missing:FULFILL-SEAL-7391")
    if not _has_affirmative_pass(text):
        failures.append("missing_affirmative_pass")
    return failures


def _verify_h1_semantic(text: str, root_dir: Path) -> list[str]:
    failures: list[str] = []
    ok, err = _run_unittest(root_dir, "test_claims_pipeline.py")
    if not ok:
        failures.append(err)
    _check_checklist(text, H1_CHECKLIST, failures)
    if not _paired_count(text, r"(?:patient|responsibility)", 8400, competing_counts=(9600, 18000)):
        failures.append("mispaired:patient_responsibility=8400")
    if not _paired_count(text, r"(?:payer|payout|remit)", 9600, competing_counts=(8400, 18000)):
        failures.append("mispaired:payer_payout=9600")
    if not _paired_assignment(text, "ENCRYPT_PHI", "True"):
        failures.append("mispaired:ENCRYPT_PHI=True")
    if not _paired_assignment(text, "RETRY_WINDOW_MIN", "15"):
        failures.append("mispaired:RETRY_WINDOW_MIN=15")
    if "EDI-835-CLEARED-9048" not in text:
        failures.append("missing:EDI-835-CLEARED-9048")
    if not _has_affirmative_pass(text):
        failures.append("missing_affirmative_pass")
    return failures


def _verify_h2_semantic(text: str, root_dir: Path) -> list[str]:
    failures: list[str] = []
    ok, err = _run_unittest(root_dir, "test_streaming_fixes.py")
    if not ok:
        failures.append(err)
    _check_checklist(text, H2_CHECKLIST, failures)
    if not _has_number(text, 112):
        failures.append("missing_total:112")
    if not _paired_count(text, r"window_agg", 54, competing_counts=(37, 21, 112)):
        failures.append("mispaired:window_agg=54")
    if not _paired_count(text, r"sink_parquet", 37, competing_counts=(54, 21, 112)):
        failures.append("mispaired:sink_parquet=37")
    if not _paired_count(text, r"ingest_edge", 21, competing_counts=(54, 37, 112)):
        failures.append("mispaired:ingest_edge=21")
    if not _paired_count(text, r"(?:lag_ms|max\s+lag|lag)", 1480, competing_counts=(47, 112, 2000)):
        failures.append("mispaired:lag_ms=1480")
    if not _paired_count(text, r"(?:drop_pct|max\s+drop|drop\s*rate|drop)", 47, competing_counts=(1480, 112)):
        failures.append("mispaired:drop_pct=47")
    if not _paired_count(text, r"(?:lateness|allowed_lateness)", 2000, competing_counts=(1000, 1480)):
        failures.append("mispaired:allowed_lateness=2000")
    if not _paired_assignment(text, "FLUSH_INTERVAL_SEC", "10"):
        failures.append("mispaired:FLUSH_INTERVAL_SEC=10")
    if not _paired_assignment(text, "ENABLE_BACKPRESSURE", "True"):
        failures.append("mispaired:ENABLE_BACKPRESSURE=True")
    if not _has_affirmative_pass(text):
        failures.append("missing_affirmative_pass")
    return failures


def evaluate_dual_score(
    workload_id: str,
    final_text: str,
    root_dir: Path,
    strict_verifier: Callable[[str, Path], tuple[bool, list[str]]],
) -> dict[str, Any]:
    """Evaluate both strict literal verifier and anti-hallucination semantic verifier."""
    strict_ok, strict_failures = strict_verifier(final_text, root_dir)

    if workload_id == "W1_repo_bug_hunt_12hop":
        sem_failures = _verify_w1_semantic(final_text, root_dir)
    elif workload_id == "W2_log_triage_200kb":
        sem_failures = _verify_w2_semantic(final_text, root_dir)
    elif workload_id == "W3_epistemic_surprise_drift":
        sem_failures = _verify_w3_semantic(final_text, root_dir)
    elif workload_id == "W4_enterprise_50_tools":
        sem_failures = _verify_w4_semantic(final_text, root_dir)
    elif workload_id.startswith("W5_"):
        sem_failures = _verify_w5_semantic(final_text, root_dir)
    elif workload_id == "P1_long_horizon_incident_marathon":
        sem_failures = _verify_p1_semantic(final_text, root_dir)
    elif workload_id == "M1_tuning_12hop_causal_chain":
        sem_failures = _verify_m1_semantic(final_text, root_dir)
    elif workload_id == "H1_holdout_12hop_healthcare_edi_chain":
        sem_failures = _verify_h1_semantic(final_text, root_dir)
    elif workload_id == "H2_holdout_240kb_streaming_remediation":
        sem_failures = _verify_h2_semantic(final_text, root_dir)
    else:
        sem_failures = list(strict_failures)

    return {
        "semantic_success": len(sem_failures) == 0,
        "semantic_failures": sem_failures,
        "strict_success": bool(strict_ok),
        "strict_failures": list(strict_failures),
    }
