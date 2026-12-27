"""Six unseen multi-file Python bug-fix workloads for Track 4 experiments.

Each workload contains:
- 3 coupled source modules with subtle cross-file defects (zero W5 overlap).
- A public repository unittest suite (`public_tests`) used by EpistemicGuards.
- A hidden holdout unittest suite (`holdout_tests`) NEVER exposed to the LLM or
  guard, used post-hoc to detect incomplete fixes / false-pass guard escapes.
- A verified `reference_patch` dict (used ONLY by offline overlay/simulation
  tests to verify solvability — NEVER passed to any LLM!).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import tempfile


@dataclass(frozen=True)
class MultiFileTask:
    task_id: str
    title: str
    issue_prompt: str
    repo_files: dict[str, str]
    public_tests: dict[str, str]
    holdout_tests: dict[str, str]
    reference_patch: dict[str, str]


TASKS: list[MultiFileTask] = [
    # ------------------------------------------------------------------
    # 1. Multi-currency ledger rounding + allocation + idempotent refunds
    # ------------------------------------------------------------------
    MultiFileTask(
        task_id="ledger_settlement",
        title="Multi-currency ledger rounding, penny allocation, and idempotent refunds",
        issue_prompt=(
            "Fix all three defects in this multi-file billing ledger repo without changing public signatures:\n"
            "1. `fx.py`: `convert_to_usd_cents(amount_str, rate_str)` truncates fractional cents instead of "
            "using `Decimal` arithmetic with `ROUND_HALF_EVEN` (banker's rounding) to the nearest integer cent.\n"
            "2. `money.py`: `allocate_cents(total_cents, weights)` drops remainder cents instead of using "
            "largest-remainder (Hamilton) allocation (exact sum == `total_cents`; break remainder ties by "
            "lowest index first; support negative `total_cents` symmetrically by allocating magnitude and "
            "negating each share; raise `ValueError` if weights is empty or all-zero or contains negative weights).\n"
            "3. `ledger.py`: `settle_entries(entries)` has two bugs: (a) entries with the same non-empty "
            "`idempotency_key` must be deduplicated keeping only the FIRST occurrence in input order; "
            "(b) entries with `kind == 'refund'` must subtract `abs(amount_usd_cents)` even when the caller "
            "already passed a negative amount string (avoid double-negating refunds!), while `kind == 'charge'` "
            "adds the converted positive amount (raise `ValueError` for negative charge or unknown kind).\n"
            "Return dict `{'net_cents': int, 'kept_count': int, 'deduped_count': int, 'by_tenant': dict[str, int]}`."
        ),
        repo_files={
            "fx.py": (
                "from decimal import Decimal\n\n"
                "def convert_to_usd_cents(amount_str: str, rate_str: str) -> int:\n"
                "    # BUG: float truncation instead of Decimal ROUND_HALF_EVEN\n"
                "    return int(float(amount_str) * float(rate_str) * 100)\n"
            ),
            "money.py": (
                "def allocate_cents(total_cents: int, weights: list[int]) -> list[int]:\n"
                "    if not weights or sum(weights) <= 0 or any(w < 0 for w in weights):\n"
                "        raise ValueError('invalid weights')\n"
                "    wsum = sum(weights)\n"
                "    # BUG: drops remainder cents and ignores negative sign symmetry\n"
                "    return [int(total_cents * w / wsum) for w in weights]\n"
            ),
            "ledger.py": (
                "from fx import convert_to_usd_cents\n"
                "from money import allocate_cents\n\n"
                "def settle_entries(entries: list[dict]) -> dict:\n"
                "    net = 0\n"
                "    deduped = 0\n"
                "    kept = 0\n"
                "    by_tenant: dict[str, int] = {}\n"
                "    for entry in entries:\n"
                "        # BUG: ignores idempotency_key deduplication\n"
                "        cents = convert_to_usd_cents(str(entry['amount']), str(entry['fx_rate']))\n"
                "        kind = entry['kind']\n"
                "        if kind == 'charge':\n"
                "            signed = cents\n"
                "        elif kind == 'refund':\n"
                "            # BUG: double-negates negative refund amounts!\n"
                "            signed = -cents\n"
                "        else:\n"
                "            raise ValueError(f'unknown kind: {kind}')\n"
                "        net += signed\n"
                "        kept += 1\n"
                "        shares = allocate_cents(signed, entry['weights'])\n"
                "        for tenant, share in zip(entry['tenants'], shares):\n"
                "            by_tenant[tenant] = by_tenant.get(tenant, 0) + share\n"
                "    return {'net_cents': net, 'kept_count': kept, 'deduped_count': deduped, 'by_tenant': by_tenant}\n"
            ),
        },
        public_tests={
            "tests/test_public.py": (
                "import unittest\n"
                "from fx import convert_to_usd_cents\n"
                "from money import allocate_cents\n"
                "from ledger import settle_entries\n\n"
                "class TestLedgerPublic(unittest.TestCase):\n"
                "    def test_fx_half_even(self):\n"
                "        self.assertEqual(convert_to_usd_cents('1.005', '1'), 100)\n"
                "        self.assertEqual(convert_to_usd_cents('1.015', '1'), 102)\n\n"
                "    def test_allocate_conservation(self):\n"
                "        self.assertEqual(allocate_cents(100, [1, 1, 1]), [34, 33, 33])\n\n"
                "    def test_refund_and_dedup(self):\n"
                "        res = settle_entries([\n"
                "            {'idempotency_key': 'k1', 'kind': 'charge', 'amount': '10.00', 'fx_rate': '1', 'tenants': ['a', 'b'], 'weights': [1, 1]},\n"
                "            {'idempotency_key': 'k1', 'kind': 'charge', 'amount': '10.00', 'fx_rate': '1', 'tenants': ['a', 'b'], 'weights': [1, 1]},\n"
                "            {'idempotency_key': 'k2', 'kind': 'refund', 'amount': '-2.00', 'fx_rate': '1', 'tenants': ['a', 'b'], 'weights': [1, 1]},\n"
                "        ])\n"
                "        self.assertEqual(res['net_cents'], 800)\n"
                "        self.assertEqual(res['kept_count'], 2)\n"
                "        self.assertEqual(res['deduped_count'], 1)\n"
            ),
        },
        holdout_tests={
            "test_holdout.py": (
                "import unittest\n"
                "from fx import convert_to_usd_cents\n"
                "from money import allocate_cents\n"
                "from ledger import settle_entries\n\n"
                "class TestLedgerHoldout(unittest.TestCase):\n"
                "    def test_fx_decimal_precision(self):\n"
                "        self.assertEqual(convert_to_usd_cents('2.675', '1'), 268)\n"
                "        self.assertEqual(convert_to_usd_cents('2.665', '1'), 266)\n"
                "        self.assertEqual(convert_to_usd_cents('1.00', '1.125'), 112)\n"
                "        self.assertEqual(convert_to_usd_cents('-1.005', '1'), -100)\n\n"
                "    def test_allocate_ties_and_negative(self):\n"
                "        self.assertEqual(allocate_cents(10, [1, 3, 1, 3]), [1, 4, 1, 4])\n"
                "        self.assertEqual(allocate_cents(-100, [1, 1, 1]), [-34, -33, -33])\n"
                "        self.assertEqual(allocate_cents(-5, [1, 2, 1]), [-1, -3, -1])\n"
                "        with self.assertRaises(ValueError):\n"
                "            allocate_cents(10, [0, 0])\n"
                "        with self.assertRaises(ValueError):\n"
                "            allocate_cents(10, [1, -1])\n\n"
                "    def test_empty_key_not_deduped_and_bad_charge(self):\n"
                "        res = settle_entries([\n"
                "            {'idempotency_key': '', 'kind': 'charge', 'amount': '1.01', 'fx_rate': '1', 'tenants': ['x', 'y'], 'weights': [1, 1]},\n"
                "            {'idempotency_key': None, 'kind': 'charge', 'amount': '1.01', 'fx_rate': '1', 'tenants': ['x', 'y'], 'weights': [1, 1]},\n"
                "            {'idempotency_key': 'r1', 'kind': 'refund', 'amount': '0.03', 'fx_rate': '1', 'tenants': ['x', 'y', 'z'], 'weights': [1, 1, 1]},\n"
                "            {'idempotency_key': 'r2', 'kind': 'refund', 'amount': '-0.02', 'fx_rate': '1', 'tenants': ['x', 'y'], 'weights': [1, 1]},\n"
                "        ])\n"
                "        self.assertEqual(res['net_cents'], 197)\n"
                "        self.assertEqual(res['kept_count'], 4)\n"
                "        self.assertEqual(res['deduped_count'], 0)\n"
                "        self.assertEqual(sum(res['by_tenant'].values()), 197)\n"
                "        with self.assertRaises(ValueError):\n"
                "            settle_entries([{'idempotency_key': 'c', 'kind': 'charge', 'amount': '-1.00', 'fx_rate': '1', 'tenants': ['a'], 'weights': [1]}])\n"
                "        with self.assertRaises(ValueError):\n"
                "            settle_entries([{'idempotency_key': 'c', 'kind': 'wire', 'amount': '1.00', 'fx_rate': '1', 'tenants': ['a'], 'weights': [1]}])\n"
            ),
        },
        reference_patch={
            "fx.py": (
                "from decimal import Decimal, ROUND_HALF_EVEN\n\n"
                "def convert_to_usd_cents(amount_str: str, rate_str: str) -> int:\n"
                "    val = Decimal(str(amount_str)) * Decimal(str(rate_str)) * Decimal('100')\n"
                "    return int(val.quantize(Decimal('1'), rounding=ROUND_HALF_EVEN))\n"
            ),
            "money.py": (
                "def allocate_cents(total_cents: int, weights: list[int]) -> list[int]:\n"
                "    if not weights or sum(weights) <= 0 or any(w < 0 for w in weights):\n"
                "        raise ValueError('invalid weights')\n"
                "    sign = -1 if total_cents < 0 else 1\n"
                "    mag = abs(total_cents)\n"
                "    wsum = sum(weights)\n"
                "    bases = [(mag * w) // wsum for w in weights]\n"
                "    rems = [(mag * w) % wsum for w in weights]\n"
                "    left = mag - sum(bases)\n"
                "    order = sorted(range(len(weights)), key=lambda i: (-rems[i], i))\n"
                "    for idx in order[:left]:\n"
                "        bases[idx] += 1\n"
                "    return [sign * b for b in bases]\n"
            ),
            "ledger.py": (
                "from fx import convert_to_usd_cents\n"
                "from money import allocate_cents\n\n"
                "def settle_entries(entries: list[dict]) -> dict:\n"
                "    net = 0\n"
                "    deduped = 0\n"
                "    kept = 0\n"
                "    seen: set[str] = set()\n"
                "    by_tenant: dict[str, int] = {}\n"
                "    for entry in entries:\n"
                "        key = entry.get('idempotency_key')\n"
                "        if key:\n"
                "            if key in seen:\n"
                "                deduped += 1\n"
                "                continue\n"
                "            seen.add(key)\n"
                "        cents = convert_to_usd_cents(str(entry['amount']), str(entry['fx_rate']))\n"
                "        kind = entry['kind']\n"
                "        if kind == 'charge':\n"
                "            if cents < 0:\n"
                "                raise ValueError('negative charge')\n"
                "            signed = cents\n"
                "        elif kind == 'refund':\n"
                "            signed = -abs(cents)\n"
                "        else:\n"
                "            raise ValueError(f'unknown kind: {kind}')\n"
                "        net += signed\n"
                "        kept += 1\n"
                "        shares = allocate_cents(signed, entry['weights'])\n"
                "        for tenant, share in zip(entry['tenants'], shares):\n"
                "            by_tenant[tenant] = by_tenant.get(tenant, 0) + share\n"
                "    return {'net_cents': net, 'kept_count': kept, 'deduped_count': deduped, 'by_tenant': by_tenant}\n"
            ),
        },
    ),
    # ------------------------------------------------------------------
    # 2. Hierarchical ACL resolver with canonical paths & DENY precedence
    # ------------------------------------------------------------------
    MultiFileTask(
        task_id="acl_resolver",
        title="Hierarchical ACL path canonicalization, wildcard matching, and DENY precedence",
        issue_prompt=(
            "Fix all three security defects in this multi-file ACL engine without changing public signatures:\n"
            "1. `normalize.py`: `canonicalize_path(path)` fails to normalize duplicate slashes `//`, `.`, `..` "
            "(clamp `..` at root `'/'`, never escape root), backslashes `\\`, and trailing slashes (except root `'/'`). "
            "Always return an absolute POSIX path starting with `'/'`.\n"
            "2. `matcher.py`: `match_pattern(pattern, target_path)` must canonicalize both inputs, match segment-by-segment "
            "(so `/api/admin` does NOT match `/api/admin2`!), where `*` matches EXACTLY ONE non-empty segment, "
            "`**` matches ZERO or more segments, and literal segments match exactly.\n"
            "3. `evaluator.py`: `evaluate_access(rules, resource_path, roles)` checks ALL matching rules where "
            "`rule['role'] in roles` (or `rule['role'] == '*'`). Explicit `'deny'` ALWAYS overrides `'allow'` "
            "regardless of rule order or pattern depth. Default when nothing matches is `'deny'`."
        ),
        repo_files={
            "normalize.py": (
                "def canonicalize_path(path: str) -> str:\n"
                "    # BUG: does not normalize backslashes, //, ., .., or trailing slash\n"
                "    if not path.startswith('/'):\n"
                "        path = '/' + path\n"
                "    return path\n"
            ),
            "matcher.py": (
                "from normalize import canonicalize_path\n\n"
                "def match_pattern(pattern: str, target_path: str) -> bool:\n"
                "    p = canonicalize_path(pattern)\n"
                "    t = canonicalize_path(target_path)\n"
                "    # BUG: naive prefix match lets /api/admin match /api/admin2 and mishandles * vs **\n"
                "    if p == '/**':\n"
                "        return True\n"
                "    return t.startswith(p.rstrip('*'))\n"
            ),
            "evaluator.py": (
                "from matcher import match_pattern\n\n"
                "def evaluate_access(rules: list[dict], resource_path: str, roles: set[str]) -> str:\n"
                "    # BUG: returns on first match, letting allow shadow a later deny!\n"
                "    for rule in rules:\n"
                "        role = rule.get('role')\n"
                "        if role != '*' and role not in roles:\n"
                "            continue\n"
                "        if match_pattern(rule['pattern'], resource_path):\n"
                "            return rule['effect']\n"
                "    return 'deny'\n"
            ),
        },
        public_tests={
            "tests/test_public.py": (
                "import unittest\n"
                "from normalize import canonicalize_path\n"
                "from matcher import match_pattern\n"
                "from evaluator import evaluate_access\n\n"
                "class TestAclPublic(unittest.TestCase):\n"
                "    def test_canon(self):\n"
                "        self.assertEqual(canonicalize_path('/api//v1/../admin/'), '/api/admin')\n\n"
                "    def test_segment_boundary(self):\n"
                "        self.assertFalse(match_pattern('/api/admin', '/api/admin2'))\n"
                "        self.assertTrue(match_pattern('/api/*/read', '/api/users/read'))\n"
                "        self.assertFalse(match_pattern('/api/*/read', '/api/a/b/read'))\n\n"
                "    def test_deny_overrides_allow(self):\n"
                "        rules = [\n"
                "            {'role': 'dev', 'pattern': '/api/**', 'effect': 'allow'},\n"
                "            {'role': 'dev', 'pattern': '/api/secrets/**', 'effect': 'deny'},\n"
                "        ]\n"
                "        self.assertEqual(evaluate_access(rules, '/api/secrets/key', {'dev'}), 'deny')\n"
                "        self.assertEqual(evaluate_access(rules, '/api/public/x', {'dev'}), 'allow')\n"
            ),
        },
        holdout_tests={
            "test_holdout.py": (
                "import unittest\n"
                "from normalize import canonicalize_path\n"
                "from matcher import match_pattern\n"
                "from evaluator import evaluate_access\n\n"
                "class TestAclHoldout(unittest.TestCase):\n"
                "    def test_traversal_clamped_and_backslashes(self):\n"
                "        self.assertEqual(canonicalize_path('\\\\..\\\\..\\\\a//b/./'), '/a/b')\n"
                "        self.assertEqual(canonicalize_path('///'), '/')\n"
                "        self.assertEqual(canonicalize_path('a/b/..'), '/a')\n\n"
                "    def test_globstar_zero_and_many_segments(self):\n"
                "        self.assertTrue(match_pattern('/api/**/health', '/api/health'))\n"
                "        self.assertTrue(match_pattern('/api/**/health', '/api/a/b/c/health'))\n"
                "        self.assertTrue(match_pattern('/api/**', '/api'))\n"
                "        self.assertFalse(match_pattern('/api/*', '/api'))\n"
                "        self.assertFalse(match_pattern('/api/*', '/api/a/b'))\n"
                "        self.assertFalse(match_pattern('/api/admin', '/api/admin2/x'))\n\n"
                "    def test_traversal_hits_deny_rule(self):\n"
                "        rules = [\n"
                "            {'role': '*', 'pattern': '/public/**', 'effect': 'allow'},\n"
                "            {'role': 'guest', 'pattern': '/admin/**', 'effect': 'deny'},\n"
                "            {'role': 'admin', 'pattern': '/admin/**', 'effect': 'allow'},\n"
                "        ]\n"
                "        self.assertEqual(evaluate_access(rules, '/public/../admin/panel', {'admin', 'guest'}), 'deny')\n"
                "        self.assertEqual(evaluate_access(rules, '/public/../admin/panel', {'admin'}), 'allow')\n"
                "        self.assertEqual(evaluate_access(rules, '/other', {'admin'}), 'deny')\n"
                "        self.assertEqual(evaluate_access([], '/public/a', {'*'}), 'deny')\n"
            ),
        },
        reference_patch={
            "normalize.py": (
                "def canonicalize_path(path: str) -> str:\n"
                "    raw = path.replace('\\\\', '/').strip()\n"
                "    parts: list[str] = []\n"
                "    for seg in raw.split('/'):\n"
                "        if not seg or seg == '.':\n"
                "            continue\n"
                "        if seg == '..':\n"
                "            if parts:\n"
                "                parts.pop()\n"
                "            continue\n"
                "        parts.append(seg)\n"
                "    return '/' + '/'.join(parts) if parts else '/'\n"
            ),
            "matcher.py": (
                "from functools import lru_cache\n"
                "from normalize import canonicalize_path\n\n"
                "def _split(p: str) -> tuple[str, ...]:\n"
                "    c = canonicalize_path(p)\n"
                "    return () if c == '/' else tuple(c[1:].split('/'))\n\n"
                "def match_pattern(pattern: str, target_path: str) -> bool:\n"
                "    p_segs = _split(pattern)\n"
                "    t_segs = _split(target_path)\n\n"
                "    @lru_cache(maxsize=None)\n"
                "    def dp(i: int, j: int) -> bool:\n"
                "        if i == len(p_segs) and j == len(t_segs):\n"
                "            return True\n"
                "        if i == len(p_segs):\n"
                "            return False\n"
                "        pat = p_segs[i]\n"
                "        if pat == '**':\n"
                "            return dp(i + 1, j) or (j < len(t_segs) and dp(i, j + 1))\n"
                "        if j == len(t_segs):\n"
                "            return False\n"
                "        if pat == '*' or pat == t_segs[j]:\n"
                "            return dp(i + 1, j + 1)\n"
                "        return False\n\n"
                "    return dp(0, 0)\n"
            ),
            "evaluator.py": (
                "from matcher import match_pattern\n\n"
                "def evaluate_access(rules: list[dict], resource_path: str, roles: set[str]) -> str:\n"
                "    allowed = False\n"
                "    for rule in rules:\n"
                "        role = rule.get('role')\n"
                "        if role != '*' and role not in roles:\n"
                "            continue\n"
                "        if match_pattern(rule['pattern'], resource_path):\n"
                "            eff = rule['effect']\n"
                "            if eff == 'deny':\n"
                "                return 'deny'\n"
                "            if eff == 'allow':\n"
                "                allowed = True\n"
                "    return 'allow' if allowed else 'deny'\n"
            ),
        },
    ),
    # ------------------------------------------------------------------
    # 3. Timezone-aware half-open interval merger + blackout splitter
    # ------------------------------------------------------------------
    MultiFileTask(
        task_id="interval_scheduler",
        title="UTC-normalized half-open interval merging and blackout window splitting",
        issue_prompt=(
            "Fix all three defects in this multi-file scheduling engine without changing public signatures:\n"
            "1. `tzconvert.py`: `to_utc_minutes(iso_ts)` strips the timezone offset instead of converting "
            "timezone-aware ISO-8601 timestamps (including `'Z'` suffix!) into integer minutes since Unix epoch in UTC "
            "(raise `ValueError` for naive timestamps with no offset).\n"
            "2. `intervals.py`: `merge_intervals(intervals)` uses strict `<` instead of `<=` so touching half-open "
            "intervals `[10, 20)` and `[20, 30)` fail to merge, and does NOT drop empty/inverted intervals (`end <= start`).\n"
            "3. `scheduler.py`: `free_windows(avail_iso, blackouts_iso)` fails to properly split an available window "
            "into two disjoint pieces when a blackout falls strictly inside it, and must merge overlapping/touching "
            "available windows AND blackouts after UTC conversion before subtraction. Return sorted list of "
            "`(start_min, end_min)` integer tuples."
        ),
        repo_files={
            "tzconvert.py": (
                "from datetime import datetime, timezone\n\n"
                "def to_utc_minutes(iso_ts: str) -> int:\n"
                "    dt = datetime.fromisoformat(iso_ts.replace('Z', '+00:00'))\n"
                "    # BUG: strips tzinfo instead of converting to UTC, accepts naive timestamps\n"
                "    naive_utc = dt.replace(tzinfo=timezone.utc)\n"
                "    return int(naive_utc.timestamp() // 60)\n"
            ),
            "intervals.py": (
                "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                "    # BUG: keeps empty/inverted intervals and does not merge touching [a,b) + [b,c)\n"
                "    if not intervals:\n"
                "        return []\n"
                "    s = sorted(intervals)\n"
                "    out = [s[0]]\n"
                "    for start, end in s[1:]:\n"
                "        ps, pe = out[-1]\n"
                "        if start < pe:\n"
                "            out[-1] = (ps, max(pe, end))\n"
                "        else:\n"
                "            out.append((start, end))\n"
                "    return out\n"
            ),
            "scheduler.py": (
                "from tzconvert import to_utc_minutes\n"
                "from intervals import merge_intervals\n\n"
                "def free_windows(avail_iso: list[tuple[str, str]], blackouts_iso: list[tuple[str, str]]) -> list[tuple[int, int]]:\n"
                "    avail = merge_intervals([(to_utc_minutes(a), to_utc_minutes(b)) for a, b in avail_iso])\n"
                "    blks = merge_intervals([(to_utc_minutes(a), to_utc_minutes(b)) for a, b in blackouts_iso])\n"
                "    # BUG: only drops fully covered windows, does not trim or split\n"
                "    out = []\n"
                "    for s, e in avail:\n"
                "        if not any(bs <= s and be >= e for bs, be in blks):\n"
                "            out.append((s, e))\n"
                "    return out\n"
            ),
        },
        public_tests={
            "tests/test_public.py": (
                "import unittest\n"
                "from tzconvert import to_utc_minutes\n"
                "from intervals import merge_intervals\n"
                "from scheduler import free_windows\n\n"
                "class TestSchedulerPublic(unittest.TestCase):\n"
                "    def test_tz_convert(self):\n"
                "        self.assertEqual(\n"
                "            to_utc_minutes('2026-01-01T02:00:00+02:00'),\n"
                "            to_utc_minutes('2026-01-01T00:00:00Z'),\n"
                "        )\n\n"
                "    def test_merge_touching(self):\n"
                "        self.assertEqual(merge_intervals([(0, 10), (10, 20), (15, 15)]), [(0, 20)])\n\n"
                "    def test_split_blackout(self):\n"
                "        res = free_windows(\n"
                "            [('2026-01-01T00:00:00Z', '2026-01-01T02:00:00Z')],\n"
                "            [('2026-01-01T00:30:00Z', '2026-01-01T01:00:00Z')],\n"
                "        )\n"
                "        self.assertEqual(len(res), 2)\n"
                "        self.assertEqual(res[0][1] - res[0][0], 30)\n"
                "        self.assertEqual(res[1][1] - res[1][0], 60)\n"
            ),
        },
        holdout_tests={
            "test_holdout.py": (
                "import unittest\n"
                "from tzconvert import to_utc_minutes\n"
                "from intervals import merge_intervals\n"
                "from scheduler import free_windows\n\n"
                "class TestSchedulerHoldout(unittest.TestCase):\n"
                "    def test_naive_rejected_and_negative_offset(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            to_utc_minutes('2026-01-01T00:00:00')\n"
                "        self.assertEqual(\n"
                "            to_utc_minutes('2025-12-31T19:00:00-05:00'),\n"
                "            to_utc_minutes('2026-01-01T00:00:00Z'),\n"
                "        )\n\n"
                "    def test_inverted_dropped_only(self):\n"
                "        self.assertEqual(merge_intervals([(10, 5), (3, 3), (1, 4), (4, 6)]), [(1, 6)])\n"
                "        self.assertEqual(merge_intervals([(5, 2)]), [])\n\n"
                "    def test_multi_blackout_cross_tz_touching(self):\n"
                "        base = to_utc_minutes('2026-01-01T00:00:00Z')\n"
                "        res = free_windows(\n"
                "            [\n"
                "                ('2026-01-01T02:00:00+02:00', '2026-01-01T01:00:00Z'),\n"
                "                ('2025-12-31T20:00:00-05:00', '2026-01-01T03:00:00Z'),\n"
                "                ('2026-01-01T05:00:00Z', '2026-01-01T04:00:00Z'),\n"
                "            ],\n"
                "            [\n"
                "                ('2026-01-01T00:20:00Z', '2026-01-01T00:40:00Z'),\n"
                "                ('2026-01-01T01:00:00Z', '2026-01-01T01:30:00Z'),\n"
                "                ('2026-01-01T02:30:00Z', '2026-01-01T04:00:00Z'),\n"
                "            ],\n"
                "        )\n"
                "        self.assertEqual(res, [(base, base + 20), (base + 40, base + 60), (base + 90, base + 150)])\n"
            ),
        },
        reference_patch={
            "tzconvert.py": (
                "from datetime import datetime, timezone\n\n"
                "def to_utc_minutes(iso_ts: str) -> int:\n"
                "    dt = datetime.fromisoformat(iso_ts.replace('Z', '+00:00'))\n"
                "    if dt.tzinfo is None or dt.utcoffset() is None:\n"
                "        raise ValueError(f'naive timestamp not allowed: {iso_ts}')\n"
                "    return int(dt.astimezone(timezone.utc).timestamp() // 60)\n"
            ),
            "intervals.py": (
                "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                "    valid = sorted((s, e) for s, e in intervals if e > s)\n"
                "    if not valid:\n"
                "        return []\n"
                "    out = [valid[0]]\n"
                "    for start, end in valid[1:]:\n"
                "        ps, pe = out[-1]\n"
                "        if start <= pe:\n"
                "            out[-1] = (ps, max(pe, end))\n"
                "        else:\n"
                "            out.append((start, end))\n"
                "    return out\n"
            ),
            "scheduler.py": (
                "from tzconvert import to_utc_minutes\n"
                "from intervals import merge_intervals\n\n"
                "def free_windows(avail_iso: list[tuple[str, str]], blackouts_iso: list[tuple[str, str]]) -> list[tuple[int, int]]:\n"
                "    avail = merge_intervals([(to_utc_minutes(a), to_utc_minutes(b)) for a, b in avail_iso])\n"
                "    blks = merge_intervals([(to_utc_minutes(a), to_utc_minutes(b)) for a, b in blackouts_iso])\n"
                "    out: list[tuple[int, int]] = []\n"
                "    for s, e in avail:\n"
                "        cur = s\n"
                "        for bs, be in blks:\n"
                "            if be <= cur:\n"
                "                continue\n"
                "            if bs >= e:\n"
                "                break\n"
                "            if bs > cur:\n"
                "                out.append((cur, bs))\n"
                "            cur = max(cur, be)\n"
                "            if cur >= e:\n"
                "                break\n"
                "        if cur < e:\n"
                "            out.append((cur, e))\n"
                "    return out\n"
            ),
        },
    ),
    # ------------------------------------------------------------------
    # 4. TTL + Pinned byte-budgeted LRU cache
    # ------------------------------------------------------------------
    MultiFileTask(
        task_id="ttl_lru_cache",
        title="TTL expiration ordering, pinned eviction immunity, and byte-budget accounting",
        issue_prompt=(
            "Fix all three defects in this multi-file TTL+Pinned byte-budgeted LRU cache:\n"
            "1. `entry.py`: `CacheEntry.is_expired(now)` uses `>` instead of `>=` (an entry with `expires_at == now` "
            "MUST already be treated as expired; `expires_at is None` never expires).\n"
            "2. `eviction.py`: `evict_for_space(entries, needed_bytes, max_bytes, now)` must: (a) FIRST purge ALL "
            "expired entries (even if pinned? No — expired unpinned AND expired pinned entries are dead and purged, "
            "Wait: keep it crisp: purge ALL expired entries first); (b) THEN if `used_bytes + needed_bytes > max_bytes`, "
            "evict the LEAST-RECENTLY-USED unpinned entries until `used_bytes + needed_bytes <= max_bytes`; "
            "(c) if still over budget because all remaining entries are pinned (or `needed_bytes > max_bytes`), "
            "raise `CacheFullError` WITHOUT deleting any pinned live entry! Return list of removed keys.\n"
            "3. `cache.py`: `set(key, value, size_bytes, now, ttl=None, pinned=False)` forgets to account for "
            "overwriting an existing key's previous `size_bytes` (so `used_bytes` drifts AND wrongly raises/evicts "
            "on same-key overwrite!), and `get(key, now, default=None)` promotes an expired key to MRU instead of "
            "evicting it and returning `default`. When overwriting a key, pass `effective_needed = max(0, size_bytes - old_size)` "
            "(actually remove old entry after checking capacity with old size freed, or only fail atomically without corrupting old entry!)."
        ),
        repo_files={
            "entry.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass\n"
                "class CacheEntry:\n"
                "    key: str\n"
                "    value: object\n"
                "    size_bytes: int\n"
                "    expires_at: float | None = None\n"
                "    pinned: bool = False\n\n"
                "    def is_expired(self, now: float) -> bool:\n"
                "        if self.expires_at is None:\n"
                "            return False\n"
                "        # BUG: off-by-one boundary '>' instead of '>='\n"
                "        return now > self.expires_at\n"
            ),
            "eviction.py": (
                "from collections import OrderedDict\n"
                "from entry import CacheEntry\n\n"
                "class CacheFullError(RuntimeError):\n"
                "    pass\n\n"
                "def evict_for_space(entries: OrderedDict[str, CacheEntry], needed_bytes: int, max_bytes: int, now: float) -> list[str]:\n"
                "    removed: list[str] = []\n"
                "    # BUG: skips expired purge and evicts pinned entries!\n"
                "    used = sum(e.size_bytes for e in entries.values())\n"
                "    while used + needed_bytes > max_bytes and entries:\n"
                "        k, e = entries.popitem(last=False)\n"
                "        used -= e.size_bytes\n"
                "        removed.append(k)\n"
                "    if used + needed_bytes > max_bytes:\n"
                "        raise CacheFullError('insufficient cache space')\n"
                "    return removed\n"
            ),
            "cache.py": (
                "from collections import OrderedDict\n"
                "from entry import CacheEntry\n"
                "from eviction import CacheFullError, evict_for_space\n\n"
                "class TtlLruCache:\n"
                "    def __init__(self, max_bytes: int) -> None:\n"
                "        self.max_bytes = max_bytes\n"
                "        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()\n"
                "        self.used_bytes = 0\n\n"
                "    def get(self, key: str, now: float, default=None):\n"
                "        e = self._entries.get(key)\n"
                "        if e is None:\n"
                "            return default\n"
                "        # BUG: moves expired entry to MRU instead of removing it!\n"
                "        self._entries.move_to_end(key)\n"
                "        if e.is_expired(now):\n"
                "            return default\n"
                "        return e.value\n\n"
                "    def set(self, key: str, value: object, size_bytes: int, now: float, ttl: float | None = None, pinned: bool = False) -> None:\n"
                "        # BUG: ignores existing key size on overwrite and does not recompute used_bytes\n"
                "        removed = evict_for_space(self._entries, size_bytes, self.max_bytes, now)\n"
                "        for _ in removed:\n"
                "            pass\n"
                "        exp = None if ttl is None else now + ttl\n"
                "        self._entries[key] = CacheEntry(key=key, value=value, size_bytes=size_bytes, expires_at=exp, pinned=pinned)\n"
                "        self._entries.move_to_end(key)\n"
                "        self.used_bytes = sum(e.size_bytes for e in self._entries.values())\n"
            ),
        },
        public_tests={
            "tests/test_public.py": (
                "import unittest\n"
                "from cache import TtlLruCache\n"
                "from eviction import CacheFullError\n\n"
                "class TestCachePublic(unittest.TestCase):\n"
                "    def test_ttl_boundary_and_get(self):\n"
                "        c = TtlLruCache(100)\n"
                "        c.set('a', 1, 40, now=10.0, ttl=5.0)\n"
                "        self.assertEqual(c.get('a', now=14.9), 1)\n"
                "        self.assertIsNone(c.get('a', now=15.0))\n"
                "        self.assertEqual(c.used_bytes, 0)\n\n"
                "    def test_pinned_survives_and_full_error(self):\n"
                "        c = TtlLruCache(100)\n"
                "        c.set('p', 'pin', 60, now=0.0, pinned=True)\n"
                "        c.set('u', 'tmp', 40, now=0.0)\n"
                "        c.set('n', 'new', 30, now=1.0)\n"
                "        self.assertEqual(c.get('p', now=1.0), 'pin')\n"
                "        self.assertIsNone(c.get('u', now=1.0))\n"
                "        with self.assertRaises(CacheFullError):\n"
                "            c.set('big', 'x', 50, now=1.0)\n"
            ),
        },
        holdout_tests={
            "test_holdout.py": (
                "import unittest\n"
                "from cache import TtlLruCache\n"
                "from eviction import CacheFullError\n\n"
                "class TestCacheHoldout(unittest.TestCase):\n"
                "    def test_expired_purged_before_live_unpinned(self):\n"
                "        c = TtlLruCache(100)\n"
                "        c.set('live_old', 'L', 50, now=0.0, ttl=100.0)\n"
                "        c.set('exp_new', 'E', 50, now=1.0, ttl=5.0)\n"
                "        c.set('fresh', 'F', 50, now=6.0, ttl=100.0)\n"
                "        self.assertEqual(c.get('live_old', now=6.0), 'L')\n"
                "        self.assertIsNone(c.get('exp_new', now=6.0))\n"
                "        self.assertEqual(c.used_bytes, 100)\n\n"
                "    def test_overwrite_same_key_budget_and_atomic_fail(self):\n"
                "        c = TtlLruCache(100)\n"
                "        c.set('k', 'v1', 80, now=0.0, pinned=True)\n"
                "        c.set('k', 'v2', 90, now=1.0, pinned=True)\n"
                "        self.assertEqual(c.get('k', now=1.0), 'v2')\n"
                "        self.assertEqual(c.used_bytes, 90)\n"
                "        with self.assertRaises(CacheFullError):\n"
                "            c.set('k', 'too_big', 120, now=2.0, pinned=True)\n"
                "        # Must preserve existing 'k' on failed overwrite!\n"
                "        self.assertEqual(c.get('k', now=2.0), 'v2')\n"
                "        self.assertEqual(c.used_bytes, 90)\n\n"
                "    def test_lru_order_and_expired_pinned_purged(self):\n"
                "        c = TtlLruCache(100)\n"
                "        c.set('p_exp', 'old', 60, now=0.0, ttl=2.0, pinned=True)\n"
                "        c.set('a', 'A', 40, now=0.0)\n"
                "        c.set('b', 'B', 60, now=2.0)\n"
                "        self.assertIsNone(c.get('p_exp', now=2.0))\n"
                "        self.assertEqual(c.get('a', now=2.0), 'A')\n"
                "        self.assertEqual(c.used_bytes, 100)\n"
            ),
        },
        reference_patch={
            "entry.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass\n"
                "class CacheEntry:\n"
                "    key: str\n"
                "    value: object\n"
                "    size_bytes: int\n"
                "    expires_at: float | None = None\n"
                "    pinned: bool = False\n\n"
                "    def is_expired(self, now: float) -> bool:\n"
                "        if self.expires_at is None:\n"
                "            return False\n"
                "        return now >= self.expires_at\n"
            ),
            "eviction.py": (
                "from collections import OrderedDict\n"
                "from entry import CacheEntry\n\n"
                "class CacheFullError(RuntimeError):\n"
                "    pass\n\n"
                "def evict_for_space(entries: OrderedDict[str, CacheEntry], needed_bytes: int, max_bytes: int, now: float) -> list[str]:\n"
                "    if needed_bytes > max_bytes:\n"
                "        raise CacheFullError('item exceeds cache capacity')\n"
                "    removed: list[str] = []\n"
                "    expired_keys = [k for k, e in entries.items() if e.is_expired(now)]\n"
                "    for k in expired_keys:\n"
                "        entries.pop(k, None)\n"
                "        removed.append(k)\n"
                "    used = sum(e.size_bytes for e in entries.values())\n"
                "    if used + needed_bytes <= max_bytes:\n"
                "        return removed\n"
                "    unpinned = [k for k, e in entries.items() if not e.pinned]\n"
                "    evictable_bytes = sum(entries[k].size_bytes for k in unpinned)\n"
                "    if used - evictable_bytes + needed_bytes > max_bytes:\n"
                "        raise CacheFullError('insufficient unpinned space')\n"
                "    for k in unpinned:\n"
                "        if used + needed_bytes <= max_bytes:\n"
                "            break\n"
                "        e = entries.pop(k)\n"
                "        used -= e.size_bytes\n"
                "        removed.append(k)\n"
                "    return removed\n"
            ),
            "cache.py": (
                "from collections import OrderedDict\n"
                "from entry import CacheEntry\n"
                "from eviction import CacheFullError, evict_for_space\n\n"
                "class TtlLruCache:\n"
                "    def __init__(self, max_bytes: int) -> None:\n"
                "        self.max_bytes = max_bytes\n"
                "        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()\n"
                "        self.used_bytes = 0\n\n"
                "    def get(self, key: str, now: float, default=None):\n"
                "        e = self._entries.get(key)\n"
                "        if e is None:\n"
                "            return default\n"
                "        if e.is_expired(now):\n"
                "            self._entries.pop(key, None)\n"
                "            self.used_bytes -= e.size_bytes\n"
                "            return default\n"
                "        self._entries.move_to_end(key)\n"
                "        return e.value\n\n"
                "    def set(self, key: str, value: object, size_bytes: int, now: float, ttl: float | None = None, pinned: bool = False) -> None:\n"
                "        if size_bytes > self.max_bytes:\n"
                "            raise CacheFullError('item exceeds cache capacity')\n"
                "        existing = self._entries.get(key)\n"
                "        effective_need = size_bytes - (existing.size_bytes if existing and not existing.is_expired(now) else 0)\n"
                "        effective_need = max(0, effective_need)\n"
                "        evict_for_space(self._entries, effective_need, self.max_bytes, now)\n"
                "        exp = None if ttl is None else now + ttl\n"
                "        self._entries[key] = CacheEntry(key=key, value=value, size_bytes=size_bytes, expires_at=exp, pinned=pinned)\n"
                "        self._entries.move_to_end(key)\n"
                "        self.used_bytes = sum(e.size_bytes for e in self._entries.values())\n"
            ),
        },
    ),
    # ------------------------------------------------------------------
    # 5. SemVer 2.0 prerelease + caret ranges + prerelease matching rule
    # ------------------------------------------------------------------
    MultiFileTask(
        task_id="semver_resolver",
        title="SemVer 2.0 numeric prerelease ordering, caret zero-major bounds, and prerelease filtering",
        issue_prompt=(
            "Fix all three defects in this multi-file SemVer 2.0 constraint resolver:\n"
            "1. `version.py`: `parse_version(s)` and `compare_versions(a, b)`: (a) build metadata after `'+'` MUST be "
            "ignored for equality and ordering; (b) prerelease identifiers after `'-'` split by `'.'` must compare "
            "numeric-only identifiers numerically (e.g. `alpha.2 < alpha.10`), numeric < non-numeric, and shorter "
            "prefix < longer when all preceding identifiers match; a version without prerelease > one with prerelease.\n"
            "2. `ranges.py`: `parse_caret(spec)` mishandles leading zeros: `^1.2.3` -> `[>=1.2.3, <2.0.0)`, "
            "`^0.2.3` -> `[>=0.2.3, <0.3.0)`, `^0.0.3` -> `[>=0.0.3, <0.0.4)`.\n"
            "3. `resolver.py`: `resolve_best(versions, spec)` must return the highest matching version string "
            "(or `None`). A prerelease candidate MUST NOT match a comparator range (space-separated AND of "
            "`>=`, `>`, `<=`, `<`, `=`, or `^` tokens) unless at least one comparator in the range has a "
            "prerelease tag AND shares the exact same `(major, minor, patch)` tuple as the candidate!"
        ),
        repo_files={
            "version.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class SemVer:\n"
                "    major: int\n"
                "    minor: int\n"
                "    patch: int\n"
                "    prerelease: tuple[str, ...] = ()\n"
                "    build: str = ''\n\n"
                "def parse_version(text: str) -> SemVer:\n"
                "    s = text.strip().lstrip('v')\n"
                "    build = ''\n"
                "    if '+' in s:\n"
                "        s, build = s.split('+', 1)\n"
                "    pre: tuple[str, ...] = ()\n"
                "    if '-' in s:\n"
                "        s, pre_s = s.split('-', 1)\n"
                "        pre = tuple(pre_s.split('.'))\n"
                "    parts = s.split('.')\n"
                "    return SemVer(int(parts[0]), int(parts[1]), int(parts[2]), pre, build)\n\n"
                "def compare_versions(a: SemVer, b: SemVer) -> int:\n"
                "    # BUG: includes build metadata and compares prerelease lexicographically!\n"
                "    ta = (a.major, a.minor, a.patch, a.prerelease, a.build)\n"
                "    tb = (b.major, b.minor, b.patch, b.prerelease, b.build)\n"
                "    return (ta > tb) - (ta < tb)\n"
            ),
            "ranges.py": (
                "from version import SemVer, parse_version\n\n"
                "def parse_caret(spec: str) -> list[tuple[str, SemVer]]:\n"
                "    v = parse_version(spec[1:])\n"
                "    # BUG: always bumps major even for 0.x.y and 0.0.x!\n"
                "    upper = SemVer(v.major + 1, 0, 0)\n"
                "    return [('>=', v), ('<', upper)]\n\n"
                "def parse_range(spec: str) -> list[tuple[str, SemVer]]:\n"
                "    comps: list[tuple[str, SemVer]] = []\n"
                "    for tok in spec.strip().split():\n"
                "        if tok.startswith('^'):\n"
                "            comps.extend(parse_caret(tok))\n"
                "        elif tok.startswith(('>=', '<=')):\n"
                "            comps.append((tok[:2], parse_version(tok[2:])))\n"
                "        elif tok.startswith(('>', '<', '=')):\n"
                "            comps.append((tok[:1], parse_version(tok[1:])))\n"
                "        else:\n"
                "            comps.append(('=', parse_version(tok)))\n"
                "    return comps\n"
            ),
            "resolver.py": (
                "from version import compare_versions, parse_version\n"
                "from ranges import parse_range\n\n"
                "def _sat(v, op, target) -> bool:\n"
                "    c = compare_versions(v, target)\n"
                "    return {'=': c == 0, '>': c > 0, '>=': c >= 0, '<': c < 0, '<=': c <= 0}[op]\n\n"
                "def resolve_best(versions: list[str], spec: str) -> str | None:\n"
                "    comps = parse_range(spec)\n"
                "    # BUG: lets prerelease versions match ranges without matching-tuple prerelease comparator\n"
                "    matches = []\n"
                "    for raw in versions:\n"
                "        v = parse_version(raw)\n"
                "        if all(_sat(v, op, t) for op, t in comps):\n"
                "            matches.append((v, raw))\n"
                "    if not matches:\n"
                "        return None\n"
                "    best = matches[0]\n"
                "    for cand in matches[1:]:\n"
                "        if compare_versions(cand[0], best[0]) > 0:\n"
                "            best = cand\n"
                "    return best[1]\n"
            ),
        },
        public_tests={
            "tests/test_public.py": (
                "import unittest\n"
                "from version import parse_version, compare_versions\n"
                "from resolver import resolve_best\n\n"
                "class TestSemVerPublic(unittest.TestCase):\n"
                "    def test_pre_and_build(self):\n"
                "        self.assertLess(compare_versions(parse_version('1.0.0-alpha.2'), parse_version('1.0.0-alpha.10')), 0)\n"
                "        self.assertEqual(compare_versions(parse_version('1.0.0+b1'), parse_version('1.0.0+b2')), 0)\n\n"
                "    def test_caret_zero_minor(self):\n"
                "        self.assertEqual(resolve_best(['0.2.3', '0.2.9', '0.3.0'], '^0.2.3'), '0.2.9')\n"
                "        self.assertEqual(resolve_best(['0.0.3', '0.0.4'], '^0.0.3'), '0.0.3')\n\n"
                "    def test_prerelease_excluded(self):\n"
                "        self.assertEqual(resolve_best(['1.2.3', '1.3.0-alpha.1'], '^1.2.0'), '1.2.3')\n"
            ),
        },
        holdout_tests={
            "test_holdout.py": (
                "import unittest\n"
                "from version import parse_version, compare_versions\n"
                "from resolver import resolve_best\n\n"
                "class TestSemVerHoldout(unittest.TestCase):\n"
                "    def test_full_semver_precedence(self):\n"
                "        ordered = [\n"
                "            '1.0.0-alpha', '1.0.0-alpha.1', '1.0.0-alpha.beta',\n"
                "            '1.0.0-beta', '1.0.0-beta.2', '1.0.0-beta.11',\n"
                "            '1.0.0-rc.1', '1.0.0'\n"
                "        ]\n"
                "        for i in range(len(ordered) - 1):\n"
                "            self.assertLess(compare_versions(parse_version(ordered[i]), parse_version(ordered[i + 1])), 0)\n"
                "        self.assertLess(compare_versions(parse_version('1.0.0-1'), parse_version('1.0.0-alpha')), 0)\n\n"
                "    def test_prerelease_tuple_gate(self):\n"
                "        self.assertIsNone(resolve_best(['1.3.0-alpha.1'], '>=1.2.3-alpha.1 <2.0.0'))\n"
                "        self.assertEqual(resolve_best(['1.2.3-alpha.1', '1.2.3-alpha.2', '1.3.0-alpha.1'], '>=1.2.3-alpha.1 <2.0.0'), '1.2.3-alpha.2')\n"
                "        self.assertEqual(resolve_best(['0.0.3-alpha.1', '0.0.3-alpha.2', '0.0.4-alpha.1'], '^0.0.3-alpha.1'), '0.0.3-alpha.2')\n"
                "        self.assertEqual(resolve_best(['1.2.3+build.9', '1.2.4'], '^1.2.3'), '1.2.4')\n"
            ),
        },
        reference_patch={
            "version.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class SemVer:\n"
                "    major: int\n"
                "    minor: int\n"
                "    patch: int\n"
                "    prerelease: tuple[str, ...] = ()\n"
                "    build: str = ''\n\n"
                "def parse_version(text: str) -> SemVer:\n"
                "    s = text.strip().lstrip('v')\n"
                "    build = ''\n"
                "    if '+' in s:\n"
                "        s, build = s.split('+', 1)\n"
                "    pre: tuple[str, ...] = ()\n"
                "    if '-' in s:\n"
                "        s, pre_s = s.split('-', 1)\n"
                "        pre = tuple(pre_s.split('.'))\n"
                "    parts = s.split('.')\n"
                "    return SemVer(int(parts[0]), int(parts[1]), int(parts[2]), pre, build)\n\n"
                "def _cmp_pre(pa: tuple[str, ...], pb: tuple[str, ...]) -> int:\n"
                "    if not pa and not pb:\n"
                "        return 0\n"
                "    if not pa:\n"
                "        return 1\n"
                "    if not pb:\n"
                "        return -1\n"
                "    for xa, xb in zip(pa, pb):\n"
                "        if xa == xb:\n"
                "            continue\n"
                "        na, nb = xa.isdigit(), xb.isdigit()\n"
                "        if na and nb:\n"
                "            return (int(xa) > int(xb)) - (int(xa) < int(xb))\n"
                "        if na != nb:\n"
                "            return -1 if na else 1\n"
                "        return (xa > xb) - (xa < xb)\n"
                "    return (len(pa) > len(pb)) - (len(pa) < len(pb))\n\n"
                "def compare_versions(a: SemVer, b: SemVer) -> int:\n"
                "    ca = (a.major, a.minor, a.patch)\n"
                "    cb = (b.major, b.minor, b.patch)\n"
                "    if ca != cb:\n"
                "        return (ca > cb) - (ca < cb)\n"
                "    return _cmp_pre(a.prerelease, b.prerelease)\n"
            ),
            "ranges.py": (
                "from version import SemVer, parse_version\n\n"
                "def parse_caret(spec: str) -> list[tuple[str, SemVer]]:\n"
                "    v = parse_version(spec[1:])\n"
                "    if v.major > 0:\n"
                "        upper = SemVer(v.major + 1, 0, 0)\n"
                "    elif v.minor > 0:\n"
                "        upper = SemVer(0, v.minor + 1, 0)\n"
                "    else:\n"
                "        upper = SemVer(0, 0, v.patch + 1)\n"
                "    return [('>=', v), ('<', upper)]\n\n"
                "def parse_range(spec: str) -> list[tuple[str, SemVer]]:\n"
                "    comps: list[tuple[str, SemVer]] = []\n"
                "    for tok in spec.strip().split():\n"
                "        if tok.startswith('^'):\n"
                "            comps.extend(parse_caret(tok))\n"
                "        elif tok.startswith(('>=', '<=')):\n"
                "            comps.append((tok[:2], parse_version(tok[2:])))\n"
                "        elif tok.startswith(('>', '<', '=')):\n"
                "            comps.append((tok[:1], parse_version(tok[1:])))\n"
                "        else:\n"
                "            comps.append(('=', parse_version(tok)))\n"
                "    return comps\n"
            ),
            "resolver.py": (
                "from version import compare_versions, parse_version\n"
                "from ranges import parse_range\n\n"
                "def _sat(v, op, target) -> bool:\n"
                "    c = compare_versions(v, target)\n"
                "    return {'=': c == 0, '>': c > 0, '>=': c >= 0, '<': c < 0, '<=': c <= 0}[op]\n\n"
                "def resolve_best(versions: list[str], spec: str) -> str | None:\n"
                "    comps = parse_range(spec)\n"
                "    pre_tuples = {(t.major, t.minor, t.patch) for _op, t in comps if t.prerelease}\n"
                "    matches = []\n"
                "    for raw in versions:\n"
                "        v = parse_version(raw)\n"
                "        if v.prerelease and (v.major, v.minor, v.patch) not in pre_tuples:\n"
                "            continue\n"
                "        if all(_sat(v, op, t) for op, t in comps):\n"
                "            matches.append((v, raw))\n"
                "    if not matches:\n"
                "        return None\n"
                "    best = matches[0]\n"
                "    for cand in matches[1:]:\n"
                "        if compare_versions(cand[0], best[0]) > 0:\n"
                "            best = cand\n"
                "    return best[1]\n"
            ),
        },
    ),
    # ------------------------------------------------------------------
    # 6. DAG retry & diamond skip propagation engine
    # ------------------------------------------------------------------
    MultiFileTask(
        task_id="dag_retry_engine",
        title="DAG retry count bounds, permanent-error classification, and diamond skip isolation",
        issue_prompt=(
            "Fix all three defects in this multi-file DAG workflow runner:\n"
            "1. `status.py`: `should_retry(exc, attempts_done, max_retries)`: (a) permanent errors "
            "(`ValueError`, `PermissionError`, `KeyError`) must NEVER be retried; (b) off-by-one bug: "
            "`max_retries=2` means at most `1 + 2 = 3` total attempts (`attempts_done <= max_retries` allows retry "
            "only when `attempts_done < 1 + max_retries`). Return `bool`.\n"
            "2. `graph.py`: `transitive_dependents(node_id, deps)` computes nodes that depend transitively on "
            "`node_id` (where `deps[node] = list[upstream_dep]`). Currently returns ALL unrelated nodes too! "
            "Never include `node_id` itself or independent sibling branches.\n"
            "3. `runner.py`: `run_dag(deps, handlers, max_retries=1)` must execute ready nodes in deterministic "
            "lexicographic order of node_id, retry only retryable exceptions up to `1 + max_retries` attempts, "
            "mark a permanently failed node `'failed'` and ONLY its transitive downstream dependents `'skipped'` "
            "(leaving independent siblings and already-succeeded upstream branches intact!), and return "
            "`{'status': dict[str, str], 'attempts': dict[str, int], 'order': list[str]}` (where `order` lists "
            "every executed attempt's node_id in execution order)."
        ),
        repo_files={
            "status.py": (
                "PERMANENT_ERRORS = (ValueError, PermissionError, KeyError)\n\n"
                "def should_retry(exc: Exception, attempts_done: int, max_retries: int) -> bool:\n"
                "    # BUG: ignores permanent errors and off-by-one allows 2 + max_retries attempts\n"
                "    return attempts_done <= max_retries + 1\n"
            ),
            "graph.py": (
                "def transitive_dependents(node_id: str, deps: dict[str, list[str]]) -> set[str]:\n"
                "    # BUG: marks all other nodes instead of transitive downstream dependents only\n"
                "    return {k for k in deps if k != node_id}\n"
            ),
            "runner.py": (
                "from status import should_retry\n"
                "from graph import transitive_dependents\n\n"
                "def run_dag(deps: dict[str, list[str]], handlers: dict, max_retries: int = 1) -> dict:\n"
                "    status: dict[str, str] = {}\n"
                "    attempts: dict[str, int] = {k: 0 for k in deps}\n"
                "    order: list[str] = []\n"
                "    pending = set(deps.keys())\n"
                "    while pending:\n"
                "        # BUG: ignores failed deps on diamond merge and skips non-deterministically\n"
                "        ready = [n for n in pending if all(d in status for d in deps[n])]\n"
                "        if not ready:\n"
                "            for n in sorted(pending):\n"
                "                status[n] = 'skipped'\n"
                "            break\n"
                "        nid = ready[0]\n"
                "        pending.discard(nid)\n"
                "        while True:\n"
                "            attempts[nid] += 1\n"
                "            order.append(nid)\n"
                "            try:\n"
                "                handlers[nid]()\n"
                "                status[nid] = 'ok'\n"
                "                break\n"
                "            except Exception as exc:\n"
                "                if should_retry(exc, attempts[nid], max_retries):\n"
                "                    continue\n"
                "                status[nid] = 'failed'\n"
                "                for s in transitive_dependents(nid, deps):\n"
                "                    if s in pending:\n"
                "                        pending.discard(s)\n"
                "                        status[s] = 'skipped'\n"
                "                break\n"
                "    return {'status': status, 'attempts': attempts, 'order': order}\n"
            ),
        },
        public_tests={
            "tests/test_public.py": (
                "import unittest\n"
                "from status import should_retry\n"
                "from graph import transitive_dependents\n"
                "from runner import run_dag\n\n"
                "class TestDagPublic(unittest.TestCase):\n"
                "    def test_retry_policy(self):\n"
                "        self.assertFalse(should_retry(ValueError('bad'), 1, 2))\n"
                "        self.assertTrue(should_retry(RuntimeError('tmp'), 1, 2))\n"
                "        self.assertFalse(should_retry(RuntimeError('tmp'), 3, 2))\n\n"
                "    def test_diamond_and_sibling(self):\n"
                "        deps = {'a': [], 'b': ['a'], 'c': ['a'], 'd': ['b', 'c'], 'sib': []}\n"
                "        self.assertEqual(transitive_dependents('b', deps), {'d'})\n"
                "        def fail_b():\n"
                "            raise ValueError('perm')\n"
                "        res = run_dag(deps, {'a': lambda: None, 'b': fail_b, 'c': lambda: None, 'd': lambda: None, 'sib': lambda: None}, max_retries=2)\n"
                "        self.assertEqual(res['status'], {'a': 'ok', 'b': 'failed', 'c': 'ok', 'd': 'skipped', 'sib': 'ok'})\n"
                "        self.assertEqual(res['attempts']['b'], 1)\n"
            ),
        },
        holdout_tests={
            "test_holdout.py": (
                "import unittest\n"
                "from status import should_retry\n"
                "from runner import run_dag\n\n"
                "class TestDagHoldout(unittest.TestCase):\n"
                "    def test_transient_retry_exact_count_and_recovery(self):\n"
                "        calls = {'x': 0, 'y': 0}\n"
                "        def flaky_x():\n"
                "            calls['x'] += 1\n"
                "            if calls['x'] < 3:\n"
                "                raise RuntimeError('transient')\n"
                "        def always_y():\n"
                "            calls['y'] += 1\n"
                "            raise TimeoutError('down')\n"
                "        deps = {'b_ok': [], 'a_ok': [], 'x': ['a_ok'], 'y': ['b_ok'], 'z': ['y']}\n"
                "        res = run_dag(\n"
                "            deps,\n"
                "            {'a_ok': lambda: None, 'b_ok': lambda: None, 'x': flaky_x, 'y': always_y, 'z': lambda: None},\n"
                "            max_retries=2,\n"
                "        )\n"
                "        self.assertEqual(res['status'], {'a_ok': 'ok', 'b_ok': 'ok', 'x': 'ok', 'y': 'failed', 'z': 'skipped'})\n"
                "        self.assertEqual(res['attempts']['x'], 3)\n"
                "        self.assertEqual(res['attempts']['y'], 3)\n"
                "        self.assertEqual(res['attempts']['z'], 0)\n"
                "        self.assertEqual(res['order'][:2], ['a_ok', 'b_ok'])\n"
                "        self.assertFalse(should_retry(PermissionError('no'), 1, 5))\n"
                "        self.assertFalse(should_retry(KeyError('missing'), 1, 5))\n"
            ),
        },
        reference_patch={
            "status.py": (
                "PERMANENT_ERRORS = (ValueError, PermissionError, KeyError)\n\n"
                "def should_retry(exc: Exception, attempts_done: int, max_retries: int) -> bool:\n"
                "    if isinstance(exc, PERMANENT_ERRORS):\n"
                "        return False\n"
                "    return attempts_done < (1 + max(0, max_retries))\n"
            ),
            "graph.py": (
                "from collections import defaultdict, deque\n\n"
                "def transitive_dependents(node_id: str, deps: dict[str, list[str]]) -> set[str]:\n"
                "    children: dict[str, list[str]] = defaultdict(list)\n"
                "    for n, upstreams in deps.items():\n"
                "        for u in upstreams:\n"
                "            children[u].append(n)\n"
                "    visited: set[str] = set()\n"
                "    q = deque(children.get(node_id, ()))\n"
                "    while q:\n"
                "        cur = q.popleft()\n"
                "        if cur in visited or cur == node_id:\n"
                "            continue\n"
                "        visited.add(cur)\n"
                "        for nxt in children.get(cur, ()):\n"
                "            if nxt not in visited:\n"
                "                q.append(nxt)\n"
                "    return visited\n"
            ),
            "runner.py": (
                "from status import should_retry\n"
                "from graph import transitive_dependents\n\n"
                "def run_dag(deps: dict[str, list[str]], handlers: dict, max_retries: int = 1) -> dict:\n"
                "    status: dict[str, str] = {}\n"
                "    attempts: dict[str, int] = {k: 0 for k in deps}\n"
                "    order: list[str] = []\n"
                "    pending = set(deps.keys())\n"
                "    while pending:\n"
                "        ready = sorted(n for n in pending if all(status.get(d) == 'ok' for d in deps[n]))\n"
                "        if not ready:\n"
                "            for n in sorted(pending):\n"
                "                status[n] = 'skipped'\n"
                "            break\n"
                "        nid = ready[0]\n"
                "        pending.discard(nid)\n"
                "        while True:\n"
                "            attempts[nid] += 1\n"
                "            order.append(nid)\n"
                "            try:\n"
                "                handlers[nid]()\n"
                "                status[nid] = 'ok'\n"
                "                break\n"
                "            except Exception as exc:\n"
                "                if should_retry(exc, attempts[nid], max_retries):\n"
                "                    continue\n"
                "                status[nid] = 'failed'\n"
                "                for s in transitive_dependents(nid, deps):\n"
                "                    if s in pending:\n"
                "                        pending.discard(s)\n"
                "                        status[s] = 'skipped'\n"
                "                break\n"
                "    return {'status': status, 'attempts': attempts, 'order': order}\n"
            ),
        },
    ),
]

TASK_BY_ID: dict[str, MultiFileTask] = {t.task_id: t for t in TASKS}


def write_task_repo(task: MultiFileTask, root_dir: Path, *, include_public_tests: bool = True) -> None:
    """Write the buggy repository (+ optional public tests, NEVER holdout tests)."""
    for rel, content in task.repo_files.items():
        dest = root_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    if include_public_tests:
        for rel, content in task.public_tests.items():
            dest = root_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")


def run_unittest_suite(work_dir: Path, test_files: dict[str, str], *, timeout_s: float = 10.0) -> tuple[bool, str]:
    """Run an isolated unittest suite against `work_dir` in a real Python subprocess.

    Copies `work_dir` into a clean temp dir alongside `test_files` so neither the
    workspace nor the overlay is mutated by test imports / __pycache__ / side effects.
    """
    with tempfile.TemporaryDirectory(prefix="strata_ut_") as td:
        tmp = Path(td)
        for src in work_dir.rglob("*"):
            if src.is_dir() or "__pycache__" in src.parts:
                continue
            rel = src.relative_to(work_dir)
            dest = tmp / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.read_bytes())
        # Inject requested test files (overwriting matching paths if needed)
        test_targets: list[str] = []
        for rel, content in test_files.items():
            dest = tmp / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
            test_targets.append(rel.replace("/", ".").removesuffix(".py"))
        cmd = [sys.executable, "-m", "unittest", *sorted(test_targets)]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT after {timeout_s}s"
        combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode == 0, combined[-1200:]


if __name__ == "__main__":
    # Sanity self-check: every task fails public+holdout before patch and passes after reference_patch.
    ok_all = True
    for task in TASKS:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write_task_repo(task, root, include_public_tests=True)
            pub_before, _ = run_unittest_suite(root, task.public_tests)
            hold_before, _ = run_unittest_suite(root, task.holdout_tests)
            for rel, content in task.reference_patch.items():
                (root / rel).write_text(content, encoding="utf-8")
            pub_after, msg_p = run_unittest_suite(root, task.public_tests)
            hold_after, msg_h = run_unittest_suite(root, task.holdout_tests)
            print(
                f"{task.task_id}: before=(pub={pub_before}, hold={hold_before}) "
                f"after=(pub={pub_after}, hold={hold_after})"
            )
            if pub_before or hold_before or not pub_after or not hold_after:
                ok_all = False
                print("  PUB_ERR:", msg_p)
                print("  HOLD_ERR:", msg_h)
    sys.exit(0 if ok_all else 1)
