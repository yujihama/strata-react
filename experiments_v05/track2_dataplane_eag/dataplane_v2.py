"""STRATA-ReAct v0.5 Data-Plane v2 & Generalized EAG Executor prototype.

Phase-1 prototype living strictly inside ``experiments_v05/track2_dataplane_eag/``.
Zero changes to ``src/``, ``tests/``, ``benchmarks/``, or ``KernelABI`` (2,162 B,
sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf).

Additions over v0.4:
1. ``dp.aggregate`` v2: adds ``min``, ``max``, ``mean``/``avg``, ``median``/``p50``,
   ``p95``, ``p99``, ``stats``, plus optional ``group_by`` and ``where``.
2. ``dp.top_k`` & ``dp.sort_by``: zero-token ranking and ordering over dicts/rows/scalars.
3. ``dp.compute``: AST-whitelisted, zero-``eval`` arithmetic/logical evaluator with
   strict anti-DoS and anti-sandbox-escape guards.
4. ``dp.render_template``: provenance-checked ``{{var}}`` template renderer with zero
   ``str.format`` attribute gadgets.
5. Generalized dotted JSON-path ``$ref`` resolution (``$n1.max_p99``,
   ``$h1.totals.net_cents``, ``$h1.rows[0].amount``) parsing JSON/JSONL strings
   safely while ignoring currency literals (``$15000``, ``$12.50``).
6. Auto-fuzzy field key suggestions strictly capped at ``< 200`` UTF-8 bytes.
"""

from __future__ import annotations

import ast
import asyncio
import contextvars
import difflib
import inspect
import json
import math
import operator
import re
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from strata_react.eag import (
    _INTERNAL_ARG_KEYS,
    _coerce_guard,
    _evaluate_guard,
    _format_inlined_payload,
    _build_inline_digest,
    _attr_from_payload,
    EAGExecutor,
)
from strata_react.handles import (
    HandleStore,
    _as_numeric,
    _extract_path,
    _get_nested,
    _hashable_key,
    _matches_condition,
    _parse_json_or_jsonl,
    _to_lines,
    _tokenize_path,
    looks_like_error,
)
from strata_react.types import (
    EAGExecutionReport,
    EAGNode,
    EAGPlan,
    EpistemicGuard,
    HandleDigest,
)

# ---------------------------------------------------------------------------
# Constants & Regexes
# ---------------------------------------------------------------------------

MAX_DIAG_BYTES = 199  # strictly < 200 bytes UTF-8
MAX_EXPR_CHARS = 2000
MAX_AST_NODES = 256
MAX_POW_EXPONENT = 1000
MAX_SUM_ITEMS = 100_000
_EMBEDDED_SCALAR_MAX_CHARS = 240

_META_ATTRS_STRICT = frozenset({"preview", "uri", "handle_id", "raw", "data"})
_META_ATTRS_FALLBACK = frozenset({"text", "items"})

# Requires [A-Za-z_] immediately after '$' so currency literals ($15000, $12.50) NEVER match.
_REF_PATH_RE = re.compile(
    r"^\$([A-Za-z_][A-Za-z0-9_-]*)((?:\.[A-Za-z0-9_-]+|\[\d+\]|\[\*\])+)?$"
)
_EMBEDDED_REF_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_\\$])\$([A-Za-z_][A-Za-z0-9_-]*)((?:\.[A-Za-z0-9_-]+|\[\d+\]|\[\*\])+)?(?![A-Za-z0-9_])"
)
_TEMPLATE_PLACEHOLDER_RE = re.compile(r"\{\{([^{}]+)\}\}")
_VALID_VAR_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*$")

_DIAGNOSTIC_DP_OPS_V2 = frozenset(
    {
        "dp.filter_lines",
        "dp.json_select",
        "dp.regex_extract",
        "dp.aggregate",
        "dp.top_k",
        "dp.sort_by",
        "dp.compute",
        "dp.render_template",
    }
)

_ACTIVE_DIAG_SINK: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "_strata_v05_dp_diag_sink",
    default=None,
)

# ---------------------------------------------------------------------------
# Byte-bounded Fuzzy Key Diagnostics (<200B UTF-8)
# ---------------------------------------------------------------------------


def clamp_utf8_bytes(text: str, max_bytes: int = MAX_DIAG_BYTES) -> str:
    """Truncate *text* deterministically so ``len(out.encode('utf-8')) <= max_bytes``."""
    clean = " ".join(text.split())
    raw = clean.encode("utf-8")
    if len(raw) <= max_bytes:
        return clean
    suffix = "..."
    budget = max(0, max_bytes - len(suffix))
    clipped = raw[:budget].decode("utf-8", errors="ignore").rstrip()
    out = f"{clipped}{suffix}" if clipped else suffix[:max_bytes]
    while len(out.encode("utf-8")) > max_bytes and out:
        if clipped:
            clipped = clipped[:-1].rstrip()
            out = f"{clipped}{suffix}" if clipped else suffix[:max_bytes]
        else:
            out = out[:-1]
    return out


def _collect_available_keys(data: Any, *, max_depth: int = 2, max_keys: int = 40) -> list[str]:
    """Collect representative top-level and nested dotted keys from JSON-like payloads."""
    keys: list[str] = []
    seen: set[str] = set()

    def _visit(obj: Any, prefix: str, depth: int) -> None:
        if len(keys) >= max_keys or depth > max_depth:
            return
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                sk = str(k)
                if sk.startswith("__"):
                    continue
                full = f"{prefix}.{sk}" if prefix else sk
                if full not in seen:
                    seen.add(full)
                    keys.append(full)
                    if len(keys) >= max_keys:
                        return
                if depth < max_depth and isinstance(v, Mapping):
                    _visit(v, full, depth + 1)
        elif isinstance(obj, list):
            for item in obj[:15]:
                if isinstance(item, Mapping):
                    _visit(item, prefix, depth)
                if len(keys) >= max_keys:
                    return

    _visit(data, "", 1)
    return keys


def _norm_key_token(k: str) -> str:
    return re.sub(r"[^a-z0-9]", "", k.lower())


def suggest_similar_keys(
    target_key: str,
    available_keys: Sequence[str],
    *,
    max_suggestions: int = 3,
    cutoff: float = 0.5,
) -> list[str]:
    """Suggest closest keys using exact-normalized + difflib similarity."""
    if not target_key or not available_keys:
        return []
    uniq = list(dict.fromkeys(str(k) for k in available_keys if k))
    if not uniq:
        return []

    target_norm = _norm_key_token(target_key)
    target_leaf = target_key.split(".")[-1]
    target_leaf_norm = _norm_key_token(target_leaf)

    ranked: list[str] = []

    def _add(cand: str) -> None:
        if cand not in ranked and cand != target_key:
            ranked.append(cand)

    # 1. Normalized exact match (e.g. p99ms -> p99_ms, amountUSD -> amount_usd)
    for k in uniq:
        kn = _norm_key_token(k)
        kln = _norm_key_token(k.split(".")[-1])
        if target_norm and (kn == target_norm or (target_leaf_norm and kln == target_leaf_norm)):
            _add(k)

    # 2. Substring/prefix affinity (e.g. "amount" -> "amount_usd", "net" -> "totals.net_cents")
    if target_leaf_norm and len(target_leaf_norm) >= 3:
        for k in uniq:
            kln = _norm_key_token(k.split(".")[-1])
            if target_leaf_norm in kln or kln in target_leaf_norm:
                _add(k)

    # 3. difflib sequence ratio on full key and leaf key
    for k in difflib.get_close_matches(target_key, uniq, n=max_suggestions, cutoff=cutoff):
        _add(k)
    leaf_matches = difflib.get_close_matches(
        target_leaf.lower(),
        [k.split(".")[-1].lower() for k in uniq],
        n=max_suggestions,
        cutoff=cutoff,
    )
    if leaf_matches:
        leaf_set = set(leaf_matches)
        for k in uniq:
            if k.split(".")[-1].lower() in leaf_set:
                _add(k)

    return ranked[:max_suggestions]


def format_fuzzy_key_hint(
    missing_key: str,
    available_keys: Sequence[str],
    *,
    context: str = "",
) -> str:
    """Format a strictly ``< 200``-byte UTF-8 diagnostic with fuzzy key suggestions."""
    suggestions = suggest_similar_keys(missing_key, available_keys)
    prefix = f"[{context}] " if context else ""
    if suggestions:
        msg = f"{prefix}Key '{missing_key}' missing; did you mean: {', '.join(suggestions)}?"
    else:
        shown = ", ".join(list(dict.fromkeys(available_keys))[:5]) or "(none)"
        msg = f"{prefix}Key '{missing_key}' missing; keys: {shown}"
    return clamp_utf8_bytes(msg, MAX_DIAG_BYTES)


def _emit_diag(msg: str, fallback_list: list[str] | None = None) -> None:
    clamped = clamp_utf8_bytes(msg, MAX_DIAG_BYTES)
    sink = _ACTIVE_DIAG_SINK.get()
    if sink is not None:
        if clamped not in sink:
            sink.append(clamped)
    if fallback_list is not None and clamped not in fallback_list:
        fallback_list.append(clamped)


# ---------------------------------------------------------------------------
# Numeric & Percentile Helpers
# ---------------------------------------------------------------------------


def _percentile_type7(sorted_vals: list[float], pct: float) -> float:
    """Standard linear-interpolated Type-7 percentile (matches numpy.percentile)."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute percentile of empty sequence")
    if n == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _clean_num(val: float, all_int: bool) -> int | float:
    if all_int and float(val).is_integer():
        return int(val)
    return round(val, 6)


def _extract_numeric_series(values: Sequence[Any]) -> tuple[list[float], bool]:
    nums: list[float] = []
    all_int = True
    for v in values:
        num = _as_numeric(v)
        if num is None or not math.isfinite(num):
            continue
        if isinstance(v, float) or (isinstance(v, str) and ("." in v or "e" in v.lower())):
            all_int = False
        nums.append(num)
    return nums, all_int


def _compute_agg_op(op: str, values: list[Any]) -> Any:
    op_norm = op.strip().lower()
    if op_norm == "count":
        return len(values)

    if op_norm == "unique":
        unique_vals: list[Any] = []
        seen: set[Any] = set()
        for v in values:
            key = _hashable_key(v)
            if key not in seen:
                seen.add(key)
                unique_vals.append(v)
        return unique_vals

    if op_norm == "group_count":
        counts: Counter[str] = Counter()
        for v in values:
            label = (
                v
                if isinstance(v, str)
                else json.dumps(v, sort_keys=True, ensure_ascii=False, default=str)
            )
            counts[label] += 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    if op_norm in {"sum", "min", "max", "mean", "avg", "median", "p50", "p95", "p99", "stats"}:
        nums, all_int = _extract_numeric_series(values)
        if op_norm == "sum":
            total = sum(nums)
            return int(total) if all_int and float(total).is_integer() else round(total, 6)
        if not nums:
            return (
                {
                    "count": 0,
                    "min": None,
                    "max": None,
                    "sum": 0,
                    "mean": None,
                    "p50": None,
                    "p95": None,
                    "p99": None,
                }
                if op_norm == "stats"
                else None
            )
        s_nums = sorted(nums)
        if op_norm == "min":
            return _clean_num(s_nums[0], all_int)
        if op_norm == "max":
            return _clean_num(s_nums[-1], all_int)
        if op_norm in {"mean", "avg"}:
            return round(sum(s_nums) / len(s_nums), 6)
        if op_norm in {"median", "p50"}:
            return _clean_num(_percentile_type7(s_nums, 50.0), all_int)
        if op_norm == "p95":
            return round(_percentile_type7(s_nums, 95.0), 6)
        if op_norm == "p99":
            return round(_percentile_type7(s_nums, 99.0), 6)
        if op_norm == "stats":
            total = sum(s_nums)
            return {
                "count": len(s_nums),
                "min": _clean_num(s_nums[0], all_int),
                "max": _clean_num(s_nums[-1], all_int),
                "sum": int(total) if all_int and float(total).is_integer() else round(total, 6),
                "mean": round(total / len(s_nums), 6),
                "p50": _clean_num(_percentile_type7(s_nums, 50.0), all_int),
                "p95": round(_percentile_type7(s_nums, 95.0), 6),
                "p99": round(_percentile_type7(s_nums, 99.0), 6),
            }

    raise ValueError(
        f"Unsupported dp.aggregate op {op!r}; expected one of: "
        "count, sum, unique, group_count, min, max, mean, avg, median, p50, p95, p99, stats"
    )


def _sort_key_tuple(val: Any) -> tuple[int, Any]:
    """Type-safe sort key placing None last and comparing numeric strings numerically."""
    if val is None:
        return (2, "")
    num = _as_numeric(val)
    if num is not None and math.isfinite(num):
        return (0, num)
    if isinstance(val, bool):
        return (0, int(val))
    return (1, str(val))


def _filter_rows_with_diag(
    data: Any,
    where: Mapping[str, Any] | None,
    *,
    op_name: str,
) -> Any:
    if not where:
        return data
    avail_keys = _collect_available_keys(data)
    if isinstance(data, list):
        dict_rows = [r for r in data if isinstance(r, Mapping)]
        if dict_rows:
            for k in where.keys():
                if not any(_get_nested(r, k)[0] for r in dict_rows[:200]):
                    _emit_diag(format_fuzzy_key_hint(k, avail_keys, context=op_name))
        filtered = []
        for row in data:
            if not isinstance(row, Mapping):
                continue
            ok = True
            for k, cond in where.items():
                exists, val = _get_nested(row, k)
                if not exists or not _matches_condition(val, cond):
                    ok = False
                    break
            if ok:
                filtered.append(row)
        return filtered
    if isinstance(data, Mapping):
        for k in where.keys():
            if not _get_nested(data, k)[0]:
                _emit_diag(format_fuzzy_key_hint(k, avail_keys, context=op_name))
        ok = True
        for k, cond in where.items():
            exists, val = _get_nested(data, k)
            if not exists or not _matches_condition(val, cond):
                ok = False
                break
        return data if ok else {}
    return []


# ---------------------------------------------------------------------------
# Safe AST-Whitelisted Zero-Eval Expression Evaluator
# ---------------------------------------------------------------------------

_SAFE_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}
_SAFE_CMPOPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def _safe_sum(iterable: Any, start: Any = 0) -> Any:
    if not isinstance(iterable, (list, tuple)):
        raise ValueError("sum() only accepts list or tuple")
    if len(iterable) > MAX_SUM_ITEMS:
        raise ValueError(f"sum() input exceeds limit of {MAX_SUM_ITEMS}")
    return sum(iterable, start)


def _safe_round(number: Any, ndigits: int | None = None) -> Any:
    if not isinstance(number, (int, float)) or isinstance(number, bool):
        raise ValueError("round() requires numeric value")
    if ndigits is None:
        return round(number)
    if not isinstance(ndigits, int) or isinstance(ndigits, bool):
        raise ValueError("round() ndigits must be int")
    return round(number, ndigits)


_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": _safe_round,
    "min": min,
    "max": max,
    "sum": _safe_sum,
    "len": len,
    "int": int,
    "float": float,
    "floor": math.floor,
    "ceil": math.ceil,
}


def _is_real_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def safe_ast_eval(expr: str, variables: Mapping[str, Any] | None = None) -> Any:
    """Evaluate *expr* strictly over whitelisted AST nodes (zero ``eval``/``exec``)."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("dp.compute expr must be a non-empty string")
    if len(expr) > MAX_EXPR_CHARS:
        raise ValueError(f"dp.compute expr exceeds max length {MAX_EXPR_CHARS}")

    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise ValueError(f"Expression AST exceeds max node count {MAX_AST_NODES}")

    env = dict(variables or {})

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)

        if isinstance(node, ast.Constant):
            val = node.value
            if val is None or isinstance(val, (int, float, bool, str)):
                return val
            raise ValueError(f"Disallowed constant type: {type(val).__name__}")

        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise ValueError(f"Forbidden identifier: {node.id!r}")
            if node.id in env:
                return env[node.id]
            avail = list(env.keys())
            raise KeyError(format_fuzzy_key_hint(node.id, avail, context="dp.compute"))

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            fn = _SAFE_BINOPS.get(op_type)
            if fn is None:
                raise ValueError(f"Disallowed binary operator: {op_type.__name__}")
            left = _eval(node.left)
            right = _eval(node.right)
            if op_type is ast.Add and isinstance(left, str) and isinstance(right, str):
                if len(left) + len(right) > 4096:
                    raise ValueError("String concatenation exceeds 4096 chars")
                return left + right
            if not (_is_real_number(left) and _is_real_number(right)):
                raise ValueError(
                    f"Binary operator {op_type.__name__} requires numeric operands, "
                    f"got {type(left).__name__} and {type(right).__name__}"
                )
            if op_type is ast.Pow:
                if abs(right) > MAX_POW_EXPONENT:
                    raise ValueError(f"Exponent {right} exceeds safety limit {MAX_POW_EXPONENT}")
                if abs(left) > 1e12 and right > 10:
                    raise ValueError("Power base/exponent too large")
            if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
                raise ZeroDivisionError("Division by zero in dp.compute")
            res = fn(left, right)
            if isinstance(res, float) and not math.isfinite(res):
                raise ValueError("Non-finite float result in dp.compute")
            return res

        if isinstance(node, ast.UnaryOp):
            fn = _SAFE_UNARYOPS.get(type(node.op))
            if fn is None:
                raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
            operand = _eval(node.operand)
            if type(node.op) in (ast.UAdd, ast.USub) and not _is_real_number(operand):
                raise ValueError("Unary +/- requires numeric operand")
            return fn(operand)

        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                result: Any = True
                for v_node in node.values:
                    result = _eval(v_node)
                    if not result:
                        return result
                return result
            if isinstance(node.op, ast.Or):
                result = False
                for v_node in node.values:
                    result = _eval(v_node)
                    if result:
                        return result
                return result
            raise ValueError(f"Disallowed bool operator: {type(node.op).__name__}")

        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op_node, comp_node in zip(node.ops, node.comparators):
                fn = _SAFE_CMPOPS.get(type(op_node))
                if fn is None:
                    raise ValueError(f"Disallowed comparison: {type(op_node).__name__}")
                right = _eval(comp_node)
                if not fn(left, right):
                    return False
                left = right
            return True

        if isinstance(node, ast.IfExp):
            return _eval(node.body) if _eval(node.test) else _eval(node.orelse)

        if isinstance(node, ast.Tuple):
            return tuple(_eval(e) for e in node.elts)

        if isinstance(node, ast.List):
            return [_eval(e) for e in node.elts]

        if isinstance(node, ast.Dict):
            out: dict[Any, Any] = {}
            for k_node, v_node in zip(node.keys, node.values):
                if k_node is None:
                    raise ValueError("Dict unpacking is disallowed in dp.compute")
                out[_eval(k_node)] = _eval(v_node)
            return out

        if isinstance(node, ast.Subscript):
            container = _eval(node.value)
            if isinstance(node.slice, ast.Slice):
                raise ValueError("Slice syntax disallowed in dp.compute")
            idx = _eval(node.slice)
            if isinstance(container, Mapping):
                if isinstance(idx, str) and idx.startswith("_"):
                    raise ValueError(f"Forbidden key access: {idx!r}")
                if idx not in container:
                    avail = [str(k) for k in container.keys() if not str(k).startswith("_")]
                    raise KeyError(format_fuzzy_key_hint(str(idx), avail, context="dp.compute"))
                return container[idx]
            if isinstance(container, (list, tuple)) and isinstance(idx, int) and not isinstance(idx, bool):
                return container[idx]
            raise ValueError(f"Disallowed subscript on {type(container).__name__}")

        if isinstance(node, ast.Attribute):
            # Allow dotted key access ONLY on exact plain Python dicts with non-underscore keys.
            if node.attr.startswith("_"):
                raise ValueError(f"Forbidden attribute access: {node.attr!r}")
            target = _eval(node.value)
            if type(target) is not dict:
                raise ValueError(
                    f"Attribute access '{node.attr}' disallowed on non-dict type {type(target).__name__}"
                )
            if node.attr not in target:
                avail = [str(k) for k in target.keys() if not str(k).startswith("_")]
                raise KeyError(format_fuzzy_key_hint(node.attr, avail, context="dp.compute"))
            return target[node.attr]

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct whitelisted function calls are allowed")
            fn_name = node.func.id
            fn = _SAFE_FUNCS.get(fn_name)
            if fn is None:
                raise ValueError(f"Disallowed function call: {fn_name!r}")
            if node.keywords:
                if fn_name != "round":
                    raise ValueError(f"Keyword args disallowed for {fn_name!r}")
            args = [_eval(a) for a in node.args]
            kwargs = {kw.arg: _eval(kw.value) for kw in node.keywords if kw.arg is not None}
            return fn(*args, **kwargs)

        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    return _eval(tree)


# ---------------------------------------------------------------------------
# Dotted JSON-Path Ref Resolution Helper
# ---------------------------------------------------------------------------


def _extract_dotted_path_strict(
    parsed: Any,
    path_suffix: str,
    *,
    source_label: str,
) -> tuple[bool, Any, str]:
    """Traverse *path_suffix* (e.g. ``.totals.net_cents`` or ``[0].amount``).

    Returns ``(ok, value, error_message)``. Blocks dunder keys and never uses
    ``getattr`` on Python objects.
    """
    tokens = _tokenize_path(path_suffix)
    if not tokens:
        return True, parsed, ""
    for tok in tokens:
        if isinstance(tok, str) and tok.startswith("__"):
            return False, None, clamp_utf8_bytes(f"Forbidden dunder path segment '{tok}' in {source_label}")

    current: Any = parsed
    for idx, tok in enumerate(tokens):
        if tok == "*":
            remaining = tokens[idx + 1 :]
            if isinstance(current, list):
                return True, [_extract_path(item, remaining) for item in current], ""
            if isinstance(current, Mapping):
                return True, [_extract_path(v, remaining) for v in current.values()], ""
            return False, None, clamp_utf8_bytes(
                f"Wildcard '[*]' invalid on {type(current).__name__} in {source_label}"
            )
        if isinstance(tok, int):
            if isinstance(current, list) and 0 <= tok < len(current):
                current = current[tok]
                continue
            if isinstance(current, Mapping) and str(tok) in current:
                current = current[str(tok)]
                continue
            return False, None, clamp_utf8_bytes(
                f"Index [{tok}] out of bounds in {source_label} (len={len(current) if hasattr(current, '__len__') else 0})"
            )
        # string key token
        if isinstance(current, Mapping):
            if tok in current:
                current = current[tok]
                continue
            avail = _collect_available_keys(current, max_depth=2, max_keys=30)
            return False, None, format_fuzzy_key_hint(tok, avail, context=source_label)
        if isinstance(current, list):
            # Support projecting over list-of-dicts only when every dict has key or at least one matches
            if current and all(isinstance(x, Mapping) for x in current[:20]):
                vals = [x[tok] for x in current if isinstance(x, Mapping) and tok in x]
                if vals:
                    current = vals
                    continue
                avail = _collect_available_keys(current, max_depth=2, max_keys=30)
                return False, None, format_fuzzy_key_hint(tok, avail, context=source_label)
        avail = _collect_available_keys(parsed, max_depth=2, max_keys=30)
        return False, None, format_fuzzy_key_hint(tok, avail, context=source_label)
    return True, current, ""


def resolve_ref_attr_v2(
    raw: Any,
    digest: HandleDigest,
    path_suffix: str | None,
    *,
    source_label: str = "$ref",
) -> Any:
    """Resolve optional v0.4 meta-attr OR generalized dotted JSON path against *raw*."""
    if not path_suffix:
        return raw

    # Single bare segment (e.g. ".preview", ".max_p99", ".items")
    bare_attr = path_suffix[1:] if path_suffix.startswith(".") and "." not in path_suffix[1:] and "[" not in path_suffix else None

    if bare_attr in _META_ATTRS_STRICT:
        return _attr_from_payload(raw, digest, bare_attr)

    parsed = _parse_json_or_jsonl(raw)

    if bare_attr in _META_ATTRS_FALLBACK:
        if isinstance(parsed, Mapping) and bare_attr in parsed:
            return parsed[bare_attr]
        return _attr_from_payload(raw, digest, bare_attr)

    # Multi-segment or non-meta path: traverse JSON/JSONL first.
    if isinstance(parsed, (Mapping, list)):
        ok, val, err = _extract_dotted_path_strict(parsed, path_suffix, source_label=source_label)
        if ok:
            return val
        raise KeyError(err)

    # Fallback: e.g. "$n1.data.net" where raw wasn't parsed as mapping
    raise KeyError(
        clamp_utf8_bytes(
            f"Cannot traverse '{path_suffix}' on {digest.kind} {source_label} ({type(raw).__name__})"
        )
    )


def _extract_refs_v2(value: Any) -> list[tuple[str, str | None]]:
    """Collect exact and embedded ``$name`` / ``$name.a.b[0]`` references inside *value*."""
    refs: list[tuple[str, str | None]] = []
    if isinstance(value, str):
        stripped = value.strip()
        m = _REF_PATH_RE.match(stripped)
        if m:
            refs.append((m.group(1), m.group(2)))
        else:
            for em in _EMBEDDED_REF_PATH_RE.finditer(value):
                refs.append((em.group(1), em.group(2)))
    elif isinstance(value, dict):
        for k, v in value.items():
            if k in _INTERNAL_ARG_KEYS:
                continue
            refs.extend(_extract_refs_v2(v))
    elif isinstance(value, (list, tuple)):
        for item in value:
            refs.extend(_extract_refs_v2(item))
    return refs


# ---------------------------------------------------------------------------
# HandleStoreV2
# ---------------------------------------------------------------------------


class HandleStoreV2(HandleStore):
    """Drop-in v0.5 Data-Plane v2 HandleStore preserving full v0.4 compatibility."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._last_op_diagnostics: list[str] = []

    def pop_last_diagnostics(self) -> list[str]:
        out = list(self._last_op_diagnostics)
        self._last_op_diagnostics.clear()
        return out

    def resolve_ref_value(self, value: Any) -> tuple[Any, str | None]:
        """Resolve ``$hN`` or ``$hN.dotted.path`` directly against this store.

        Returns ``(resolved_value, provenance_source_or_None)``.
        """
        if not isinstance(value, str):
            return value, None
        m = _REF_PATH_RE.match(value.strip())
        if not m:
            return value, None
        ref_name, path_suffix = m.group(1), m.group(2)
        if not self.has(ref_name):
            return value, None
        digest = self.get_digest(ref_name)
        raw = self.get_raw(ref_name)
        resolved = resolve_ref_attr_v2(raw, digest, path_suffix, source_label=value.strip())
        return resolved, value.strip()

    def dp_json_select(
        self,
        source: Any,
        path: str = "",
        keys: list[str] | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> Any:
        """v2 json_select with ``<200B`` auto-fuzzy key diagnostics on misses."""
        data = _parse_json_or_jsonl(self.resolve_source(source))
        orig_avail = _collect_available_keys(data)

        if path:
            tokens = _tokenize_path(path)
            extracted = _extract_path(data, tokens)
            if extracted is None or extracted == []:
                leaf = str(tokens[-1]) if tokens else path
                if leaf != "*" and not leaf.isdigit():
                    hint = format_fuzzy_key_hint(leaf, orig_avail, context="dp.json_select")
                    _emit_diag(hint)
                    self._last_op_diagnostics.append(hint)
            data = extracted

        if where:
            before_sink = len(_ACTIVE_DIAG_SINK.get() or ())
            data = _filter_rows_with_diag(data, where, op_name="dp.json_select")
            sink = _ACTIVE_DIAG_SINK.get()
            if sink is not None and len(sink) > before_sink:
                self._last_op_diagnostics.extend(sink[before_sink:])
            elif sink is None:
                # Mirror fuzzy missing-where-key hints into _last_op_diagnostics for direct calls
                avail_w = _collect_available_keys(_parse_json_or_jsonl(self.resolve_source(source)))
                raw_rows = _parse_json_or_jsonl(self.resolve_source(source))
                if isinstance(raw_rows, list):
                    d_rows = [r for r in raw_rows if isinstance(r, Mapping)]
                    for k in where.keys():
                        if d_rows and not any(_get_nested(r, k)[0] for r in d_rows[:200]):
                            _emit_diag(
                                format_fuzzy_key_hint(k, avail_w, context="dp.json_select"),
                                self._last_op_diagnostics,
                            )

        if keys:
            avail_post = _collect_available_keys(data) or orig_avail
            if isinstance(data, list):
                dict_rows = [r for r in data if isinstance(r, Mapping)]
                if dict_rows:
                    for k in keys:
                        if not any(_get_nested(r, k)[0] for r in dict_rows[:200]):
                            hint = format_fuzzy_key_hint(k, avail_post, context="dp.json_select")
                            _emit_diag(hint)
                            self._last_op_diagnostics.append(hint)
                projected = []
                for row in data:
                    if isinstance(row, Mapping):
                        out_row: dict[str, Any] = {}
                        for k in keys:
                            exists, val = _get_nested(row, k)
                            if exists:
                                out_row[k] = val
                        projected.append(out_row)
                    else:
                        projected.append(row)
                data = projected
            elif isinstance(data, Mapping):
                for k in keys:
                    if not _get_nested(data, k)[0]:
                        hint = format_fuzzy_key_hint(k, avail_post, context="dp.json_select")
                        _emit_diag(hint)
                        self._last_op_diagnostics.append(hint)
                out_map: dict[str, Any] = {}
                for k in keys:
                    exists, val = _get_nested(data, k)
                    if exists:
                        out_map[k] = val
                data = out_map

        return data

    def dp_aggregate(
        self,
        source: Any,
        op: str = "count",
        field: str | None = None,
        group_by: str | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> Any:
        """v2 aggregate supporting count/sum/unique/group_count/min/max/mean/avg/median/p50/p95/p99/stats."""
        raw = self.resolve_source(source)
        data = _parse_json_or_jsonl(raw)
        orig_avail = _collect_available_keys(data)

        if where:
            if _ACTIVE_DIAG_SINK.get() is None and isinstance(data, list):
                d_rows = [r for r in data if isinstance(r, Mapping)]
                for k in where.keys():
                    if d_rows and not any(_get_nested(r, k)[0] for r in d_rows[:200]):
                        _emit_diag(
                            format_fuzzy_key_hint(k, orig_avail, context="dp.aggregate"),
                            self._last_op_diagnostics,
                        )
            data = _filter_rows_with_diag(data, where, op_name="dp.aggregate")

        items: list[Any]
        if isinstance(data, list):
            items = data
        elif isinstance(data, Mapping):
            items = [data] if (field is not None or group_by is not None) else list(data.items())
        elif isinstance(data, (bytes, bytearray, str)):
            items = _to_lines(data)
        elif data is None:
            items = []
        else:
            items = [data]

        dict_items = [x for x in items if isinstance(x, Mapping)]

        if group_by is not None:
            if dict_items and not any(_get_nested(x, group_by)[0] for x in dict_items[:200]):
                hint = format_fuzzy_key_hint(group_by, orig_avail, context="dp.aggregate")
                _emit_diag(hint)
                self._last_op_diagnostics.append(hint)
            if field is not None and dict_items and not any(_get_nested(x, field)[0] for x in dict_items[:200]):
                hint = format_fuzzy_key_hint(field, orig_avail, context="dp.aggregate")
                _emit_diag(hint)
                self._last_op_diagnostics.append(hint)
            buckets: dict[str, list[Any]] = defaultdict(list)
            for item in dict_items:
                g_exists, g_val = _get_nested(item, group_by)
                if not g_exists:
                    continue
                g_label = g_val if isinstance(g_val, str) else json.dumps(g_val, sort_keys=True, ensure_ascii=False, default=str)
                if field is not None:
                    f_exists, f_val = _get_nested(item, field)
                    if f_exists and f_val is not None:
                        buckets[g_label].append(f_val)
                else:
                    buckets[g_label].append(item)
            grouped = {k: _compute_agg_op(op, vals) for k, vals in buckets.items()}
            # Sort deterministically: numeric descending if scalar values, else key ascending
            if grouped and all(_is_real_number(v) for v in grouped.values()):
                return dict(sorted(grouped.items(), key=lambda kv: (-kv[1], kv[0])))
            return dict(sorted(grouped.items(), key=lambda kv: kv[0]))

        if field is not None:
            if dict_items and not any(_get_nested(x, field)[0] for x in dict_items[:200]):
                hint = format_fuzzy_key_hint(field, orig_avail, context="dp.aggregate")
                _emit_diag(hint)
                self._last_op_diagnostics.append(hint)
            extracted: list[Any] = []
            for item in items:
                if isinstance(item, Mapping):
                    exists, val = _get_nested(item, field)
                    if exists and val is not None:
                        extracted.append(val)
            values = extracted
        else:
            values = items

        return _compute_agg_op(op, values)

    def dp_top_k(
        self,
        source: Any,
        key: str | None = None,
        k: int = 10,
        reverse: bool = True,
        where: Mapping[str, Any] | None = None,
    ) -> Any:
        """Return top-K entries from a dict (by value), list of dicts (by dotted key), or scalar list."""
        k_lim = max(0, int(k))
        data = _parse_json_or_jsonl(self.resolve_source(source))
        orig_avail = _collect_available_keys(data)
        if where:
            data = _filter_rows_with_diag(data, where, op_name="dp.top_k")

        if isinstance(data, Mapping):
            entries = list(data.items())
            if key == "key":
                entries.sort(key=lambda kv: _sort_key_tuple(kv[0]), reverse=reverse)
            else:
                entries.sort(
                    key=lambda kv: (_sort_key_tuple(kv[1]), kv[0]),
                    reverse=reverse,
                )
            return dict(entries[:k_lim])

        if isinstance(data, list):
            if key is not None:
                dict_rows = [r for r in data if isinstance(r, Mapping)]
                if dict_rows and not any(_get_nested(r, key)[0] for r in dict_rows[:200]):
                    hint = format_fuzzy_key_hint(key, orig_avail, context="dp.top_k")
                    _emit_diag(hint)
                    self._last_op_diagnostics.append(hint)
                decorated = []
                for idx, row in enumerate(data):
                    if isinstance(row, Mapping):
                        exists, val = _get_nested(row, key)
                        sk = _sort_key_tuple(val if exists else None)
                    else:
                        sk = (2, "")
                    decorated.append((sk, idx, row))
                # Always keep None (bucket 2) at the end even when reverse=True
                non_null = [d for d in decorated if d[0][0] != 2]
                nulls = [d for d in decorated if d[0][0] == 2]
                non_null.sort(key=lambda d: d[0], reverse=reverse)
                return [d[2] for d in (non_null + nulls)[:k_lim]]
            items = list(data)
            items.sort(key=_sort_key_tuple, reverse=reverse)
            return items[:k_lim]

        return data

    def dp_sort_by(
        self,
        source: Any,
        key: str | None = None,
        reverse: bool = False,
        limit: int | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> Any:
        """Sort dict entries, list of dicts by dotted *key*, or scalar lists."""
        data = _parse_json_or_jsonl(self.resolve_source(source))
        k_lim = len(data) if (limit is None and isinstance(data, (list, Mapping))) else (int(limit) if limit is not None else 10_000)
        return self.dp_top_k(data, key=key, k=k_lim, reverse=reverse, where=where)

    def dp_compute(
        self,
        expr: str,
        vars: Mapping[str, Any] | None = None,
        round_digits: int | None = None,
    ) -> Any:
        """Safely evaluate *expr* using strict AST whitelisting (zero ``eval``)."""
        resolved_vars: dict[str, Any] = {}
        if vars:
            for name, val in vars.items():
                if not isinstance(name, str) or name.startswith("__"):
                    raise ValueError(f"Invalid variable name in dp.compute: {name!r}")
                rval, _prov = self.resolve_ref_value(val)
                resolved_vars[name] = rval
        result = safe_ast_eval(expr, resolved_vars)
        if round_digits is not None and isinstance(result, float):
            result = round(result, int(round_digits))
        return result

    def dp_render_template(
        self,
        template: str,
        vars: Mapping[str, Any] | None = None,
        strict: bool = True,
        max_chars: int = 2000,
    ) -> dict[str, Any]:
        """Render ``{{var}}`` template with strict provenance tracking (zero ``str.format``)."""
        if not isinstance(template, str):
            raise ValueError("dp.render_template template must be a string")
        resolved_vars: dict[str, Any] = {}
        sources: dict[str, str] = {}
        if vars:
            for name, val in vars.items():
                rval, prov = self.resolve_ref_value(val)
                resolved_vars[name] = rval
                sources[name] = prov if prov is not None else f"literal:{name}"

        provenance: dict[str, dict[str, Any]] = {}
        missing: list[str] = []

        def _replace(match: re.Match[str]) -> str:
            token = match.group(1).strip()
            if not _VALID_VAR_NAME_RE.match(token):
                raise ValueError(f"Disallowed template placeholder '{{{{{token}}}}}'")
            parts = token.split(".")
            if any(p.startswith("_") for p in parts):
                raise ValueError(f"Forbidden underscore segment in placeholder '{{{{{token}}}}}'")

            if token in resolved_vars:
                val = resolved_vars[token]
                src = sources[token]
            elif parts[0] in resolved_vars and len(parts) > 1:
                exists, val = _get_nested(resolved_vars[parts[0]], ".".join(parts[1:]))
                if not exists:
                    missing.append(token)
                    return match.group(0)
                src = f"{sources[parts[0]]}.{'.'.join(parts[1:])}"
            else:
                missing.append(token)
                return match.group(0)

            if val is None and strict:
                missing.append(f"{token}=None")
                return match.group(0)

            if isinstance(val, (dict, list)):
                rendered_val = json.dumps(val, ensure_ascii=False, separators=(",", ":"), default=str)
            elif isinstance(val, bool):
                rendered_val = "true" if val else "false"
            else:
                rendered_val = str(val)

            provenance[token] = {
                "source": src,
                "value": rendered_val[:80],
                "grounded": True,
            }
            return rendered_val

        rendered = _TEMPLATE_PLACEHOLDER_RE.sub(_replace, template)
        if strict and missing:
            avail = list(resolved_vars.keys())
            hint = format_fuzzy_key_hint(missing[0].split("=")[0], avail, context="dp.render_template")
            raise ValueError(f"Unresolved/null placeholders {missing}. {hint}")
        if len(rendered) > max_chars:
            rendered = rendered[: max_chars - 3].rstrip() + "..."
        return {
            "text": rendered,
            "grounded": len(missing) == 0,
            "missing": missing,
            "provenance": provenance,
        }

    def data_plane_ops(self) -> dict[str, Callable[..., Any]]:
        """Return v0.4 + v0.5 zero-token ``dp.*`` operator dispatch table."""
        ops = super().data_plane_ops()
        ops.update(
            {
                "dp.json_select": self.dp_json_select,
                "dp.aggregate": self.dp_aggregate,
                "dp.top_k": self.dp_top_k,
                "dp.sort_by": self.dp_sort_by,
                "dp.compute": self.dp_compute,
                "dp.render_template": self.dp_render_template,
            }
        )
        return ops


# ---------------------------------------------------------------------------
# EAGExecutorV2 (Generalized dotted JSON-path $ref + <200B fuzzy diagnostics)
# ---------------------------------------------------------------------------


def _stringify_embedded_ref_v2(
    raw: Any,
    digest: HandleDigest,
    path_suffix: str | None,
    *,
    source_label: str,
) -> str:
    val = resolve_ref_attr_v2(raw, digest, path_suffix, source_label=source_label)
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        if path_suffix in {".preview", ".uri", ".handle_id", ".text"}:
            return val
        if len(val) <= _EMBEDDED_SCALAR_MAX_CHARS:
            return val
        return digest.preview
    rendered = json.dumps(val, ensure_ascii=False, default=str)
    if len(rendered) <= _EMBEDDED_SCALAR_MAX_CHARS:
        return rendered
    return digest.preview


class EAGExecutorV2(EAGExecutor):
    """EAGExecutor subclass adding dotted JSON-path ``$ref`` resolution and <200B fuzzy hints."""

    def _build_graph(
        self, plan: EAGPlan
    ) -> tuple[
        dict[str, EAGNode],
        dict[str, set[str]],
        dict[str, set[str]],
        dict[str, str],
    ]:
        nodes: dict[str, EAGNode] = {}
        for node in plan.nodes:
            if node.node_id in nodes:
                raise ValueError(f"Duplicate node_id in EAG plan: {node.node_id!r}")
            nodes[node.node_id] = node

        deps: dict[str, set[str]] = {nid: set() for nid in nodes}
        dependents: dict[str, set[str]] = defaultdict(set)

        for nid, node in nodes.items():
            for explicit_dep in node.depends_on:
                if explicit_dep not in nodes:
                    raise ValueError(
                        f"Unknown dependency {explicit_dep!r} referenced by node {nid!r}"
                    )
                deps[nid].add(explicit_dep)
            for ref_name, _path in _extract_refs_v2(node.args):
                if ref_name in nodes:
                    deps[nid].add(ref_name)

        for nid, dep_set in deps.items():
            if nid in dep_set:
                raise ValueError(f"Cycle detected in EAG plan involving self-loop on {nid!r}")
            for d in dep_set:
                dependents[d].add(nid)

        indegree = {nid: len(dep_set) for nid, dep_set in deps.items()}
        queue = deque(nid for nid, deg in indegree.items() if deg == 0)
        visited = 0
        while queue:
            current = queue.popleft()
            visited += 1
            for child in dependents.get(current, ()):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if visited != len(nodes):
            cycle_nodes = sorted(nid for nid, deg in indegree.items() if deg > 0)
            raise ValueError(f"Cycle detected in EAG plan involving nodes: {cycle_nodes}")

        hedge_groups: dict[str, str] = {}
        explicit_groups: dict[str, list[str]] = defaultdict(list)
        implicit_groups: dict[tuple[tuple[str, ...], str], list[str]] = defaultdict(list)
        for nid, node in nodes.items():
            hg = node.args.get("_hedge_group")
            if hg:
                explicit_groups[str(hg)].append(nid)
            elif node.speculative:
                implicit_key = (tuple(sorted(deps[nid])), self._resolve_op_name(node.op))
                implicit_groups[implicit_key].append(nid)
        for hg, members in explicit_groups.items():
            if len(members) >= 2:
                for nid in members:
                    hedge_groups[nid] = f"explicit:{hg}"
        for implicit_key, members in implicit_groups.items():
            if len(members) >= 2:
                group_name = f"spec:{implicit_key[1]}:{','.join(members)}"
                for nid in members:
                    hedge_groups[nid] = group_name

        return nodes, deps, dependents, hedge_groups

    def _resolve_args(
        self,
        value: Any,
        node_ids: set[str],
        completed_raw: dict[str, Any],
        completed_digests: dict[str, HandleDigest],
    ) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            match = _REF_PATH_RE.match(stripped)
            if match:
                ref_name, path_suffix = match.group(1), match.group(2)
                if ref_name in node_ids:
                    if ref_name in completed_raw:
                        return resolve_ref_attr_v2(
                            completed_raw[ref_name],
                            completed_digests[ref_name],
                            path_suffix,
                            source_label=stripped,
                        )
                    raise KeyError(f"Referenced node {ref_name!r} has no completed result")
                if self._handle_store.has(ref_name):
                    digest = self._handle_store.get_digest(ref_name)
                    raw = self._handle_store.get_raw(ref_name)
                    return resolve_ref_attr_v2(raw, digest, path_suffix, source_label=stripped)
                return value

            def _replace_embedded(m: re.Match[str]) -> str:
                ref_name, path_suffix = m.group(1), m.group(2)
                src_label = m.group(0)
                if ref_name in node_ids:
                    if ref_name in completed_raw:
                        return _stringify_embedded_ref_v2(
                            completed_raw[ref_name],
                            completed_digests[ref_name],
                            path_suffix,
                            source_label=src_label,
                        )
                    raise KeyError(f"Referenced node {ref_name!r} has no completed result")
                if self._handle_store.has(ref_name):
                    digest = self._handle_store.get_digest(ref_name)
                    raw = self._handle_store.get_raw(ref_name)
                    return _stringify_embedded_ref_v2(raw, digest, path_suffix, source_label=src_label)
                return m.group(0)

            return _EMBEDDED_REF_PATH_RE.sub(_replace_embedded, value)
        if isinstance(value, dict):
            return {
                k: self._resolve_args(v, node_ids, completed_raw, completed_digests)
                for k, v in value.items()
                if k not in _INTERNAL_ARG_KEYS
            }
        if isinstance(value, list):
            return [
                self._resolve_args(item, node_ids, completed_raw, completed_digests)
                for item in value
            ]
        if isinstance(value, tuple):
            return tuple(
                self._resolve_args(item, node_ids, completed_raw, completed_digests)
                for item in value
            )
        return value

    async def execute(self, plan: EAGPlan) -> EAGExecutionReport:
        """Execute DAG with dotted JSON-path refs and isolated <200B fuzzy diagnostics."""
        t_start = time.perf_counter()
        if not plan.nodes:
            empty_report = EAGExecutionReport(
                completed_nodes={},
                tripped_guard=None,
                skipped_nodes=[],
                wall_time_ms=0.0,
                critical_path_ms=0.0,
                raw_bytes_offloaded=0,
            )
            object.__setattr__(empty_report, "_inlined_payloads", {})
            object.__setattr__(empty_report, "_zero_result_hints", {})
            return empty_report

        nodes, deps, dependents, hedge_groups = self._build_graph(plan)
        node_ids = set(nodes.keys())
        consumed_nodes: set[str] = set()
        for node in nodes.values():
            for ref_name, _path in _extract_refs_v2(node.args):
                if ref_name in node_ids:
                    consumed_nodes.add(ref_name)

        group_members: dict[str, set[str]] = defaultdict(set)
        for nid, grp in hedge_groups.items():
            group_members[grp].add(nid)

        completed_digests: dict[str, HandleDigest] = {}
        completed_raw: dict[str, Any] = {}
        node_durations: dict[str, float] = {}
        node_diags: dict[str, list[str]] = defaultdict(list)
        skipped_set: set[str] = set()
        failed_set: set[str] = set()
        won_groups: set[str] = set()
        tripped_guard: dict[str, Any] | None = None
        aborted_all = False

        running: dict[str, asyncio.Task[tuple[str, Any, float, list[str]]]] = {}
        pending: set[str] = set(nodes.keys())

        async def _run_node(nid: str, kwargs: dict[str, Any]) -> tuple[str, Any, float, list[str]]:
            t0 = time.perf_counter()
            sink: list[str] = []
            tok = _ACTIVE_DIAG_SINK.set(sink)
            try:
                raw = await self._invoke_tool(nodes[nid].op, kwargs)
            finally:
                _ACTIVE_DIAG_SINK.reset(tok)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return nid, raw, elapsed_ms, sink

        def _mark_skipped(target_ids: set[str]) -> None:
            for tid in target_ids:
                if tid in completed_digests or tid in failed_set:
                    continue
                pending.discard(tid)
                skipped_set.add(tid)
                task = running.pop(tid, None)
                if task is not None and not task.done():
                    task.cancel()

        def _record_trip(info: dict[str, Any]) -> None:
            nonlocal tripped_guard
            if tripped_guard is None:
                tripped_guard = info

        def _store_result(nid: str, raw: Any) -> HandleDigest:
            if self._enable_handles:
                return self._handle_store.put(raw, label=nid)
            return _build_inline_digest(nid, raw, self._max_inline_chars)

        def _schedule_ready() -> None:
            nonlocal aborted_all
            if aborted_all:
                return
            ready = [
                nid for nid in list(pending) if deps[nid].issubset(completed_digests.keys())
            ]
            order = {n.node_id: idx for idx, n in enumerate(plan.nodes)}
            ready.sort(key=lambda nid: order[nid])
            for nid in ready:
                if not self._enable_parallel and running:
                    break
                if nid in hedge_groups and hedge_groups[nid] in won_groups:
                    pending.discard(nid)
                    skipped_set.add(nid)
                    continue
                try:
                    kwargs = self._resolve_args(
                        nodes[nid].args,
                        node_ids,
                        completed_raw,
                        completed_digests,
                    )
                except Exception as exc:
                    pending.discard(nid)
                    failed_set.add(nid)
                    msg = clamp_utf8_bytes(f"{type(exc).__name__}: {exc}", MAX_DIAG_BYTES)
                    node_diags[nid].append(msg)
                    on_fail = (
                        "abort_all"
                        if any(_coerce_guard(g).on_fail == "abort_all" for g in nodes[nid].guards)
                        else "abort_branch"
                    )
                    _record_trip(
                        {
                            "node_id": nid,
                            "guard": "ref_error",
                            "on_fail": on_fail,
                            "reason": msg,
                            "preview": msg[:160],
                        }
                    )
                    if on_fail == "abort_all":
                        aborted_all = True
                        cancelled_tasks_to_drain.extend(running.values())
                        _mark_skipped(set(pending) | set(running.keys()))
                        return
                    _mark_skipped(self._transitive_dependents(nid, dependents))
                    continue
                pending.discard(nid)
                running[nid] = asyncio.create_task(_run_node(nid, kwargs))

        cancelled_tasks_to_drain: list[asyncio.Task[Any]] = []
        try:
            while pending or running:
                _schedule_ready()
                if not running:
                    _mark_skipped(set(pending))
                    break

                done_tasks, _ = await asyncio.wait(
                    set(running.values()),
                    return_when=asyncio.FIRST_COMPLETED,
                )

                order = {n.node_id: idx for idx, n in enumerate(plan.nodes)}
                done_entries = []
                for nid, task in list(running.items()):
                    if task in done_tasks:
                        done_entries.append((nid, running.pop(nid)))
                done_entries.sort(key=lambda entry: order.get(entry[0], 10**9))

                for idx, (nid, task) in enumerate(done_entries):
                    remaining_batch = {m for m, _ in done_entries[idx + 1 :]}
                    if task.cancelled():
                        if nid not in completed_digests and nid not in failed_set:
                            skipped_set.add(nid)
                        continue
                    grp = hedge_groups.get(nid)
                    if grp is not None and grp in won_groups:
                        skipped_set.add(nid)
                        continue
                    exc = task.exception()
                    if exc is not None:
                        failed_set.add(nid)
                        if grp is not None:
                            survivors = [
                                m
                                for m in group_members[grp]
                                if m != nid and (m in running or m in pending or m in remaining_batch)
                            ]
                            if survivors:
                                skipped_set.add(nid)
                                continue
                        on_fail = (
                            "abort_all"
                            if any(_coerce_guard(g).on_fail == "abort_all" for g in nodes[nid].guards)
                            else "abort_branch"
                        )
                        reason = clamp_utf8_bytes(f"{type(exc).__name__}: {exc}", MAX_DIAG_BYTES)
                        _record_trip(
                            {
                                "node_id": nid,
                                "guard": "tool_error",
                                "on_fail": on_fail,
                                "reason": reason,
                                "preview": reason[:160],
                            }
                        )
                        if on_fail == "abort_all":
                            aborted_all = True
                            cancelled_tasks_to_drain.extend(running.values())
                            _mark_skipped(set(pending) | set(running.keys()) | remaining_batch)
                            break
                        _mark_skipped(self._transitive_dependents(nid, dependents))
                        continue

                    _done_nid, raw, elapsed_ms, sink = task.result()
                    if sink:
                        node_diags[nid].extend(clamp_utf8_bytes(s, MAX_DIAG_BYTES) for s in sink)
                    digest = _store_result(nid, raw)

                    failed_guard: EpistemicGuard | None = None
                    fail_reason = ""
                    if self._enable_guards:
                        for guard in nodes[nid].guards:
                            coerced = _coerce_guard(guard)
                            passed, reason = _evaluate_guard(coerced, raw, digest)
                            if not passed:
                                failed_guard = coerced
                                fail_reason = reason
                                break

                    if failed_guard is not None:
                        failed_set.add(nid)
                        if grp is not None:
                            survivors = [
                                m
                                for m in group_members[grp]
                                if m != nid and (m in running or m in pending or m in remaining_batch)
                            ]
                            if survivors:
                                skipped_set.add(nid)
                                continue
                        _record_trip(
                            {
                                "node_id": nid,
                                "guard": failed_guard.kind,
                                "on_fail": failed_guard.on_fail,
                                "reason": fail_reason,
                                "preview": digest.preview,
                            }
                        )
                        if failed_guard.on_fail == "abort_all":
                            aborted_all = True
                            cancelled_tasks_to_drain.extend(running.values())
                            _mark_skipped(set(pending) | set(running.keys()) | remaining_batch)
                            break
                        _mark_skipped(self._transitive_dependents(nid, dependents))
                        continue

                    completed_digests[nid] = digest
                    completed_raw[nid] = raw
                    node_durations[nid] = elapsed_ms

                    if grp is not None:
                        won_groups.add(grp)
                        losers = {m for m in group_members[grp] if m != nid}
                        for loser in losers:
                            loser_task = running.get(loser)
                            if loser_task is not None and not loser_task.done():
                                cancelled_tasks_to_drain.append(loser_task)
                        _mark_skipped(losers)

                if aborted_all:
                    break
        finally:
            pending_drain = [t for t in cancelled_tasks_to_drain if not t.done()]
            if pending_drain:
                await asyncio.gather(*pending_drain, return_exceptions=True)

        wall_time_ms = (time.perf_counter() - t_start) * 1000.0
        dp_finish: dict[str, float] = {}

        def _longest(nid: str) -> float:
            if nid in dp_finish:
                return dp_finish[nid]
            best_dep = max(
                (_longest(d) for d in deps[nid] if d in completed_digests),
                default=0.0,
            )
            dp_finish[nid] = node_durations[nid] + best_dep
            return dp_finish[nid]

        critical_path_ms = max((_longest(nid) for nid in completed_digests), default=0.0)
        order = {n.node_id: idx for idx, n in enumerate(plan.nodes)}
        skipped_sorted = sorted(skipped_set, key=lambda nid: order.get(nid, 10**9))

        inlined_payloads: dict[str, str] = {}
        inline_bytes_used = 0
        if self._enable_handles:
            seen_offloaded_sha: set[str] = set()
            raw_bytes_offloaded = 0
            for nid, digest in sorted(
                completed_digests.items(), key=lambda item: order.get(item[0], 10**9)
            ):
                can_inline = (
                    self._inline_threshold_bytes > 0
                    and nid not in consumed_nodes
                    and digest.byte_size <= self._inline_threshold_bytes
                    and (inline_bytes_used + digest.byte_size) <= self._wave_inline_budget_bytes
                )
                if can_inline:
                    inlined_payloads[nid] = _format_inlined_payload(completed_raw[nid])
                    inline_bytes_used += digest.byte_size
                elif digest.sha256 not in seen_offloaded_sha:
                    seen_offloaded_sha.add(digest.sha256)
                    raw_bytes_offloaded += digest.byte_size
        else:
            raw_bytes_offloaded = 0

        zero_result_hints: dict[str, str] = {}
        wave_nodes_str = ",".join(sorted(node_ids)[:8]) or "(none)"
        cand_ids = sorted(set(completed_digests.keys()) | failed_set, key=lambda n: order.get(n, 10**9))
        for nid in cand_ids:
            parts: list[str] = []
            # Unresolved $ref diagnostic (<200B fuzzy!)
            seen_unresolved: set[str] = set()
            for ref_name, _path in _extract_refs_v2(nodes[nid].args):
                if (
                    ref_name not in seen_unresolved
                    and ref_name not in node_ids
                    and not self._handle_store.has(ref_name)
                ):
                    seen_unresolved.add(ref_name)
                    all_names = list(node_ids) + list(self._handle_store.all_ids())
                    hint = format_fuzzy_key_hint(f"${ref_name}", [f"${x}" for x in all_names], context=f"{nid}:ref")
                    parts.append(clamp_utf8_bytes(hint, MAX_DIAG_BYTES))

            # Per-node fuzzy diagnostics emitted by dp.* v2 ops (already <200B)
            for dmsg in node_diags.get(nid, ()):
                clamped = clamp_utf8_bytes(dmsg, MAX_DIAG_BYTES)
                if clamped not in parts:
                    parts.append(clamped)

            if nid in completed_digests:
                digest = completed_digests[nid]
                raw_val = completed_raw[nid]
                if digest.kind == "error" or looks_like_error(raw_val):
                    parts.append(clamp_utf8_bytes(f"[DIAGNOSTIC: error on {nid}: {digest.preview}]", MAX_DIAG_BYTES))
                elif not node_diags.get(nid):
                    resolved_op = self._resolve_op_name(nodes[nid].op)
                    is_empty = (
                        digest.item_count == 0
                        or raw_val is None
                        or (not isinstance(raw_val, bool) and raw_val == 0)
                        or raw_val == []
                        or raw_val == {}
                        or raw_val == ""
                    )
                    if resolved_op in _DIAGNOSTIC_DP_OPS_V2 and is_empty:
                        for ref_name, _path in _extract_refs_v2(nodes[nid].args):
                            up_d = completed_digests.get(ref_name) or (
                                self._handle_store.get_digest(ref_name)
                                if self._handle_store.has(ref_name)
                                else None
                            )
                            if up_d is not None and (up_d.item_count >= 1 or up_d.byte_size >= 32):
                                parts.append(
                                    clamp_utf8_bytes(
                                        f"[DIAGNOSTIC: 0/empty from ${up_d.handle_id} "
                                        f"({up_d.item_count} items) schema={up_d.schema_summary}]",
                                        MAX_DIAG_BYTES,
                                    )
                                )
                                break

            if parts:
                zero_result_hints[nid] = "\n".join(parts)

        report = EAGExecutionReport(
            completed_nodes=completed_digests,
            tripped_guard=tripped_guard,
            skipped_nodes=skipped_sorted,
            wall_time_ms=wall_time_ms,
            critical_path_ms=critical_path_ms,
            raw_bytes_offloaded=raw_bytes_offloaded,
        )
        object.__setattr__(report, "_inlined_payloads", inlined_payloads)
        object.__setattr__(report, "_zero_result_hints", zero_result_hints)
        return report


__all__ = [
    "MAX_DIAG_BYTES",
    "EAGExecutorV2",
    "HandleStoreV2",
    "clamp_utf8_bytes",
    "format_fuzzy_key_hint",
    "resolve_ref_attr_v2",
    "safe_ast_eval",
    "suggest_similar_keys",
]
