"""Content-addressed Symbolic Handle Store and zero-token Data-Plane operators.

Pillar I of STRATA-ReAct: bulk tool/file payloads stay out of the LLM Control
Plane as compact ``HandleDigest`` references (``$h1``, ``$h2``, ...), while pure
Python ``dp.*`` operators filter, slice, select, extract, aggregate, join, and
diff handles in sub-millisecond time at zero token cost.
"""

from __future__ import annotations

import ast
import base64
import contextvars
import difflib
import hashlib
import json
import math
import operator
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from strata_react.types import HandleDigest

_HANDLE_PREFIX_RE = re.compile(r"^\$([A-Za-z0-9_-]+)$")
_CODE_EXTS = (
    ".py",
    ".pyi",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".sql",
    ".sh",
    ".ps1",
    ".yaml",
    ".yml",
    ".toml",
)
_CODE_SIGNAL_RE = re.compile(
    r"(?m)^\s*(?:def |async def |class |import |from \S+ import |function |export |const |let |var |package |func |pub fn |SELECT\s+.+\s+FROM\s+)"
)
_PATH_TOKEN_RE = re.compile(r"\[(\d+|\*)\]|([^.\[\]]+)")
_LINE_NUM_PREFIX_RE = re.compile(r"^\s*\d+\s*[:\t|→]\s*(?=[{\[])")
_SHORT_STATUS_RE = re.compile(r"^[A-Za-z][A-Za-z_-]{0,31}$")
_ERROR_PREFIXES = (
    "error:",
    "[error]",
    "traceback (most recent call last)",
    "exception:",
    "fatal:",
)


def normalize_handle_id(handle_id: str) -> str:
    """Strip an optional leading ``$`` from a handle ID."""
    stripped = handle_id.strip()
    if stripped.startswith("$"):
        return stripped[1:]
    return stripped


def canonical_bytes(content: Any) -> bytes:
    """Serialize *content* deterministically for SHA-256 hashing and sizing."""
    if isinstance(content, (bytes, bytearray)):
        return bytes(content)
    if isinstance(content, str):
        return content.encode("utf-8", errors="replace")
    return json.dumps(
        content,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")


def looks_like_error(value: Any) -> bool:
    """Heuristic check for tool/runtime error payloads."""
    if isinstance(value, Mapping):
        if value.get("is_error") is True:
            return True
        if str(value.get("status", "")).lower() in {"error", "failed", "failure"}:
            return True
        err = value.get("error")
        if err and len(value) <= 4 and value.get("ok") is not True:
            return True
        return False
    if isinstance(value, str):
        head = value.lstrip().lower()
        return any(head.startswith(prefix) for prefix in _ERROR_PREFIXES)
    return False


def _short_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, bytes):
        return "bytes"
    if isinstance(value, list):
        return f"list[{len(value)}]"
    if isinstance(value, dict):
        return f"dict[{len(value)}]"
    return type(value).__name__


def _detect_kind(content: Any, uri: str = "") -> str:
    if looks_like_error(content):
        return "error"
    if isinstance(content, Mapping):
        return "json"
    if isinstance(content, list):
        if not content:
            return "json"
        if all(isinstance(item, Mapping) for item in content):
            if len(content) == 1:
                return "table"
            shared = set(content[0].keys())
            for item in content[1:20]:
                shared &= set(item.keys())
            if shared:
                return "table"
            return "json"
        if all(isinstance(item, str) for item in content):
            return "lines"
        return "json"
    if isinstance(content, (bytes, bytearray)):
        text = bytes(content).decode("utf-8", errors="replace")
        return _detect_kind(text, uri=uri)
    if isinstance(content, str):
        stripped = content.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                json.loads(stripped)
                return "json"
            except (json.JSONDecodeError, ValueError):
                pass
        lower_uri = uri.lower()
        if lower_uri and any(lower_uri.endswith(ext) for ext in _CODE_EXTS):
            return "code"
        if len(_CODE_SIGNAL_RE.findall(content)) >= 2:
            return "code"
        if "\n" in content:
            return "lines"
        return "text"
    return "json"


def _count_items(content: Any, kind: str) -> int:
    if content is None:
        return 0
    if isinstance(content, (Mapping, list, tuple, set)):
        return len(content)
    if isinstance(content, (bytes, bytearray)):
        text = bytes(content).decode("utf-8", errors="replace")
        return len(text.splitlines()) if text else 0
    if isinstance(content, str):
        if not content:
            return 0
        if kind == "json":
            try:
                parsed = json.loads(content)
                if isinstance(parsed, (Mapping, list)):
                    return len(parsed)
            except (json.JSONDecodeError, ValueError):
                pass
        return len(content.splitlines())
    return 1


def _summarize_schema(content: Any, kind: str, byte_size: int) -> str:
    if isinstance(content, Mapping):
        raw_keys = list(content.keys())
        sorted_keys = sorted(str(k) for k in raw_keys)
        shown_keys = ",".join(sorted_keys[:12])
        key_suffix = f",+{len(sorted_keys) - 12}" if len(sorted_keys) > 12 else ""
        typed = ", ".join(f"{k}:{_short_type_name(content[k])}" for k in raw_keys[:6])
        return f"dict({len(sorted_keys)}) keys=[{shown_keys}{key_suffix}] {typed}"
    if isinstance(content, list):
        if not content:
            return "list[](0)"
        if all(isinstance(item, Mapping) for item in content[:20]):
            col_set: set[str] = set()
            for item in content[:20]:
                for k in item.keys():
                    col_set.add(str(k))
            sorted_cols = sorted(col_set)
            shown_cols = ",".join(sorted_cols[:12])
            col_suffix = f",+{len(sorted_cols) - 12}" if len(sorted_cols) > 12 else ""
            return f"list[dict]({len(content)}) keys=[{shown_cols}{col_suffix}]"
        elem_types = sorted({_short_type_name(item) for item in content[:20]})
        return f"list[{'|'.join(elem_types[:3])}]({len(content)})"
    if isinstance(content, str):
        if kind == "json":
            try:
                parsed = json.loads(content)
                return f"json-str:{_summarize_schema(parsed, _detect_kind(parsed), byte_size)}"
            except (json.JSONDecodeError, ValueError):
                pass
        lines = len(content.splitlines()) if content else 0
        return f"{kind}({lines} lines, {byte_size}B)"
    if isinstance(content, (bytes, bytearray)):
        text = bytes(content).decode("utf-8", errors="replace")
        lines = len(text.splitlines()) if text else 0
        return f"bytes/{kind}({lines} lines, {byte_size}B)"
    return _short_type_name(content)


def _normalize_preview(content: Any, max_chars: int = 160) -> str:
    if isinstance(content, (bytes, bytearray)):
        raw = bytes(content).decode("utf-8", errors="replace")
    elif isinstance(content, str):
        raw = content
    else:
        raw = json.dumps(content, ensure_ascii=False, default=str)
    single_line = re.sub(r"\s+", " ", raw).strip()
    if len(single_line) <= max_chars:
        return single_line
    if max_chars <= 3:
        return single_line[:max_chars]
    return single_line[: max_chars - 3].rstrip() + "..."


def _encode_envelope(content: Any) -> bytes:
    """Encode arbitrary Python/JSON/bytes payload into a JSON persistence envelope."""
    if isinstance(content, (bytes, bytearray)):
        envelope = {
            "__strata_type__": "bytes",
            "data": base64.b64encode(bytes(content)).decode("ascii"),
        }
    else:
        envelope = {
            "__strata_type__": "json",
            "data": content,
        }
    return json.dumps(envelope, ensure_ascii=False, default=str).encode("utf-8")


def _decode_envelope(raw: bytes | str) -> Any:
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else raw
    parsed = json.loads(text)
    if isinstance(parsed, dict) and "__strata_type__" in parsed and "data" in parsed:
        if parsed["__strata_type__"] == "bytes":
            return base64.b64decode(parsed["data"].encode("ascii"))
        return parsed["data"]
    return parsed


def _try_parse_json_lines(raw_lines: list[str]) -> list[Any] | None:
    """Parse JSONL lines, stripping leading line-number prefixes and tolerating headers/footers.

    Accepts a collection when every non-empty line parses as a JSON object/array, OR
    when at least 2 lines and >= 80% of non-empty lines parse as JSON objects/arrays.
    """
    non_empty = [ln for ln in raw_lines if ln.strip()]
    if not non_empty:
        return None
    parsed_rows: list[Any] = []
    for ln in non_empty:
        cleaned = _LINE_NUM_PREFIX_RE.sub("", ln).strip()
        if not cleaned or cleaned[0] not in "{[":
            continue
        try:
            parsed_rows.append(json.loads(cleaned))
        except (json.JSONDecodeError, ValueError):
            continue
    total = len(non_empty)
    ok = len(parsed_rows)
    if ok == total or (ok >= 2 and (ok / total) >= 0.80):
        return parsed_rows
    return None


def _parse_json_or_jsonl(value: Any) -> Any:
    """Coerce JSON strings, JSONL (incl. line-numbered) strings, or lists of JSON lines."""
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped[0] in "{[":
            try:
                return json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                pass
        parsed_rows = _try_parse_json_lines(value.splitlines())
        if parsed_rows is not None:
            return parsed_rows
        return value
    if isinstance(value, list) and value and all(isinstance(x, str) for x in value):
        parsed_rows = _try_parse_json_lines(value)
        if parsed_rows is not None:
            return parsed_rows
    return value


def _tokenize_path(path: str) -> list[str | int]:
    cleaned = path.strip()
    if cleaned.startswith("$."):
        cleaned = cleaned[2:]
    elif cleaned == "$":
        return []
    elif cleaned.startswith("$"):
        cleaned = cleaned[1:]
    if not cleaned:
        return []
    tokens: list[str | int] = []
    for match in _PATH_TOKEN_RE.finditer(cleaned):
        bracket, ident = match.groups()
        if bracket is not None:
            tokens.append("*" if bracket == "*" else int(bracket))
        elif ident is not None:
            if ident.isdigit():
                tokens.append(int(ident))
            else:
                tokens.append(ident)
    return tokens


def _extract_path(obj: Any, tokens: list[str | int]) -> Any:
    if not tokens:
        return obj
    head = tokens[0]
    rest = tokens[1:]
    if head == "*":
        if isinstance(obj, list):
            out = [_extract_path(item, rest) for item in obj]
            return out
        if isinstance(obj, Mapping):
            return [_extract_path(v, rest) for v in obj.values()]
        return None
    if isinstance(head, int):
        if isinstance(obj, list) and 0 <= head < len(obj):
            return _extract_path(obj[head], rest)
        if isinstance(obj, Mapping):
            str_key = str(head)
            if str_key in obj:
                return _extract_path(obj[str_key], rest)
        return None
    if isinstance(obj, Mapping):
        if head in obj:
            return _extract_path(obj[head], rest)
        return None
    if isinstance(obj, list):
        projected = []
        for item in obj:
            val = _extract_path(item, tokens)
            if val is not None:
                projected.append(val)
        return projected
    return None


def _get_nested(mapping: Any, dotted_key: str) -> tuple[bool, Any]:
    if not isinstance(mapping, Mapping):
        return False, None
    if dotted_key in mapping:
        return True, mapping[dotted_key]
    current: Any = mapping
    for part in dotted_key.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit():
            idx = int(part)
            if 0 <= idx < len(current):
                current = current[idx]
            else:
                return False, None
        else:
            return False, None
    return True, current


def _scalar_eq_with_status_fallback(actual: Any, expected: Any) -> bool:
    if actual == expected:
        return True
    if isinstance(actual, str) and isinstance(expected, str):
        a = actual.strip()
        e = expected.strip()
        if _SHORT_STATUS_RE.match(a) and _SHORT_STATUS_RE.match(e):
            return a.lower() == e.lower()
    return False


def _matches_condition(actual: Any, cond: Any) -> bool:
    if isinstance(cond, Mapping) and set(cond.keys()).issubset(
        {"eq", "ne", "gt", "gte", "lt", "lte", "contains", "in", "regex"}
    ):
        for op_name, expected in cond.items():
            if op_name == "eq" and not _scalar_eq_with_status_fallback(actual, expected):
                return False
            elif op_name == "ne" and _scalar_eq_with_status_fallback(actual, expected):
                return False
            elif op_name == "gt" and not (actual is not None and actual > expected):
                return False
            elif op_name == "gte" and not (actual is not None and actual >= expected):
                return False
            elif op_name == "lt" and not (actual is not None and actual < expected):
                return False
            elif op_name == "lte" and not (actual is not None and actual <= expected):
                return False
            elif op_name == "contains":
                if actual is None or str(expected).lower() not in str(actual).lower():
                    return False
            elif op_name == "in":
                if actual not in expected:
                    return False
            elif op_name == "regex":
                if actual is None or re.search(str(expected), str(actual)) is None:
                    return False
        return True
    return _scalar_eq_with_status_fallback(actual, cond)


def _to_lines(value: Any) -> list[str]:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace").splitlines()
    if isinstance(value, str):
        return value.splitlines()
    if isinstance(value, list):
        return [
            item if isinstance(item, str) else json.dumps(item, ensure_ascii=False, default=str)
            for item in value
        ]
    if isinstance(value, Mapping):
        return json.dumps(value, indent=2, ensure_ascii=False, default=str).splitlines()
    if value is None:
        return []
    return [str(value)]


def _hashable_key(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool, type(None), tuple)):
        return value
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _as_numeric(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


MAX_DIAG_BYTES = 199  # strictly < 200 bytes UTF-8
MAX_EXPR_CHARS = 2000
MAX_AST_NODES = 256
MAX_POW_EXPONENT = 1000
MAX_SUM_ITEMS = 100_000

_TEMPLATE_PLACEHOLDER_RE = re.compile(r"\{\{([^{}]+)\}\}")
_VALID_VAR_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*$")
_HANDLE_REF_PATH_RE = re.compile(
    r"^\$([A-Za-z_][A-Za-z0-9_-]*)((?:\.[A-Za-z0-9_-]+|\[\d+\]|\[\*\])+)?$"
)
_ACTIVE_DIAG_SINK: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "_strata_dp_diag_sink",
    default=None,
)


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
    """Suggest closest keys using exact-normalized, substring, and difflib similarity."""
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

    for k in uniq:
        kn = _norm_key_token(k)
        kln = _norm_key_token(k.split(".")[-1])
        if target_norm and (kn == target_norm or (target_leaf_norm and kln == target_leaf_norm)):
            _add(k)

    if target_leaf_norm and len(target_leaf_norm) >= 3:
        for k in uniq:
            kln = _norm_key_token(k.split(".")[-1])
            if target_leaf_norm in kln or kln in target_leaf_norm:
                _add(k)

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
    if sink is not None and clamped not in sink:
        sink.append(clamped)
    if fallback_list is not None and clamped not in fallback_list:
        fallback_list.append(clamped)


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
    return sorted_vals[lo] + (rank - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _is_real_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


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
    fallback_diags: list[str] | None = None,
) -> Any:
    if not where:
        return data
    avail_keys = _collect_available_keys(data)
    if isinstance(data, list):
        dict_rows = [r for r in data if isinstance(r, Mapping)]
        if dict_rows:
            for k in where.keys():
                if not any(_get_nested(r, k)[0] for r in dict_rows[:200]):
                    _emit_diag(
                        format_fuzzy_key_hint(k, avail_keys, context=op_name),
                        fallback_diags,
                    )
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
                _emit_diag(
                    format_fuzzy_key_hint(k, avail_keys, context=op_name),
                    fallback_diags,
                )
        ok = True
        for k, cond in where.items():
            exists, val = _get_nested(data, k)
            if not exists or not _matches_condition(val, cond):
                ok = False
                break
        return data if ok else {}
    return []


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
    if not _is_real_number(number):
        raise ValueError("round() requires numeric value")
    if ndigits is None:
        return round(number)
    if not isinstance(ndigits, int) or isinstance(ndigits, bool):
        raise ValueError("round() ndigits must be int")
    return round(number, ndigits)


_MUTATION_OP_RE = re.compile(
    r"(?:^|\.|_)(?:write|edit|patch|update|create|delete|remove|apply|save|remediate)(?:$|_)",
    re.IGNORECASE,
)
_VERIFY_OP_RE = re.compile(
    r"(?:^|\.|_)(?:verify|test|unittest|pytest|check|validate|lint|assert)(?:$|_)",
    re.IGNORECASE,
)
_PATH_ARG_KEYS = ("file_path", "path", "rel_path", "shard_id", "shard_name", "target_path", "filename")
_SHARD_TOKEN_RE = re.compile(r"\b(?:ops_)?shard_[A-Za-z0-9_-]+\.(?:log|jsonl|json|txt)\b")


def _is_mutating_op(op: str) -> bool:
    name = op.strip().lower()
    if name.startswith("dp."):
        return False
    if name in {"write", "write_file", "edit", "edit_file", "delete", "delete_file"}:
        return True
    if name.startswith("patch_"):
        return True
    return bool(_MUTATION_OP_RE.search(name))


def _is_verification_op(op: str) -> bool:
    name = op.strip().lower()
    if name.startswith("dp."):
        return False
    return bool(_VERIFY_OP_RE.search(name))


def _normalize_provenance_path(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    return cleaned


def _extract_target_paths(args: Mapping[str, Any] | None) -> list[str]:
    if not args:
        return []
    paths: list[str] = []
    for key in _PATH_ARG_KEYS:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            norm = _normalize_provenance_path(val)
            if norm and norm not in paths:
                paths.append(norm)
    if not paths:
        for val in args.values():
            if isinstance(val, str):
                for m in _SHARD_TOKEN_RE.findall(val):
                    norm = _normalize_provenance_path(m)
                    if norm and norm not in paths:
                        paths.append(norm)
    return paths


def _safe_weighted_sum(values_map: Any, weights_map: Any) -> int | float:
    """Compute ``sum(values_map[k] * weights_map[k])`` over matching mapping keys."""
    if not isinstance(values_map, Mapping) or not isinstance(weights_map, Mapping):
        raise ValueError("weighted_sum() requires two mappings")
    if len(values_map) > MAX_SUM_ITEMS or len(weights_map) > MAX_SUM_ITEMS:
        raise ValueError(f"weighted_sum() mapping exceeds limit of {MAX_SUM_ITEMS}")
    total = 0.0
    all_int = True
    for k, val in values_map.items():
        if k not in weights_map:
            continue
        w = weights_map[k]
        if val is None or w is None:
            continue
        if not (_is_real_number(val) and _is_real_number(w)):
            raise ValueError(
                f"weighted_sum() requires numeric values for key {k!r}, "
                f"got {type(val).__name__} and {type(w).__name__}"
            )
        if isinstance(val, float) or isinstance(w, float):
            all_int = False
        total += float(val) * float(w)
    if not math.isfinite(total):
        raise ValueError("Non-finite float result in weighted_sum()")
    return int(round(total)) if (all_int or abs(total - round(total)) < 1e-9) else round(total, 6)


def _safe_dot(seq_a: Any, seq_b: Any) -> int | float:
    """Compute element-wise dot product of two equal-length numeric lists/tuples."""
    if not isinstance(seq_a, (list, tuple)) or not isinstance(seq_b, (list, tuple)):
        raise ValueError("dot() requires two lists or tuples")
    if len(seq_a) != len(seq_b):
        raise ValueError(f"dot() length mismatch: {len(seq_a)} != {len(seq_b)}")
    if len(seq_a) > MAX_SUM_ITEMS:
        raise ValueError(f"dot() input exceeds limit of {MAX_SUM_ITEMS}")
    total = 0.0
    all_int = True
    for a, b in zip(seq_a, seq_b):
        if not (_is_real_number(a) and _is_real_number(b)):
            raise ValueError(
                f"dot() requires numeric elements, got {type(a).__name__} and {type(b).__name__}"
            )
        if isinstance(a, float) or isinstance(b, float):
            all_int = False
        total += float(a) * float(b)
    if not math.isfinite(total):
        raise ValueError("Non-finite float result in dot()")
    return int(round(total)) if (all_int or abs(total - round(total)) < 1e-9) else round(total, 6)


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
    "weighted_sum": _safe_weighted_sum,
    "dot": _safe_dot,
}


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
            raise KeyError(format_fuzzy_key_hint(node.id, list(env.keys()), context="dp.compute"))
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
            if node.keywords and fn_name != "round":
                raise ValueError(f"Keyword args disallowed for {fn_name!r}")
            args = [_eval(a) for a in node.args]
            kwargs = {kw.arg: _eval(kw.value) for kw in node.keywords if kw.arg is not None}
            return fn(*args, **kwargs)
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    return _eval(tree)


def _extract_dotted_path_strict(
    parsed: Any,
    path_suffix: str,
    *,
    source_label: str,
) -> tuple[bool, Any, str]:
    """Traverse *path_suffix* strictly on Mapping/list containers (blocking ``__`` dunders)."""
    tokens = _tokenize_path(path_suffix)
    if not tokens:
        return True, parsed, ""
    for tok in tokens:
        if isinstance(tok, str) and tok.startswith("__"):
            return (
                False,
                None,
                clamp_utf8_bytes(f"Forbidden dunder path segment '{tok}' in {source_label}"),
            )

    current: Any = parsed
    for idx, tok in enumerate(tokens):
        if tok == "*":
            remaining = tokens[idx + 1 :]
            if isinstance(current, list):
                return True, [_extract_path(item, remaining) for item in current], ""
            if isinstance(current, Mapping):
                return True, [_extract_path(v, remaining) for v in current.values()], ""
            return (
                False,
                None,
                clamp_utf8_bytes(f"Wildcard '[*]' invalid on {type(current).__name__} in {source_label}"),
            )
        if isinstance(tok, int):
            if isinstance(current, list) and 0 <= tok < len(current):
                current = current[tok]
                continue
            if isinstance(current, Mapping) and str(tok) in current:
                current = current[str(tok)]
                continue
            size = len(current) if hasattr(current, "__len__") else 0
            return (
                False,
                None,
                clamp_utf8_bytes(f"Index [{tok}] out of bounds in {source_label} (len={size})"),
            )
        if isinstance(current, Mapping):
            if tok in current:
                current = current[tok]
                continue
            avail = _collect_available_keys(current, max_depth=2, max_keys=30)
            return False, None, format_fuzzy_key_hint(tok, avail, context=source_label)
        if isinstance(current, list) and current and all(isinstance(x, Mapping) for x in current[:20]):
            vals = [x[tok] for x in current if isinstance(x, Mapping) and tok in x]
            if vals:
                current = vals
                continue
            avail = _collect_available_keys(current, max_depth=2, max_keys=30)
            return False, None, format_fuzzy_key_hint(tok, avail, context=source_label)
        avail = _collect_available_keys(parsed, max_depth=2, max_keys=30)
        return False, None, format_fuzzy_key_hint(tok, avail, context=source_label)
    return True, current, ""


class HandleStore:
    """Content-addressed out-of-context payload store with zero-token ``dp.*`` ops.

    Payloads are stored in-memory under sequential symbolic IDs (``h1``, ``h2``,
    ...) deduplicated by SHA-256 hash of their canonical serialized bytes.
    Optionally persists payloads via ``persist_fn`` / ``load_fn`` callables or a
    duck-typed ``deepagents`` ``BackendProtocol`` instance.
    """

    def __init__(
        self,
        backend: Any = None,
        persist_fn: Callable[[str, bytes], Any] | None = None,
        load_fn: Callable[[str], bytes | str | None] | None = None,
        namespace: str = "/.strata_handles",
        max_preview_chars: int = 160,
    ) -> None:
        self._backend = backend
        self._persist_fn = persist_fn
        self._load_fn = load_fn
        self._namespace = namespace.rstrip("/") or "/.strata_handles"
        self._max_preview_chars = max_preview_chars

        self._raw: dict[str, Any] = {}
        self._digests: dict[str, HandleDigest] = {}
        self._sha_to_id: dict[str, str] = {}
        self._label_aliases: dict[str, str] = {}
        self._counter: int = 0
        self._unique_bytes_stored: int = 0
        self._total_bytes_ingested: int = 0
        self._last_op_diagnostics: list[str] = []
        self._provenance: list[dict[str, Any]] = []
        self._provenance_seq: int = 0

    def record_provenance(
        self,
        op: str,
        args: Mapping[str, Any] | None,
        handle_id: str,
        sha256: str,
        byte_size: int,
        *,
        is_mutation: bool | None = None,
        is_verification: bool | None = None,
        status: str = "ok",
    ) -> dict[str, Any]:
        """Record an artifact read/write/verify provenance ledger entry."""
        self._provenance_seq += 1
        entry = {
            "seq": self._provenance_seq,
            "timestamp": time.time(),
            "op": str(op),
            "paths": _extract_target_paths(args),
            "handle_id": normalize_handle_id(str(handle_id)),
            "sha256": str(sha256),
            "byte_size": int(byte_size),
            "is_mutation": _is_mutating_op(str(op)) if is_mutation is None else bool(is_mutation),
            "is_verification": (
                _is_verification_op(str(op)) if is_verification is None else bool(is_verification)
            ),
            "status": str(status),
        }
        self._provenance.append(entry)
        return dict(entry)

    @property
    def provenance_entries(self) -> tuple[dict[str, Any], ...]:
        """Immutable snapshot of recorded artifact provenance ledger entries."""
        return tuple(dict(e) for e in self._provenance)

    def verified_paths_read(self) -> list[str]:
        """Return unique normalized artifact paths read cleanly (non-mutation, ok status)."""
        seen: set[str] = set()
        ordered: list[str] = []
        for entry in self._provenance:
            if entry.get("status") != "ok" or entry.get("is_mutation"):
                continue
            for p in entry.get("paths") or ():
                if p not in seen:
                    seen.add(p)
                    ordered.append(p)
        return ordered

    def pop_last_diagnostics(self) -> list[str]:
        """Return and clear bounded ``<200B`` fuzzy diagnostics from recent ``dp.*`` calls."""
        out = list(self._last_op_diagnostics)
        self._last_op_diagnostics.clear()
        return out

    def resolve_ref_value(self, value: Any) -> tuple[Any, str | None]:
        """Resolve ``$hN`` or ``$hN.dotted.path`` directly against this store."""
        if not isinstance(value, str):
            return value, None
        m = _HANDLE_REF_PATH_RE.match(value.strip())
        if not m:
            return value, None
        ref_name, path_suffix = m.group(1), m.group(2)
        if not self.has(ref_name):
            return value, None
        raw = self.get_raw(ref_name)
        if not path_suffix:
            return raw, value.strip()
        parsed = _parse_json_or_jsonl(raw)
        ok, val, err = _extract_dotted_path_strict(parsed, path_suffix, source_label=value.strip())
        if not ok:
            raise KeyError(err)
        return val, value.strip()

    def clear(self) -> None:
        """Remove all in-memory handles, digests, hashes, and label aliases."""
        self._raw.clear()
        self._digests.clear()
        self._sha_to_id.clear()
        self._label_aliases.clear()
        self._counter = 0
        self._unique_bytes_stored = 0
        self._total_bytes_ingested = 0
        self._last_op_diagnostics.clear()
        self._provenance.clear()
        self._provenance_seq = 0

    def _register_label_alias(self, label: str, handle_id: str) -> None:
        if not label:
            return
        alias = normalize_handle_id(label)
        if not alias or alias == handle_id or alias in self._digests:
            return
        self._label_aliases[alias] = handle_id

    def _resolve_handle_id(self, handle_id: str) -> str:
        """Resolve a canonical handle ID or cross-wave label alias (with or without ``$``)."""
        hid = normalize_handle_id(handle_id)
        if hid in self._digests:
            return hid
        aliased = self._label_aliases.get(hid)
        if aliased is not None and aliased in self._digests:
            return aliased
        return hid

    def _format_available_handles(self, limit: int = 8) -> str:
        if not self._digests:
            return "(none)"
        aliases_by_id: dict[str, list[str]] = {}
        for alias, target in self._label_aliases.items():
            if target in self._digests:
                aliases_by_id.setdefault(target, []).append(alias)
        recent = list(reversed(list(self._digests.values())[-max(1, limit) :]))
        parts: list[str] = []
        for d in recent:
            hid = d.handle_id if d.handle_id.startswith("$") else f"${d.handle_id}"
            aliases = aliases_by_id.get(d.handle_id, [])
            alias_str = f"alias={'/'.join(f'${a}' for a in aliases[:3])}, " if aliases else ""
            parts.append(
                f"{hid} ({alias_str}{d.kind}, {d.item_count} items, schema={d.schema_summary})"
            )
        return ", ".join(parts)

    def _format_unknown_handle_error(self, handle_id: str) -> str:
        display = handle_id.strip()
        if display and not display.startswith("$"):
            display = f"${display}"
        return (
            f"Unknown handle {display!r}. "
            f"Available handles: {self._format_available_handles(limit=8)}"
        )

    @property
    def raw_bytes_offloaded(self) -> int:
        """Total unique raw payload bytes currently held out-of-context."""
        return self._unique_bytes_stored

    @property
    def total_bytes_ingested(self) -> int:
        """Total bytes passed to :meth:`put`, including deduplicated hits."""
        return self._total_bytes_ingested

    def _storage_path(self, handle_id: str) -> str:
        return f"{self._namespace}/{handle_id}.json"

    def _persist(self, handle_id: str, content: Any) -> None:
        path = self._storage_path(handle_id)
        if self._persist_fn is not None:
            self._persist_fn(path, _encode_envelope(content))
            return
        backend = self._backend
        if backend is None:
            return
        payload = _encode_envelope(content)
        if hasattr(backend, "write_bytes") and callable(backend.write_bytes):
            try:
                backend.write_bytes(path, payload)
                return
            except NotImplementedError:
                pass
        if hasattr(backend, "upload_files") and callable(backend.upload_files):
            try:
                backend.upload_files([(path, payload)])
                return
            except NotImplementedError:
                pass
        if hasattr(backend, "write") and callable(backend.write):
            backend.write(path, payload.decode("utf-8"))

    def _load(self, handle_id: str) -> tuple[bool, Any]:
        path = self._storage_path(handle_id)
        if self._load_fn is not None:
            loaded = self._load_fn(path)
            if loaded is None:
                return False, None
            return True, _decode_envelope(loaded)
        backend = self._backend
        if backend is None:
            return False, None
        if hasattr(backend, "read_bytes") and callable(backend.read_bytes):
            try:
                loaded = backend.read_bytes(path)
                if loaded is not None:
                    return True, _decode_envelope(loaded)
            except NotImplementedError:
                pass
        if hasattr(backend, "download_files") and callable(backend.download_files):
            try:
                results = backend.download_files([path])
                if results:
                    first = results[0]
                    content = getattr(first, "content", None)
                    error = getattr(first, "error", None)
                    if error is None and content is not None:
                        return True, _decode_envelope(content)
                    return False, None
            except NotImplementedError:
                pass
        if hasattr(backend, "read") and callable(backend.read):
            loaded = backend.read(path)
            if loaded is None:
                return False, None
            # Support deepagents BackendProtocol ReadResult(error, file_data={"content": ...})
            if hasattr(loaded, "file_data") or hasattr(loaded, "error"):
                if getattr(loaded, "error", None) is not None:
                    return False, None
                file_data = getattr(loaded, "file_data", None)
                if isinstance(file_data, Mapping) and "content" in file_data:
                    return True, _decode_envelope(file_data["content"])
                return False, None
            return True, _decode_envelope(loaded)
        return False, None

    def put(
        self,
        content: Any,
        kind: str = "auto",
        uri: str = "",
        label: str = "",
    ) -> HandleDigest:
        """Store *content* and return its compact ``HandleDigest`` (deduplicated by SHA-256)."""
        raw_bytes = canonical_bytes(content)
        byte_size = len(raw_bytes)
        self._total_bytes_ingested += byte_size
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        existing_id = self._sha_to_id.get(sha256)
        if existing_id is not None:
            self._register_label_alias(label, existing_id)
            return self._digests[existing_id]

        self._counter += 1
        handle_id = f"h{self._counter}"
        resolved_kind = _detect_kind(content, uri=uri) if kind == "auto" else kind
        resolved_uri = uri
        if not resolved_uri:
            if label:
                safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_")
                resolved_uri = f"handle://{handle_id}/{safe_label}"
            else:
                resolved_uri = f"handle://{handle_id}"

        digest = HandleDigest(
            handle_id=handle_id,
            uri=resolved_uri,
            kind=resolved_kind,
            byte_size=byte_size,
            item_count=_count_items(content, resolved_kind),
            schema_summary=_summarize_schema(content, resolved_kind, byte_size),
            preview=_normalize_preview(content, max_chars=self._max_preview_chars),
            sha256=sha256,
        )

        self._raw[handle_id] = content
        self._digests[handle_id] = digest
        self._sha_to_id[sha256] = handle_id
        self._register_label_alias(label, handle_id)
        self._unique_bytes_stored += byte_size
        self._persist(handle_id, content)
        return digest

    def has(self, handle_id: str) -> bool:
        """Return True if *handle_id* or label alias (with or without leading ``$``) exists."""
        hid = self._resolve_handle_id(handle_id)
        return hid in self._digests

    def get_raw(self, handle_id: str) -> Any:
        """Dereference *handle_id* or label alias (accepts ``"h1"``, ``"$h1"``, ``"$n1"``)."""
        hid = self._resolve_handle_id(handle_id)
        if hid in self._raw:
            return self._raw[hid]
        found, value = self._load(hid)
        if found:
            self._raw[hid] = value
            return value
        raise KeyError(self._format_unknown_handle_error(handle_id))

    def get_digest(self, handle_id: str) -> HandleDigest:
        """Return the ``HandleDigest`` for *handle_id* or label alias."""
        hid = self._resolve_handle_id(handle_id)
        if hid in self._digests:
            return self._digests[hid]
        raise KeyError(self._format_unknown_handle_error(handle_id))

    def list_digests(self) -> list[HandleDigest]:
        """Return all stored digests in insertion order."""
        return list(self._digests.values())

    def all_ids(self) -> list[str]:
        """Return all stored handle IDs in insertion order."""
        return list(self._digests.keys())

    def resolve_source(self, source: Any) -> Any:
        """Resolve a handle reference (``"$h1"``, ``"$n1"``, or existing ID/alias) to raw data."""
        if isinstance(source, str):
            match = _HANDLE_PREFIX_RE.match(source.strip())
            if match:
                return self.get_raw(match.group(1))
            if source in self._digests:
                return self.get_raw(source)
            aliased = self._label_aliases.get(source)
            if aliased is not None and aliased in self._digests:
                return self.get_raw(aliased)
        return source

    def inspect(
        self,
        handle_id: str,
        query: str | None = None,
        start: int = 0,
        limit: int = 30,
    ) -> str:
        """Surgically inspect a handle via slicing, JSON-path, or regex query."""
        digest = self.get_digest(handle_id)
        raw = self.get_raw(handle_id)
        start = max(0, int(start))
        limit = max(1, int(limit))

        selected: Any = raw
        mode = "slice"

        if query:
            q = query.strip()
            parsed = _parse_json_or_jsonl(raw)
            if isinstance(parsed, (Mapping, list)) and (
                q.startswith("$.")
                or q.startswith("$[")
                or q == "$"
                or (isinstance(parsed, Mapping) and q.split(".")[0].split("[")[0] in parsed)
            ):
                tokens = _tokenize_path(q)
                selected = _extract_path(parsed, tokens)
                mode = f"json:{q}"
            else:
                lines = _to_lines(raw)
                try:
                    compiled = re.compile(q, re.IGNORECASE)
                    selected = [ln for ln in lines if compiled.search(ln)]
                    mode = f"regex:{q}"
                except re.error:
                    q_low = q.lower()
                    selected = [ln for ln in lines if q_low in ln.lower()]
                    mode = f"substr:{q}"

        if isinstance(selected, list):
            total = len(selected)
            page = selected[start : start + limit]
            body_lines = [
                f"{start + i}: {item if isinstance(item, str) else json.dumps(item, ensure_ascii=False, default=str)}"
                for i, item in enumerate(page)
            ]
        elif isinstance(selected, Mapping):
            items = list(selected.items())
            total = len(items)
            page = items[start : start + limit]
            body_lines = [
                f"{k}: {json.dumps(v, ensure_ascii=False, default=str)}"
                for k, v in page
            ]
        elif isinstance(selected, str):
            lines = selected.splitlines()
            total = len(lines)
            page = lines[start : start + limit]
            body_lines = [f"{start + i}: {ln}" for i, ln in enumerate(page)]
        elif selected is None:
            total = 0
            page = []
            body_lines = ["(no match / null)"]
        else:
            rendered = str(selected)
            total = 1
            page = [rendered] if start == 0 else []
            body_lines = [rendered] if start == 0 else []

        end = min(total, start + len(page))
        header = f"[${digest.handle_id} | {digest.kind} | {mode} | items {start}:{end}/{total}]"
        output = header + ("\n" + "\n".join(body_lines) if body_lines else "\n(empty)")
        max_out = 8000
        if len(output) > max_out:
            return output[: max_out - 24].rstrip() + "\n... [inspect truncated]"
        return output

    # ------------------------------------------------------------------
    # Zero-Token Data-Plane Operators (dp.*)
    # ------------------------------------------------------------------

    def dp_filter_lines(
        self,
        source: Any,
        pattern: str,
        regex: bool = False,
        ignore_case: bool = True,
        invert: bool = False,
        limit: int = 500,
    ) -> list[Any]:
        """Filter lines or list records by literal substring or regex."""
        data = self.resolve_source(source)
        flags = re.IGNORECASE if ignore_case else 0
        compiled = re.compile(pattern, flags) if regex else None
        needle = pattern.lower() if ignore_case else pattern

        is_dict_list = isinstance(data, list) and any(isinstance(x, Mapping) for x in data)
        if is_dict_list:
            candidates = list(data)
        else:
            candidates = _to_lines(data)

        matched: list[Any] = []
        for item in candidates:
            text = (
                item
                if isinstance(item, str)
                else json.dumps(item, ensure_ascii=False, default=str)
            )
            if compiled is not None:
                hit = compiled.search(text) is not None
            else:
                hay = text.lower() if ignore_case else text
                hit = needle in hay
            if hit != invert:
                matched.append(item)
                if limit is not None and len(matched) >= int(limit):
                    break
        return matched

    def dp_slice(
        self,
        source: Any,
        start: int = 0,
        end: int | None = None,
        step: int = 1,
    ) -> Any:
        """Slice a list, string (by lines), dict (by entries), or bytes."""
        data = self.resolve_source(source)
        if isinstance(data, (list, tuple)):
            return list(data[start:end:step])
        if isinstance(data, str):
            return "\n".join(data.splitlines()[start:end:step])
        if isinstance(data, Mapping):
            entries = list(data.items())[start:end:step]
            return dict(entries)
        if isinstance(data, (bytes, bytearray)):
            return bytes(data[start:end:step])
        return data

    def dp_json_select(
        self,
        source: Any,
        path: str = "",
        keys: list[str] | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> Any:
        """Select JSON fields via dotted path, ``where`` predicates, and key projection."""
        data = _parse_json_or_jsonl(self.resolve_source(source))
        orig_avail = _collect_available_keys(data)
        if path:
            tokens = _tokenize_path(path)
            extracted = _extract_path(data, tokens)
            if extracted is None or extracted == []:
                leaf = str(tokens[-1]) if tokens else path
                if leaf != "*" and not leaf.isdigit():
                    _emit_diag(
                        format_fuzzy_key_hint(leaf, orig_avail, context="dp.json_select"),
                        self._last_op_diagnostics,
                    )
            data = extracted

        if where:
            data = _filter_rows_with_diag(
                data,
                where,
                op_name="dp.json_select",
                fallback_diags=self._last_op_diagnostics,
            )

        if keys:
            avail_post = _collect_available_keys(data) or orig_avail
            if isinstance(data, list):
                dict_rows = [r for r in data if isinstance(r, Mapping)]
                if dict_rows:
                    for k in keys:
                        if not any(_get_nested(r, k)[0] for r in dict_rows[:200]):
                            _emit_diag(
                                format_fuzzy_key_hint(k, avail_post, context="dp.json_select"),
                                self._last_op_diagnostics,
                            )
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
                        _emit_diag(
                            format_fuzzy_key_hint(k, avail_post, context="dp.json_select"),
                            self._last_op_diagnostics,
                        )
                out_map: dict[str, Any] = {}
                for k in keys:
                    exists, val = _get_nested(data, k)
                    if exists:
                        out_map[k] = val
                data = out_map

        return data

    def dp_regex_extract(
        self,
        source: Any,
        pattern: str,
        group: int | str | list[int | str] | tuple[int | str, ...] = 0,
        unique: bool = False,
        limit: int = 500,
    ) -> list[Any]:
        """Extract regex matches or capture groups from *source*."""
        data = self.resolve_source(source)
        text = "\n".join(_to_lines(data))
        compiled = re.compile(pattern)
        results: list[Any] = []
        seen: set[Any] = set()
        for match in compiled.finditer(text):
            if isinstance(group, (list, tuple)):
                value: Any = tuple(match.group(g) for g in group)
            else:
                value = match.group(group)
            if unique:
                key = _hashable_key(value)
                if key in seen:
                    continue
                seen.add(key)
            results.append(value)
            if limit is not None and len(results) >= int(limit):
                break
        return results

    def dp_aggregate(
        self,
        source: Any,
        op: str = "count",
        field: str | None = None,
        group_by: str | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> Any:
        """Aggregate *source* (count/sum/unique/group_count/min/max/mean/avg/median/p50/p95/p99/stats)."""
        raw = self.resolve_source(source)
        data = _parse_json_or_jsonl(raw)
        orig_avail = _collect_available_keys(data)

        if where:
            data = _filter_rows_with_diag(
                data,
                where,
                op_name="dp.aggregate",
                fallback_diags=self._last_op_diagnostics,
            )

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
                _emit_diag(
                    format_fuzzy_key_hint(group_by, orig_avail, context="dp.aggregate"),
                    self._last_op_diagnostics,
                )
            if (
                field is not None
                and dict_items
                and not any(_get_nested(x, field)[0] for x in dict_items[:200])
            ):
                _emit_diag(
                    format_fuzzy_key_hint(field, orig_avail, context="dp.aggregate"),
                    self._last_op_diagnostics,
                )
            buckets: dict[str, list[Any]] = defaultdict(list)
            for item in dict_items:
                g_exists, g_val = _get_nested(item, group_by)
                if not g_exists:
                    continue
                g_label = (
                    g_val
                    if isinstance(g_val, str)
                    else json.dumps(g_val, sort_keys=True, ensure_ascii=False, default=str)
                )
                if field is not None:
                    f_exists, f_val = _get_nested(item, field)
                    if f_exists and f_val is not None:
                        buckets[g_label].append(f_val)
                else:
                    buckets[g_label].append(item)
            grouped = {k: _compute_agg_op(op, vals) for k, vals in buckets.items()}
            if grouped and all(_is_real_number(v) for v in grouped.values()):
                return dict(sorted(grouped.items(), key=lambda kv: (-kv[1], kv[0])))
            return dict(sorted(grouped.items(), key=lambda kv: kv[0]))

        if field is not None:
            if dict_items and not any(_get_nested(x, field)[0] for x in dict_items[:200]):
                _emit_diag(
                    format_fuzzy_key_hint(field, orig_avail, context="dp.aggregate"),
                    self._last_op_diagnostics,
                )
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
            data = _filter_rows_with_diag(
                data,
                where,
                op_name="dp.top_k",
                fallback_diags=self._last_op_diagnostics,
            )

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
                    _emit_diag(
                        format_fuzzy_key_hint(key, orig_avail, context="dp.top_k"),
                        self._last_op_diagnostics,
                    )
                decorated = []
                for idx, row in enumerate(data):
                    if isinstance(row, Mapping):
                        exists, val = _get_nested(row, key)
                        sk = _sort_key_tuple(val if exists else None)
                    else:
                        sk = (2, "")
                    decorated.append((sk, idx, row))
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
        k_lim = (
            len(data)
            if (limit is None and isinstance(data, (list, Mapping)))
            else (int(limit) if limit is not None else 10_000)
        )
        return self.dp_top_k(data, key=key, k=k_lim, reverse=reverse, where=where)

    def dp_compute(
        self,
        expr: str,
        vars: Mapping[str, Any] | None = None,
        round_digits: int | None = None,
    ) -> Any:
        """Safely evaluate *expr* via AST whitelisting (zero ``eval``/``exec``)."""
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
        """Render ``{{var}}`` template with provenance tracking (zero ``str.format``)."""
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
            elif isinstance(val, float) and math.isfinite(val) and val.is_integer():
                rendered_val = str(int(val))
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
            hint = format_fuzzy_key_hint(
                missing[0].split("=")[0],
                list(resolved_vars.keys()),
                context="dp.render_template",
            )
            raise ValueError(f"Unresolved/null placeholders {missing}. {hint}")
        if len(rendered) > max_chars:
            rendered = rendered[: max_chars - 3].rstrip() + "..."
        return {
            "text": rendered,
            "grounded": len(missing) == 0,
            "missing": missing,
            "provenance": provenance,
        }

    def dp_join(
        self,
        left: Any,
        right: Any,
        on: str | None = None,
        how: str = "inner",
        right_on: str | None = None,
    ) -> list[Any]:
        """Join two datasets (list-of-dicts on key, or line/element intersection/concat)."""
        l_raw = _parse_json_or_jsonl(self.resolve_source(left))
        r_raw = _parse_json_or_jsonl(self.resolve_source(right))
        r_key = right_on or on

        if how == "concat":
            l_list = l_raw if isinstance(l_raw, list) else _to_lines(l_raw)
            r_list = r_raw if isinstance(r_raw, list) else _to_lines(r_raw)
            return list(l_list) + list(r_list)

        if on is not None:
            l_rows = l_raw if isinstance(l_raw, list) else ([l_raw] if isinstance(l_raw, Mapping) else [])
            r_rows = r_raw if isinstance(r_raw, list) else ([r_raw] if isinstance(r_raw, Mapping) else [])
            r_index: dict[Any, list[Mapping[str, Any]]] = {}
            for r_row in r_rows:
                if not isinstance(r_row, Mapping):
                    continue
                exists, val = _get_nested(r_row, r_key or on)
                if not exists:
                    continue
                r_index.setdefault(_hashable_key(val), []).append(r_row)

            def _merge_rows(l_row: Mapping[str, Any], r_row: Mapping[str, Any]) -> dict[str, Any]:
                merged = dict(l_row)
                for k, v in r_row.items():
                    if k in merged and k != r_key and k != on:
                        merged[f"right_{k}"] = v
                    elif k not in merged:
                        merged[k] = v
                return merged

            joined: list[dict[str, Any]] = []
            matched_right_keys: set[Any] = set()
            for l_row in l_rows:
                if not isinstance(l_row, Mapping):
                    continue
                exists, l_val = _get_nested(l_row, on)
                key = _hashable_key(l_val) if exists else None
                matches = r_index.get(key, []) if exists else []
                if matches:
                    matched_right_keys.add(key)
                    for r_row in matches:
                        joined.append(_merge_rows(l_row, r_row))
                elif how in {"left", "outer"}:
                    joined.append(dict(l_row))

            if how in {"right", "outer"}:
                for key, r_group in r_index.items():
                    if key not in matched_right_keys:
                        for r_row in r_group:
                            joined.append(dict(r_row))
            elif how not in {"inner", "left"}:
                raise ValueError(
                    f"Unsupported dp.join how={how!r}; expected inner, left, right, outer, or concat"
                )
            return joined

        # Line / element join
        l_items = l_raw if isinstance(l_raw, list) else _to_lines(l_raw)
        r_items = r_raw if isinstance(r_raw, list) else _to_lines(r_raw)
        r_keys = {_hashable_key(x) for x in r_items}
        l_keys = {_hashable_key(x) for x in l_items}

        if how == "inner":
            return [x for x in l_items if _hashable_key(x) in r_keys]
        if how == "left":
            return list(l_items)
        if how == "right":
            return list(r_items)
        if how in {"outer", "union"}:
            out: list[Any] = []
            seen: set[Any] = set()
            for x in list(l_items) + list(r_items):
                k = _hashable_key(x)
                if k not in seen:
                    seen.add(k)
                    out.append(x)
            return out
        raise ValueError(
            f"Unsupported dp.join how={how!r}; expected inner, left, right, outer, or concat"
        )

    def dp_diff(
        self,
        left: Any,
        right: Any,
        context_lines: int = 2,
    ) -> dict[str, Any] | str:
        """Compute key-level diff for dicts or unified diff for text/lines."""
        l_raw = _parse_json_or_jsonl(self.resolve_source(left))
        r_raw = _parse_json_or_jsonl(self.resolve_source(right))
        if isinstance(l_raw, Mapping) and isinstance(r_raw, Mapping):
            l_keys = set(l_raw.keys())
            r_keys = set(r_raw.keys())
            added = {k: r_raw[k] for k in sorted(r_keys - l_keys, key=str)}
            removed = {k: l_raw[k] for k in sorted(l_keys - r_keys, key=str)}
            changed = {
                k: {"left": l_raw[k], "right": r_raw[k]}
                for k in sorted(l_keys & r_keys, key=str)
                if l_raw[k] != r_raw[k]
            }
            return {"added": added, "removed": removed, "changed": changed}

        l_lines = _to_lines(l_raw)
        r_lines = _to_lines(r_raw)
        diff_lines = difflib.unified_diff(
            l_lines,
            r_lines,
            fromfile="left",
            tofile="right",
            n=max(0, int(context_lines)),
            lineterm="",
        )
        return "\n".join(diff_lines)

    def data_plane_ops(self) -> dict[str, Callable[..., Any]]:
        """Return the built-in zero-token ``dp.*`` v2 operator dispatch table."""
        return {
            "dp.filter_lines": self.dp_filter_lines,
            "dp.slice": self.dp_slice,
            "dp.json_select": self.dp_json_select,
            "dp.regex_extract": self.dp_regex_extract,
            "dp.aggregate": self.dp_aggregate,
            "dp.top_k": self.dp_top_k,
            "dp.sort_by": self.dp_sort_by,
            "dp.compute": self.dp_compute,
            "dp.render_template": self.dp_render_template,
            "dp.join": self.dp_join,
            "dp.diff": self.dp_diff,
        }
