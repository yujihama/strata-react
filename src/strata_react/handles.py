"""Content-addressed Symbolic Handle Store and zero-token Data-Plane operators.

Pillar I of STRATA-ReAct: bulk tool/file payloads stay out of the LLM Control
Plane as compact ``HandleDigest`` references (``$h1``, ``$h2``, ...), while pure
Python ``dp.*`` operators filter, slice, select, extract, aggregate, join, and
diff handles in sub-millisecond time at zero token cost.
"""

from __future__ import annotations

import base64
import difflib
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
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

    def clear(self) -> None:
        """Remove all in-memory handles, digests, hashes, and label aliases."""
        self._raw.clear()
        self._digests.clear()
        self._sha_to_id.clear()
        self._label_aliases.clear()
        self._counter = 0
        self._unique_bytes_stored = 0
        self._total_bytes_ingested = 0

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

    def allocate_next_handle_number(self) -> int:
        """Reserve and return the next monotonically increasing handle number."""
        self._counter += 1
        return self._counter

    def rehydrate_digests(self, digests: Iterable[HandleDigest]) -> None:
        """Register checkpointed ``HandleDigest`` metadata without requiring raw bytes in RAM."""
        for digest in digests:
            hid = normalize_handle_id(digest.handle_id)
            if not hid:
                continue
            if hid not in self._digests:
                self._digests[hid] = digest
                self._unique_bytes_stored += digest.byte_size
            if digest.sha256:
                self._sha_to_id.setdefault(digest.sha256, hid)
            m = re.match(r"^h(\d+)$", hid)
            if m:
                num = int(m.group(1))
                if num > self._counter:
                    self._counter = num
            prefix = f"handle://{hid}/"
            if digest.uri.startswith(prefix):
                alias = digest.uri[len(prefix) :]
                if alias and "/" not in alias:
                    self._register_label_alias(alias, hid)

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
            if existing_id not in self._raw:
                self._raw[existing_id] = content
            self._register_label_alias(label, existing_id)
            return self._digests[existing_id]

        handle_id = f"h{self.allocate_next_handle_number()}"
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
        if hid in self._digests:
            digest = self._digests[hid]
            display = digest.handle_id if digest.handle_id.startswith("$") else f"${digest.handle_id}"
            raise KeyError(
                f"Handle {display} metadata was restored from checkpoint "
                f"(kind={digest.kind}, {digest.byte_size}B, preview={digest.preview!r}), "
                f"but raw payload bytes are unavailable without a persistent backend/load_fn."
            )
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
        if path:
            tokens = _tokenize_path(path)
            data = _extract_path(data, tokens)

        if where:
            if isinstance(data, list):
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
                data = filtered
            elif isinstance(data, Mapping):
                ok = True
                for k, cond in where.items():
                    exists, val = _get_nested(data, k)
                    if not exists or not _matches_condition(val, cond):
                        ok = False
                        break
                data = data if ok else {}
            else:
                data = []

        if keys:
            if isinstance(data, list):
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
    ) -> Any:
        """Compute ``count``, ``sum``, ``unique``, or ``group_count`` over *source*."""
        raw = self.resolve_source(source)
        data = _parse_json_or_jsonl(raw)

        items: list[Any]
        if isinstance(data, list):
            items = data
        elif isinstance(data, Mapping):
            items = [data] if field is not None else list(data.items())
        elif isinstance(data, (bytes, bytearray, str)):
            items = _to_lines(data)
        elif data is None:
            items = []
        else:
            items = [data]

        if field is not None:
            extracted: list[Any] = []
            for item in items:
                if isinstance(item, Mapping):
                    exists, val = _get_nested(item, field)
                    if exists and val is not None:
                        extracted.append(val)
            values = extracted
        else:
            values = items

        if op == "count":
            return len(values)

        if op == "sum":
            total = 0.0
            all_int = True
            for v in values:
                num = _as_numeric(v)
                if num is None:
                    continue
                if isinstance(v, float) or (isinstance(v, str) and "." in v):
                    all_int = False
                total += num
            return int(total) if all_int else total

        if op == "unique":
            unique_vals: list[Any] = []
            seen: set[Any] = set()
            for v in values:
                key = _hashable_key(v)
                if key not in seen:
                    seen.add(key)
                    unique_vals.append(v)
            return unique_vals

        if op == "group_count":
            counts: Counter[str] = Counter()
            for v in values:
                label = v if isinstance(v, str) else json.dumps(v, sort_keys=True, ensure_ascii=False, default=str)
                counts[label] += 1
            return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

        raise ValueError(
            f"Unsupported dp.aggregate op {op!r}; expected one of: count, sum, unique, group_count"
        )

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
        """Return the built-in zero-token ``dp.*`` operator dispatch table."""
        return {
            "dp.filter_lines": self.dp_filter_lines,
            "dp.slice": self.dp_slice,
            "dp.json_select": self.dp_json_select,
            "dp.regex_extract": self.dp_regex_extract,
            "dp.aggregate": self.dp_aggregate,
            "dp.join": self.dp_join,
            "dp.diff": self.dp_diff,
        }
