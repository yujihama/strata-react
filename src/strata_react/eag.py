"""Async Epistemic Action Graph (EAG) DAG executor.

Pillar I of STRATA-ReAct: compiles a bounded declarative micro-DAG (``EAGPlan``)
into concurrent ``asyncio`` tasks with automatic ``$ref`` edge inference,
instant epistemic guard short-circuiting, speculative hedged sibling
cancellation, and zero-copy ``HandleStore`` payload offloading.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Literal

from strata_react.futures import (
    EvidenceLedger,
    IdempotentWriteGuard,
    classify_tool_safety,
    normalize_target_key,
    sha256_bytes,
    sha256_file,
    sha256_text,
)

from strata_react.handles import (
    HandleStore,
    _count_items,
    _detect_kind,
    _normalize_preview,
    _summarize_schema,
    canonical_bytes,
    looks_like_error,
)
from strata_react.types import (
    EAGExecutionReport,
    EAGNode,
    EAGPlan,
    EpistemicGuard,
    HandleDigest,
)

_REF_RE = re.compile(
    r"^\$([A-Za-z_][A-Za-z0-9_-]*)(?:\.(data|raw|preview|uri|handle_id|text|items))?$"
)
_EMBEDDED_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_\\$])\$([A-Za-z_][A-Za-z0-9_-]*)(?:\.(data|raw|preview|uri|handle_id|text|items))?(?![A-Za-z0-9_])"
)
_INTERNAL_ARG_KEYS = {"_hedge_group"}
_EMBEDDED_SCALAR_MAX_CHARS = 240
_DIAGNOSTIC_DP_OPS = {
    "dp.filter_lines",
    "dp.json_select",
    "dp.regex_extract",
    "dp.aggregate",
}


def _extract_refs(value: Any) -> list[tuple[str, str | None]]:
    """Collect all exact or embedded ``$name`` / ``$name.attr`` references inside *value*."""
    refs: list[tuple[str, str | None]] = []
    if isinstance(value, str):
        match = _REF_RE.match(value.strip())
        if match:
            refs.append((match.group(1), match.group(2)))
        else:
            for m in _EMBEDDED_REF_RE.finditer(value):
                refs.append((m.group(1), m.group(2)))
    elif isinstance(value, dict):
        for k, v in value.items():
            if k in _INTERNAL_ARG_KEYS:
                continue
            refs.extend(_extract_refs(v))
    elif isinstance(value, (list, tuple)):
        for item in value:
            refs.extend(_extract_refs(item))
    return refs


def _stringify_embedded_ref(
    raw: Any,
    digest: HandleDigest,
    attr: str | None,
) -> str:
    """Render a resolved reference safely for interpolation inside a larger string."""
    val = _attr_from_payload(raw, digest, attr)
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        if attr in {"preview", "uri", "handle_id", "text"}:
            return val
        if len(val) <= _EMBEDDED_SCALAR_MAX_CHARS:
            return val
        return digest.preview
    rendered = json.dumps(val, ensure_ascii=False, default=str)
    if len(rendered) <= _EMBEDDED_SCALAR_MAX_CHARS:
        return rendered
    return digest.preview


def _build_inline_digest(
    node_id: str,
    content: Any,
    max_inline_chars: int,
) -> HandleDigest:
    """Create a HandleDigest for ``enable_handles=False`` ablation mode."""
    raw_bytes = canonical_bytes(content)
    byte_size = len(raw_bytes)
    kind = _detect_kind(content)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    return HandleDigest(
        handle_id=node_id,
        uri=f"inline://{node_id}",
        kind=kind,
        byte_size=byte_size,
        item_count=_count_items(content, kind),
        schema_summary=_summarize_schema(content, kind, byte_size),
        preview=_normalize_preview(content, max_chars=max_inline_chars),
        sha256=sha256,
    )


def _attr_from_payload(
    raw: Any,
    digest: HandleDigest,
    attr: str | None,
) -> Any:
    if attr is None or attr in {"data", "raw"}:
        return raw
    if attr == "preview":
        return digest.preview
    if attr == "uri":
        return digest.uri
    if attr == "handle_id":
        return digest.handle_id
    if attr == "text":
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw).decode("utf-8", errors="replace")
        if isinstance(raw, str):
            return raw
        if isinstance(raw, list):
            return "\n".join(
                x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str)
                for x in raw
            )
        return json.dumps(raw, ensure_ascii=False, default=str)
    if attr == "items":
        if isinstance(raw, list):
            return raw
        if isinstance(raw, dict):
            return list(raw.items())
        if isinstance(raw, str):
            return raw.splitlines()
        return [raw]
    return raw


def _stringify_for_guard(value: Any) -> str:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _coerce_guard(guard: EpistemicGuard | dict[str, Any] | str) -> EpistemicGuard:
    """Normalize ``EpistemicGuard``, loose dicts, or shorthand strings."""
    if isinstance(guard, EpistemicGuard):
        return guard
    if isinstance(guard, str):
        return EpistemicGuard(kind=guard.strip())  # type: ignore[arg-type]
    if isinstance(guard, dict):
        kind = str(guard.get("kind") or guard.get("type") or guard.get("guard") or "").strip()
        raw_on_fail = str(guard.get("on_fail", "abort_branch")).strip()
        on_fail = "abort_all" if raw_on_fail == "abort_all" else "abort_branch"
        params = dict(guard["params"]) if isinstance(guard.get("params"), dict) else {}
        for k, v in guard.items():
            if k not in {"kind", "type", "guard", "params", "on_fail"}:
                params.setdefault(k, v)
        return EpistemicGuard(kind=kind, params=params, on_fail=on_fail)  # type: ignore[arg-type]
    raise TypeError(f"Unsupported guard specification: {guard!r}")


def _evaluate_guard(
    guard: EpistemicGuard | dict[str, Any] | str,
    raw_value: Any,
    digest: HandleDigest,
) -> tuple[bool, str]:
    coerced = _coerce_guard(guard)
    kind = coerced.kind
    params = coerced.params or {}

    if kind == "non_empty":
        if raw_value is None:
            return False, "result is None"
        if isinstance(raw_value, str) and not raw_value.strip():
            return False, "result string is empty"
        if isinstance(raw_value, (list, tuple, dict, set, bytes, bytearray)) and len(raw_value) == 0:
            return False, f"result {type(raw_value).__name__} is empty"
        if digest.item_count == 0:
            return False, "result item_count is 0"
        return True, ""

    if kind == "max_items":
        limit = params.get("max", params.get("limit", params.get("value")))
        if limit is None:
            return False, "max_items guard missing 'max'/'limit'/'value' param"
        if digest.item_count > int(limit):
            return False, f"item_count {digest.item_count} exceeds max {int(limit)}"
        return True, ""

    if kind == "min_items":
        limit = params.get("min", params.get("limit", params.get("value")))
        if limit is None:
            return False, "min_items guard missing 'min'/'limit'/'value' param"
        if digest.item_count < int(limit):
            return False, f"item_count {digest.item_count} is below min {int(limit)}"
        return True, ""

    if kind == "contains":
        needle = params.get(
            "pattern",
            params.get("text", params.get("substring", params.get("value", ""))),
        )
        needle_str = str(needle)
        use_regex = bool(params.get("regex", False))
        ignore_case = bool(params.get("ignore_case", True))
        haystack = _stringify_for_guard(raw_value)
        if use_regex:
            flags = re.IGNORECASE if ignore_case else 0
            if re.search(needle_str, haystack, flags) is None:
                return False, f"regex {needle_str!r} not found"
        else:
            hay = haystack.lower() if ignore_case else haystack
            nd = needle_str.lower() if ignore_case else needle_str
            if nd not in hay:
                return False, f"substring {needle_str!r} not found"
        return True, ""

    if kind == "not_error":
        if digest.kind == "error" or looks_like_error(raw_value):
            return False, f"error payload detected: {digest.preview}"
        return True, ""

    if kind == "json_has_keys":
        required_keys = list(params.get("keys", []))
        target = raw_value
        if isinstance(target, (bytes, bytearray)):
            target = bytes(target).decode("utf-8", errors="replace")
        if isinstance(target, str):
            try:
                target = json.loads(target)
            except (json.JSONDecodeError, ValueError):
                return False, "payload is not valid JSON"
        if isinstance(target, dict):
            missing = [k for k in required_keys if k not in target]
            if missing:
                return False, f"missing JSON keys: {missing}"
            return True, ""
        if isinstance(target, list):
            if not target:
                return False, "JSON list is empty; required keys missing"
            for idx, item in enumerate(target):
                if not isinstance(item, dict):
                    return False, f"list item {idx} is not a JSON object"
                missing = [k for k in required_keys if k not in item]
                if missing:
                    return False, f"list item {idx} missing JSON keys: {missing}"
            return True, ""
        return False, f"expected JSON dict or list of dicts, got {type(target).__name__}"

    return False, f"unknown guard kind: {kind!r}"


def _format_inlined_payload(raw: Any) -> str:
    """Serialize a terminal sink payload losslessly for inline observation."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw).decode("utf-8", errors="replace")
    return json.dumps(raw, ensure_ascii=False, default=str)


def _is_langchain_tool(obj: Any) -> bool:
    return (hasattr(obj, "ainvoke") or hasattr(obj, "invoke")) and not inspect.isfunction(obj)


def _extract_target_key(kwargs: dict[str, Any]) -> str:
    for key in ("file_path", "path", "rel_path", "target", "filename", "file"):
        val = kwargs.get(key)
        if isinstance(val, str) and val.strip():
            return normalize_target_key(val)
    return ""


def _resolve_workspace_file(root_dir: Path | None, target_key: str) -> Path | None:
    if root_dir is None or not target_key:
        return None
    try:
        candidate = (root_dir / target_key).resolve()
        root_res = root_dir.resolve()
        if candidate == root_res or root_res in candidate.parents:
            return candidate
    except OSError:
        return None
    return None


def _compute_proposed_write_sha256(
    kwargs: dict[str, Any],
    root_dir: Path | None,
    target_key: str,
) -> str:
    fpath = _resolve_workspace_file(root_dir, target_key)
    uses_crlf = False
    existing_bytes: bytes | None = None
    if fpath is not None and fpath.is_file():
        existing_bytes = fpath.read_bytes()
        uses_crlf = b"\r\n" in existing_bytes

    if "content" in kwargs and isinstance(kwargs["content"], str):
        text = kwargs["content"]
        if uses_crlf and "\r\n" not in text:
            text = text.replace("\n", "\r\n")
        return sha256_text(text)
    if "content" in kwargs and isinstance(kwargs["content"], (bytes, bytearray)):
        return sha256_bytes(bytes(kwargs["content"]))
    if "old_string" in kwargs and "new_string" in kwargs and existing_bytes is not None:
        existing = existing_bytes.decode("utf-8", errors="replace")
        old_s = str(kwargs["old_string"])
        new_s = str(kwargs["new_string"])
        if uses_crlf and "\r\n" not in old_s:
            old_s = old_s.replace("\n", "\r\n")
        if uses_crlf and "\r\n" not in new_s:
            new_s = new_s.replace("\n", "\r\n")
        if old_s in existing:
            if kwargs.get("replace_all"):
                return sha256_text(existing.replace(old_s, new_s))
            return sha256_text(existing.replace(old_s, new_s, 1))
    return sha256_bytes(canonical_bytes(kwargs))


def _detect_verification_pass(raw_value: Any) -> bool | None:
    if isinstance(raw_value, dict):
        for key in ("passed", "ok", "success"):
            if isinstance(raw_value.get(key), bool):
                return raw_value[key]
        if isinstance(raw_value.get("exit_code"), int):
            return raw_value["exit_code"] == 0
        status = str(raw_value.get("status", "")).upper()
        if status in {"PASS", "PASSED", "OK", "SUCCESS"}:
            return True
        if status in {"FAIL", "FAILED", "ERROR"}:
            return False
    if isinstance(raw_value, str):
        up = raw_value.upper()
        if re.search(
            r"\b[A-Z_]+\s*=\s*(?:FAIL|FAILED|ERROR)\b"
            r"|\bFAILED\s*\("
            r"|\bFAIL\s*\("
            r"|\b(?:RETURNCODE|EXIT|EXIT_CODE|CODE)\s*=\s*[1-9]\d*\b"
            r"|\bRETURNCODE\s*!=\s*0\b"
            r"|\b(?:ASSERTIONERROR|TRACEBACK)\b"
            r"|(?<!\b0\s)(?<!\bNO\s)\bFAILED\b",
            up,
        ):
            return False
        if re.search(r"\b[A-Z_]+\s*=\s*(?:PASS|PASSED|OK)\b|\b(?:PASSED|PASS|OK)\b", up):
            return True
    return None


def _snapshot_verified_hashes(
    ledger: EvidenceLedger | None,
    root_dir: Path | None,
    target_key: str,
) -> dict[str, str]:
    if root_dir is None:
        return {}
    keys: set[str] = set()
    if ledger is not None:
        keys.update(ledger.mutated_targets(scope="main"))
    if target_key:
        keys.add(target_key)
    snaps: dict[str, str] = {}
    for k in keys:
        fpath = _resolve_workspace_file(root_dir, k)
        if fpath is not None and fpath.is_file():
            digest = sha256_file(fpath)
            if digest is not None:
                snaps[k] = digest
    return snaps


def _safe_args_canonical(kwargs: dict[str, Any]) -> str:
    try:
        return json.dumps(kwargs, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return "{}"


class EAGExecutor:
    """Concurrent micro-DAG executor with guards, hedging, and handle offloading."""

    def __init__(
        self,
        tools: dict[str, Any],
        handle_store: HandleStore,
        *,
        register_dp_ops: bool = True,
        enable_guards: bool = True,
        enable_parallel: bool = True,
        enable_handles: bool = True,
        max_inline_chars: int = 8000,
        inline_threshold_bytes: int = 0,
        wave_inline_budget_bytes: int = 12288,
        evidence_ledger: EvidenceLedger | None = None,
        write_guard: IdempotentWriteGuard | None = None,
        agent_id: str = "root",
        execution_scope: Literal["main", "speculative"] = "main",
        root_dir: str | Path | None = None,
    ) -> None:
        self._handle_store = handle_store
        self._dp_op_names: set[str] = set()
        merged: dict[str, Any] = {}
        if register_dp_ops:
            dp_ops = handle_store.data_plane_ops()
            self._dp_op_names = set(dp_ops.keys())
            merged.update(dp_ops)
        merged.update(tools)
        self._tools = merged
        self._enable_guards = enable_guards
        self._enable_parallel = enable_parallel
        self._enable_handles = enable_handles
        self._max_inline_chars = max_inline_chars
        self._inline_threshold_bytes = max(0, int(inline_threshold_bytes))
        self._wave_inline_budget_bytes = max(0, int(wave_inline_budget_bytes))
        self._evidence_ledger = evidence_ledger
        self._write_guard = write_guard
        self._agent_id = agent_id
        self._execution_scope: Literal["main", "speculative"] = execution_scope
        self._root_dir = Path(root_dir) if root_dir is not None else None

    @property
    def evidence_ledger(self) -> EvidenceLedger | None:
        return self._evidence_ledger

    @property
    def write_guard(self) -> IdempotentWriteGuard | None:
        return self._write_guard

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def execution_scope(self) -> Literal["main", "speculative"]:
        return self._execution_scope

    @property
    def root_dir(self) -> Path | None:
        return self._root_dir

    @property
    def inline_threshold_bytes(self) -> int:
        return self._inline_threshold_bytes

    @property
    def wave_inline_budget_bytes(self) -> int:
        return self._wave_inline_budget_bytes

    @property
    def handle_store(self) -> HandleStore:
        return self._handle_store

    @property
    def tools(self) -> dict[str, Any]:
        return dict(self._tools)

    def register_tool(self, name: str, tool: Any) -> None:
        """Register or replace a tool handler in the executor."""
        self._tools[name] = tool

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

            for ref_name, _attr in _extract_refs(node.args):
                if ref_name in nodes:
                    deps[nid].add(ref_name)

        # Self-cycle check + reverse adjacency
        for nid, dep_set in deps.items():
            if nid in dep_set:
                raise ValueError(f"Cycle detected in EAG plan involving self-loop on {nid!r}")
            for d in dep_set:
                dependents[d].add(nid)

        # Kahn's topological check for cycles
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

        # Build speculative hedge groups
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

    def _resolve_op_name(self, op: str) -> str:
        """Resolve bare Data-Plane names (e.g. ``filter_lines`` -> ``dp.filter_lines``)."""
        if op in self._tools:
            return op
        dp_name = f"dp.{op}"
        if dp_name in self._tools:
            return dp_name
        return op

    def _resolve_args(
        self,
        value: Any,
        node_ids: set[str],
        completed_raw: dict[str, Any],
        completed_digests: dict[str, HandleDigest],
    ) -> Any:
        if isinstance(value, str):
            match = _REF_RE.match(value.strip())
            if match:
                ref_name, attr = match.group(1), match.group(2)
                if ref_name in node_ids:
                    if ref_name in completed_raw:
                        return _attr_from_payload(
                            completed_raw[ref_name],
                            completed_digests[ref_name],
                            attr,
                        )
                    raise KeyError(f"Referenced node {ref_name!r} has no completed result")
                if self._handle_store.has(ref_name):
                    digest = self._handle_store.get_digest(ref_name)
                    raw = self._handle_store.get_raw(ref_name)
                    return _attr_from_payload(raw, digest, attr)
                return value

            def _replace_embedded(m: re.Match[str]) -> str:
                ref_name, attr = m.group(1), m.group(2)
                if ref_name in node_ids:
                    if ref_name in completed_raw:
                        return _stringify_embedded_ref(
                            completed_raw[ref_name],
                            completed_digests[ref_name],
                            attr,
                        )
                    raise KeyError(f"Referenced node {ref_name!r} has no completed result")
                if self._handle_store.has(ref_name):
                    digest = self._handle_store.get_digest(ref_name)
                    raw = self._handle_store.get_raw(ref_name)
                    return _stringify_embedded_ref(raw, digest, attr)
                return m.group(0)

            return _EMBEDDED_REF_RE.sub(_replace_embedded, value)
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

    async def _invoke_tool(self, op: str, kwargs: dict[str, Any]) -> Any:
        resolved_op = self._resolve_op_name(op)
        if resolved_op not in self._tools:
            if self._execution_scope == "speculative":
                raise PermissionError(
                    f"Speculative execution forbids mutating/irreversible op: {op}"
                )
            raise KeyError(f"Unknown EAG operator/tool: {op!r}")
        tool = self._tools[resolved_op]
        if self._execution_scope == "speculative":
            safety = classify_tool_safety(resolved_op, tool)
            if safety in {"mutating", "irreversible"}:
                raise PermissionError(
                    f"Speculative execution forbids mutating/irreversible op: {resolved_op}"
                )
        if _is_langchain_tool(tool):
            if hasattr(tool, "ainvoke") and callable(tool.ainvoke):
                return await tool.ainvoke(kwargs)
            return await asyncio.to_thread(tool.invoke, kwargs)
        if inspect.iscoroutinefunction(tool):
            return await tool(**kwargs)
        if resolved_op in self._dp_op_names:
            return tool(**kwargs)
        result = await asyncio.to_thread(tool, **kwargs)
        if inspect.isawaitable(result):
            return await result
        return result

    def _transitive_dependents(
        self, start_id: str, dependents: dict[str, set[str]]
    ) -> set[str]:
        visited: set[str] = set()
        queue = deque(dependents.get(start_id, ()))
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            for nxt in dependents.get(cur, ()):
                if nxt not in visited:
                    queue.append(nxt)
        return visited

    async def execute(self, plan: EAGPlan) -> EAGExecutionReport:
        """Execute an ``EAGPlan`` DAG and return a compact ``EAGExecutionReport``."""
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
        # Any upstream node referenced via exact or embedded $node_id is an intermediate
        # data-plane producer and must NEVER be inlined into the control-plane observation.
        consumed_nodes: set[str] = set()
        for node in nodes.values():
            for ref_name, _attr in _extract_refs(node.args):
                if ref_name in node_ids:
                    consumed_nodes.add(ref_name)
        group_members: dict[str, set[str]] = defaultdict(set)
        for nid, grp in hedge_groups.items():
            group_members[grp].add(nid)

        completed_digests: dict[str, HandleDigest] = {}
        completed_raw: dict[str, Any] = {}
        node_durations: dict[str, float] = {}
        skipped_set: set[str] = set()
        failed_set: set[str] = set()
        won_groups: set[str] = set()
        tripped_guard: dict[str, Any] | None = None
        aborted_all = False

        running: dict[str, asyncio.Task[tuple[str, Any, float, dict[str, Any]]]] = {}
        pending: set[str] = set(nodes.keys())
        node_evidence_meta: dict[str, dict[str, Any]] = {}

        async def _run_node(
            nid: str, kwargs: dict[str, Any]
        ) -> tuple[str, Any, float, dict[str, Any]]:
            resolved_op = self._resolve_op_name(nodes[nid].op)
            tool_obj = self._tools.get(resolved_op)
            safety = classify_tool_safety(resolved_op, tool_obj)
            target_key = _extract_target_key(kwargs)
            args_canon = _safe_args_canonical(kwargs)
            start_ns = time.perf_counter_ns()
            t0 = time.perf_counter()

            # Check speculative safety + write idempotency before executing mutating ops
            if self._execution_scope == "speculative" and safety in {"mutating", "irreversible"}:
                end_ns = time.perf_counter_ns()
                if self._evidence_ledger is not None:
                    self._evidence_ledger.record(
                        tool_name=resolved_op,
                        safety_class=safety,
                        target_key=target_key,
                        args_canonical=args_canon,
                        content_sha256="",
                        handle_id=None,
                        ok=False,
                        passed_verification=None,
                        start_ns=start_ns,
                        end_ns=end_ns,
                        agent_id=self._agent_id,
                        scope=self._execution_scope,
                    )
                raise PermissionError(
                    f"Speculative execution forbids mutating/irreversible op: {resolved_op}"
                )

            effective_target_key = target_key
            proposed_sha = ""
            if safety == "mutating" and self._write_guard is not None:
                effective_target_key = target_key or f"__tool__:{resolved_op}"
                proposed_sha = _compute_proposed_write_sha256(
                    kwargs, self._root_dir, target_key
                )
                current_disk_sha = ""
                if target_key and self._root_dir is not None:
                    fpath_pre = _resolve_workspace_file(self._root_dir, target_key)
                    if fpath_pre is not None and fpath_pre.is_file():
                        current_disk_sha = sha256_file(fpath_pre) or ""
                decision, reason = self._write_guard.check_before_write(
                    effective_target_key,
                    proposed_sha,
                    current_disk_sha256=current_disk_sha,
                    scope=self._execution_scope,
                )
                if decision == "skip_duplicate":
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    end_ns = time.perf_counter_ns()
                    return (
                        nid,
                        reason,
                        elapsed_ms,
                        {
                            "resolved_op": resolved_op,
                            "safety": safety,
                            "target_key": effective_target_key,
                            "args_canonical": args_canon,
                            "content_sha256": proposed_sha,
                            "start_ns": start_ns,
                            "end_ns": end_ns,
                            "skipped_duplicate": True,
                            "passed_verification": None,
                            "verified_target_sha256s": {},
                        },
                    )
                if decision == "reject_conflict":
                    end_ns = time.perf_counter_ns()
                    if self._evidence_ledger is not None:
                        self._evidence_ledger.record(
                            tool_name=resolved_op,
                            safety_class=safety,
                            target_key=effective_target_key,
                            args_canonical=args_canon,
                            content_sha256=proposed_sha,
                            handle_id=None,
                            ok=False,
                            passed_verification=None,
                            start_ns=start_ns,
                            end_ns=end_ns,
                            agent_id=self._agent_id,
                            scope=self._execution_scope,
                        )
                    raise ValueError(reason)

            try:
                raw = await self._invoke_tool(nodes[nid].op, kwargs)
            except BaseException as exc:
                end_ns = time.perf_counter_ns()
                if self._evidence_ledger is not None and not isinstance(
                    exc, asyncio.CancelledError
                ):
                    self._evidence_ledger.record(
                        tool_name=resolved_op,
                        safety_class=safety,
                        target_key=target_key,
                        args_canonical=args_canon,
                        content_sha256="",
                        handle_id=None,
                        ok=False,
                        passed_verification=(False if safety == "sandbox_verify" else None),
                        start_ns=start_ns,
                        end_ns=end_ns,
                        agent_id=self._agent_id,
                        scope=self._execution_scope,
                    )
                raise

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            end_ns = time.perf_counter_ns()

            # Hash post-write file bytes when mutating a file under root_dir;
            # keep deterministic args hash for unnamed-target tool mutators.
            if safety == "mutating" and not target_key and proposed_sha:
                content_sha = proposed_sha
            else:
                content_sha = sha256_bytes(canonical_bytes(raw))
                if safety == "mutating" and self._root_dir is not None and target_key:
                    fpath = _resolve_workspace_file(self._root_dir, target_key)
                    if fpath is not None and fpath.is_file():
                        file_sha = sha256_file(fpath)
                        if file_sha is not None:
                            content_sha = file_sha

            passed_ver: bool | None = None
            verified_snaps: dict[str, str] = {}
            if safety == "sandbox_verify":
                passed_ver = _detect_verification_pass(raw)
                verified_snaps = _snapshot_verified_hashes(
                    self._evidence_ledger, self._root_dir, target_key
                )

            return (
                nid,
                raw,
                elapsed_ms,
                {
                    "resolved_op": resolved_op,
                    "safety": safety,
                    "target_key": effective_target_key,
                    "args_canonical": args_canon,
                    "content_sha256": content_sha,
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "skipped_duplicate": False,
                    "passed_verification": passed_ver,
                    "verified_target_sha256s": verified_snaps,
                },
            )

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
            if aborted_all:
                return
            ready = [
                nid
                for nid in list(pending)
                if deps[nid].issubset(completed_digests.keys())
            ]
            # Deterministic order matching plan declaration
            order = {n.node_id: idx for idx, n in enumerate(plan.nodes)}
            ready.sort(key=lambda nid: order[nid])
            has_inflight_mutating = any(
                classify_tool_safety(
                    self._resolve_op_name(nodes[rnid].op),
                    self._tools.get(self._resolve_op_name(nodes[rnid].op)),
                )
                == "mutating"
                for rnid in running
            )
            for nid in ready:
                if not self._enable_parallel and running:
                    # Wait for the single in-flight node unless hedging?
                    # Sequential ablation runs strictly one node at a time.
                    break
                if nid in hedge_groups and hedge_groups[nid] in won_groups:
                    pending.discard(nid)
                    skipped_set.add(nid)
                    continue
                resolved_op = self._resolve_op_name(nodes[nid].op)
                is_mutating = (
                    classify_tool_safety(resolved_op, self._tools.get(resolved_op))
                    == "mutating"
                )
                if is_mutating and has_inflight_mutating:
                    continue
                kwargs = self._resolve_args(
                    nodes[nid].args,
                    node_ids,
                    completed_raw,
                    completed_digests,
                )
                pending.discard(nid)
                running[nid] = asyncio.create_task(_run_node(nid, kwargs))
                if is_mutating:
                    has_inflight_mutating = True

        cancelled_tasks_to_drain: list[asyncio.Task[Any]] = []
        try:
            while pending or running:
                _schedule_ready()
                if not running:
                    # Any remaining pending nodes are blocked by skipped/failed deps.
                    _mark_skipped(set(pending))
                    break

                done_tasks, _ = await asyncio.wait(
                    set(running.values()),
                    return_when=asyncio.FIRST_COMPLETED,
                )

                # Map completed tasks back to node_ids in deterministic declaration order
                order = {n.node_id: idx for idx, n in enumerate(plan.nodes)}
                done_entries: list[tuple[str, asyncio.Task[tuple[str, Any, float, dict[str, Any]]]]] = []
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
                        # If a speculative sibling can still succeed, defer tripping.
                        if grp is not None:
                            survivors = [
                                m
                                for m in group_members[grp]
                                if m != nid
                                and (m in running or m in pending or m in remaining_batch)
                            ]
                            if survivors:
                                skipped_set.add(nid)
                                continue

                        on_fail = (
                            "abort_all"
                            if any(_coerce_guard(g).on_fail == "abort_all" for g in nodes[nid].guards)
                            else "abort_branch"
                        )
                        _record_trip(
                            {
                                "node_id": nid,
                                "guard": "tool_error",
                                "on_fail": on_fail,
                                "reason": f"{type(exc).__name__}: {exc}",
                                "preview": str(exc)[:160],
                            }
                        )
                        if on_fail == "abort_all":
                            aborted_all = True
                            cancelled_tasks_to_drain.extend(running.values())
                            _mark_skipped(set(pending) | set(running.keys()) | remaining_batch)
                            break
                        _mark_skipped(self._transitive_dependents(nid, dependents))
                        continue

                    _done_nid, raw, elapsed_ms, ev_meta = task.result()
                    digest = _store_result(nid, raw)
                    node_evidence_meta[nid] = ev_meta

                    if (
                        self._evidence_ledger is not None
                        and not ev_meta.get("skipped_duplicate")
                    ):
                        ok_flag = not (digest.kind == "error" or looks_like_error(raw))
                        if ev_meta["safety"] == "mutating" and self._write_guard is not None:
                            self._write_guard.record_after_write(
                                tool_name=ev_meta["resolved_op"],
                                target_key=ev_meta["target_key"],
                                args_canonical=ev_meta["args_canonical"],
                                content_sha256=ev_meta["content_sha256"],
                                handle_id=digest.handle_id if self._enable_handles else None,
                                ok=ok_flag,
                                start_ns=ev_meta["start_ns"],
                                end_ns=ev_meta["end_ns"],
                                agent_id=self._agent_id,
                                scope=self._execution_scope,
                            )
                        else:
                            self._evidence_ledger.record(
                                tool_name=ev_meta["resolved_op"],
                                safety_class=ev_meta["safety"],
                                target_key=ev_meta["target_key"],
                                args_canonical=ev_meta["args_canonical"],
                                content_sha256=ev_meta["content_sha256"],
                                handle_id=digest.handle_id if self._enable_handles else None,
                                ok=ok_flag,
                                passed_verification=ev_meta["passed_verification"],
                                verified_target_sha256s=ev_meta["verified_target_sha256s"],
                                start_ns=ev_meta["start_ns"],
                                end_ns=ev_meta["end_ns"],
                                agent_id=self._agent_id,
                                scope=self._execution_scope,
                            )

                    # Evaluate guards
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
                                if m != nid
                                and (m in running or m in pending or m in remaining_batch)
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

                    # Success!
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
            for t in list(running.values()):
                if not t.done():
                    t.cancel()
            all_drain = list({*running.values(), *cancelled_tasks_to_drain})
            if all_drain:
                await asyncio.gather(*all_drain, return_exceptions=True)

        wall_time_ms = (time.perf_counter() - t_start) * 1000.0

        # True DAG critical path over completed nodes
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

        # Preserve deterministic declaration order for skipped_nodes and inline budget
        order = {n.node_id: idx for idx, n in enumerate(plan.nodes)}
        skipped_sorted = sorted(skipped_set, key=lambda nid: order.get(nid, 10**9))

        inlined_payloads: dict[str, str] = {}
        inline_bytes_used = 0
        if self._enable_handles:
            seen_offloaded_sha: set[str] = set()
            raw_bytes_offloaded = 0
            ordered_completed = sorted(
                completed_digests.items(), key=lambda item: order.get(item[0], 10**9)
            )
            for nid, digest in ordered_completed:
                can_inline = (
                    self._inline_threshold_bytes > 0
                    and nid not in consumed_nodes
                    and digest.byte_size <= self._inline_threshold_bytes
                    and (inline_bytes_used + digest.byte_size) <= self._wave_inline_budget_bytes
                )
                if can_inline:
                    inlined_payloads[nid] = _format_inlined_payload(completed_raw[nid])
                    inline_bytes_used += digest.byte_size
                else:
                    if digest.sha256 not in seen_offloaded_sha:
                        seen_offloaded_sha.add(digest.sha256)
                        raw_bytes_offloaded += digest.byte_size
        else:
            raw_bytes_offloaded = 0

        zero_result_hints: dict[str, str] = {}
        wave_nodes_str = ",".join(sorted(node_ids)[:8]) or "(none)"
        handles_str = self._handle_store._format_available_handles(limit=8)
        diag_candidate_ids = sorted(
            set(completed_digests.keys()) | failed_set,
            key=lambda n: order.get(n, 10**9),
        )
        for nid in diag_candidate_ids:
            parts: list[str] = []
            # Unresolved $ref diagnostic (matched neither wave node_ids nor HandleStore IDs/aliases)
            seen_unresolved: set[str] = set()
            for ref_name, _attr in _extract_refs(nodes[nid].args):
                if (
                    ref_name not in seen_unresolved
                    and ref_name not in node_ids
                    and not self._handle_store.has(ref_name)
                ):
                    seen_unresolved.add(ref_name)
                    parts.append(
                        f"[DIAGNOSTIC: unresolved reference '${ref_name}' in {nid} args; "
                        f"valid wave nodes={wave_nodes_str} handles={handles_str}]"
                    )

            if nid in completed_digests:
                digest = completed_digests[nid]
                raw_val = completed_raw[nid]
                # Error payload diagnostic (when not_error guard did not already trip)
                if digest.kind == "error" or looks_like_error(raw_val):
                    parts.append(
                        f"[DIAGNOSTIC: error output on {nid}: {digest.preview[:140]}]"
                    )
                else:
                    resolved_op = self._resolve_op_name(nodes[nid].op)
                    is_empty = (
                        digest.item_count == 0
                        or raw_val is None
                        or (not isinstance(raw_val, bool) and raw_val == 0)
                        or raw_val == []
                        or raw_val == {}
                        or raw_val == ""
                    )
                    if resolved_op in _DIAGNOSTIC_DP_OPS and is_empty:
                        for ref_name, _attr in _extract_refs(nodes[nid].args):
                            up_digest: HandleDigest | None = None
                            if ref_name in completed_digests:
                                up_digest = completed_digests[ref_name]
                            elif self._handle_store.has(ref_name):
                                up_digest = self._handle_store.get_digest(ref_name)
                            if up_digest is None:
                                continue
                            if up_digest.item_count >= 1 or up_digest.byte_size >= 32:
                                hid = (
                                    up_digest.handle_id
                                    if up_digest.handle_id.startswith("$")
                                    else f"${up_digest.handle_id}"
                                )
                                prev = up_digest.preview[:80]
                                parts.append(
                                    f"[DIAGNOSTIC: 0/empty result from non-empty upstream {hid} "
                                    f"({up_digest.item_count} items, {up_digest.byte_size}B, "
                                    f"schema={up_digest.schema_summary}, preview={prev}); "
                                    f"check filter pattern, JSON keys, or file read line limit!]"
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
