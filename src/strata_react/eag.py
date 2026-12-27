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
from collections.abc import Callable
from typing import Any

from strata_react.handles import (
    MAX_DIAG_BYTES,
    HandleStore,
    _ACTIVE_DIAG_SINK,
    _count_items,
    _detect_kind,
    _extract_dotted_path_strict,
    _extract_target_paths,
    _is_mutating_op,
    _normalize_preview,
    _parse_json_or_jsonl,
    _summarize_schema,
    canonical_bytes,
    clamp_utf8_bytes,
    looks_like_error,
)
from strata_react.types import (
    EAGExecutionReport,
    EAGNode,
    EAGPlan,
    EpistemicGuard,
    HandleDigest,
)

# Requires [A-Za-z_] immediately after '$' so currency literals ($15000, $12.50) NEVER match.
_REF_RE = re.compile(
    r"^\$([A-Za-z_][A-Za-z0-9_-]*)((?:\.[A-Za-z0-9_-]+|\[\d+\]|\[\*\])+)?$"
)
_EMBEDDED_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_\\$])\$([A-Za-z_][A-Za-z0-9_-]*)((?:\.[A-Za-z0-9_-]+|\[\d+\]|\[\*\])+)?(?![A-Za-z0-9_])"
)
_META_ATTRS_STRICT = frozenset({"preview", "uri", "handle_id", "raw", "data"})
_META_ATTRS_FALLBACK = frozenset({"text", "items"})
_INTERNAL_ARG_KEYS = {"_hedge_group"}
_EMBEDDED_SCALAR_MAX_CHARS = 240
_DIAGNOSTIC_DP_OPS = {
    "dp.filter_lines",
    "dp.json_select",
    "dp.regex_extract",
    "dp.aggregate",
    "dp.top_k",
    "dp.sort_by",
    "dp.compute",
    "dp.render_template",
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


def _resolve_ref_attr(
    raw: Any,
    digest: HandleDigest,
    path_suffix: str | None,
    *,
    source_label: str = "$ref",
) -> Any:
    """Resolve optional v0.4 meta-attr OR generalized dotted JSON path against *raw*."""
    if not path_suffix:
        return raw
    bare_attr = (
        path_suffix[1:]
        if path_suffix.startswith(".") and "." not in path_suffix[1:] and "[" not in path_suffix
        else None
    )
    if bare_attr in _META_ATTRS_STRICT:
        return _attr_from_payload(raw, digest, bare_attr)

    parsed = _parse_json_or_jsonl(raw)
    if bare_attr in _META_ATTRS_FALLBACK:
        if isinstance(parsed, dict) and bare_attr in parsed:
            return parsed[bare_attr]
        return _attr_from_payload(raw, digest, bare_attr)

    if isinstance(parsed, (dict, list)):
        ok, val, err = _extract_dotted_path_strict(parsed, path_suffix, source_label=source_label)
        if ok:
            return val
        raise KeyError(err)

    raise KeyError(
        clamp_utf8_bytes(
            f"Cannot traverse '{path_suffix}' on {digest.kind} {source_label} ({type(raw).__name__})"
        )
    )


def _stringify_embedded_ref(
    raw: Any,
    digest: HandleDigest,
    path_suffix: str | None,
    *,
    source_label: str = "$ref",
) -> str:
    """Render a resolved reference safely for interpolation inside a larger string."""
    val = _resolve_ref_attr(raw, digest, path_suffix, source_label=source_label)
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        if path_suffix in {".preview", ".uri", ".handle_id", ".text", "preview", "uri", "handle_id", "text"}:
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
        enable_transactions: bool = False,
        transaction_overlay: Any = None,
        on_tx_begin: Callable[[EAGPlan], Any] | None = None,
        on_tx_commit: Callable[[EAGPlan, EAGExecutionReport], Any] | None = None,
        on_tx_rollback: Callable[[EAGPlan, dict[str, Any]], Any] | None = None,
        deduplicate_identical_mutations: bool = False,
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
        self._enable_transactions = bool(
            enable_transactions
            or transaction_overlay is not None
            or on_tx_begin is not None
            or on_tx_commit is not None
            or on_tx_rollback is not None
        )
        self._transaction_overlay = transaction_overlay
        self._on_tx_begin = on_tx_begin
        self._on_tx_commit = on_tx_commit
        self._on_tx_rollback = on_tx_rollback
        self._deduplicate_identical_mutations = bool(deduplicate_identical_mutations)
        self._mutation_history: dict[tuple[str, str], dict[str, Any]] = {}
        self._mutation_by_path: dict[str, set[tuple[str, str]]] = defaultdict(set)

    def reset_mutation_history(self) -> None:
        """Clear cached successful mutation signatures used by idempotent dedup."""
        self._mutation_history.clear()
        self._mutation_by_path.clear()

    def _mutation_target_keys(self, resolved_op: str, kwargs: dict[str, Any]) -> list[str]:
        paths = _extract_target_paths(kwargs)
        return paths if paths else [f"__op__:{resolved_op}"]

    def _mutation_sig(self, resolved_op: str, kwargs: dict[str, Any]) -> tuple[str, str]:
        return (
            resolved_op,
            json.dumps(kwargs, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str),
        )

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
            stripped = value.strip()
            match = _REF_RE.match(stripped)
            if match:
                ref_name, path_suffix = match.group(1), match.group(2)
                if ref_name in node_ids:
                    if ref_name in completed_raw:
                        return _resolve_ref_attr(
                            completed_raw[ref_name],
                            completed_digests[ref_name],
                            path_suffix,
                            source_label=stripped,
                        )
                    raise KeyError(f"Referenced node {ref_name!r} has no completed result")
                if self._handle_store.has(ref_name):
                    digest = self._handle_store.get_digest(ref_name)
                    raw = self._handle_store.get_raw(ref_name)
                    return _resolve_ref_attr(raw, digest, path_suffix, source_label=stripped)
                return value

            def _replace_embedded(m: re.Match[str]) -> str:
                ref_name, path_suffix = m.group(1), m.group(2)
                src_label = m.group(0)
                if ref_name in node_ids:
                    if ref_name in completed_raw:
                        return _stringify_embedded_ref(
                            completed_raw[ref_name],
                            completed_digests[ref_name],
                            path_suffix,
                            source_label=src_label,
                        )
                    raise KeyError(f"Referenced node {ref_name!r} has no completed result")
                if self._handle_store.has(ref_name):
                    digest = self._handle_store.get_digest(ref_name)
                    raw = self._handle_store.get_raw(ref_name)
                    return _stringify_embedded_ref(
                        raw,
                        digest,
                        path_suffix,
                        source_label=src_label,
                    )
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
            raise KeyError(f"Unknown EAG operator/tool: {op!r}")
        tool = self._tools[resolved_op]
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
        node_diags: dict[str, list[str]] = defaultdict(list)
        idempotent_noops: dict[str, dict[str, Any]] = {}
        wave_mut_keys_added: list[tuple[tuple[str, str], list[str]]] = []
        skipped_set: set[str] = set()
        failed_set: set[str] = set()
        won_groups: set[str] = set()
        tripped_guard: dict[str, Any] | None = None
        aborted_all = False

        # Snapshot pre-wave mutation history so abort_all / exceptions restore cleanly.
        mut_hist_snapshot = (
            dict(self._mutation_history) if self._deduplicate_identical_mutations else None
        )
        mut_path_snapshot = (
            {k: set(v) for k, v in self._mutation_by_path.items()}
            if self._deduplicate_identical_mutations
            else None
        )

        tx_active = False
        tx_settled = False
        if self._enable_transactions:
            tx_active = True
            if self._on_tx_begin is not None:
                res = self._on_tx_begin(plan)
                if inspect.isawaitable(res):
                    await res
            if self._transaction_overlay is not None and hasattr(self._transaction_overlay, "begin"):
                begin_fn = self._transaction_overlay.begin
                if callable(begin_fn):
                    bres = begin_fn()
                    if inspect.isawaitable(bres):
                        await bres

        running: dict[str, asyncio.Task[tuple[str, Any, float, list[str], bool, dict[str, Any], str]]] = {}
        pending: set[str] = set(nodes.keys())

        async def _run_node(
            nid: str, kwargs: dict[str, Any]
        ) -> tuple[str, Any, float, list[str], bool, dict[str, Any], str]:
            t0 = time.perf_counter()
            resolved_op = self._resolve_op_name(nodes[nid].op)
            if self._deduplicate_identical_mutations and _is_mutating_op(resolved_op):
                sig = self._mutation_sig(resolved_op, kwargs)
                cached = self._mutation_history.get(sig)
                if cached is not None:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return (
                        nid,
                        cached["raw"],
                        elapsed_ms,
                        [
                            clamp_utf8_bytes(
                                f"[IDEMPOTENT_NOOP] skipped duplicate {resolved_op} (prior ${cached['digest'].handle_id})",
                                MAX_DIAG_BYTES,
                            )
                        ],
                        True,
                        kwargs,
                        resolved_op,
                    )
            sink: list[str] = []
            tok = _ACTIVE_DIAG_SINK.set(sink)
            try:
                raw = await self._invoke_tool(nodes[nid].op, kwargs)
            finally:
                _ACTIVE_DIAG_SINK.reset(tok)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return nid, raw, elapsed_ms, sink, False, kwargs, resolved_op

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
                nid
                for nid in list(pending)
                if deps[nid].issubset(completed_digests.keys())
            ]
            # Deterministic order matching plan declaration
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
                    # Any remaining pending nodes are blocked by skipped/failed deps.
                    _mark_skipped(set(pending))
                    break

                done_tasks, _ = await asyncio.wait(
                    set(running.values()),
                    return_when=asyncio.FIRST_COMPLETED,
                )

                # Map completed tasks back to node_ids in deterministic declaration order
                order = {n.node_id: idx for idx, n in enumerate(plan.nodes)}
                done_entries: list[tuple[str, asyncio.Task[tuple[str, Any, float]]]] = []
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

                    _done_nid, raw, elapsed_ms, sink, was_noop, node_kwargs, resolved_op = task.result()
                    if sink:
                        node_diags[nid].extend(clamp_utf8_bytes(s, MAX_DIAG_BYTES) for s in sink)
                    if was_noop:
                        sig = self._mutation_sig(resolved_op, node_kwargs)
                        digest = self._mutation_history[sig]["digest"]
                        idempotent_noops[nid] = {
                            "op": resolved_op,
                            "handle_id": digest.handle_id,
                            "reason": "duplicate_identical_mutation",
                        }
                    else:
                        digest = _store_result(nid, raw)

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

                    if resolved_op not in self._dp_op_names and not was_noop:
                        is_err_out = digest.kind == "error" or looks_like_error(raw)
                        if hasattr(self._handle_store, "record_provenance"):
                            self._handle_store.record_provenance(
                                resolved_op,
                                node_kwargs,
                                digest.handle_id,
                                digest.sha256,
                                digest.byte_size,
                                status="error" if is_err_out else "ok",
                            )
                        if (
                            self._deduplicate_identical_mutations
                            and _is_mutating_op(resolved_op)
                            and not is_err_out
                        ):
                            t_paths = self._mutation_target_keys(resolved_op, node_kwargs)
                            for tp in t_paths:
                                for old_sig in list(self._mutation_by_path.pop(tp, ())):
                                    self._mutation_history.pop(old_sig, None)
                            sig = self._mutation_sig(resolved_op, node_kwargs)
                            self._mutation_history[sig] = {
                                "raw": raw,
                                "digest": digest,
                                "paths": tuple(t_paths),
                            }
                            for tp in t_paths:
                                self._mutation_by_path[tp].add(sig)
                            wave_mut_keys_added.append((sig, t_paths))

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
        except BaseException as exc:
            if mut_hist_snapshot is not None and mut_path_snapshot is not None:
                self._mutation_history = mut_hist_snapshot
                self._mutation_by_path = defaultdict(set, mut_path_snapshot)
            if tx_active and not tx_settled:
                info = {"node_id": "wave", "guard": "exception", "on_fail": "abort_all", "reason": f"{type(exc).__name__}: {exc}"}
                if self._on_tx_rollback is not None:
                    rb_res = self._on_tx_rollback(plan, info)
                    if inspect.isawaitable(rb_res):
                        await rb_res
                if self._transaction_overlay is not None and hasattr(self._transaction_overlay, "rollback"):
                    rb_fn = self._transaction_overlay.rollback
                    if callable(rb_fn):
                        ov_rb = rb_fn()
                        if inspect.isawaitable(ov_rb):
                            await ov_rb
                tx_settled = True
            raise
        finally:
            pending_drain = [t for t in cancelled_tasks_to_drain if not t.done()]
            if pending_drain:
                await asyncio.gather(*pending_drain, return_exceptions=True)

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

            # Per-node <200B fuzzy diagnostics emitted by dp.* operators
            for dmsg in node_diags.get(nid, ()):
                clamped = clamp_utf8_bytes(dmsg, MAX_DIAG_BYTES)
                if clamped not in parts:
                    parts.append(clamped)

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
        object.__setattr__(report, "_idempotent_noops", idempotent_noops)

        tx_status = "disabled"
        if tx_active and not tx_settled:
            should_rollback = bool(
                tripped_guard is not None and tripped_guard.get("on_fail") == "abort_all"
            )
            if should_rollback:
                if mut_hist_snapshot is not None and mut_path_snapshot is not None:
                    self._mutation_history = mut_hist_snapshot
                    self._mutation_by_path = defaultdict(set, mut_path_snapshot)
                if self._on_tx_rollback is not None:
                    rb_res = self._on_tx_rollback(plan, tripped_guard or {})
                    if inspect.isawaitable(rb_res):
                        await rb_res
                if self._transaction_overlay is not None and hasattr(self._transaction_overlay, "rollback"):
                    rb_fn = self._transaction_overlay.rollback
                    if callable(rb_fn):
                        ov_rb = rb_fn()
                        if inspect.isawaitable(ov_rb):
                            await ov_rb
                tx_status = "rolled_back"
            else:
                if self._on_tx_commit is not None:
                    cm_res = self._on_tx_commit(plan, report)
                    if inspect.isawaitable(cm_res):
                        await cm_res
                tx_status = "committed"
                if self._transaction_overlay is not None and hasattr(self._transaction_overlay, "commit"):
                    cm_fn = self._transaction_overlay.commit
                    if callable(cm_fn):
                        ov_cm = cm_fn()
                        if inspect.isawaitable(ov_cm):
                            ov_cm = await ov_cm
                        if hasattr(ov_cm, "ok") or hasattr(ov_cm, "committed"):
                            if not bool(getattr(ov_cm, "ok", getattr(ov_cm, "committed", True))):
                                tx_status = "commit_failed"
                        elif isinstance(ov_cm, dict):
                            if ov_cm.get("ok") is False or ov_cm.get("committed") is False:
                                tx_status = "commit_failed"
            tx_settled = True
        elif (
            tripped_guard is not None
            and tripped_guard.get("on_fail") == "abort_all"
            and mut_hist_snapshot is not None
            and mut_path_snapshot is not None
        ):
            self._mutation_history = mut_hist_snapshot
            self._mutation_by_path = defaultdict(set, mut_path_snapshot)
        object.__setattr__(report, "_tx_status", tx_status)
        return report
