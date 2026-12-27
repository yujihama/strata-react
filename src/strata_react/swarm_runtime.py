"""Prefix-Coherent Subagent Swarm Runtime for STRATA-ReAct (Pillar IV, v0.5).

Executes concurrent DAGs of heterogeneous subagents (`explorer`, `analyzer`,
`patcher`, `verifier`, or arbitrary custom roles) while sharing a 100%
byte-identical ``[Tier 0 (+ Pinned Task + Tier 1)]`` KV-cache prefix per model
pool and injecting role specialization strictly into late-bound ``Tier 1.5``.

v0.5 production upgrades:
- Default-ON continuous event-driven DAG scheduler (``enable_continuous_dag=True``,
  ``asyncio.FIRST_COMPLETED`` readiness; ``False`` preserves legacy barrier path).
- Immediate ``hedge_group`` early downstream unblocking + winner handle redirect
  (supports both sibling-ID and hedge-group-name dependencies, cross-level hedges,
  and best-fallback resolution when all siblings fail/low-confidence).
- Default-ON upstream-failure branch short-circuiting
  (``short_circuit_on_failure=True``) preserving healthy & hedged-backup branches.
- Optional ``max_concurrency`` with structural critical-path priority admission
  (``critical_path``, ``out_degree``, ``depth``, or ``fifo``; zero oracle access;
  always eager hedge admission — ``defer_backups`` was falsified and omitted).
- Opt-in heterogeneous ``role_models`` routing preserving byte-identical Tier-0/1
  prefix coherence per model pool with per-pool ``strata_prompt_cache_key``.
- Default-ON Role/Intent- & Guard-Verified 1-Turn Leaf Auto-Commit
  (``enable_one_turn_leaf_commit=True``; rejects naive unconditional 1-turn exit).
- Optional ``catalog_store`` / ``catalog_handle_id`` read-through for
  ``$h_tool_catalog`` inspection inside subagents.
- Optional duck-typed COW ``overlay_factory`` hook (commit winner / rollback
  losers and failures cleanly).
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import heapq
import inspect
import json
import re
import time
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from strata_react.abi import KernelABI
from strata_react.eag import EAGExecutor
from strata_react.epochs import StratifiedContextManager, count_tokens
from strata_react.handles import HandleStore, looks_like_error, normalize_handle_id
from strata_react.types import (
    EAGExecutionReport,
    EAGNode,
    EAGPlan,
    EpistemicGuard,
    HandleDigest,
    SubagentContractEnvelope,
    SubagentTaskSpec,
)

DEFAULT_ROLE_CAPSULES: dict[str, str] = {
    "explorer": (
        "Role: explorer (leaf worker — NEVER call `delegate_wave`). Batch discovery into one "
        "`execute_eag` wave; do not modify state. Return ONLY single-line JSON: "
        '{"status":"ok","digest":"<=40 words exact facts + $h IDs","confidence":0.95}'
    ),
    "analyzer": (
        "Role: analyzer (leaf worker — NEVER call `delegate_wave`). Batch `dp.*` and surgical "
        "`inspect_handle` calls; verify metrics. Return ONLY single-line JSON: "
        '{"status":"ok","digest":"<=40 words exact facts + $h IDs","confidence":0.95}'
    ),
    "patcher": (
        "Role: patcher (leaf worker — NEVER call `delegate_wave`). Batch reads/edits/guards into "
        "minimal `execute_eag` waves. Return ONLY single-line JSON: "
        '{"status":"ok","digest":"<=40 words exact facts + $h IDs","confidence":0.95}'
    ),
    "verifier": (
        "Role: verifier (leaf worker — NEVER call `delegate_wave`). Verify invariants/tests with "
        "guards. Return ONLY single-line JSON: "
        '{"status":"ok","digest":"<=40 words exact facts + $h IDs","confidence":0.95}'
    ),
}

PriorityPolicy = Literal["critical_path", "out_degree", "depth", "fifo"]

_MAX_ABLATION_PROSE_CHARS = 16_000
_MAX_ABLATION_INLINE_CHARS = 100_000
_STATUS_RANK = {"ok": 3, "partial": 2, "surprise": 1, "failed": 0}

_READ_ONLY_ELIGIBLE_ROLES = frozenset({"explorer", "analyzer", "verifier"})
_MUTATING_ROLES = frozenset({"patcher", "editor", "fixer", "writer", "implementer"})

_MUTATION_INTENT_RE = re.compile(
    r"\b(?:patch|edit|write|modify|update|rewrite|create|delete|remove|apply|remediate)\b"
    r"|\bfix\s+(?:the\s+|this\s+)?(?:bug|code|file|config|issue|retry|discount|backoff|module|error)\b",
    re.IGNORECASE,
)
_VERIFY_INTENT_RE = re.compile(
    r"\b(?:re-?run|verify|pytest|unittest|run_tests?|test_suite|confirm\s+pass|validate\s+fix|check\s+tests?)\b",
    re.IGNORECASE,
)
_MUTATION_OP_RE = re.compile(
    r"(?:^|\.|_)(?:write|edit|patch|update|create|delete|remove|put|set|apply|save|remediate)(?:$|_)",
    re.IGNORECASE,
)
_VERIFY_OP_RE = re.compile(
    r"(?:^|\.|_)(?:verify|test|unittest|pytest|check|validate|lint|assert)(?:$|_)",
    re.IGNORECASE,
)
_DIAG_MARKER_RE = re.compile(
    r"\[DIAGNOSTIC:|Key\s+'[^']+'\s+missing|did you mean:|tripped_guard:|^\s*ERROR:",
    re.IGNORECASE | re.MULTILINE,
)
_PROSE_INTENT_RE = re.compile(
    r"\b(?:explain\s+why|root[\s-]+cause\s+narrative|prose\s+summary|write\s+a\s+paragraph|recommend\s+architecture)\b",
    re.IGNORECASE,
)
_TRUNCATED_HEADER_RE = re.compile(r"items\s+(\d+):(\d+)/(\d+)")


@dataclass(frozen=True)
class AutoCommitDecision:
    """Decision emitted by the Role/Intent- & Guard-Verified 1-Turn Leaf Auto-Commit gate."""

    should_commit: bool
    reason: str
    status: Literal["ok", "partial", "surprise", "failed"] = "ok"
    digest: str = ""
    confidence: float = 0.0


@dataclass(frozen=True)
class TaskScheduleEvent:
    """Per-task timing, routing, and lifecycle record captured during ``run_wave``."""

    task_id: str
    role: str
    model_name: str
    hedge_group: str | None
    ready_at_ms: float
    started_at_ms: float | None
    finished_at_ms: float
    wait_ms: float
    exec_ms: float
    status: str
    priority_key: tuple[float, ...]
    cancelled_by: str | None = None
    short_circuited_by: tuple[str, ...] = ()
    resolved_via: str | None = None
    turns_used: int = 0
    invoked_llm: bool = False
    auto_committed_turn1: bool = False
    escalated: bool = False
    overlay_outcome: str | None = None


@dataclass
class SchedulerMetrics:
    """Wave-level telemetry for auditing DAG execution and per-pool prefix coherence."""

    continuous_dag: bool
    short_circuit_on_failure: bool
    priority_policy: str
    max_concurrency: int | None
    total_wall_ms: float
    drain_ms: float
    max_concurrent_observed: int
    peak_queue_depth: int
    hedge_wins: dict[str, str] = field(default_factory=dict)
    hedge_cancellations: list[str] = field(default_factory=list)
    short_circuited_tasks: list[str] = field(default_factory=list)
    auto_committed_tasks: list[str] = field(default_factory=list)
    escalated_task_ids: list[str] = field(default_factory=list)
    slack_spec_decisions: list[dict[str, Any]] = field(default_factory=list)
    llm_tasks_launched: int = 0
    llm_tasks_completed: int = 0
    events: list[TaskScheduleEvent] = field(default_factory=list)


def _extract_plain_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if "text" in block:
                    parts.append(str(block["text"]))
                else:
                    parts.append(json.dumps(block, sort_keys=True, ensure_ascii=False))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    if content is None:
        return ""
    if isinstance(content, Mapping):
        return json.dumps(dict(content), sort_keys=True, ensure_ascii=False)
    return str(content)


def _serialize_wire_message(message: BaseMessage) -> str:
    role = getattr(message, "type", message.__class__.__name__.lower())
    text = _extract_plain_text(message.content)
    parts: list[str] = [f"[{role}]"]
    if isinstance(message, ToolMessage):
        meta: list[str] = []
        if message.name:
            meta.append(f"name={message.name}")
        if message.tool_call_id:
            meta.append(f"id={message.tool_call_id}")
        if meta:
            parts.append(f"({','.join(meta)})")
    if text:
        parts.append(text)
    if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
        calls_json = json.dumps(
            message.tool_calls,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        parts.append(f"tool_calls={calls_json}")
    return " ".join(parts)


def truncate_to_tokens(
    text: str,
    max_tokens: int,
    encoding_name: str = "cl100k_base",
) -> str:
    """Truncate *text* deterministically so ``count_tokens(result) <= max_tokens``."""
    clean = " ".join(text.split())
    if max_tokens <= 0 or not clean:
        return ""
    if count_tokens(clean, encoding_name) <= max_tokens:
        return clean

    ellipsis = "..."
    ellipsis_toks = count_tokens(ellipsis, encoding_name)
    budget = max(0, max_tokens - ellipsis_toks)
    if budget == 0:
        return ellipsis if ellipsis_toks <= max_tokens else ""

    lo, hi = 0, len(clean)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = clean[:mid].rstrip()
        if count_tokens(candidate, encoding_name) <= budget:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1

    out = f"{best}{ellipsis}" if best else ellipsis
    while out and count_tokens(out, encoding_name) > max_tokens:
        if best:
            best = best[:-1].rstrip()
            out = f"{best}{ellipsis}" if best else ellipsis
        else:
            out = out[:-1]
    return out


def parse_eag_plan(raw: Mapping[str, Any]) -> EAGPlan:
    """Parse an ``execute_eag`` argument mapping into a typed ``EAGPlan``."""
    nodes: list[EAGNode] = []
    for idx, item in enumerate(raw.get("nodes") or []):
        if isinstance(item, EAGNode):
            nodes.append(item)
            continue
        if not isinstance(item, Mapping):
            raise TypeError(f"EAG node at index {idx} must be a mapping or EAGNode")

        raw_node_id = item.get("node_id") if item.get("node_id") not in (None, "") else item.get("id")
        if raw_node_id in (None, ""):
            raise KeyError(f"EAG node at index {idx} missing 'node_id' (or alias 'id')")
        raw_op = item.get("op")
        if raw_op in (None, ""):
            raw_op = item.get("tool")
        if raw_op in (None, ""):
            raw_op = item.get("action")
        if raw_op in (None, ""):
            raise KeyError(f"EAG node {raw_node_id!r} missing 'op' (or alias 'tool'/'action')")

        raw_args = item.get("args")
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
                node_args = dict(parsed_args) if isinstance(parsed_args, Mapping) else {}
            except json.JSONDecodeError:
                node_args = {}
        elif isinstance(raw_args, Mapping):
            node_args = dict(raw_args)
        else:
            node_args = {}

        if item.get("hedge_group") and "_hedge_group" not in node_args:
            node_args["_hedge_group"] = str(item["hedge_group"])

        guards: list[EpistemicGuard] = []
        for g in item.get("guards") or []:
            if isinstance(g, EpistemicGuard):
                guards.append(g)
            elif isinstance(g, str):
                kind_name = g.strip()
                if not kind_name:
                    continue
                guards.append(EpistemicGuard(kind=kind_name))  # type: ignore[arg-type]
            elif isinstance(g, Mapping):
                guard_kind = g.get("kind") or g.get("type") or g.get("guard")
                if not guard_kind:
                    raise KeyError(f"EAG guard on node {raw_node_id!r} missing 'kind'")
                params = dict(g.get("params") or {})
                for gk, gv in g.items():
                    if gk not in ("kind", "type", "guard", "params", "on_fail"):
                        params.setdefault(gk, gv)
                guards.append(
                    EpistemicGuard(
                        kind=str(guard_kind),  # type: ignore[arg-type]
                        params=params,
                        on_fail=g.get("on_fail", "abort_branch"),
                    )
                )
            else:
                raise TypeError(f"EAG guard on node {raw_node_id!r} must be a mapping or string")

        nodes.append(
            EAGNode(
                node_id=str(raw_node_id),
                op=str(raw_op),
                args=node_args,
                depends_on=[str(d) for d in (item.get("depends_on") or [])],
                guards=guards,
                speculative=bool(item.get("speculative", False)),
            )
        )
    return EAGPlan(
        nodes=nodes,
        goal_note=str(raw.get("goal_note") or ""),
        fold_epoch_on_success=bool(raw.get("fold_epoch_on_success", False)),
        completed_subgoal=str(raw.get("completed_subgoal") or ""),
    )


def parse_subagent_tasks(raw_tasks: Sequence[Any]) -> list[SubagentTaskSpec]:
    """Parse ``delegate_wave`` task specs into typed ``SubagentTaskSpec`` items."""
    specs: list[SubagentTaskSpec] = []
    for idx, item in enumerate(raw_tasks):
        if isinstance(item, SubagentTaskSpec):
            specs.append(item)
            continue
        if not isinstance(item, Mapping):
            raise TypeError(f"Subagent task at index {idx} must be a mapping or SubagentTaskSpec")
        role = str(item.get("role") or "analyzer")
        raw_task_id = item.get("task_id") if item.get("task_id") not in (None, "") else item.get("id")
        task_id = str(raw_task_id) if raw_task_id not in (None, "") else f"{role}_{idx + 1}"
        raw_objective = item.get("objective")
        if raw_objective in (None, ""):
            raw_objective = item.get("task")
        if raw_objective in (None, ""):
            raw_objective = item.get("prompt")
        if raw_objective in (None, ""):
            raise KeyError(
                f"Subagent task {task_id!r} missing 'objective' (or alias 'task'/'prompt')"
            )
        raw_handles = item.get("input_handles")
        if isinstance(raw_handles, str):
            input_handles = [raw_handles] if raw_handles.strip() else []
        else:
            input_handles = [str(h) for h in (raw_handles or [])]
        raw_deps = item.get("depends_on")
        if isinstance(raw_deps, str):
            depends_on = [raw_deps.strip()] if raw_deps.strip() else []
        else:
            depends_on = [str(d).strip() for d in (raw_deps or []) if str(d).strip()]
        hedge_raw = item.get("hedge_group")
        spec = SubagentTaskSpec(
            task_id=task_id,
            role=role,
            objective=str(raw_objective),
            input_handles=input_handles,
            max_turns=max(1, int(item.get("max_turns", 4))),
            hedge_group=str(hedge_raw) if hedge_raw not in (None, "") else None,
        )
        if depends_on:
            object.__setattr__(spec, "_depends_on", depends_on)
        if "auto_commit_eligible" in item and item["auto_commit_eligible"] is not None:
            object.__setattr__(spec, "_auto_commit_eligible", bool(item["auto_commit_eligible"]))
        specs.append(spec)
    return specs


def _format_zero_result_hints(report: EAGExecutionReport) -> list[str]:
    hints = getattr(report, "_zero_result_hints", None)
    if not hints:
        return []
    if isinstance(hints, Mapping):
        return [f"  {nid}: {msg}" for nid, msg in hints.items()]
    if isinstance(hints, (list, tuple)):
        return [f"  {msg}" for msg in hints]
    return [f"  {hints}"]


def render_eag_observation(
    report: EAGExecutionReport,
    *,
    enable_handles: bool,
) -> str:
    """Format an ``EAGExecutionReport`` for the LLM tool observation channel."""
    hint_lines = _format_zero_result_hints(report)
    if enable_handles:
        inlined_payloads: Mapping[str, str] = getattr(report, "_inlined_payloads", None) or {}
        if not inlined_payloads:
            base = report.to_control_plane_observation()
            return "\n".join([base, *hint_lines]) if hint_lines else base

        status = "GUARD_TRIPPED" if report.tripped_guard is not None else "OK"
        lines = [
            (
                f"EAG_REPORT [{status}] completed={len(report.completed_nodes)} "
                f"skipped={len(report.skipped_nodes)} wall_ms={report.wall_time_ms:.1f} "
                f"crit_ms={report.critical_path_ms:.1f} offloaded={report.raw_bytes_offloaded}B"
            )
        ]
        for node_id, digest in report.completed_nodes.items():
            if node_id in inlined_payloads:
                hid = (
                    digest.handle_id
                    if digest.handle_id.startswith("$")
                    else f"${digest.handle_id}"
                )
                lines.append(
                    f"  {node_id} -> {hid} [inline | {digest.kind} | {digest.byte_size}B | "
                    f"{digest.item_count} items]:\n{inlined_payloads[node_id]}"
                )
            else:
                lines.append(f"  {node_id}: {digest.to_compact_prompt()}")
        if report.tripped_guard is not None:
            node = report.tripped_guard.get("node_id", "unknown")
            guard_kind = report.tripped_guard.get(
                "guard", report.tripped_guard.get("kind", "unknown")
            )
            reason = " ".join(str(report.tripped_guard.get("reason", "")).split())
            if len(reason) > 96:
                reason = reason[:93].rstrip() + "..."
            lines.append(f"  tripped_guard: node={node} kind={guard_kind} reason={reason}")
        if report.skipped_nodes:
            lines.append(f"  skipped: {', '.join(report.skipped_nodes)}")
        lines.extend(hint_lines)
        return "\n".join(lines)

    status = "GUARD_TRIPPED" if report.tripped_guard is not None else "OK"
    lines = [
        (
            f"EAG_REPORT [{status}] completed={len(report.completed_nodes)} "
            f"skipped={len(report.skipped_nodes)} wall_ms={report.wall_time_ms:.1f} "
            f"crit_ms={report.critical_path_ms:.1f} mode=inline"
        )
    ]
    for node_id, digest in report.completed_nodes.items():
        lines.append(f"  {node_id} ({digest.kind}, {digest.byte_size}B): {digest.preview}")
    if report.tripped_guard is not None:
        node = report.tripped_guard.get("node_id", "unknown")
        kind = report.tripped_guard.get("guard", report.tripped_guard.get("kind", "unknown"))
        reason = str(report.tripped_guard.get("reason", ""))
        lines.append(f"  tripped_guard: node={node} kind={kind} reason={reason}")
    if report.skipped_nodes:
        lines.append(f"  skipped: {', '.join(report.skipped_nodes)}")
    lines.extend(hint_lines)
    return "\n".join(lines)


def format_wave_envelopes(
    envelopes: Sequence[SubagentContractEnvelope],
    *,
    synthesis_mode: str = "handles",
) -> str:
    """Render child ``SubagentContractEnvelope`` outputs for the parent agent."""
    if not envelopes:
        return "WAVE_REPORT [OK] tasks=0"
    lines = [f"WAVE_REPORT tasks={len(envelopes)} mode={synthesis_mode}"]
    for env in envelopes:
        lines.append(
            f"- {env.task_id} status={env.status} conf={env.confidence:.2f} "
            f"wall_ms={env.wall_time_ms:.1f} handles={len(env.output_handles)}"
        )
        if synthesis_mode == "handles":
            for digest in env.output_handles:
                lines.append(f"    {digest.to_compact_prompt()}")
            if env.digest:
                lines.append(f"    digest={env.digest}")
        elif synthesis_mode == "digest":
            handle_ids = ",".join(
                d.handle_id if d.handle_id.startswith("$") else f"${d.handle_id}"
                for d in env.output_handles
            )
            if handle_ids:
                lines.append(f"    handle_ids={handle_ids}")
            if env.digest:
                lines.append(f"    digest={env.digest}")
        else:  # hybrid
            if env.digest:
                lines.append(f"    digest={env.digest}")
            for digest in env.output_handles:
                lines.append(f"    {digest.to_compact_prompt()}")
    return "\n".join(lines)


def _parse_final_contract(
    text: str,
) -> tuple[Literal["ok", "partial", "surprise", "failed"], str, float]:
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            payload = json.loads(stripped)
            if isinstance(payload, dict) and (
                "digest" in payload or "status" in payload
            ):
                raw_status = str(payload.get("status", "ok")).lower()
                if raw_status not in ("ok", "partial", "surprise", "failed"):
                    raw_status = "ok"
                status: Literal["ok", "partial", "surprise", "failed"] = raw_status  # type: ignore[assignment]
                digest = str(payload.get("digest", stripped))
                default_conf = {"ok": 0.9, "partial": 0.6, "surprise": 0.4, "failed": 0.0}[status]
                conf = float(payload.get("confidence", default_conf))
                conf = max(0.0, min(1.0, conf))
                return status, digest, conf
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    upper = stripped.upper()
    if upper.startswith("FAILED:") or upper.startswith("[FAILED]"):
        return "failed", stripped, 0.0
    if upper.startswith("SURPRISE:") or upper.startswith("[SURPRISE]"):
        return "surprise", stripped, 0.4
    if upper.startswith("PARTIAL:") or upper.startswith("[PARTIAL]"):
        return "partial", stripped, 0.6
    return "ok", stripped, 0.9


def _render_raw_for_ablation(value: Any, max_chars: int = _MAX_ABLATION_INLINE_CHARS) -> str:
    if isinstance(value, (bytes, bytearray)):
        text = bytes(value).decode("utf-8", errors="replace")
    elif isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... [truncated]"


def _infer_model_name(model: BaseChatModel) -> str:
    for attr in ("model_name", "model"):
        val = getattr(model, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return type(model).__name__


def _build_dependency_graph(
    tasks: Sequence[SubagentTaskSpec],
) -> tuple[
    dict[str, int],
    dict[str, SubagentTaskSpec],
    dict[str, list[str]],
    dict[str, str],
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, int],
]:
    """Validate DAG (including hedge_group dependencies) and compute topological levels."""
    task_order = {spec.task_id: idx for idx, spec in enumerate(tasks)}
    if len(task_order) != len(tasks):
        raise ValueError("Duplicate task_id values in run_wave(tasks)")
    spec_by_id = {spec.task_id: spec for spec in tasks}

    group_members: dict[str, list[str]] = defaultdict(list)
    for spec in tasks:
        if spec.hedge_group is not None and str(spec.hedge_group).strip():
            group_members[str(spec.hedge_group).strip()].append(spec.task_id)

    active_hedge_groups = {
        grp: members for grp, members in group_members.items() if len(members) >= 2
    }
    for grp in active_hedge_groups:
        if grp in task_order:
            raise ValueError(
                f"Ambiguous identifier: hedge_group {grp!r} collides with a task_id"
            )
    task_to_group = {
        tid: grp for grp, members in active_hedge_groups.items() for tid in members
    }

    raw_dep_map: dict[str, list[str]] = {}
    dep_units_map: dict[str, list[str]] = {}
    unit_dependents: dict[str, list[str]] = defaultdict(list)
    expanded_edges_out: dict[str, set[str]] = defaultdict(set)
    expanded_edges_in: dict[str, set[str]] = defaultdict(set)

    for spec in tasks:
        raw_deps = list(getattr(spec, "_depends_on", ()) or ())
        dedup_raw = list(dict.fromkeys(str(d).strip() for d in raw_deps if str(d).strip()))
        units: list[str] = []
        seen_units: set[str] = set()
        for dep in dedup_raw:
            if dep == spec.task_id:
                raise ValueError(
                    f"Cycle detected in delegate_wave tasks: self-loop on {dep!r}"
                )
            if dep in task_order:
                dep_grp = task_to_group.get(dep)
                if dep_grp is not None:
                    if task_to_group.get(spec.task_id) == dep_grp:
                        raise ValueError(
                            f"Cycle detected: task {spec.task_id!r} depends on sibling "
                            f"{dep!r} in same hedge_group {dep_grp!r}"
                        )
                    unit = f"grp:{dep_grp}"
                    expanded_targets = active_hedge_groups[dep_grp]
                else:
                    unit = f"task:{dep}"
                    expanded_targets = [dep]
            elif dep in active_hedge_groups:
                if task_to_group.get(spec.task_id) == dep:
                    raise ValueError(
                        f"Cycle detected: task {spec.task_id!r} depends on its own "
                        f"hedge_group {dep!r}"
                    )
                unit = f"grp:{dep}"
                expanded_targets = active_hedge_groups[dep]
            elif dep.startswith("hedge:") and dep[6:] in active_hedge_groups:
                grp_name = dep[6:]
                if task_to_group.get(spec.task_id) == grp_name:
                    raise ValueError(
                        f"Cycle detected: task {spec.task_id!r} depends on its own "
                        f"hedge_group {grp_name!r}"
                    )
                unit = f"grp:{grp_name}"
                expanded_targets = active_hedge_groups[grp_name]
            else:
                raise ValueError(
                    f"Unknown dependency {dep!r} referenced by task {spec.task_id!r}"
                )
            if unit not in seen_units:
                seen_units.add(unit)
                units.append(unit)
                unit_dependents[unit].append(spec.task_id)
            for src_tid in expanded_targets:
                expanded_edges_out[src_tid].add(spec.task_id)
                expanded_edges_in[spec.task_id].add(src_tid)
        raw_dep_map[spec.task_id] = dedup_raw
        dep_units_map[spec.task_id] = units

    # Verify DAG acyclicity via Kahn's algorithm and derive longest-path topological level.
    indeg = {tid: len(expanded_edges_in[tid]) for tid in task_order}
    topo_level = {tid: 0 for tid in task_order}
    queue = [tid for tid, deg in indeg.items() if deg == 0]
    visited = 0
    while queue:
        cur = queue.pop(0)
        visited += 1
        cur_lvl = topo_level[cur]
        for nxt in expanded_edges_out.get(cur, ()):
            if cur_lvl + 1 > topo_level[nxt]:
                topo_level[nxt] = cur_lvl + 1
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if visited != len(tasks):
        cycle_ids = sorted(tid for tid, deg in indeg.items() if deg > 0)
        raise ValueError(f"Cycle detected in delegate_wave tasks: {cycle_ids}")

    return (
        task_order,
        spec_by_id,
        active_hedge_groups,
        task_to_group,
        raw_dep_map,
        dep_units_map,
        {k: list(v) for k, v in unit_dependents.items()},
        topo_level,
    )


def compute_dag_priorities(
    tasks: Sequence[SubagentTaskSpec],
) -> dict[str, dict[str, float]]:
    """Compute strictly structural (zero-oracle) DAG priority features for each task."""
    (
        task_order,
        _spec_by_id,
        _active_hedge_groups,
        task_to_group,
        _raw_dep_map,
        _dep_units_map,
        unit_dependents,
        _topo_level,
    ) = _build_dependency_graph(tasks)

    adj: dict[str, list[str]] = {}
    for tid in task_order:
        own_unit = f"grp:{task_to_group[tid]}" if tid in task_to_group else f"task:{tid}"
        direct = list(
            dict.fromkeys(
                [
                    *unit_dependents.get(f"task:{tid}", ()),
                    *(unit_dependents.get(own_unit, ()) if own_unit.startswith("grp:") else ()),
                ]
            )
        )
        adj[tid] = direct

    desc_memo: dict[str, frozenset[str]] = {}
    hops_memo: dict[str, int] = {}

    def _descendants(tid: str) -> frozenset[str]:
        if tid in desc_memo:
            return desc_memo[tid]
        out: set[str] = set()
        for nxt in adj[tid]:
            out.add(nxt)
            out.update(_descendants(nxt))
        res = frozenset(out)
        desc_memo[tid] = res
        return res

    def _hops(tid: str) -> int:
        if tid in hops_memo:
            return hops_memo[tid]
        if not adj[tid]:
            hops_memo[tid] = 0
            return 0
        val = 1 + max(_hops(nxt) for nxt in adj[tid])
        hops_memo[tid] = val
        return val

    return {
        tid: {
            "out_degree": float(len(adj[tid])),
            "transitive_descendants": float(len(_descendants(tid))),
            "remaining_hops": float(_hops(tid)),
            "declaration_order": float(task_order[tid]),
        }
        for tid in task_order
    }


def verify_pool_prefix_coherence(
    wire_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify byte-identical ``[tools_json][Tier 0][pre-role Tier 1]`` prefix per model pool."""
    by_model: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in wire_records:
        by_model[str(rec.get("model_name") or "default")].append(rec)

    pools: dict[str, Any] = {}
    all_ok = True
    for model_name, recs in sorted(by_model.items()):
        tools_hashes = {
            hashlib.sha256(str(r.get("serialized_tools_json", "")).encode("utf-8")).hexdigest()
            for r in recs
        }
        sys_hashes = {
            hashlib.sha256(str(r.get("system_prompt", "")).encode("utf-8")).hexdigest()
            for r in recs
        }
        pre_role_hashes: set[str] = set()
        for r in recs:
            shared: list[str] = []
            for m in r.get("serialized_messages_list") or []:
                if "[ROLE CAPSULE]" in m:
                    break
                shared.append(m)
            pre_role_hashes.add(
                hashlib.sha256("\n<|MSG|>\n".join(shared).encode("utf-8")).hexdigest()
            )
        pool_ok = (len(tools_hashes) == 1) and (len(sys_hashes) == 1) and (len(pre_role_hashes) == 1)
        if not pool_ok:
            all_ok = False
        pools[model_name] = {
            "call_count": len(recs),
            "distinct_tools_hashes": len(tools_hashes),
            "distinct_system_hashes": len(sys_hashes),
            "distinct_pre_role_prefix_hashes": len(pre_role_hashes),
            "tools_sha256": next(iter(tools_hashes)) if len(tools_hashes) == 1 else None,
            "system_sha256": next(iter(sys_hashes)) if len(sys_hashes) == 1 else None,
            "pre_role_prefix_sha256": (
                next(iter(pre_role_hashes)) if len(pre_role_hashes) == 1 else None
            ),
            "coherent": pool_ok,
        }
    return {"all_pools_coherent": all_ok, "pool_count": len(pools), "pools": pools}


def _has_mutation_then_verify_in_dag(executed_deps: Mapping[str, tuple[str, ...]]) -> bool:
    """Return True iff Turn-1 EAG ran both a mutation node and a dependent verify node."""
    mut_ids: set[str] = set()
    ver_ids: list[str] = []
    for nid, info in executed_deps.items():
        if not info:
            continue
        op_name = info[0]
        if _MUTATION_OP_RE.search(op_name):
            mut_ids.add(nid)
        if _VERIFY_OP_RE.search(op_name):
            ver_ids.append(nid)
    if not mut_ids or not ver_ids:
        return False
    for vid in ver_ids:
        frontier = list(executed_deps[vid][1:])
        seen = set(frontier)
        while frontier:
            cur = frontier.pop()
            if cur in mut_ids:
                return True
            parent_info = executed_deps.get(cur)
            if parent_info:
                for pdep in parent_info[1:]:
                    if pdep not in seen:
                        seen.add(pdep)
                        frontier.append(pdep)
    return False


def _synthesize_turn1_digest(
    reports: Sequence[EAGExecutionReport],
    observations: Sequence[str],
    produced_handles: Mapping[str, HandleDigest],
    max_tokens: int,
    encoding_name: str,
) -> str:
    snippets: list[str] = []
    for report in reports:
        inlined: Mapping[str, str] = getattr(report, "_inlined_payloads", None) or {}
        for nid, payload in inlined.items():
            d = report.completed_nodes.get(nid)
            hid = (
                (d.handle_id if d.handle_id.startswith("$") else f"${d.handle_id}")
                if d is not None
                else f"${nid}"
            )
            compact = " ".join(payload.split())
            if len(compact) > 220:
                compact = compact[:217].rstrip() + "..."
            snippets.append(f"{nid}={compact} ({hid})")
    if not snippets:
        for obs in observations:
            compact = " ".join(obs.split())
            if len(compact) > 260:
                compact = compact[:257].rstrip() + "..."
            snippets.append(compact)
    hids = [
        d.handle_id if d.handle_id.startswith("$") else f"${d.handle_id}"
        for d in produced_handles.values()
    ]
    body = "; ".join(snippets)
    if hids and not any(h in body for h in hids):
        body = f"{body} [{','.join(hids[:4])}]"
    return truncate_to_tokens(body, max_tokens, encoding_name)


def evaluate_verified_turn1_commit(
    *,
    task: SubagentTaskSpec,
    synthesis_mode: str,
    tool_names: Sequence[str],
    executed_ops: Sequence[str],
    executed_deps: Mapping[str, tuple[str, ...]],
    observations: Sequence[str],
    reports: Sequence[EAGExecutionReport],
    produced_handles: Mapping[str, HandleDigest],
    max_digest_tokens: int = 120,
    encoding_name: str = "cl100k_base",
) -> AutoCommitDecision:
    """Role/Intent- & Guard-Verified 1-Turn Leaf Auto-Commit safety gate.

    Never performs naive unconditional 1-turn exit. Auto-commits after Turn 1
    ONLY when health checks, role/intent checks (no pending mutation or
    verification step), and inline grounding checks all pass cleanly.
    """
    if not tool_names:
        return AutoCommitDecision(should_commit=False, reason="no_tool_called")

    has_err = False
    has_guard = False
    has_diag = False
    has_inlined = False
    has_large = False
    has_trunc_inspect = False

    for obs in observations:
        if obs.lstrip().startswith("ERROR:"):
            has_err = True
        if _DIAG_MARKER_RE.search(obs):
            has_diag = True
        if "tripped_guard:" in obs:
            has_guard = True
        m_slice = _TRUNCATED_HEADER_RE.search(obs)
        if m_slice and int(m_slice.group(2)) < int(m_slice.group(3)):
            has_trunc_inspect = True

    for rep in reports:
        if rep.tripped_guard is not None:
            has_guard = True
        if getattr(rep, "_zero_result_hints", None):
            has_diag = True
        inlined: Mapping[str, str] = getattr(rep, "_inlined_payloads", None) or {}
        if inlined:
            has_inlined = True
        for payload in inlined.values():
            if looks_like_error(payload):
                has_err = True
        for nid, d in rep.completed_nodes.items():
            if d.kind == "error":
                has_err = True
            if nid not in inlined and d.byte_size > 2048:
                has_large = True

    if not reports and observations and not has_err and not has_trunc_inspect:
        if all(len(o.encode("utf-8")) <= 2048 for o in observations) and not any(
            o.startswith("$h") and "schema=" in o for o in observations
        ):
            has_inlined = True

    if has_err:
        return AutoCommitDecision(should_commit=False, reason="turn1_tool_error")
    if has_guard:
        return AutoCommitDecision(should_commit=False, reason="turn1_guard_tripped")
    if has_diag:
        return AutoCommitDecision(should_commit=False, reason="turn1_diagnostic_present")
    if has_trunc_inspect:
        return AutoCommitDecision(should_commit=False, reason="truncated_inspect_slice")
    if has_large and not has_inlined:
        return AutoCommitDecision(should_commit=False, reason="uninspected_large_handle")

    explicit_ac = getattr(task, "_auto_commit_eligible", None)
    if explicit_ac is False:
        return AutoCommitDecision(should_commit=False, reason="explicit_opt_out")
    if _PROSE_INTENT_RE.search(task.objective):
        return AutoCommitDecision(should_commit=False, reason="narrative_synthesis_required")

    role_low = task.role.strip().lower()
    wants_mutation = bool(_MUTATION_INTENT_RE.search(task.objective))
    wants_verify = bool(_VERIFY_INTENT_RE.search(task.objective))
    ran_mutation = any(_MUTATION_OP_RE.search(op) for op in executed_ops)
    ran_verify = any(_VERIFY_OP_RE.search(op) for op in executed_ops)

    if role_low in _MUTATING_ROLES or wants_mutation:
        if not ran_mutation:
            return AutoCommitDecision(should_commit=False, reason="pending_mutation_op")
        if wants_verify and not _has_mutation_then_verify_in_dag(executed_deps):
            return AutoCommitDecision(should_commit=False, reason="pending_post_patch_verify")
        if role_low in _MUTATING_ROLES and explicit_ac is not True and not _has_mutation_then_verify_in_dag(executed_deps):
            return AutoCommitDecision(should_commit=False, reason="mutating_role_unverified")
        if not has_inlined:
            return AutoCommitDecision(should_commit=False, reason="mutation_output_not_inlined")
    elif role_low not in _READ_ONLY_ELIGIBLE_ROLES and explicit_ac is not True:
        return AutoCommitDecision(should_commit=False, reason=f"role_not_eligible:{role_low}")

    if wants_verify and not ran_verify:
        return AutoCommitDecision(should_commit=False, reason="pending_verify_op")
    if not has_inlined:
        return AutoCommitDecision(should_commit=False, reason="no_terminal_inline_output")

    digest = _synthesize_turn1_digest(
        reports=reports,
        observations=observations,
        produced_handles=produced_handles,
        max_tokens=max_digest_tokens,
        encoding_name=encoding_name,
    )
    return AutoCommitDecision(
        should_commit=True,
        reason="verified_role_intent_guard_clean",
        status="ok",
        digest=digest,
        confidence=0.90 if ran_mutation else 0.88,
    )


async def _call_overlay_method(overlay: Any, method_name: str) -> tuple[bool, str]:
    fn = getattr(overlay, method_name, None)
    if not callable(fn):
        return True, ""
    try:
        res = fn()
        if inspect.isawaitable(res):
            res = await res
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if res is None:
        return True, ""
    if isinstance(res, Mapping):
        if res.get("ok") is False or res.get("committed") is False or res.get("error"):
            return False, str(res.get("error") or res.get("reason") or "conflict")
        return True, ""
    if getattr(res, "ok", None) is False or getattr(res, "committed", None) is False:
        return False, str(getattr(res, "error", None) or getattr(res, "reason", None) or "conflict")
    err = getattr(res, "error", None)
    if err:
        return False, str(err)
    return True, ""


class PrefixCoherentSubagentPool:
    """Concurrent prefix-coherent subagent DAG runtime (v0.5).

    Defaults enable continuous event-driven DAG readiness (``asyncio.FIRST_COMPLETED``),
    ``hedge_group`` early unblocking with winner handle redirect, hedge-safe
    upstream-failure short-circuiting, and Role/Intent- & Guard-Verified 1-turn
    leaf auto-commit. Legacy barrier mode remains available via
    ``enable_continuous_dag=False`` for faithful ablations.
    """

    def __init__(
        self,
        model: BaseChatModel,
        kernel_abi: KernelABI,
        handle_store: HandleStore,
        parent_context: StratifiedContextManager,
        eag_executor: EAGExecutor,
        role_capsules: dict[str, str] | None = None,
        enable_prefix_subagents: bool = True,
        max_digest_tokens: int = 120,
        *,
        enable_handles: bool = True,
        include_cache_control: bool = True,
        share_tier1: bool = True,
        hedge_accept_confidence: float = 0.5,
        raw_tools: Sequence[BaseTool] | None = None,
        pin_tier2_tail: bool | None = None,
        min_tier2_tokens_for_auto_fold: int | None = None,
        min_turns_between_folds: int | None = None,
        keep_tail_on_auto_fold: bool | None = None,
        inline_threshold_bytes: int | None = None,
        wave_inline_budget_bytes: int | None = None,
        subagent_max_output_tokens: int | None = 640,
        allow_nested_delegation: bool = False,
        # v0.5 DAG runtime & leaf-commit controls:
        enable_continuous_dag: bool = True,
        short_circuit_on_failure: bool = True,
        max_concurrency: int | None = None,
        priority_policy: PriorityPolicy = "critical_path",
        role_models: Mapping[str, BaseChatModel] | None = None,
        role_model_names: Mapping[str, str] | None = None,
        enable_one_turn_leaf_commit: bool = True,
        catalog_store: HandleStore | None = None,
        catalog_handle_id: str = "h_tool_catalog",
        overlay_factory: Callable[[str], Any] | None = None,
        prompt_cache_key_prefix: str | None = None,
        # v0.5.1 COW-staggered cross-model cascade & runtime slack gate:
        cascade_strong_model: BaseChatModel | None = None,
        cascade_strong_model_name: str | None = None,
        cascade_cost_ratio_min: float = 5.0,
        cascade_on_statuses: tuple[str, ...] = ("failed", "partial", "surprise"),
        slack_spec_policy: Any | None = None,
    ) -> None:
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1 or None")
        self._model = model
        self._role_models: dict[str, BaseChatModel] = dict(role_models or {})
        self._role_model_names: dict[str, str] = dict(role_model_names or {})
        self._kernel_abi = kernel_abi
        self._handle_store = handle_store
        self._parent_context = parent_context
        self._eag_executor = eag_executor
        self._role_capsules: dict[str, str] = dict(DEFAULT_ROLE_CAPSULES)
        if role_capsules:
            self._role_capsules.update(role_capsules)
        self._enable_prefix_subagents = enable_prefix_subagents
        self._max_digest_tokens = max(1, int(max_digest_tokens))
        self._enable_handles = enable_handles
        self._include_cache_control = include_cache_control
        self._share_tier1 = share_tier1
        self._hedge_accept_confidence = hedge_accept_confidence
        self._raw_tools: tuple[BaseTool, ...] | None = (
            tuple(raw_tools) if raw_tools is not None else None
        )
        self._pin_tier2_tail = pin_tier2_tail
        self._min_tier2_tokens_for_auto_fold = min_tier2_tokens_for_auto_fold
        self._min_turns_between_folds = min_turns_between_folds
        self._keep_tail_on_auto_fold = keep_tail_on_auto_fold
        self._inline_threshold_bytes = inline_threshold_bytes
        self._wave_inline_budget_bytes = wave_inline_budget_bytes
        self._subagent_max_output_tokens = subagent_max_output_tokens
        self._allow_nested_delegation = bool(allow_nested_delegation)

        self._enable_continuous_dag = bool(enable_continuous_dag)
        self._short_circuit_on_failure = bool(short_circuit_on_failure)
        self._max_concurrency = max_concurrency
        self._priority_policy: PriorityPolicy = priority_policy
        self._enable_one_turn_leaf_commit = bool(enable_one_turn_leaf_commit)
        self._catalog_store = catalog_store
        self._catalog_handle_id = str(catalog_handle_id or "h_tool_catalog")
        self._overlay_factory = overlay_factory
        self._prompt_cache_key_prefix = prompt_cache_key_prefix
        self._cascade_strong_model = cascade_strong_model
        self._cascade_strong_model_name = cascade_strong_model_name
        self._cascade_cost_ratio_min = float(cascade_cost_ratio_min)
        self._cascade_on_statuses = tuple(cascade_on_statuses)
        self._slack_spec_policy = slack_spec_policy

        self._wave_counter = 0
        self._bound_cache: dict[int, Any] = {}
        self.last_metrics: SchedulerMetrics | None = None
        self.last_commit_decisions: dict[str, AutoCommitDecision] = {}
        self._active_slack_decisions: list[dict[str, Any]] | None = None

    def update_parent_context(self, parent_context: StratifiedContextManager) -> None:
        """Bind a new parent ``StratifiedContextManager`` (e.g. for a fresh graph run)."""
        self._parent_context = parent_context

    def get_role_model(self, role: str) -> tuple[BaseChatModel, str]:
        """Resolve ``(model_instance, model_pool_name)`` for *role*."""
        model = self._role_models.get(role, self._model)
        if role in self._role_model_names:
            name = self._role_model_names[role]
        else:
            name = _infer_model_name(model)
        return model, name

    def get_role_capsule(self, role: str) -> str:
        """Resolve the late-bound Tier 1.5 role capsule for *role*."""
        if role in self._role_capsules:
            return self._role_capsules[role]
        return (
            f"Role: {role}. Execute the assigned objective using available tools and "
            "symbolic handles; return a concise factual summary citing handle IDs."
        )

    def _lookup_store_for_handle(self, hid: str) -> tuple[HandleStore, str] | None:
        norm = normalize_handle_id(hid)
        if self._handle_store.has(norm):
            return self._handle_store, norm
        cat_norm = normalize_handle_id(self._catalog_handle_id)
        if self._catalog_store is not None and norm == cat_norm:
            if self._catalog_store.has(cat_norm):
                return self._catalog_store, cat_norm
            # Support agent.py's catalog_store pattern (put with label="tool_catalog" / uri="handle://h_tool_catalog").
            if cat_norm.startswith("h_"):
                alias_map = getattr(self._catalog_store, "_label_aliases", None) or {}
                alias_target = alias_map.get(cat_norm[2:])
                if alias_target and self._catalog_store.has(alias_target):
                    return self._catalog_store, normalize_handle_id(alias_target)
            target_uri = f"handle://{cat_norm}"
            digests_map = getattr(self._catalog_store, "_digests", None) or {}
            for cand_id, digest in digests_map.items():
                if getattr(digest, "uri", None) == target_uri:
                    return self._catalog_store, normalize_handle_id(cand_id)
        return None

    def _resolve_input_handles(
        self, handle_ids: Sequence[str]
    ) -> tuple[list[HandleDigest], list[str]]:
        digests: list[HandleDigest] = []
        missing: list[str] = []
        for raw_hid in handle_ids:
            found = self._lookup_store_for_handle(raw_hid)
            if found is not None:
                store, resolved_hid = found
                digests.append(store.get_digest(resolved_hid))
            else:
                missing.append(raw_hid)
        return digests, missing

    def _build_child_messages_and_wire(
        self,
        task: SubagentTaskSpec,
        child_ctx: StratifiedContextManager | None,
        cold_system_prompt: str,
        cold_messages: list[BaseMessage],
    ) -> tuple[list[BaseMessage], str, list[str], list[str], int]:
        if child_ctx is not None:
            messages = child_ctx.build_messages(
                include_cache_control=self._include_cache_control
            )
            sys_prompt, serialized_msgs, _bp_idx = child_ctx.export_wire_segments(
                include_cache_control=self._include_cache_control
            )
            breakpoints = child_ctx.export_physics_breakpoints(
                include_cache_control=self._include_cache_control
            )
            pinned_tokens = child_ctx.tier0_tokens() + (
                child_ctx.tier1_tokens() if self._share_tier1 else 0
            )
            return messages, sys_prompt, serialized_msgs, breakpoints, pinned_tokens

        messages = [SystemMessage(content=cold_system_prompt), *cold_messages]
        serialized_msgs = [_serialize_wire_message(m) for m in cold_messages]
        breakpoints = ["system"] if self._include_cache_control else []
        return messages, cold_system_prompt, serialized_msgs, breakpoints, 0

    def _bound_model_instance(self, model: BaseChatModel) -> Any:
        cache_key = id(model)
        if cache_key not in self._bound_cache:
            tools = self._raw_tools if self._raw_tools is not None else self._kernel_abi.tools
            self._bound_cache[cache_key] = model.bind_tools(list(tools)) if tools else model
        return self._bound_cache[cache_key]

    def _bound_model_for_role(self, role: str) -> tuple[Any, str]:
        model, model_name = self.get_role_model(role)
        return self._bound_model_instance(model), model_name

    def _cascade_strong_target(self) -> tuple[BaseChatModel, str] | None:
        if self._cascade_strong_model is None:
            return None
        name = self._cascade_strong_model_name or _infer_model_name(self._cascade_strong_model)
        return self._cascade_strong_model, name

    def _can_cascade_escalate(self, cheap_model: BaseChatModel, cheap_model_name: str) -> bool:
        target = self._cascade_strong_target()
        if target is None:
            return False
        strong_model, strong_name = target
        if cheap_model is strong_model or cheap_model_name == strong_name:
            return False
        try:
            from strata_react.physics import resolve_provider_economics

            cheap_econ = resolve_provider_economics(cheap_model_name)
            strong_econ = resolve_provider_economics(strong_name)
        except Exception:
            return False
        if cheap_econ.input_price_per_m <= 0.0:
            return False
        ratio = strong_econ.input_price_per_m / cheap_econ.input_price_per_m
        return ratio >= self._cascade_cost_ratio_min

    def should_launch_speculative_dependent(
        self,
        task_id: str,
        *,
        estimated_dep_ms: float,
        estimated_sibling_remaining_ms: float,
        active_running_count: int = 0,
        estimated_verify_ms: float = 0.0,
        estimated_lead_ms: float | None = None,
        hit_rate: float = 0.75,
        miss_extra_ms: float | None = None,
        verify_cost_usd: float = 0.0,
        available_slots: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate whether a speculative dependent should launch under live slack & slots."""
        if available_slots is not None:
            free_slots = max(0, int(available_slots))
        elif self._max_concurrency is not None:
            free_slots = max(0, self._max_concurrency - int(active_running_count))
        else:
            free_slots = 999

        lead_ms = estimated_dep_ms * 0.5 if estimated_lead_ms is None else estimated_lead_ms
        if self._slack_spec_policy is None:
            slack = float(estimated_sibling_remaining_ms) - (
                float(estimated_dep_ms) + float(estimated_verify_ms)
            )
            record: dict[str, Any] = {
                "task_id": task_id,
                "allow": False,
                "reason": "policy_disabled",
                "slack_ms": slack,
                "gain_hit_ms": 0.0,
                "penalty_miss_ms": 0.0,
                "ev_wall_ms": 0.0,
                "ev_util_ms": 0.0,
                "free_slots": free_slots,
            }
        else:
            dec = self._slack_spec_policy.evaluate(
                est_other_ms=float(estimated_sibling_remaining_ms),
                est_patch_ms=float(estimated_dep_ms),
                est_verify_ms=float(estimated_verify_ms),
                est_lead_ms=float(lead_ms),
                p_hit=float(hit_rate),
                free_slots=free_slots,
                miss_extra_ms=miss_extra_ms,
                verify_cost_usd=float(verify_cost_usd),
            )
            allow = bool(
                getattr(
                    dec,
                    "should_speculate",
                    getattr(dec, "allow", False),
                )
            )
            record = {
                "task_id": task_id,
                "allow": allow,
                "reason": str(getattr(dec, "reason", "")),
                "slack_ms": float(getattr(dec, "slack_ms", 0.0)),
                "gain_hit_ms": float(getattr(dec, "gain_hit_ms", 0.0)),
                "penalty_miss_ms": float(getattr(dec, "penalty_miss_ms", 0.0)),
                "ev_wall_ms": float(getattr(dec, "ev_wall_ms", 0.0)),
                "ev_util_ms": float(getattr(dec, "ev_util_ms", 0.0)),
                "free_slots": free_slots,
            }

        if self._active_slack_decisions is not None:
            self._active_slack_decisions.append(record)
        elif self.last_metrics is not None:
            self.last_metrics.slack_spec_decisions.append(record)
        return record

    def _bound_model(self) -> Any:
        bound, _ = self._bound_model_for_role("")
        return bound

    def _tools_json_for_wire(self) -> str:
        if self._raw_tools is None:
            return self._kernel_abi.serialized_tools_json()
        from strata_react.abi import serialize_dynamic_tools_for_comparison

        return serialize_dynamic_tools_for_comparison(self._raw_tools)

    async def _dispatch_subagent_tool_call(
        self,
        tool_call: Mapping[str, Any],
        produced_handles: dict[str, HandleDigest],
    ) -> str:
        obs, _ops, _deps, _rep = await self._dispatch_subagent_tool_call_with_telemetry(
            tool_call, produced_handles
        )
        return obs

    async def _dispatch_subagent_tool_call_with_telemetry(
        self,
        tool_call: Mapping[str, Any],
        produced_handles: dict[str, HandleDigest],
    ) -> tuple[str, list[str], dict[str, tuple[str, ...]], EAGExecutionReport | None]:
        name = str(tool_call.get("name") or "")
        args = tool_call.get("args") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return (
                    f"ERROR: invalid JSON arguments for {name!r}: {args[:120]}",
                    [],
                    {},
                    None,
                )

        if name == "execute_eag":
            ops: list[str] = []
            deps: dict[str, tuple[str, ...]] = {}
            try:
                plan = parse_eag_plan(args)
                for n in plan.nodes:
                    ops.append(n.op)
                    raw_arg_str = json.dumps(n.args, ensure_ascii=False, default=str)
                    inferred = [
                        other.node_id
                        for other in plan.nodes
                        if other.node_id != n.node_id and f"${other.node_id}" in raw_arg_str
                    ]
                    deps[n.node_id] = (n.op, *dict.fromkeys([*n.depends_on, *inferred]))
                report = await self._eag_executor.execute(plan)
            except Exception as exc:
                return f"ERROR: execute_eag failed: {type(exc).__name__}: {exc}", ops, deps, None
            for digest in report.completed_nodes.values():
                if self._enable_handles:
                    produced_handles.setdefault(digest.handle_id, digest)
            return render_eag_observation(report, enable_handles=self._enable_handles), ops, deps, report

        if name == "inspect_handle":
            try:
                hid = str(args["handle_id"])
                query = args.get("query") or None
                start = int(args.get("start", 0))
                limit = int(args.get("limit", 30))
                found = self._lookup_store_for_handle(hid)
                if found is not None:
                    store, resolved_hid = found
                    return store.inspect(resolved_hid, query=query, start=start, limit=limit), [], {}, None
                return self._handle_store.inspect(hid, query=query, start=start, limit=limit), [], {}, None
            except Exception as exc:
                return f"ERROR: inspect_handle failed: {type(exc).__name__}: {exc}", [], {}, None

        if name == "delegate_wave":
            if not self._allow_nested_delegation:
                return (
                    "ERROR: nested delegate_wave is disabled inside leaf worker subagents; "
                    "execute directly via execute_eag or inspect_handle.",
                    [],
                    {},
                    None,
                )
            return (
                "ERROR: nested delegate_wave is not yet supported inside leaf subagent loops; "
                "execute directly via execute_eag or inspect_handle.",
                [],
                {},
                None,
            )

        if name in self._eag_executor.tools:
            try:
                raw_result = await self._eag_executor._invoke_tool(name, dict(args))
                if self._enable_handles:
                    digest = self._handle_store.put(raw_result, label=name)
                    produced_handles.setdefault(digest.handle_id, digest)
                    return digest.to_compact_prompt(), [name], {}, None
                return _render_raw_for_ablation(raw_result), [name], {}, None
            except Exception as exc:
                return f"ERROR: tool {name!r} failed: {type(exc).__name__}: {exc}", [name], {}, None

        return f"ERROR: unknown tool {name!r}", [], {}, None

    def _finalize_digest(
        self,
        raw_digest: str,
        produced_handles: dict[str, HandleDigest],
        synthesis_mode: str,
    ) -> str:
        encoding = self._parent_context.encoding_name
        if not self._enable_prefix_subagents:
            parts = [raw_digest.strip()] if raw_digest.strip() else []
            for digest in produced_handles.values():
                if self._handle_store.has(digest.handle_id):
                    raw_val = self._handle_store.get_raw(digest.handle_id)
                    parts.append(
                        f"\n[RAW OUTPUT {digest.handle_id}]\n"
                        f"{_render_raw_for_ablation(raw_val, max_chars=4000)}"
                    )
            return "\n".join(parts)[:_MAX_ABLATION_PROSE_CHARS]

        text = raw_digest.strip()
        if synthesis_mode == "handles" and produced_handles:
            hlist = ", ".join(
                d.handle_id if d.handle_id.startswith("$") else f"${d.handle_id}"
                for d in produced_handles.values()
            )
            if not text:
                text = f"handles={hlist}"
            elif hlist and not any(
                (d.handle_id if d.handle_id.startswith("$") else f"${d.handle_id}") in text
                for d in produced_handles.values()
            ):
                text = f"{text} [{hlist}]"
        return truncate_to_tokens(text, self._max_digest_tokens, encoding)

    async def _run_subagent_attempt(
        self,
        task: SubagentTaskSpec,
        model: BaseChatModel,
        model_name: str,
        wave_num: int,
        synthesis_mode: str,
        wire_recorder: Callable[[dict[str, Any]], Any] | None,
        parent_config: Mapping[str, Any] | None = None,
        *,
        overlay_label: str | None = None,
        escalated_retry: bool = False,
    ) -> tuple[SubagentContractEnvelope, int, bool, Any, bool]:
        t0 = time.perf_counter()
        capsule = self.get_role_capsule(task.role)
        input_digests, missing = self._resolve_input_handles(task.input_handles)

        objective = task.objective.strip()
        if missing:
            objective = f"{objective}\n(Missing input handles: {', '.join(missing)})"

        child_ctx: StratifiedContextManager | None = None
        cold_system_prompt = ""
        cold_messages: list[BaseMessage] = []

        if self._enable_prefix_subagents:
            child_ctx = self._parent_context.fork_for_subagent(
                role_capsule=capsule,
                task_objective=objective,
                input_handle_digests=input_digests,
                share_tier1=self._share_tier1,
            )
            if self._pin_tier2_tail is not None:
                child_ctx.pin_tier2_tail = self._pin_tier2_tail
            if self._min_tier2_tokens_for_auto_fold is not None and hasattr(
                child_ctx, "min_tier2_tokens_for_auto_fold"
            ):
                child_ctx.min_tier2_tokens_for_auto_fold = self._min_tier2_tokens_for_auto_fold
            if self._min_turns_between_folds is not None and hasattr(
                child_ctx, "min_turns_between_folds"
            ):
                child_ctx.min_turns_between_folds = self._min_turns_between_folds
            if self._keep_tail_on_auto_fold is not None and hasattr(
                child_ctx, "keep_tail_on_auto_fold"
            ):
                child_ctx.keep_tail_on_auto_fold = self._keep_tail_on_auto_fold
        else:
            cold_system_prompt = (
                f"You are the {task.role.upper()} subagent (task_id={task.task_id}).\n"
                f"{capsule}\n\n"
                f"{self._parent_context.tier0_text}"
            )
            user_lines = [f"Task ({task.role}): {objective}"]
            if self._share_tier1 and self._parent_context.tier1_blocks:
                user_lines.append("Prior checkpoints:")
                user_lines.extend(self._parent_context.tier1_blocks)
            for digest in input_digests:
                found = self._lookup_store_for_handle(digest.handle_id)
                if found is not None:
                    store, resolved_hid = found
                    raw_payload = store.get_raw(resolved_hid)
                else:
                    raw_payload = self._handle_store.get_raw(digest.handle_id)
                user_lines.append(
                    f"\n--- RAW INPUT {digest.handle_id} ({digest.byte_size}B) ---\n"
                    f"{_render_raw_for_ablation(raw_payload)}"
                )
            cold_messages.append(HumanMessage(content="\n".join(user_lines)))

        bound = self._bound_model_instance(model)
        tools_json = self._tools_json_for_wire()
        produced_handles: dict[str, HandleDigest] = {}
        last_observation = ""
        unresolved_guard = False
        max_turns = max(1, int(task.max_turns))
        turns_used = 0
        overlay: Any = None
        if self._overlay_factory is not None:
            overlay = self._overlay_factory(overlay_label or task.task_id)

        try:
            for turn in range(1, max_turns + 1):
                turns_used = turn
                messages, sys_prompt, serialized_msgs, breakpoints, pinned_toks = (
                    self._build_child_messages_and_wire(
                        task=task,
                        child_ctx=child_ctx,
                        cold_system_prompt=cold_system_prompt,
                        cold_messages=cold_messages,
                    )
                )
                wave_id = f"wave_{wave_num}_t{turn}"
                run_config: dict[str, Any] = {}
                if parent_config:
                    for key in ("callbacks", "metadata", "tags"):
                        if key in parent_config and parent_config[key] is not None:
                            val = parent_config[key]
                            if key == "metadata" and isinstance(val, Mapping):
                                run_config[key] = dict(val)
                            elif key == "tags" and isinstance(val, (list, tuple)):
                                run_config[key] = list(val)
                            else:
                                run_config[key] = val
                base_configurable = dict((parent_config or {}).get("configurable") or {})
                pool_cache_key: str | None = None
                if self._prompt_cache_key_prefix:
                    pool_cache_key = f"{self._prompt_cache_key_prefix}_{model_name}"
                elif (
                    (self._role_models or self._cascade_strong_model is not None)
                    and base_configurable.get("strata_prompt_cache_key")
                ):
                    pool_cache_key = f"{base_configurable['strata_prompt_cache_key']}_{model_name}"
                base_configurable.update(
                    {
                        "strata_agent_id": task.task_id,
                        "strata_wave_id": wave_id,
                        "strata_cache_breakpoints": breakpoints,
                        "strata_tier_tag": f"subagent:{task.role}",
                        "strata_role": task.role,
                        "strata_model_name": model_name,
                        "strata_served_model_name": model_name,
                        "strata_parent_agent_id": "root",
                        "strata_turn": turn,
                        "strata_pinned_prefix_tokens": pinned_toks,
                        "strata_hedge_group": task.hedge_group,
                        "strata_synthesis_mode": synthesis_mode,
                        "strata_enable_prefix_subagents": self._enable_prefix_subagents,
                        "strata_max_output_tokens": self._subagent_max_output_tokens,
                    }
                )
                if escalated_retry:
                    base_configurable["strata_escalated_retry"] = True
                if pool_cache_key:
                    base_configurable["strata_prompt_cache_key"] = pool_cache_key
                if overlay is not None:
                    base_configurable["strata_overlay"] = overlay
                run_config["configurable"] = base_configurable

                response = await bound.ainvoke(messages, config=run_config)
                if not isinstance(response, AIMessage):
                    response = AIMessage(content=_extract_plain_text(response))

                output_text = _extract_plain_text(response.content)
                if wire_recorder is not None:
                    record = {
                        "agent_id": task.task_id,
                        "role": task.role,
                        "model_name": model_name,
                        "served_model_name": model_name,
                        "parallel_wave_id": wave_id,
                        "turn": turn,
                        "serialized_tools_json": tools_json,
                        "system_prompt": sys_prompt,
                        "serialized_messages_list": serialized_msgs,
                        "output_text": output_text,
                        "cache_breakpoints": breakpoints,
                        "pinned_prefix_tokens": pinned_toks,
                        "hedge_group": task.hedge_group,
                    }
                    if escalated_retry:
                        record["escalated_retry"] = True
                    if pool_cache_key:
                        record["pool_cache_key"] = pool_cache_key
                    rec_result = wire_recorder(record)
                    if inspect.isawaitable(rec_result):
                        await rec_result

                tool_calls = list(getattr(response, "tool_calls", None) or [])
                if not tool_calls:
                    status, parsed_digest, confidence = _parse_final_contract(output_text)
                    final_digest = self._finalize_digest(
                        parsed_digest,
                        produced_handles,
                        synthesis_mode,
                    )
                    env = SubagentContractEnvelope(
                        task_id=task.task_id,
                        status=status,
                        digest=final_digest,
                        output_handles=list(produced_handles.values()),
                        confidence=confidence,
                        wall_time_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                    return env, turns_used, False, overlay, unresolved_guard

                if child_ctx is not None:
                    child_ctx.append_tier2(response)
                else:
                    cold_messages.append(response)

                executed_ops: list[str] = []
                executed_deps: dict[str, tuple[str, ...]] = {}
                observations: list[str] = []
                reports: list[EAGExecutionReport] = []

                for tc_idx, tc in enumerate(tool_calls):
                    tc_id = str(tc.get("id") or f"{task.task_id}_t{turn}_c{tc_idx}")
                    tc_name = str(tc.get("name") or "")
                    obs, ops, deps, rep = await self._dispatch_subagent_tool_call_with_telemetry(
                        tc, produced_handles
                    )
                    last_observation = obs
                    observations.append(obs)
                    executed_ops.extend(ops)
                    executed_deps.update(deps)
                    if rep is not None:
                        reports.append(rep)
                        unresolved_guard = rep.tripped_guard is not None
                    tool_msg = ToolMessage(content=obs, name=tc_name, tool_call_id=tc_id)
                    if child_ctx is not None:
                        child_ctx.append_tier2(tool_msg)
                    else:
                        cold_messages.append(tool_msg)

                if (
                    turn == 1
                    and self._enable_one_turn_leaf_commit
                    and self._enable_prefix_subagents
                    and self._enable_handles
                ):
                    decision = evaluate_verified_turn1_commit(
                        task=task,
                        synthesis_mode=synthesis_mode,
                        tool_names=[str(tc.get("name") or "") for tc in tool_calls],
                        executed_ops=executed_ops,
                        executed_deps=executed_deps,
                        observations=observations,
                        reports=reports,
                        produced_handles=produced_handles,
                        max_digest_tokens=self._max_digest_tokens,
                        encoding_name=self._parent_context.encoding_name,
                    )
                    self.last_commit_decisions[task.task_id] = decision
                    if decision.should_commit:
                        env = SubagentContractEnvelope(
                            task_id=task.task_id,
                            status=decision.status,
                            digest=decision.digest,
                            output_handles=list(produced_handles.values()),
                            confidence=decision.confidence,
                            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                        return env, turns_used, True, overlay, False

            fallback_text = (
                f"max_turns={max_turns} reached. {last_observation}"
                if last_observation
                else f"max_turns={max_turns} reached with no final answer."
            )
            env = SubagentContractEnvelope(
                task_id=task.task_id,
                status="partial",
                digest=self._finalize_digest(fallback_text, produced_handles, synthesis_mode),
                output_handles=list(produced_handles.values()),
                confidence=0.4,
                wall_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return env, turns_used, False, overlay, unresolved_guard
        except asyncio.CancelledError:
            if overlay is not None:
                await _call_overlay_method(overlay, "rollback")
            raise
        except Exception as exc:
            err_text = f"error: {type(exc).__name__}: {exc}"
            env = SubagentContractEnvelope(
                task_id=task.task_id,
                status="failed",
                digest=(
                    truncate_to_tokens(
                        err_text,
                        self._max_digest_tokens,
                        self._parent_context.encoding_name,
                    )
                    if self._enable_prefix_subagents
                    else err_text
                ),
                output_handles=list(produced_handles.values()),
                confidence=0.0,
                wall_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return env, turns_used, False, overlay, unresolved_guard

    def _build_escalated_task(
        self,
        task: SubagentTaskSpec,
        prior_env: SubagentContractEnvelope,
        reason: str,
    ) -> SubagentTaskSpec:
        note = f"\n(Escalated retry after prior attempt {reason}: {prior_env.digest})"
        patched = SubagentTaskSpec(
            task_id=task.task_id,
            role=task.role,
            objective=f"{task.objective.strip()}{note}",
            input_handles=list(task.input_handles),
            max_turns=task.max_turns,
            hedge_group=task.hedge_group,
        )
        deps = getattr(task, "_depends_on", None)
        if deps:
            object.__setattr__(patched, "_depends_on", list(deps))
        explicit_ac = getattr(task, "_auto_commit_eligible", None)
        if explicit_ac is not None:
            object.__setattr__(patched, "_auto_commit_eligible", explicit_ac)
        return patched

    async def _run_single_subagent_internal(
        self,
        task: SubagentTaskSpec,
        wave_num: int,
        synthesis_mode: str,
        wire_recorder: Callable[[dict[str, Any]], Any] | None,
        parent_config: Mapping[str, Any] | None = None,
    ) -> tuple[SubagentContractEnvelope, int, str, bool, Any, bool]:
        cheap_model, cheap_name = self.get_role_model(task.role)
        env, turns_used, auto_committed, overlay, unresolved_guard = (
            await self._run_subagent_attempt(
                task=task,
                model=cheap_model,
                model_name=cheap_name,
                wave_num=wave_num,
                synthesis_mode=synthesis_mode,
                wire_recorder=wire_recorder,
                parent_config=parent_config,
                overlay_label=task.task_id,
                escalated_retry=False,
            )
        )
        needs_escalation = (
            env.status in self._cascade_on_statuses or unresolved_guard
        )
        if needs_escalation and self._can_cascade_escalate(cheap_model, cheap_name):
            if overlay is not None:
                await _call_overlay_method(overlay, "rollback")
            target = self._cascade_strong_target()
            assert target is not None
            strong_model, strong_name = target
            reason = (
                "guard_tripped"
                if unresolved_guard and env.status not in self._cascade_on_statuses
                else f"status={env.status}"
            )
            strong_task = self._build_escalated_task(task, env, reason)
            s_env, s_turns, s_ac, s_overlay, _s_guard = await self._run_subagent_attempt(
                task=strong_task,
                model=strong_model,
                model_name=strong_name,
                wave_num=wave_num,
                synthesis_mode=synthesis_mode,
                wire_recorder=wire_recorder,
                parent_config=parent_config,
                overlay_label=f"{task.task_id}:strong",
                escalated_retry=True,
            )
            return s_env, turns_used + s_turns, strong_name, s_ac, s_overlay, True
        return env, turns_used, cheap_name, auto_committed, overlay, False

    async def _commit_or_escalate_overlay(
        self,
        *,
        task: SubagentTaskSpec,
        env: SubagentContractEnvelope,
        overlay: Any,
        model_name: str,
        escalated: bool,
        wave_num: int,
        synthesis_mode: str,
        wire_recorder: Callable[[dict[str, Any]], Any] | None,
        parent_config: Mapping[str, Any] | None,
    ) -> tuple[SubagentContractEnvelope, str, bool, str, int]:
        """Commit *overlay* on success; on conflict, rollback and optionally escalate once."""
        ok, err = await _call_overlay_method(overlay, "commit")
        if ok:
            return env, model_name, escalated, "committed", 0

        await _call_overlay_method(overlay, "rollback")
        conflict_env = SubagentContractEnvelope(
            task_id=task.task_id,
            status="failed",
            digest=truncate_to_tokens(
                f"overlay_commit_conflict: {err}",
                self._max_digest_tokens,
                self._parent_context.encoding_name,
            ),
            output_handles=[],
            confidence=0.0,
            wall_time_ms=env.wall_time_ms,
        )
        cheap_model, _ = self.get_role_model(task.role)
        if not escalated and self._can_cascade_escalate(cheap_model, model_name):
            target = self._cascade_strong_target()
            assert target is not None
            strong_model, strong_name = target
            strong_task = self._build_escalated_task(task, conflict_env, "overlay_commit_conflict")
            s_env, s_turns, _s_ac, s_ov, _s_guard = await self._run_subagent_attempt(
                task=strong_task,
                model=strong_model,
                model_name=strong_name,
                wave_num=wave_num,
                synthesis_mode=synthesis_mode,
                wire_recorder=wire_recorder,
                parent_config=parent_config,
                overlay_label=f"{task.task_id}:strong",
                escalated_retry=True,
            )
            if s_ov is not None:
                if s_env.status == "ok":
                    s_ok, s_err = await _call_overlay_method(s_ov, "commit")
                    if not s_ok:
                        await _call_overlay_method(s_ov, "rollback")
                        return (
                            SubagentContractEnvelope(
                                task_id=task.task_id,
                                status="failed",
                                digest=truncate_to_tokens(
                                    f"overlay_commit_conflict: {s_err}",
                                    self._max_digest_tokens,
                                    self._parent_context.encoding_name,
                                ),
                                output_handles=[],
                                confidence=0.0,
                                wall_time_ms=env.wall_time_ms + s_env.wall_time_ms,
                            ),
                            strong_name,
                            True,
                            "conflict_rolled_back",
                            s_turns,
                        )
                    return s_env, strong_name, True, "committed", s_turns
                await _call_overlay_method(s_ov, "rollback")
            return s_env, strong_name, True, "rolled_back", s_turns
        return conflict_env, model_name, escalated, "conflict_rolled_back", 0

    async def _run_single_subagent(
        self,
        task: SubagentTaskSpec,
        wave_num: int,
        synthesis_mode: str,
        wire_recorder: Callable[[dict[str, Any]], Any] | None,
        parent_config: Mapping[str, Any] | None = None,
    ) -> SubagentContractEnvelope:
        env, _turns, mname, _ac, overlay, escalated = await self._run_single_subagent_internal(
            task=task,
            wave_num=wave_num,
            synthesis_mode=synthesis_mode,
            wire_recorder=wire_recorder,
            parent_config=parent_config,
        )
        if overlay is not None:
            if env.status == "ok":
                env, _mname, _esc, _out, _eturns = await self._commit_or_escalate_overlay(
                    task=task,
                    env=env,
                    overlay=overlay,
                    model_name=mname,
                    escalated=escalated,
                    wave_num=wave_num,
                    synthesis_mode=synthesis_mode,
                    wire_recorder=wire_recorder,
                    parent_config=parent_config,
                )
            else:
                await _call_overlay_method(overlay, "rollback")
        return env

    def _priority_key(
        self,
        spec: SubagentTaskSpec,
        features: dict[str, dict[str, float]],
    ) -> tuple[float, ...]:
        f = features[spec.task_id]
        if self._priority_policy == "fifo":
            return (f["declaration_order"],)
        if self._priority_policy == "out_degree":
            return (-f["out_degree"], -f["remaining_hops"], f["declaration_order"])
        if self._priority_policy == "depth":
            return (-f["remaining_hops"], -f["out_degree"], f["declaration_order"])
        return (
            -f["remaining_hops"],
            -f["transitive_descendants"],
            -f["out_degree"],
            f["declaration_order"],
        )

    def _prepare_spec_with_upstream(
        self,
        spec: SubagentTaskSpec,
        raw_deps: list[str],
        resolve_env_fn: Callable[[str], SubagentContractEnvelope],
    ) -> SubagentTaskSpec:
        if not raw_deps:
            return spec
        merged_handles: list[str] = list(spec.input_handles)
        seen_h = {normalize_handle_id(h) for h in merged_handles}
        dep_lines: list[str] = []
        for dep_tok in raw_deps:
            env = resolve_env_fn(dep_tok)
            label = dep_tok if dep_tok == env.task_id else f"{dep_tok}->{env.task_id}"
            dep_lines.append(f"- {label} ({env.status}): {env.digest}")
            for hd in env.output_handles:
                norm = normalize_handle_id(hd.handle_id)
                if norm not in seen_h:
                    seen_h.add(norm)
                    merged_handles.append(
                        hd.handle_id if hd.handle_id.startswith("$") else f"${hd.handle_id}"
                    )
        enriched_obj = spec.objective.strip()
        if dep_lines:
            enriched_obj = f"{enriched_obj}\nUpstream results:\n" + "\n".join(dep_lines)
        patched = SubagentTaskSpec(
            task_id=spec.task_id,
            role=spec.role,
            objective=enriched_obj,
            input_handles=merged_handles,
            max_turns=spec.max_turns,
            hedge_group=spec.hedge_group,
        )
        object.__setattr__(patched, "_depends_on", list(raw_deps))
        explicit_ac = getattr(spec, "_auto_commit_eligible", None)
        if explicit_ac is not None:
            object.__setattr__(patched, "_auto_commit_eligible", explicit_ac)
        return patched

    def _pick_fallback_envelope(
        self,
        candidates: list[SubagentContractEnvelope],
        task_order: dict[str, int],
    ) -> SubagentContractEnvelope:
        return sorted(
            candidates,
            key=lambda e: (
                -_STATUS_RANK.get(e.status, 0),
                -e.confidence,
                e.wall_time_ms,
                task_order[e.task_id],
            ),
        )[0]

    async def _run_subwave(
        self,
        subwave_specs: list[SubagentTaskSpec],
        wave_num: int,
        task_order: dict[str, int],
        synthesis_mode: str,
        wire_recorder: Callable[[dict[str, Any]], Any] | None,
        parent_config: Mapping[str, Any] | None,
    ) -> dict[str, SubagentContractEnvelope]:
        """Legacy level-by-level barrier sub-wave (used when ``enable_continuous_dag=False``)."""
        wave_start = time.perf_counter()
        group_members: dict[str, list[str]] = defaultdict(list)
        for spec in subwave_specs:
            if spec.hedge_group is not None:
                group_members[spec.hedge_group].append(spec.task_id)
        active_hedge_groups = {
            grp: members for grp, members in group_members.items() if len(members) >= 2
        }
        task_to_group = {
            tid: grp for grp, members in active_hedge_groups.items() for tid in members
        }

        running: dict[str, asyncio.Task[tuple[SubagentContractEnvelope, int, str, bool, Any, bool]]] = {
            spec.task_id: asyncio.create_task(
                self._run_single_subagent_internal(
                    spec,
                    wave_num,
                    synthesis_mode,
                    wire_recorder,
                    parent_config=parent_config,
                ),
                name=f"strata_subagent_{spec.task_id}",
            )
            for spec in subwave_specs
        }
        envelopes: dict[str, SubagentContractEnvelope] = {}
        overlays: dict[str, Any] = {}
        hedge_winners: dict[str, str] = {}
        cancelled_to_drain: list[asyncio.Task[Any]] = []

        try:
            while running:
                done_set, _ = await asyncio.wait(
                    set(running.values()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                done_entries = [
                    (tid, running.pop(tid))
                    for tid in list(running.keys())
                    if running[tid] in done_set
                ]
                ok_candidates: dict[str, list[SubagentContractEnvelope]] = defaultdict(list)
                for tid, task_obj in done_entries:
                    if task_obj.cancelled():
                        winner_id = hedge_winners.get(task_to_group.get(tid, ""), "unknown")
                        envelopes[tid] = SubagentContractEnvelope(
                            task_id=tid,
                            status="failed",
                            digest=f"cancelled_by_hedge_winner:{winner_id}",
                            output_handles=[],
                            confidence=0.0,
                            wall_time_ms=(time.perf_counter() - wave_start) * 1000.0,
                        )
                        continue
                    env, _turns, mname, _ac, ov, escalated = task_obj.result()
                    if ov is not None:
                        overlays[tid] = ov
                    envelopes[tid] = env
                    grp = task_to_group.get(tid)
                    if (
                        grp is not None
                        and grp not in hedge_winners
                        and env.status == "ok"
                        and env.confidence >= self._hedge_accept_confidence
                    ):
                        ok_candidates[grp].append(env)
                    elif grp is None and ov is not None:
                        if env.status == "ok":
                            env, _mname, _esc, _out, _eturns = await self._commit_or_escalate_overlay(
                                task=next(s for s in subwave_specs if s.task_id == tid),
                                env=env,
                                overlay=ov,
                                model_name=mname,
                                escalated=escalated,
                                wave_num=wave_num,
                                synthesis_mode=synthesis_mode,
                                wire_recorder=wire_recorder,
                                parent_config=parent_config,
                            )
                            envelopes[tid] = env
                        else:
                            await _call_overlay_method(ov, "rollback")
                        overlays.pop(tid, None)

                for grp, candidates in ok_candidates.items():
                    if grp in hedge_winners:
                        continue
                    candidates.sort(
                        key=lambda e: (-e.confidence, e.wall_time_ms, task_order[e.task_id])
                    )
                    for winner in candidates:
                        w_ov = overlays.pop(winner.task_id, None)
                        if w_ov is not None:
                            ok, err = await _call_overlay_method(w_ov, "commit")
                            if not ok:
                                await _call_overlay_method(w_ov, "rollback")
                                envelopes[winner.task_id] = SubagentContractEnvelope(
                                    task_id=winner.task_id,
                                    status="failed",
                                    digest=truncate_to_tokens(
                                        f"overlay_commit_conflict: {err}",
                                        self._max_digest_tokens,
                                        self._parent_context.encoding_name,
                                    ),
                                    output_handles=[],
                                    confidence=0.0,
                                    wall_time_ms=winner.wall_time_ms,
                                )
                                continue
                        hedge_winners[grp] = winner.task_id
                        for sibling_id in active_hedge_groups[grp]:
                            if sibling_id == winner.task_id:
                                continue
                            sib_task = running.pop(sibling_id, None)
                            if sib_task is not None and not sib_task.done():
                                sib_task.cancel()
                                cancelled_to_drain.append(sib_task)
                            sib_ov = overlays.pop(sibling_id, None)
                            if sib_ov is not None:
                                await _call_overlay_method(sib_ov, "rollback")
                            if sibling_id not in envelopes:
                                envelopes[sibling_id] = SubagentContractEnvelope(
                                    task_id=sibling_id,
                                    status="failed",
                                    digest=f"cancelled_by_hedge_winner:{winner.task_id}",
                                    output_handles=[],
                                    confidence=0.0,
                                    wall_time_ms=(time.perf_counter() - wave_start) * 1000.0,
                                )
                        break
        finally:
            pending_drain = [t for t in running.values() if not t.done()]
            for t in pending_drain:
                t.cancel()
            all_drain = [t for t in (*cancelled_to_drain, *pending_drain) if not t.done()]
            if all_drain:
                await asyncio.gather(*all_drain, return_exceptions=True)
            elif cancelled_to_drain:
                await asyncio.gather(*cancelled_to_drain, return_exceptions=True)
            for leftover_ov in list(overlays.values()):
                await _call_overlay_method(leftover_ov, "rollback")
            overlays.clear()

        return envelopes

    async def run_wave(
        self,
        tasks: list[SubagentTaskSpec],
        synthesis_mode: str = "handles",
        wire_recorder: Callable[[dict[str, Any]], Any] | None = None,
        parent_config: Mapping[str, Any] | None = None,
    ) -> list[SubagentContractEnvelope]:
        """Execute a concurrent subagent DAG wave preserving input declaration order."""
        envelopes, _metrics = await self.run_wave_with_metrics(
            tasks=tasks,
            synthesis_mode=synthesis_mode,
            wire_recorder=wire_recorder,
            parent_config=parent_config,
        )
        return envelopes

    async def run_wave_with_metrics(
        self,
        tasks: list[SubagentTaskSpec],
        synthesis_mode: str = "handles",
        wire_recorder: Callable[[dict[str, Any]], Any] | None = None,
        parent_config: Mapping[str, Any] | None = None,
    ) -> tuple[list[SubagentContractEnvelope], SchedulerMetrics]:
        """Execute a subagent DAG wave and return ``(envelopes, SchedulerMetrics)``."""
        self.last_commit_decisions = {}
        if not tasks:
            empty = SchedulerMetrics(
                continuous_dag=self._enable_continuous_dag,
                short_circuit_on_failure=self._short_circuit_on_failure,
                priority_policy=self._priority_policy,
                max_concurrency=self._max_concurrency,
                total_wall_ms=0.0,
                drain_ms=0.0,
                max_concurrent_observed=0,
                peak_queue_depth=0,
            )
            self.last_metrics = empty
            return [], empty

        (
            task_order,
            spec_by_id,
            active_hedge_groups,
            task_to_group,
            raw_dep_map,
            dep_units_map,
            unit_dependents,
            topo_level,
        ) = _build_dependency_graph(tasks)
        features = compute_dag_priorities(tasks)

        t_wave0 = time.perf_counter()
        now_ms = lambda: (time.perf_counter() - t_wave0) * 1000.0
        base_wave_num = self._wave_counter + 1
        max_lvl = max(topo_level.values()) if topo_level else 0

        metrics = SchedulerMetrics(
            continuous_dag=self._enable_continuous_dag,
            short_circuit_on_failure=self._short_circuit_on_failure,
            priority_policy=self._priority_policy,
            max_concurrency=self._max_concurrency,
            total_wall_ms=0.0,
            drain_ms=0.0,
            max_concurrent_observed=0,
            peak_queue_depth=0,
        )

        self._active_slack_decisions = metrics.slack_spec_decisions
        try:
            if not self._enable_continuous_dag:
                all_envelopes: dict[str, SubagentContractEnvelope] = {}
                completed_ids: set[str] = set()
                remaining_specs = list(tasks)
                while remaining_specs:
                    ready_raw = [
                        spec
                        for spec in remaining_specs
                        if all(
                            (
                                all(m in completed_ids for m in active_hedge_groups[dep[6:]])
                                if dep.startswith("hedge:")
                                else (
                                    all(m in completed_ids for m in active_hedge_groups[dep])
                                    if dep in active_hedge_groups
                                    else dep in completed_ids
                                )
                            )
                            for dep in raw_dep_map[spec.task_id]
                        )
                    ]
                    if not ready_raw:
                        unresolved = [spec.task_id for spec in remaining_specs]
                        raise ValueError(f"Cycle detected in delegate_wave tasks: {unresolved}")

                    def _resolve_barrier(dep_tok: str) -> SubagentContractEnvelope:
                        if dep_tok.startswith("hedge:"):
                            return self._pick_fallback_envelope(
                                [all_envelopes[m] for m in active_hedge_groups[dep_tok[6:]]],
                                task_order,
                            )
                        if dep_tok in active_hedge_groups:
                            return self._pick_fallback_envelope(
                                [all_envelopes[m] for m in active_hedge_groups[dep_tok]],
                                task_order,
                            )
                        return all_envelopes[dep_tok]

                    prepared_specs = [
                        self._prepare_spec_with_upstream(s, raw_dep_map[s.task_id], _resolve_barrier)
                        for s in ready_raw
                    ]
                    self._wave_counter += 1
                    sub_envs = await self._run_subwave(
                        subwave_specs=prepared_specs,
                        wave_num=self._wave_counter,
                        task_order=task_order,
                        synthesis_mode=synthesis_mode,
                        wire_recorder=wire_recorder,
                        parent_config=parent_config,
                    )
                    all_envelopes.update(sub_envs)
                    completed_ids.update(sub_envs.keys())
                    remaining_specs = [
                        spec for spec in remaining_specs if spec.task_id not in completed_ids
                    ]
                metrics.total_wall_ms = now_ms()
                self.last_metrics = metrics
                return [all_envelopes[spec.task_id] for spec in tasks], metrics

            self._wave_counter = base_wave_num + max_lvl
            envelopes = await self._run_continuous_dag(
                tasks=tasks,
                task_order=task_order,
                spec_by_id=spec_by_id,
                active_hedge_groups=active_hedge_groups,
                task_to_group=task_to_group,
                raw_dep_map=raw_dep_map,
                dep_units_map=dep_units_map,
                unit_dependents=unit_dependents,
                topo_level=topo_level,
                base_wave_num=base_wave_num,
                features=features,
                synthesis_mode=synthesis_mode,
                wire_recorder=wire_recorder,
                parent_config=parent_config,
                metrics=metrics,
                now_ms=now_ms,
            )
            metrics.total_wall_ms = now_ms()
            self.last_metrics = metrics
            return envelopes, metrics
        finally:
            self._active_slack_decisions = None

    async def _run_continuous_dag(
        self,
        *,
        tasks: list[SubagentTaskSpec],
        task_order: dict[str, int],
        spec_by_id: dict[str, SubagentTaskSpec],
        active_hedge_groups: dict[str, list[str]],
        task_to_group: dict[str, str],
        raw_dep_map: dict[str, list[str]],
        dep_units_map: dict[str, list[str]],
        unit_dependents: dict[str, list[str]],
        topo_level: dict[str, int],
        base_wave_num: int,
        features: dict[str, dict[str, float]],
        synthesis_mode: str,
        wire_recorder: Callable[[dict[str, Any]], Any] | None,
        parent_config: Mapping[str, Any] | None,
        metrics: SchedulerMetrics,
        now_ms: Callable[[], float],
    ) -> list[SubagentContractEnvelope]:
        envelopes: dict[str, SubagentContractEnvelope] = {}
        overlays: dict[str, Any] = {}
        unit_resolved_env: dict[str, SubagentContractEnvelope] = {}
        hedge_winner_env: dict[str, SubagentContractEnvelope] = {}
        hedge_completed_members: dict[str, list[SubagentContractEnvelope]] = defaultdict(list)

        remaining_units = {tid: len(dep_units_map[tid]) for tid in task_order}
        queued_or_dispatched: set[str] = set()
        cancelled_before_launch: set[str] = set()

        ready_heap: list[tuple[tuple[float, ...], int, str, float]] = []
        running: dict[str, asyncio.Task[tuple[SubagentContractEnvelope, int, str, bool, Any, bool]]] = {}
        meta_started: dict[str, tuple[float, float, tuple[float, ...]]] = {}
        cancelled_to_drain: list[asyncio.Task[Any]] = []
        events_by_tid: dict[str, TaskScheduleEvent] = {}

        def _resolve_dep_env(dep_tok: str) -> SubagentContractEnvelope:
            if dep_tok.startswith("hedge:"):
                return unit_resolved_env[f"grp:{dep_tok[6:]}"]
            if dep_tok in active_hedge_groups:
                return unit_resolved_env[f"grp:{dep_tok}"]
            dep_grp = task_to_group.get(dep_tok)
            if dep_grp is not None and f"grp:{dep_grp}" in unit_resolved_env:
                return unit_resolved_env[f"grp:{dep_grp}"]
            if dep_tok in envelopes:
                return envelopes[dep_tok]
            return unit_resolved_env[f"grp:{dep_grp}"]

        def _record_event(ev: TaskScheduleEvent) -> None:
            events_by_tid[ev.task_id] = ev

        async def _rollback_if_any(tid: str) -> str | None:
            ov = overlays.pop(tid, None)
            if ov is not None:
                await _call_overlay_method(ov, "rollback")
                return "rolled_back"
            return None

        async def _short_circuit_task(tid: str, failed_deps: tuple[str, ...]) -> None:
            t_now = now_ms()
            spec = spec_by_id[tid]
            _, model_name = self.get_role_model(spec.role)
            env = SubagentContractEnvelope(
                task_id=tid,
                status="failed",
                digest=f"skipped_upstream_failed:{','.join(failed_deps)}",
                output_handles=[],
                confidence=0.0,
                wall_time_ms=0.0,
            )
            envelopes[tid] = env
            metrics.short_circuited_tasks.append(tid)
            _record_event(
                TaskScheduleEvent(
                    task_id=tid,
                    role=spec.role,
                    model_name=model_name,
                    hedge_group=spec.hedge_group,
                    ready_at_ms=t_now,
                    started_at_ms=None,
                    finished_at_ms=t_now,
                    wait_ms=0.0,
                    exec_ms=0.0,
                    status="failed",
                    priority_key=self._priority_key(spec, features),
                    short_circuited_by=failed_deps,
                    invoked_llm=False,
                )
            )
            if tid in task_to_group:
                await _on_hedge_member_terminal(tid, env, None)
            else:
                await _on_unit_resolved(f"task:{tid}", env)

        async def _cancel_queued_or_pending_sibling(sib_id: str, winner_id: str) -> None:
            if sib_id in envelopes:
                return
            cancelled_before_launch.add(sib_id)
            queued_or_dispatched.add(sib_id)
            t_now = now_ms()
            spec = spec_by_id[sib_id]
            _, model_name = self.get_role_model(spec.role)
            metrics.hedge_cancellations.append(sib_id)
            envelopes[sib_id] = SubagentContractEnvelope(
                task_id=sib_id,
                status="failed",
                digest=f"cancelled_by_hedge_winner:{winner_id}",
                output_handles=[],
                confidence=0.0,
                wall_time_ms=0.0,
            )
            ov_state = await _rollback_if_any(sib_id)
            _record_event(
                TaskScheduleEvent(
                    task_id=sib_id,
                    role=spec.role,
                    model_name=model_name,
                    hedge_group=spec.hedge_group,
                    ready_at_ms=t_now,
                    started_at_ms=None,
                    finished_at_ms=t_now,
                    wait_ms=0.0,
                    exec_ms=0.0,
                    status="failed",
                    priority_key=self._priority_key(spec, features),
                    cancelled_by=winner_id,
                    resolved_via=winner_id,
                    invoked_llm=False,
                    overlay_outcome=ov_state,
                )
            )

        async def _enqueue_if_ready(tid: str) -> None:
            if tid in queued_or_dispatched or tid in envelopes:
                return
            if remaining_units[tid] > 0:
                return
            grp = task_to_group.get(tid)
            if grp is not None and grp in hedge_winner_env:
                await _cancel_queued_or_pending_sibling(tid, hedge_winner_env[grp].task_id)
                return
            if self._short_circuit_on_failure:
                failed_deps = tuple(
                    dep_tok
                    for dep_tok in raw_dep_map[tid]
                    if _resolve_dep_env(dep_tok).status == "failed"
                )
                if failed_deps:
                    queued_or_dispatched.add(tid)
                    await _short_circuit_task(tid, failed_deps)
                    return

            queued_or_dispatched.add(tid)
            spec = spec_by_id[tid]
            prio = self._priority_key(spec, features)
            heapq.heappush(ready_heap, (prio, task_order[tid], tid, now_ms()))
            if len(ready_heap) > metrics.peak_queue_depth:
                metrics.peak_queue_depth = len(ready_heap)

        async def _on_unit_resolved(unit: str, env: SubagentContractEnvelope) -> None:
            if unit in unit_resolved_env:
                return
            unit_resolved_env[unit] = env
            for dep_tid in unit_dependents.get(unit, ()):
                remaining_units[dep_tid] -= 1
                if remaining_units[dep_tid] == 0:
                    await _enqueue_if_ready(dep_tid)

        async def _on_hedge_member_terminal(
            tid: str,
            env: SubagentContractEnvelope,
            ov: Any,
        ) -> None:
            grp = task_to_group[tid]
            if grp in hedge_winner_env:
                if ov is not None:
                    await _call_overlay_method(ov, "rollback")
                return

            if env.status == "ok" and env.confidence >= self._hedge_accept_confidence:
                if ov is not None:
                    ok, err = await _call_overlay_method(ov, "commit")
                    if not ok:
                        await _call_overlay_method(ov, "rollback")
                        env = SubagentContractEnvelope(
                            task_id=tid,
                            status="failed",
                            digest=truncate_to_tokens(
                                f"overlay_commit_conflict: {err}",
                                self._max_digest_tokens,
                                self._parent_context.encoding_name,
                            ),
                            output_handles=[],
                            confidence=0.0,
                            wall_time_ms=env.wall_time_ms,
                        )
                        envelopes[tid] = env
                    else:
                        overlays.pop(tid, None)
                if env.status == "ok":
                    hedge_completed_members[grp].append(env)
                    hedge_winner_env[grp] = env
                    metrics.hedge_wins[grp] = env.task_id
                    for sib_id in active_hedge_groups[grp]:
                        if sib_id == env.task_id:
                            continue
                        sib_task = running.pop(sib_id, None)
                        if sib_task is not None:
                            if not sib_task.done():
                                sib_task.cancel()
                            cancelled_to_drain.append(sib_task)
                            r_ms, s_ms, prio = meta_started.pop(sib_id, (0.0, 0.0, ()))
                            t_now = now_ms()
                            spec = spec_by_id[sib_id]
                            _, model_name = self.get_role_model(spec.role)
                            metrics.hedge_cancellations.append(sib_id)
                            envelopes[sib_id] = SubagentContractEnvelope(
                                task_id=sib_id,
                                status="failed",
                                digest=f"cancelled_by_hedge_winner:{env.task_id}",
                                output_handles=[],
                                confidence=0.0,
                                wall_time_ms=max(0.0, t_now - s_ms),
                            )
                            ov_state = await _rollback_if_any(sib_id)
                            _record_event(
                                TaskScheduleEvent(
                                    task_id=sib_id,
                                    role=spec.role,
                                    model_name=model_name,
                                    hedge_group=grp,
                                    ready_at_ms=r_ms,
                                    started_at_ms=s_ms,
                                    finished_at_ms=t_now,
                                    wait_ms=max(0.0, s_ms - r_ms),
                                    exec_ms=max(0.0, t_now - s_ms),
                                    status="failed",
                                    priority_key=prio,
                                    cancelled_by=env.task_id,
                                    resolved_via=env.task_id,
                                    invoked_llm=True,
                                    overlay_outcome=ov_state,
                                )
                            )
                        else:
                            await _cancel_queued_or_pending_sibling(sib_id, env.task_id)
                    await _on_unit_resolved(f"grp:{grp}", env)
                    return

            hedge_completed_members[grp].append(env)
            if len(hedge_completed_members[grp]) == len(active_hedge_groups[grp]):
                for m_id in active_hedge_groups[grp]:
                    await _rollback_if_any(m_id)
                fallback = self._pick_fallback_envelope(hedge_completed_members[grp], task_order)
                hedge_winner_env[grp] = fallback
                metrics.hedge_wins[grp] = f"fallback:{fallback.task_id}"
                await _on_unit_resolved(f"grp:{grp}", fallback)

        async def _dispatch_ready() -> None:
            while ready_heap:
                if self._max_concurrency is not None and len(running) >= self._max_concurrency:
                    break
                prio, _ord, tid, ready_ms = heapq.heappop(ready_heap)
                if tid in cancelled_before_launch or tid in envelopes:
                    continue
                grp = task_to_group.get(tid)
                if grp is not None and grp in hedge_winner_env:
                    await _cancel_queued_or_pending_sibling(tid, hedge_winner_env[grp].task_id)
                    continue
                spec = spec_by_id[tid]
                prepared = self._prepare_spec_with_upstream(
                    spec, raw_dep_map[tid], _resolve_dep_env
                )
                start_ms = now_ms()
                meta_started[tid] = (ready_ms, start_ms, prio)
                metrics.llm_tasks_launched += 1
                task_wave_num = base_wave_num + topo_level[tid]
                running[tid] = asyncio.create_task(
                    self._run_single_subagent_internal(
                        prepared,
                        task_wave_num,
                        synthesis_mode,
                        wire_recorder,
                        parent_config=parent_config,
                    ),
                    name=f"strata_subagent_{tid}",
                )
                if len(running) > metrics.max_concurrent_observed:
                    metrics.max_concurrent_observed = len(running)

        try:
            for spec in tasks:
                if remaining_units[spec.task_id] == 0:
                    await _enqueue_if_ready(spec.task_id)
            await _dispatch_ready()

            while running or ready_heap:
                if not running:
                    await _dispatch_ready()
                    if not running:
                        break
                done_set, _ = await asyncio.wait(
                    set(running.values()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                done_items = [
                    (tid, running.pop(tid))
                    for tid in list(running.keys())
                    if running[tid] in done_set
                ]
                resolved_batch: list[tuple[str, SubagentContractEnvelope, int, str, bool, Any, bool, bool]] = []
                for tid, task_obj in done_items:
                    if task_obj.cancelled():
                        resolved_batch.append(
                            (
                                tid,
                                SubagentContractEnvelope(
                                    task_id=tid,
                                    status="failed",
                                    digest="cancelled",
                                    output_handles=[],
                                    confidence=0.0,
                                    wall_time_ms=0.0,
                                ),
                                0,
                                self.get_role_model(spec_by_id[tid].role)[1],
                                False,
                                None,
                                True,
                                False,
                            )
                        )
                        continue
                    env, turns_used, model_name, auto_committed, ov, escalated = task_obj.result()
                    resolved_batch.append(
                        (tid, env, turns_used, model_name, auto_committed, ov, False, escalated)
                    )

                resolved_batch.sort(
                    key=lambda item: (
                        -_STATUS_RANK.get(item[1].status, 0),
                        -item[1].confidence,
                        item[1].wall_time_ms,
                        task_order[item[0]],
                    )
                )

                for (
                    tid,
                    env,
                    turns_used,
                    model_name,
                    auto_committed,
                    ov,
                    was_cancelled,
                    escalated,
                ) in resolved_batch:
                    if tid in envelopes:
                        if ov is not None:
                            await _call_overlay_method(ov, "rollback")
                        continue
                    t_now = now_ms()
                    r_ms, s_ms, prio = meta_started.pop(tid, (t_now, t_now, ()))
                    if ov is not None:
                        overlays[tid] = ov
                    ov_outcome: str | None = None
                    if not was_cancelled:
                        metrics.llm_tasks_completed += 1
                    if auto_committed:
                        metrics.auto_committed_tasks.append(tid)
                    if escalated and tid not in metrics.escalated_task_ids:
                        metrics.escalated_task_ids.append(tid)

                    if tid in task_to_group:
                        envelopes[tid] = env
                        await _on_hedge_member_terminal(tid, env, ov)
                        final_env = envelopes[tid]
                        if ov is not None:
                            ov_outcome = (
                                "committed"
                                if (
                                    hedge_winner_env.get(task_to_group[tid]) is not None
                                    and hedge_winner_env[task_to_group[tid]].task_id == tid
                                    and final_env.status == "ok"
                                )
                                else "rolled_back"
                            )
                        _record_event(
                            TaskScheduleEvent(
                                task_id=tid,
                                role=spec_by_id[tid].role,
                                model_name=model_name,
                                hedge_group=spec_by_id[tid].hedge_group,
                                ready_at_ms=r_ms,
                                started_at_ms=s_ms,
                                finished_at_ms=t_now,
                                wait_ms=max(0.0, s_ms - r_ms),
                                exec_ms=max(0.0, t_now - s_ms),
                                status=final_env.status,
                                priority_key=prio,
                                turns_used=turns_used,
                                invoked_llm=True,
                                auto_committed_turn1=auto_committed,
                                escalated=escalated,
                                overlay_outcome=ov_outcome,
                            )
                        )
                    else:
                        if ov is not None:
                            if env.status == "ok":
                                env, model_name, escalated, ov_outcome, extra_turns = (
                                    await self._commit_or_escalate_overlay(
                                        task=self._prepare_spec_with_upstream(
                                            spec_by_id[tid], raw_dep_map[tid], _resolve_dep_env
                                        ),
                                        env=env,
                                        overlay=ov,
                                        model_name=model_name,
                                        escalated=escalated,
                                        wave_num=base_wave_num + topo_level[tid],
                                        synthesis_mode=synthesis_mode,
                                        wire_recorder=wire_recorder,
                                        parent_config=parent_config,
                                    )
                                )
                                turns_used += extra_turns
                                if escalated and tid not in metrics.escalated_task_ids:
                                    metrics.escalated_task_ids.append(tid)
                            else:
                                await _call_overlay_method(ov, "rollback")
                                ov_outcome = "rolled_back"
                            overlays.pop(tid, None)
                        envelopes[tid] = env
                        _record_event(
                            TaskScheduleEvent(
                                task_id=tid,
                                role=spec_by_id[tid].role,
                                model_name=model_name,
                                hedge_group=spec_by_id[tid].hedge_group,
                                ready_at_ms=r_ms,
                                started_at_ms=s_ms,
                                finished_at_ms=t_now,
                                wait_ms=max(0.0, s_ms - r_ms),
                                exec_ms=max(0.0, t_now - s_ms),
                                status=env.status,
                                priority_key=prio,
                                turns_used=turns_used,
                                invoked_llm=True,
                                auto_committed_turn1=auto_committed,
                                escalated=escalated,
                                overlay_outcome=ov_outcome,
                            )
                        )
                        await _on_unit_resolved(f"task:{tid}", env)

                await _dispatch_ready()
        finally:
            t_drain0 = time.perf_counter()
            pending_drain = [t for t in running.values() if not t.done()]
            for t in pending_drain:
                t.cancel()
            all_drain = [t for t in (*cancelled_to_drain, *pending_drain) if not t.done()]
            if all_drain:
                await asyncio.gather(*all_drain, return_exceptions=True)
            elif cancelled_to_drain:
                await asyncio.gather(*cancelled_to_drain, return_exceptions=True)
            for leftover_ov in list(overlays.values()):
                await _call_overlay_method(leftover_ov, "rollback")
            overlays.clear()
            metrics.drain_ms = (time.perf_counter() - t_drain0) * 1000.0

        metrics.events = [events_by_tid[s.task_id] for s in tasks if s.task_id in events_by_tid]
        return [envelopes[s.task_id] for s in tasks]


__all__ = [
    "AutoCommitDecision",
    "DEFAULT_ROLE_CAPSULES",
    "PrefixCoherentSubagentPool",
    "SchedulerMetrics",
    "TaskScheduleEvent",
    "compute_dag_priorities",
    "evaluate_verified_turn1_commit",
    "format_wave_envelopes",
    "parse_eag_plan",
    "parse_subagent_tasks",
    "render_eag_observation",
    "truncate_to_tokens",
    "verify_pool_prefix_coherence",
]
