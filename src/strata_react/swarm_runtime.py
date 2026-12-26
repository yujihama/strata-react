"""Prefix-Coherent Subagent Swarm Runtime for STRATA-ReAct (Pillar IV).

Executes parallel waves of heterogeneous subagents (`explorer`, `analyzer`,
`patcher`, `verifier`, or arbitrary custom roles) while sharing a 100%
byte-identical ``[Tier 0 (+ Pinned Tier 1)]`` KV-cache prefix and injecting
role specialization strictly into late-bound ``Tier 1.5``.

Key mechanisms:
- Zero-copy ``HandleDigest`` handoff over the shared ``HandleStore`` (backed by
  ``deepagents`` ``BackendProtocol`` when configured).
- Speculative hedged wavefronts via ``hedge_group``: the first sibling task
  returning ``status == "ok"`` with acceptable confidence cancels slower
  in-flight sibling ``asyncio.Task`` objects cleanly.
- Token-bounded ``SubagentContractEnvelope`` returns (``<= max_digest_tokens``
  via ``count_tokens``) preventing child-to-parent context contamination.
- Full single-pillar ablation via ``enable_prefix_subagents=False`` (cold-cache
  divergent role-first system prompts + verbose prose returns).
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
import inspect
import json
import time
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from strata_react.abi import KernelABI
from strata_react.eag import EAGExecutor
from strata_react.epochs import StratifiedContextManager, count_tokens
from strata_react.handles import HandleStore, normalize_handle_id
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

_MAX_ABLATION_PROSE_CHARS = 16_000
_MAX_ABLATION_INLINE_CHARS = 100_000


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
    """Format an ``EAGExecutionReport`` for the LLM tool observation channel.

    When ``enable_handles=True`` returns compact ``HandleDigest`` lines via
    ``to_control_plane_observation()`` — and renders any terminal sink nodes
    attached under ``report._inlined_payloads`` losslessly with ``[inline | ...]``.
    Appends any ``report._zero_result_hints`` diagnostics cleanly at the bottom.
    When ``enable_handles=False`` emits inline payload previews without the
    96-character digest clamp so ablation runs faithfully reflect raw prefill bloat.
    """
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


class PrefixCoherentSubagentPool:
    """Concurrent subagent pool preserving byte-identical Tier 0 (+ Tier 1) prefix.

    When ``enable_prefix_subagents=True`` (default), every subagent is forked via
    ``parent_context.fork_for_subagent(...)`` so heterogeneous roles share the
    exact same ``[Tier 0 (+ Pinned Tier 1)]`` KV-cache prefix, receive zero-copy
    ``HandleDigest`` references, and emit ``SubagentContractEnvelope`` digests
    strictly capped to ``<= max_digest_tokens``.

    When ``enable_prefix_subagents=False`` (ablation mode), every subagent gets
    a cold-cache divergent role-first system prompt, raw inlined input payloads,
    and verbose untruncated prose returns.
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
    ) -> None:
        self._model = model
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
        self._wave_counter = 0

    def update_parent_context(self, parent_context: StratifiedContextManager) -> None:
        """Bind a new parent ``StratifiedContextManager`` (e.g. for a fresh graph run)."""
        self._parent_context = parent_context

    def get_role_capsule(self, role: str) -> str:
        """Resolve the late-bound Tier 1.5 role capsule for *role*."""
        if role in self._role_capsules:
            return self._role_capsules[role]
        return (
            f"Role: {role}. Execute the assigned objective using available tools and "
            "symbolic handles; return a concise factual summary citing handle IDs."
        )

    def _resolve_input_handles(
        self, handle_ids: Sequence[str]
    ) -> tuple[list[HandleDigest], list[str]]:
        digests: list[HandleDigest] = []
        missing: list[str] = []
        for raw_hid in handle_ids:
            hid = normalize_handle_id(raw_hid)
            if self._handle_store.has(hid):
                digests.append(self._handle_store.get_digest(hid))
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

    def _bound_model(self) -> Any:
        tools = self._raw_tools if self._raw_tools is not None else self._kernel_abi.tools
        if not tools:
            return self._model
        return self._model.bind_tools(list(tools))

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
        name = str(tool_call.get("name") or "")
        args = tool_call.get("args") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return f"ERROR: invalid JSON arguments for {name!r}: {args[:120]}"

        if name == "execute_eag":
            try:
                plan = parse_eag_plan(args)
                report = await self._eag_executor.execute(plan)
            except Exception as exc:
                return f"ERROR: execute_eag failed: {type(exc).__name__}: {exc}"
            for digest in report.completed_nodes.values():
                if self._enable_handles:
                    produced_handles.setdefault(digest.handle_id, digest)
            return render_eag_observation(report, enable_handles=self._enable_handles)

        if name == "inspect_handle":
            try:
                hid = str(args["handle_id"])
                query = args.get("query") or None
                start = int(args.get("start", 0))
                limit = int(args.get("limit", 30))
                return self._handle_store.inspect(hid, query=query, start=start, limit=limit)
            except Exception as exc:
                return f"ERROR: inspect_handle failed: {type(exc).__name__}: {exc}"

        if name == "delegate_wave":
            if not self._allow_nested_delegation:
                return (
                    "ERROR: nested delegate_wave is disabled inside leaf worker subagents; "
                    "execute directly via execute_eag or inspect_handle."
                )
            return (
                "ERROR: nested delegate_wave is not yet supported inside leaf subagent loops; "
                "execute directly via execute_eag or inspect_handle."
            )

        # Support direct domain tool dispatch when raw_tools are bound.
        if name in self._eag_executor.tools:
            try:
                raw_result = await self._eag_executor._invoke_tool(name, dict(args))
                if self._enable_handles:
                    digest = self._handle_store.put(raw_result, label=name)
                    produced_handles.setdefault(digest.handle_id, digest)
                    return digest.to_compact_prompt()
                return _render_raw_for_ablation(raw_result)
            except Exception as exc:
                return f"ERROR: tool {name!r} failed: {type(exc).__name__}: {exc}"

        return f"ERROR: unknown tool {name!r}"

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
            joined = "\n".join(parts)
            return joined[:_MAX_ABLATION_PROSE_CHARS]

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

    async def _run_single_subagent(
        self,
        task: SubagentTaskSpec,
        wave_num: int,
        synthesis_mode: str,
        wire_recorder: Callable[[dict[str, Any]], Any] | None,
        parent_config: Mapping[str, Any] | None = None,
    ) -> SubagentContractEnvelope:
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
            # Cold-cache ablation: role-first divergent system prompt (0% shared prefix)
            # + raw inlined input payloads instead of zero-copy HandleDigests.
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
                raw_payload = self._handle_store.get_raw(digest.handle_id)
                user_lines.append(
                    f"\n--- RAW INPUT {digest.handle_id} ({digest.byte_size}B) ---\n"
                    f"{_render_raw_for_ablation(raw_payload)}"
                )
            cold_messages.append(HumanMessage(content="\n".join(user_lines)))

        bound = self._bound_model()
        tools_json = self._tools_json_for_wire()
        produced_handles: dict[str, HandleDigest] = {}
        last_observation = ""
        max_turns = max(1, int(task.max_turns))

        try:
            for turn in range(1, max_turns + 1):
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
                base_configurable.update(
                    {
                        "strata_agent_id": task.task_id,
                        "strata_wave_id": wave_id,
                        "strata_cache_breakpoints": breakpoints,
                        "strata_tier_tag": f"subagent:{task.role}",
                        "strata_role": task.role,
                        "strata_parent_agent_id": "root",
                        "strata_turn": turn,
                        "strata_pinned_prefix_tokens": pinned_toks,
                        "strata_hedge_group": task.hedge_group,
                        "strata_synthesis_mode": synthesis_mode,
                        "strata_enable_prefix_subagents": self._enable_prefix_subagents,
                        "strata_max_output_tokens": self._subagent_max_output_tokens,
                    }
                )
                run_config["configurable"] = base_configurable
                response = await bound.ainvoke(messages, config=run_config)
                if not isinstance(response, AIMessage):
                    response = AIMessage(content=_extract_plain_text(response))

                output_text = _extract_plain_text(response.content)
                if wire_recorder is not None:
                    record = {
                        "agent_id": task.task_id,
                        "role": task.role,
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
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    return SubagentContractEnvelope(
                        task_id=task.task_id,
                        status=status,
                        digest=final_digest,
                        output_handles=list(produced_handles.values()),
                        confidence=confidence,
                        wall_time_ms=wall_ms,
                    )

                if child_ctx is not None:
                    child_ctx.append_tier2(response)
                else:
                    cold_messages.append(response)

                for tc_idx, tc in enumerate(tool_calls):
                    tc_id = str(tc.get("id") or f"{task.task_id}_t{turn}_c{tc_idx}")
                    tc_name = str(tc.get("name") or "")
                    obs = await self._dispatch_subagent_tool_call(tc, produced_handles)
                    last_observation = obs
                    tool_msg = ToolMessage(content=obs, name=tc_name, tool_call_id=tc_id)
                    if child_ctx is not None:
                        child_ctx.append_tier2(tool_msg)
                    else:
                        cold_messages.append(tool_msg)

            fallback_text = (
                f"max_turns={max_turns} reached. {last_observation}"
                if last_observation
                else f"max_turns={max_turns} reached with no final answer."
            )
            return SubagentContractEnvelope(
                task_id=task.task_id,
                status="partial",
                digest=self._finalize_digest(fallback_text, produced_handles, synthesis_mode),
                output_handles=list(produced_handles.values()),
                confidence=0.4,
                wall_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            err_text = f"error: {type(exc).__name__}: {exc}"
            return SubagentContractEnvelope(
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

    async def _run_subwave(
        self,
        subwave_specs: list[SubagentTaskSpec],
        wave_num: int,
        task_order: dict[str, int],
        synthesis_mode: str,
        wire_recorder: Callable[[dict[str, Any]], Any] | None,
        parent_config: Mapping[str, Any] | None,
    ) -> dict[str, SubagentContractEnvelope]:
        wave_start = time.perf_counter()
        group_members: dict[str, list[str]] = defaultdict(list)
        for spec in subwave_specs:
            if spec.hedge_group is not None:
                group_members[spec.hedge_group].append(spec.task_id)
        active_hedge_groups = {
            grp: members for grp, members in group_members.items() if len(members) >= 2
        }
        task_to_group: dict[str, str] = {
            tid: grp for grp, members in active_hedge_groups.items() for tid in members
        }

        running: dict[str, asyncio.Task[SubagentContractEnvelope]] = {
            spec.task_id: asyncio.create_task(
                self._run_single_subagent(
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
        hedge_winners: dict[str, str] = {}
        cancelled_to_drain: list[asyncio.Task[SubagentContractEnvelope]] = []

        try:
            while running:
                done_set, _ = await asyncio.wait(
                    set(running.values()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                done_entries: list[tuple[str, asyncio.Task[SubagentContractEnvelope]]] = []
                for tid in list(running.keys()):
                    if running[tid] in done_set:
                        done_entries.append((tid, running.pop(tid)))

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

                    env = task_obj.result()
                    envelopes[tid] = env
                    grp = task_to_group.get(tid)
                    if (
                        grp is not None
                        and grp not in hedge_winners
                        and env.status == "ok"
                        and env.confidence >= self._hedge_accept_confidence
                    ):
                        ok_candidates[grp].append(env)

                for grp, candidates in ok_candidates.items():
                    if grp in hedge_winners:
                        continue
                    candidates.sort(
                        key=lambda e: (-e.confidence, e.wall_time_ms, task_order[e.task_id])
                    )
                    winner = candidates[0]
                    hedge_winners[grp] = winner.task_id
                    for sibling_id in active_hedge_groups[grp]:
                        if sibling_id == winner.task_id:
                            continue
                        sib_task = running.pop(sibling_id, None)
                        if sib_task is not None and not sib_task.done():
                            sib_task.cancel()
                            cancelled_to_drain.append(sib_task)
                        if sibling_id not in envelopes:
                            envelopes[sibling_id] = SubagentContractEnvelope(
                                task_id=sibling_id,
                                status="failed",
                                digest=f"cancelled_by_hedge_winner:{winner.task_id}",
                                output_handles=[],
                                confidence=0.0,
                                wall_time_ms=(time.perf_counter() - wave_start) * 1000.0,
                            )
        finally:
            pending_drain = [t for t in running.values() if not t.done()]
            for t in pending_drain:
                t.cancel()
            all_drain = [t for t in (*cancelled_to_drain, *pending_drain) if not t.done()]
            if all_drain:
                await asyncio.gather(*all_drain, return_exceptions=True)
            elif cancelled_to_drain:
                await asyncio.gather(*cancelled_to_drain, return_exceptions=True)

        return envelopes

    async def run_wave(
        self,
        tasks: list[SubagentTaskSpec],
        synthesis_mode: str = "handles",
        wire_recorder: Callable[[dict[str, Any]], Any] | None = None,
        parent_config: Mapping[str, Any] | None = None,
    ) -> list[SubagentContractEnvelope]:
        """Execute a concurrent wave (or topological sub-waves) of subagents.

        Dependency pipelining (``_depends_on`` via ``parse_subagent_tasks``):
        Independent tasks run concurrently in Sub-Wave 1; dependent tasks wait
        for upstream completion, receive upstream ``output_handles`` plus compact
        upstream ``digest`` summaries appended to their objective, and run in
        the next sub-wave — all inside ONE parent ``delegate_wave`` turn.

        Speculative hedging contract (``hedge_group``):
        When two or more tasks share the same non-null ``hedge_group`` within a
        sub-wave, the first sibling completing with ``status == "ok"`` and
        confidence at or above ``hedge_accept_confidence`` wins the group and
        cancels all slower in-flight sibling ``asyncio.Task``s cleanly.
        Cancelled siblings are emitted in their original slot with
        ``status="failed"`` and ``digest="cancelled_by_hedge_winner:<winner_id>"``.

        Returned envelopes preserve the input ``tasks`` declaration order.
        """
        if not tasks:
            return []

        task_order = {spec.task_id: idx for idx, spec in enumerate(tasks)}
        if len(task_order) != len(tasks):
            raise ValueError("Duplicate task_id values in run_wave(tasks)")

        dep_map: dict[str, list[str]] = {}
        for spec in tasks:
            raw_deps = list(getattr(spec, "_depends_on", ()) or ())
            for dep in raw_deps:
                if dep == spec.task_id:
                    raise ValueError(
                        f"Cycle detected in delegate_wave tasks: self-loop on {dep!r}"
                    )
                if dep not in task_order:
                    raise ValueError(
                        f"Unknown dependency {dep!r} referenced by task {spec.task_id!r}"
                    )
            dep_map[spec.task_id] = list(dict.fromkeys(raw_deps))

        # Verify DAG is acyclic via Kahn's algorithm before launching any subagents.
        remaining_indeg = {tid: len(deps) for tid, deps in dep_map.items()}
        dependents: dict[str, list[str]] = defaultdict(list)
        for tid, deps in dep_map.items():
            for dep in deps:
                dependents[dep].append(tid)
        queue = [tid for tid, deg in remaining_indeg.items() if deg == 0]
        visited = 0
        while queue:
            cur = queue.pop(0)
            visited += 1
            for nxt in dependents.get(cur, ()):
                remaining_indeg[nxt] -= 1
                if remaining_indeg[nxt] == 0:
                    queue.append(nxt)
        if visited != len(tasks):
            cycle_ids = sorted(tid for tid, deg in remaining_indeg.items() if deg > 0)
            raise ValueError(f"Cycle detected in delegate_wave tasks: {cycle_ids}")

        all_envelopes: dict[str, SubagentContractEnvelope] = {}
        completed_ids: set[str] = set()
        remaining_specs = list(tasks)

        while remaining_specs:
            ready_raw = [
                spec
                for spec in remaining_specs
                if all(dep in completed_ids for dep in dep_map[spec.task_id])
            ]
            if not ready_raw:
                unresolved = [spec.task_id for spec in remaining_specs]
                raise ValueError(f"Cycle detected in delegate_wave tasks: {unresolved}")

            prepared_specs: list[SubagentTaskSpec] = []
            for spec in ready_raw:
                deps = dep_map[spec.task_id]
                if not deps:
                    prepared_specs.append(spec)
                    continue
                merged_handles: list[str] = list(spec.input_handles)
                seen_h = {normalize_handle_id(h) for h in merged_handles}
                dep_lines: list[str] = []
                for dep_id in deps:
                    env = all_envelopes[dep_id]
                    dep_lines.append(f"- {dep_id} ({env.status}): {env.digest}")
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
                object.__setattr__(patched, "_depends_on", deps)
                prepared_specs.append(patched)

            self._wave_counter += 1
            wave_num = self._wave_counter
            sub_envelopes = await self._run_subwave(
                subwave_specs=prepared_specs,
                wave_num=wave_num,
                task_order=task_order,
                synthesis_mode=synthesis_mode,
                wire_recorder=wire_recorder,
                parent_config=parent_config,
            )
            all_envelopes.update(sub_envelopes)
            completed_ids.update(sub_envelopes.keys())
            remaining_specs = [
                spec for spec in remaining_specs if spec.task_id not in completed_ids
            ]

        return [all_envelopes[spec.task_id] for spec in tasks]


__all__ = [
    "DEFAULT_ROLE_CAPSULES",
    "PrefixCoherentSubagentPool",
    "format_wave_envelopes",
    "parse_eag_plan",
    "parse_subagent_tasks",
    "render_eag_observation",
    "truncate_to_tokens",
]
