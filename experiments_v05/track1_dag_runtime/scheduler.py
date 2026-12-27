"""v0.5 Prototype: Event-Driven, Critical-Path-Prioritized, Heterogeneous Subagent DAG Scheduler.

Built cleanly inside experiments_v05/track1_dag_runtime/ without modifying src/.
Directly addresses five limitations in src/strata_react/swarm_runtime.py:
  1. Synchronous level-by-level topological barriers -> continuous asyncio FIRST_COMPLETED readiness.
  2. Hedge-group losers blocking/poisoning downstream -> immediate winner-to-loser redirect &
     early downstream unblocking (supports both sibling-ID and hedge_group-name dependencies,
     cross-level hedges, and best-fallback resolution when all siblings fail).
  3. Blind execution of dependents after upstream status=='failed' -> configurable failure_policy
     ('short_circuit' default, 'continue' legacy, 'allow_partial').
  4. Unbounded or FIFO concurrency under fan-out -> heapq priority admission controller supporting
     'fifo', 'out_degree', 'depth', 'critical_path' (purely structural, ZERO oracle latency access),
     and 'role_prior_cp' (static role-level prior only), plus hedge_slot_policy ('eager'|'defer_backups').
  5. Single homogeneous model -> heterogeneous role_models routing preserving 100% byte-identical
     [tools_json][Tier 0][Pinned Task][Tier 1] prefix coherence per model pool, with model-scoped
     prompt_cache_key isolation.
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
import time
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from strata_react.abi import KernelABI
from strata_react.eag import EAGExecutor
from strata_react.epochs import StratifiedContextManager
from strata_react.handles import HandleStore, normalize_handle_id
from strata_react.swarm_runtime import (
    DEFAULT_ROLE_CAPSULES,
    _MAX_ABLATION_PROSE_CHARS,
    _extract_plain_text,
    _parse_final_contract,
    _render_raw_for_ablation,
    _serialize_wire_message,
    parse_eag_plan,
    render_eag_observation,
    truncate_to_tokens,
)
from strata_react.types import (
    HandleDigest,
    SubagentContractEnvelope,
    SubagentTaskSpec,
)

SchedulerMode = Literal["event_driven", "barrier"]
FailurePolicy = Literal["short_circuit", "continue", "allow_partial"]
PriorityPolicy = Literal["fifo", "out_degree", "depth", "critical_path", "role_prior_cp"]
HedgeSlotPolicy = Literal["eager", "defer_backups"]

_STATUS_RANK = {"ok": 3, "partial": 2, "surprise": 1, "failed": 0}


@dataclass(frozen=True)
class TaskScheduleEvent:
    """Per-task timing and routing telemetry captured by PrefixCoherentSubagentPoolV05."""

    task_id: str
    role: str
    model_name: str
    hedge_group: str | None
    is_hedge_backup: bool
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


@dataclass
class SchedulerMetrics:
    """Wave-level telemetry for auditing scheduler behavior and prefix coherence."""

    scheduler_mode: str
    failure_policy: str
    priority_policy: str
    hedge_slot_policy: str
    max_concurrency: int | None
    total_wall_ms: float
    drain_ms: float
    max_concurrent_observed: int
    peak_queue_depth: int
    hedge_wins: dict[str, str] = field(default_factory=dict)
    hedge_cancellations: list[str] = field(default_factory=list)
    short_circuited_tasks: list[str] = field(default_factory=list)
    llm_tasks_launched: int = 0
    llm_tasks_completed: int = 0
    events: list[TaskScheduleEvent] = field(default_factory=list)
    wire_records: list[dict[str, Any]] = field(default_factory=list)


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
]:
    """Validate DAG (including hedge_group dependencies) and return structural maps.

    Returns:
      task_order, spec_by_id, active_hedge_groups, task_to_group,
      raw_dep_map (logical dep token as declared),
      expanded_task_deps (for cycle checking & graph priority),
      dependents (dep_token -> dependent task_ids).
    """
    task_order = {spec.task_id: idx for idx, spec in enumerate(tasks)}
    if len(task_order) != len(tasks):
        raise ValueError("Duplicate task_id values in run_wave(tasks)")
    spec_by_id = {spec.task_id: spec for spec in tasks}

    group_members: dict[str, list[str]] = defaultdict(list)
    for spec in tasks:
        if spec.hedge_group is not None and str(spec.hedge_group).strip():
            grp = str(spec.hedge_group).strip()
            group_members[grp].append(spec.task_id)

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

    # Resolve logical dependencies: a dependency token can be a task_id OR an active hedge_group name.
    # Also support explicit "hedge:<grp>" prefix.
    raw_dep_map: dict[str, list[str]] = {}
    # Canonical unit is either a task_id (if non-hedged) or a hedge_group key for readiness!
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
                    # Wait: if a task depends on a member of its OWN hedge group, that's a cycle unless cross-level hedge;
                    # forbid self-group cycle because group cannot resolve until member runs.
                    if task_to_group.get(spec.task_id) == dep_grp:
                        raise ValueError(
                            f"Cycle detected: task {spec.task_id!r} depends on sibling {dep!r} in same hedge_group {dep_grp!r}"
                        )
                    unit = f"grp:{dep_grp}"
                    expanded_targets = active_hedge_groups[dep_grp]
                else:
                    unit = f"task:{dep}"
                    expanded_targets = [dep]
            elif dep in active_hedge_groups:
                if task_to_group.get(spec.task_id) == dep:
                    raise ValueError(
                        f"Cycle detected: task {spec.task_id!r} depends on its own hedge_group {dep!r}"
                    )
                unit = f"grp:{dep}"
                expanded_targets = active_hedge_groups[dep]
            elif dep.startswith("hedge:") and dep[6:] in active_hedge_groups:
                grp_name = dep[6:]
                if task_to_group.get(spec.task_id) == grp_name:
                    raise ValueError(
                        f"Cycle detected: task {spec.task_id!r} depends on its own hedge_group {grp_name!r}"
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

    # Verify DAG acyclicity via Kahn's algorithm on expanded edges (catches cycles through hedge groups).
    indeg = {tid: len(expanded_edges_in[tid]) for tid in task_order}
    q = [tid for tid, deg in indeg.items() if deg == 0]
    visited = 0
    while q:
        cur = q.pop(0)
        visited += 1
        for nxt in expanded_edges_out.get(cur, ()):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    if visited != len(tasks):
        cycle_ids = sorted(tid for tid, deg in indeg.items() if deg > 0)
        raise ValueError(f"Cycle detected in delegate_wave tasks: {cycle_ids}")

    # Convert unit_dependents keys cleanly for return.
    return (
        task_order,
        spec_by_id,
        active_hedge_groups,
        task_to_group,
        raw_dep_map,
        dep_units_map,
        {k: list(v) for k, v in unit_dependents.items()},
    )


def compute_dag_priorities(
    tasks: Sequence[SubagentTaskSpec],
    *,
    role_cost_priors: Mapping[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute purely structural (non-oracle!) DAG priority features for each task.

    Features:
      - out_degree: immediate distinct downstream tasks (through task or its hedge_group)
      - transitive_descendants: count of distinct downstream tasks reachable
      - remaining_hops: longest hop path length from this task to any sink (leaf = 0)
      - weighted_cp: static prior cost + max descendant weighted_cp (uses role_cost_priors
        ONLY, never runtime latency observations).
    """
    (
        task_order,
        spec_by_id,
        active_hedge_groups,
        task_to_group,
        _raw_dep_map,
        _dep_units_map,
        unit_dependents,
    ) = _build_dependency_graph(tasks)

    # Direct downstream adjacency for each task_id.
    adj: dict[str, list[str]] = {}
    for spec in tasks:
        tid = spec.task_id
        own_unit = f"grp:{task_to_group[tid]}" if tid in task_to_group else f"task:{tid}"
        direct = list(dict.fromkeys([
            *unit_dependents.get(f"task:{tid}", ()),
            *(unit_dependents.get(own_unit, ()) if own_unit.startswith("grp:") else ()),
        ]))
        adj[tid] = direct

    # Memoized topological post-order computations.
    desc_memo: dict[str, frozenset[str]] = {}
    hops_memo: dict[str, int] = {}
    wcp_memo: dict[str, float] = {}

    def _prior(tid: str) -> float:
        if not role_cost_priors:
            return 1.0
        role = spec_by_id[tid].role
        return float(role_cost_priors.get(role, role_cost_priors.get("*", 1.0)))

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

    def _wcp(tid: str) -> float:
        if tid in wcp_memo:
            return wcp_memo[tid]
        own = _prior(tid)
        if not adj[tid]:
            wcp_memo[tid] = own
            return own
        val = own + max(_wcp(nxt) for nxt in adj[tid])
        wcp_memo[tid] = val
        return val

    result: dict[str, dict[str, float]] = {}
    for tid in task_order:
        result[tid] = {
            "out_degree": float(len(adj[tid])),
            "transitive_descendants": float(len(_descendants(tid))),
            "remaining_hops": float(_hops(tid)),
            "weighted_cp": float(_wcp(tid)),
            "declaration_order": float(task_order[tid]),
        }
    return result


def verify_pool_prefix_coherence(
    wire_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit byte-identical [tools_json][Tier 0][Pinned Task][Tier 1] prefix per model pool.

    Groups Turn-1 (and all) calls by `model_name`, verifying that:
      - `serialized_tools_json` is 100% identical across all calls in the pool
      - `system_prompt` (Tier 0) is 100% identical across all calls in the pool
      - shared pinned prefix messages (before Tier 1.5 `[ROLE CAPSULE]`) are 100% identical.
    """
    by_model: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in wire_records:
        key = str(rec.get("model_name") or "default")
        by_model[key].append(rec)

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
        # Shared prefix messages = messages before `[ROLE CAPSULE]` (or Tier 1.5).
        pre_role_hashes: set[str] = set()
        for r in recs:
            msgs = list(r.get("serialized_messages_list") or [])
            shared: list[str] = []
            for m in msgs:
                if "[ROLE CAPSULE]" in m:
                    break
                shared.append(m)
            pre_role_hashes.add(
                hashlib.sha256("\n<|MSG|>\n".join(shared).encode("utf-8")).hexdigest()
            )
        tools_ok = len(tools_hashes) == 1
        sys_ok = len(sys_hashes) == 1
        pre_role_ok = len(pre_role_hashes) == 1
        pool_ok = tools_ok and sys_ok and pre_role_ok
        if not pool_ok:
            all_ok = False
        pools[model_name] = {
            "call_count": len(recs),
            "distinct_tools_hashes": len(tools_hashes),
            "distinct_system_hashes": len(sys_hashes),
            "distinct_pre_role_prefix_hashes": len(pre_role_hashes),
            "tools_sha256": next(iter(tools_hashes)) if tools_ok else None,
            "system_sha256": next(iter(sys_hashes)) if sys_ok else None,
            "pre_role_prefix_sha256": next(iter(pre_role_hashes)) if pre_role_ok else None,
            "coherent": pool_ok,
        }
    return {"all_pools_coherent": all_ok, "pool_count": len(pools), "pools": pools}


class PrefixCoherentSubagentPoolV05:
    """Event-driven, priority-scheduled, heterogeneous prefix-coherent subagent pool."""

    def __init__(
        self,
        model: BaseChatModel,
        kernel_abi: KernelABI,
        handle_store: HandleStore,
        parent_context: StratifiedContextManager,
        eag_executor: EAGExecutor,
        role_capsules: dict[str, str] | None = None,
        role_models: Mapping[str, BaseChatModel] | None = None,
        role_model_names: Mapping[str, str] | None = None,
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
        subagent_max_output_tokens: int | None = 640,
        allow_nested_delegation: bool = False,
        # v0.5 DAG runtime controls:
        scheduler_mode: SchedulerMode = "event_driven",
        failure_policy: FailurePolicy = "short_circuit",
        priority_policy: PriorityPolicy = "critical_path",
        hedge_slot_policy: HedgeSlotPolicy = "defer_backups",
        hedge_redirect: bool = True,
        max_concurrency: int | None = None,
        role_cost_priors: Mapping[str, float] | None = None,
        prompt_cache_key_prefix: str | None = None,
        skip_statuses: frozenset[str] = frozenset({"failed"}),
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
        self._subagent_max_output_tokens = subagent_max_output_tokens
        self._allow_nested_delegation = bool(allow_nested_delegation)

        self._scheduler_mode: SchedulerMode = scheduler_mode
        self._failure_policy: FailurePolicy = failure_policy
        self._priority_policy: PriorityPolicy = priority_policy
        self._hedge_slot_policy: HedgeSlotPolicy = hedge_slot_policy
        self._hedge_redirect: bool = bool(hedge_redirect)
        self._max_concurrency: int | None = max_concurrency
        self._role_cost_priors: dict[str, float] | None = (
            dict(role_cost_priors) if role_cost_priors is not None else None
        )
        self._prompt_cache_key_prefix = prompt_cache_key_prefix
        self._skip_statuses = frozenset(skip_statuses)
        if failure_policy == "allow_partial":
            self._skip_statuses = frozenset({"failed"})

        self._wave_counter = 0
        self._bound_cache: dict[int, Any] = {}
        self.last_metrics: SchedulerMetrics | None = None

    def get_role_model(self, role: str) -> tuple[BaseChatModel, str]:
        """Resolve (model_instance, model_pool_name) for *role*."""
        model = self._role_models.get(role, self._model)
        if role in self._role_model_names:
            name = self._role_model_names[role]
        else:
            name = _infer_model_name(model)
        return model, name

    def get_role_capsule(self, role: str) -> str:
        if role in self._role_capsules:
            return self._role_capsules[role]
        return (
            f"Role: {role}. Execute the assigned objective using available tools and "
            "symbolic handles; return a concise factual summary citing handle IDs."
        )

    def _bound_model_for_role(self, role: str) -> tuple[Any, str]:
        model, model_name = self.get_role_model(role)
        cache_key = id(model)
        if cache_key not in self._bound_cache:
            tools = self._raw_tools if self._raw_tools is not None else self._kernel_abi.tools
            self._bound_cache[cache_key] = model.bind_tools(list(tools)) if tools else model
        return self._bound_cache[cache_key], model_name

    def _tools_json_for_wire(self) -> str:
        if self._raw_tools is None:
            return self._kernel_abi.serialized_tools_json()
        from strata_react.abi import serialize_dynamic_tools_for_comparison

        return serialize_dynamic_tools_for_comparison(self._raw_tools)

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
        child_ctx: StratifiedContextManager | None,
        cold_system_prompt: str,
        cold_messages: list[BaseMessage],
        *,
        include_cache_control: bool,
    ) -> tuple[list[BaseMessage], str, list[str], list[str], int]:
        if child_ctx is not None:
            messages = child_ctx.build_messages(include_cache_control=include_cache_control)
            sys_prompt, serialized_msgs, _bp_idx = child_ctx.export_wire_segments(
                include_cache_control=include_cache_control
            )
            breakpoints = child_ctx.export_physics_breakpoints(
                include_cache_control=include_cache_control
            )
            pinned_tokens = child_ctx.tier0_tokens() + (
                child_ctx.tier1_tokens() if self._share_tier1 else 0
            )
            return messages, sys_prompt, serialized_msgs, breakpoints, pinned_tokens
        messages = [SystemMessage(content=cold_system_prompt), *cold_messages]
        serialized_msgs = [_serialize_wire_message(m) for m in cold_messages]
        breakpoints = ["system"] if include_cache_control else []
        return messages, cold_system_prompt, serialized_msgs, breakpoints, 0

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
            return (
                "ERROR: nested delegate_wave is disabled inside leaf worker subagents; "
                "execute directly via execute_eag or inspect_handle."
            )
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

    async def _run_single_subagent(
        self,
        task: SubagentTaskSpec,
        wave_num: int,
        synthesis_mode: str,
        wire_recorder: Callable[[dict[str, Any]], Any] | None,
        metrics_wire_sink: list[dict[str, Any]],
        parent_config: Mapping[str, Any] | None = None,
    ) -> tuple[SubagentContractEnvelope, int, str]:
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
                raw_payload = self._handle_store.get_raw(digest.handle_id)
                user_lines.append(
                    f"\n--- RAW INPUT {digest.handle_id} ({digest.byte_size}B) ---\n"
                    f"{_render_raw_for_ablation(raw_payload)}"
                )
            cold_messages.append(HumanMessage(content="\n".join(user_lines)))

        bound, model_name = self._bound_model_for_role(task.role)
        # Preserve Anthropic cache_control tags when enabled; OpenAI wrappers safely strip them.
        use_cc = self._include_cache_control
        tools_json = self._tools_json_for_wire()
        produced_handles: dict[str, HandleDigest] = {}
        last_observation = ""
        max_turns = max(1, int(task.max_turns))
        turns_used = 0

        try:
            for turn in range(1, max_turns + 1):
                turns_used = turn
                messages, sys_prompt, serialized_msgs, breakpoints, pinned_toks = (
                    self._build_child_messages_and_wire(
                        child_ctx=child_ctx,
                        cold_system_prompt=cold_system_prompt,
                        cold_messages=cold_messages,
                        include_cache_control=use_cc,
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
                pool_cache_key = None
                if self._prompt_cache_key_prefix:
                    pool_cache_key = f"{self._prompt_cache_key_prefix}_{model_name}"
                elif base_configurable.get("strata_prompt_cache_key"):
                    pool_cache_key = f"{base_configurable['strata_prompt_cache_key']}_{model_name}"
                base_configurable.update(
                    {
                        "strata_agent_id": task.task_id,
                        "strata_wave_id": wave_id,
                        "strata_cache_breakpoints": breakpoints,
                        "strata_tier_tag": f"subagent:{task.role}:{model_name}",
                        "strata_role": task.role,
                        "strata_model_name": model_name,
                        "strata_parent_agent_id": "root",
                        "strata_turn": turn,
                        "strata_pinned_prefix_tokens": pinned_toks,
                        "strata_hedge_group": task.hedge_group,
                        "strata_synthesis_mode": synthesis_mode,
                        "strata_enable_prefix_subagents": self._enable_prefix_subagents,
                        "strata_max_output_tokens": self._subagent_max_output_tokens,
                    }
                )
                if pool_cache_key:
                    base_configurable["strata_prompt_cache_key"] = pool_cache_key
                run_config["configurable"] = base_configurable

                response = await bound.ainvoke(messages, config=run_config)
                if not isinstance(response, AIMessage):
                    response = AIMessage(content=_extract_plain_text(response))

                output_text = _extract_plain_text(response.content)
                record = {
                    "agent_id": task.task_id,
                    "role": task.role,
                    "model_name": model_name,
                    "pool_cache_key": pool_cache_key,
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
                metrics_wire_sink.append(record)
                if wire_recorder is not None:
                    rec_result = wire_recorder(record)
                    if inspect.isawaitable(rec_result):
                        await rec_result

                tool_calls = list(getattr(response, "tool_calls", None) or [])
                if not tool_calls:
                    status, parsed_digest, confidence = _parse_final_contract(output_text)
                    final_digest = self._finalize_digest(
                        parsed_digest, produced_handles, synthesis_mode
                    )
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    env = SubagentContractEnvelope(
                        task_id=task.task_id,
                        status=status,
                        digest=final_digest,
                        output_handles=list(produced_handles.values()),
                        confidence=confidence,
                        wall_time_ms=wall_ms,
                    )
                    return env, turns_used, model_name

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
            env = SubagentContractEnvelope(
                task_id=task.task_id,
                status="partial",
                digest=self._finalize_digest(fallback_text, produced_handles, synthesis_mode),
                output_handles=list(produced_handles.values()),
                confidence=0.4,
                wall_time_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return env, turns_used, model_name
        except asyncio.CancelledError:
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
            return env, turns_used, model_name

    def _priority_key(
        self,
        spec: SubagentTaskSpec,
        features: dict[str, dict[str, float]],
        is_hedge_backup: bool,
    ) -> tuple[float, ...]:
        f = features[spec.task_id]
        backup_pen = 1.0 if (self._hedge_slot_policy == "defer_backups" and is_hedge_backup) else 0.0
        if self._priority_policy == "fifo":
            return (backup_pen, f["declaration_order"])
        if self._priority_policy == "out_degree":
            return (backup_pen, -f["out_degree"], -f["remaining_hops"], f["declaration_order"])
        if self._priority_policy == "depth":
            return (backup_pen, -f["remaining_hops"], -f["out_degree"], f["declaration_order"])
        if self._priority_policy == "role_prior_cp":
            return (
                backup_pen,
                -f["weighted_cp"],
                -f["remaining_hops"],
                -f["transitive_descendants"],
                -f["out_degree"],
                f["declaration_order"],
            )
        # Default "critical_path": strictly structural topology (ZERO oracle latency access).
        return (
            backup_pen,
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
            dep_lines.append(f"- {dep_tok}->{env.task_id} ({env.status}): {env.digest}")
            for hd in env.output_handles:
                norm = normalize_handle_id(hd.handle_id)
                if norm not in seen_h:
                    seen_h.add(norm)
                    merged_handles.append(
                        hd.handle_id if hd.handle_id.startswith("$") else f"${hd.handle_id}"
                    )
        enriched = spec.objective.strip()
        if dep_lines:
            enriched = f"{enriched}\nUpstream results:\n" + "\n".join(dep_lines)
        patched = SubagentTaskSpec(
            task_id=spec.task_id,
            role=spec.role,
            objective=enriched,
            input_handles=merged_handles,
            max_turns=spec.max_turns,
            hedge_group=spec.hedge_group,
        )
        object.__setattr__(patched, "_depends_on", list(raw_deps))
        return patched

    def _pick_fallback_envelope(
        self,
        candidates: list[SubagentContractEnvelope],
        task_order: dict[str, int],
    ) -> SubagentContractEnvelope:
        candidates_sorted = sorted(
            candidates,
            key=lambda e: (-_STATUS_RANK.get(e.status, 0), -e.confidence, e.wall_time_ms, task_order[e.task_id]),
        )
        return candidates_sorted[0]

    async def run_wave(
        self,
        tasks: list[SubagentTaskSpec],
        synthesis_mode: str = "handles",
        wire_recorder: Callable[[dict[str, Any]], Any] | None = None,
        parent_config: Mapping[str, Any] | None = None,
    ) -> list[SubagentContractEnvelope]:
        envelopes, _ = await self.run_wave_with_metrics(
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
        if not tasks:
            empty_metrics = SchedulerMetrics(
                scheduler_mode=self._scheduler_mode,
                failure_policy=self._failure_policy,
                priority_policy=self._priority_policy,
                hedge_slot_policy=self._hedge_slot_policy,
                max_concurrency=self._max_concurrency,
                total_wall_ms=0.0,
                drain_ms=0.0,
                max_concurrent_observed=0,
                peak_queue_depth=0,
            )
            self.last_metrics = empty_metrics
            return [], empty_metrics

        (
            task_order,
            spec_by_id,
            active_hedge_groups,
            task_to_group,
            raw_dep_map,
            dep_units_map,
            unit_dependents,
        ) = _build_dependency_graph(tasks)
        features = compute_dag_priorities(tasks, role_cost_priors=self._role_cost_priors)

        # Mark first declared sibling in each hedge group as primary, subsequent siblings as backups.
        is_backup: dict[str, bool] = {}
        for tid in task_order:
            grp = task_to_group.get(tid)
            if grp is None:
                is_backup[tid] = False
            else:
                members = active_hedge_groups[grp]
                is_backup[tid] = (tid != members[0])

        t_wave0 = time.perf_counter()
        now_ms = lambda: (time.perf_counter() - t_wave0) * 1000.0

        self._wave_counter += 1
        wave_num = self._wave_counter
        wire_sink: list[dict[str, Any]] = []

        metrics = SchedulerMetrics(
            scheduler_mode=self._scheduler_mode,
            failure_policy=self._failure_policy,
            priority_policy=self._priority_policy,
            hedge_slot_policy=self._hedge_slot_policy,
            max_concurrency=self._max_concurrency,
            total_wall_ms=0.0,
            drain_ms=0.0,
            max_concurrent_observed=0,
            peak_queue_depth=0,
            wire_records=wire_sink,
        )

        if self._scheduler_mode == "barrier":
            envelopes = await self._run_barrier_mode(
                tasks=tasks,
                task_order=task_order,
                spec_by_id=spec_by_id,
                active_hedge_groups=active_hedge_groups,
                task_to_group=task_to_group,
                raw_dep_map=raw_dep_map,
                features=features,
                is_backup=is_backup,
                wave_num=wave_num,
                synthesis_mode=synthesis_mode,
                wire_recorder=wire_recorder,
                wire_sink=wire_sink,
                parent_config=parent_config,
                metrics=metrics,
                now_ms=now_ms,
            )
            metrics.total_wall_ms = now_ms()
            self.last_metrics = metrics
            return envelopes, metrics

        envelopes = await self._run_event_driven_mode(
            tasks=tasks,
            task_order=task_order,
            spec_by_id=spec_by_id,
            active_hedge_groups=active_hedge_groups,
            task_to_group=task_to_group,
            raw_dep_map=raw_dep_map,
            dep_units_map=dep_units_map,
            unit_dependents=unit_dependents,
            features=features,
            is_backup=is_backup,
            wave_num=wave_num,
            synthesis_mode=synthesis_mode,
            wire_recorder=wire_recorder,
            wire_sink=wire_sink,
            parent_config=parent_config,
            metrics=metrics,
            now_ms=now_ms,
        )
        metrics.total_wall_ms = now_ms()
        self.last_metrics = metrics
        return envelopes, metrics

    async def _run_event_driven_mode(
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
        features: dict[str, dict[str, float]],
        is_backup: dict[str, bool],
        wave_num: int,
        synthesis_mode: str,
        wire_recorder: Callable[[dict[str, Any]], Any] | None,
        wire_sink: list[dict[str, Any]],
        parent_config: Mapping[str, Any] | None,
        metrics: SchedulerMetrics,
        now_ms: Callable[[], float],
    ) -> list[SubagentContractEnvelope]:
        envelopes: dict[str, SubagentContractEnvelope] = {}
        unit_resolved_env: dict[str, SubagentContractEnvelope] = {}
        hedge_winner_env: dict[str, SubagentContractEnvelope] = {}
        hedge_completed_members: dict[str, list[SubagentContractEnvelope]] = defaultdict(list)

        remaining_units = {tid: len(dep_units_map[tid]) for tid in task_order}
        queued_or_dispatched: set[str] = set()
        cancelled_before_launch: set[str] = set()

        ready_heap: list[tuple[tuple[float, ...], int, str, float]] = []
        running: dict[str, asyncio.Task[tuple[SubagentContractEnvelope, int, str]]] = {}
        meta_started: dict[str, tuple[float, float, tuple[float, ...]]] = {}  # tid -> (ready_ms, start_ms, prio)
        cancelled_to_drain: list[asyncio.Task[Any]] = []
        events_by_tid: dict[str, TaskScheduleEvent] = {}

        def _resolve_dep_env(dep_tok: str) -> SubagentContractEnvelope:
            if dep_tok.startswith("hedge:"):
                return unit_resolved_env[f"grp:{dep_tok[6:]}"]
            if dep_tok in active_hedge_groups:
                return unit_resolved_env[f"grp:{dep_tok}"]
            dep_grp = task_to_group.get(dep_tok)
            if dep_grp is not None and self._hedge_redirect and f"grp:{dep_grp}" in unit_resolved_env:
                return unit_resolved_env[f"grp:{dep_grp}"]
            if dep_tok in envelopes:
                return envelopes[dep_tok]
            return unit_resolved_env[f"grp:{dep_grp}"]

        def _record_event(ev: TaskScheduleEvent) -> None:
            events_by_tid[ev.task_id] = ev

        def _short_circuit_task(tid: str, failed_deps: tuple[str, ...]) -> None:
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
                    is_hedge_backup=is_backup[tid],
                    ready_at_ms=t_now,
                    started_at_ms=None,
                    finished_at_ms=t_now,
                    wait_ms=0.0,
                    exec_ms=0.0,
                    status="failed",
                    priority_key=self._priority_key(spec, features, is_backup[tid]),
                    short_circuited_by=failed_deps,
                    invoked_llm=False,
                )
            )
            _on_unit_resolved(f"task:{tid}", env) if tid not in task_to_group else _on_hedge_member_terminal(tid, env)

        def _enqueue_if_ready(tid: str) -> None:
            if tid in queued_or_dispatched or tid in envelopes:
                return
            if remaining_units[tid] > 0:
                return
            # Check if task's hedge group already won.
            grp = task_to_group.get(tid)
            if grp is not None and grp in hedge_winner_env:
                winner_id = hedge_winner_env[grp].task_id
                _cancel_queued_or_pending_sibling(tid, winner_id)
                return
            # Check upstream failure policy.
            if self._failure_policy in ("short_circuit", "allow_partial"):
                failed_deps = tuple(
                    dep_tok
                    for dep_tok in raw_dep_map[tid]
                    if _resolve_dep_env(dep_tok).status in self._skip_statuses
                )
                if failed_deps:
                    queued_or_dispatched.add(tid)
                    _short_circuit_task(tid, failed_deps)
                    return

            queued_or_dispatched.add(tid)
            spec = spec_by_id[tid]
            prio = self._priority_key(spec, features, is_backup[tid])
            heapq.heappush(ready_heap, (prio, task_order[tid], tid, now_ms()))
            if len(ready_heap) > metrics.peak_queue_depth:
                metrics.peak_queue_depth = len(ready_heap)

        def _on_unit_resolved(unit: str, env: SubagentContractEnvelope) -> None:
            if unit in unit_resolved_env:
                return
            unit_resolved_env[unit] = env
            for dep_tid in unit_dependents.get(unit, ()):
                remaining_units[dep_tid] -= 1
                if remaining_units[dep_tid] == 0:
                    _enqueue_if_ready(dep_tid)

        def _cancel_queued_or_pending_sibling(sib_id: str, winner_id: str) -> None:
            if sib_id in envelopes:
                return
            cancelled_before_launch.add(sib_id)
            queued_or_dispatched.add(sib_id)
            t_now = now_ms()
            spec = spec_by_id[sib_id]
            _, model_name = self.get_role_model(spec.role)
            metrics.hedge_cancellations.append(sib_id)
            env = SubagentContractEnvelope(
                task_id=sib_id,
                status="failed",
                digest=f"cancelled_by_hedge_winner:{winner_id}",
                output_handles=[],
                confidence=0.0,
                wall_time_ms=0.0,
            )
            envelopes[sib_id] = env
            _record_event(
                TaskScheduleEvent(
                    task_id=sib_id,
                    role=spec.role,
                    model_name=model_name,
                    hedge_group=spec.hedge_group,
                    is_hedge_backup=is_backup[sib_id],
                    ready_at_ms=t_now,
                    started_at_ms=None,
                    finished_at_ms=t_now,
                    wait_ms=0.0,
                    exec_ms=0.0,
                    status="failed",
                    priority_key=self._priority_key(spec, features, is_backup[sib_id]),
                    cancelled_by=winner_id,
                    resolved_via=winner_id,
                    invoked_llm=False,
                )
            )

        def _on_hedge_member_terminal(tid: str, env: SubagentContractEnvelope) -> None:
            grp = task_to_group[tid]
            if grp in hedge_winner_env:
                return
            hedge_completed_members[grp].append(env)
            if (
                env.status == "ok"
                and env.confidence >= self._hedge_accept_confidence
            ):
                hedge_winner_env[grp] = env
                metrics.hedge_wins[grp] = env.task_id
                # Cancel all running, queued, and not-yet-ready siblings immediately.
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
                        _record_event(
                            TaskScheduleEvent(
                                task_id=sib_id,
                                role=spec.role,
                                model_name=model_name,
                                hedge_group=grp,
                                is_hedge_backup=is_backup[sib_id],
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
                            )
                        )
                    else:
                        _cancel_queued_or_pending_sibling(sib_id, env.task_id)

                # Immediately unblock downstream consumers of this hedge group!
                if self._hedge_redirect:
                    _on_unit_resolved(f"grp:{grp}", env)
                else:
                    # Non-redirect ablation: wait for sibling resolution semantics via winner only for grp:
                    _on_unit_resolved(f"grp:{grp}", envelopes.get(active_hedge_groups[grp][0], env))
            elif len(hedge_completed_members[grp]) == len(active_hedge_groups[grp]):
                # Every sibling finished without meeting ok + confidence threshold: emit best fallback.
                fallback = self._pick_fallback_envelope(hedge_completed_members[grp], task_order)
                hedge_winner_env[grp] = fallback
                metrics.hedge_wins[grp] = f"fallback:{fallback.task_id}"
                _on_unit_resolved(f"grp:{grp}", fallback)

        def _dispatch_ready() -> None:
            while ready_heap:
                if self._max_concurrency is not None and len(running) >= self._max_concurrency:
                    break
                prio, _ord, tid, ready_ms = heapq.heappop(ready_heap)
                if tid in cancelled_before_launch or tid in envelopes:
                    continue
                grp = task_to_group.get(tid)
                if grp is not None and grp in hedge_winner_env:
                    _cancel_queued_or_pending_sibling(tid, hedge_winner_env[grp].task_id)
                    continue
                spec = spec_by_id[tid]
                prepared = self._prepare_spec_with_upstream(
                    spec, raw_dep_map[tid], _resolve_dep_env
                )
                start_ms = now_ms()
                meta_started[tid] = (ready_ms, start_ms, prio)
                metrics.llm_tasks_launched += 1
                running[tid] = asyncio.create_task(
                    self._run_single_subagent(
                        prepared,
                        wave_num,
                        synthesis_mode,
                        wire_recorder,
                        wire_sink,
                        parent_config=parent_config,
                    ),
                    name=f"strata_v05_{tid}",
                )
                if len(running) > metrics.max_concurrent_observed:
                    metrics.max_concurrent_observed = len(running)

        try:
            # Seed initial root tasks.
            for spec in tasks:
                if remaining_units[spec.task_id] == 0:
                    _enqueue_if_ready(spec.task_id)
            _dispatch_ready()

            while running or ready_heap:
                if not running:
                    _dispatch_ready()
                    if not running:
                        break
                done_set, _ = await asyncio.wait(
                    set(running.values()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                done_items: list[tuple[str, asyncio.Task[tuple[SubagentContractEnvelope, int, str]]]] = []
                for tid in list(running.keys()):
                    if running[tid] in done_set:
                        done_items.append((tid, running.pop(tid)))

                # Sort deterministic completion handling: ok hedge candidates with higher conf first.
                resolved_batch: list[tuple[str, SubagentContractEnvelope, int, str, bool]] = []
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
                                True,
                            )
                        )
                        continue
                    env, turns_used, model_name = task_obj.result()
                    resolved_batch.append((tid, env, turns_used, model_name, False))

                resolved_batch.sort(
                    key=lambda item: (
                        -_STATUS_RANK.get(item[1].status, 0),
                        -item[1].confidence,
                        item[1].wall_time_ms,
                        task_order[item[0]],
                    )
                )

                for tid, env, turns_used, model_name, was_cancelled in resolved_batch:
                    if tid in envelopes:
                        continue
                    t_now = now_ms()
                    r_ms, s_ms, prio = meta_started.pop(tid, (t_now, t_now, ()))
                    envelopes[tid] = env
                    if not was_cancelled:
                        metrics.llm_tasks_completed += 1
                    _record_event(
                        TaskScheduleEvent(
                            task_id=tid,
                            role=spec_by_id[tid].role,
                            model_name=model_name,
                            hedge_group=spec_by_id[tid].hedge_group,
                            is_hedge_backup=is_backup[tid],
                            ready_at_ms=r_ms,
                            started_at_ms=s_ms,
                            finished_at_ms=t_now,
                            wait_ms=max(0.0, s_ms - r_ms),
                            exec_ms=max(0.0, t_now - s_ms),
                            status=env.status,
                            priority_key=prio,
                            turns_used=turns_used,
                            invoked_llm=True,
                        )
                    )
                    if tid in task_to_group:
                        _on_hedge_member_terminal(tid, env)
                    else:
                        _on_unit_resolved(f"task:{tid}", env)

                _dispatch_ready()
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
            metrics.drain_ms = (time.perf_counter() - t_drain0) * 1000.0

        metrics.events = [events_by_tid[spec.task_id] for spec in tasks if spec.task_id in events_by_tid]
        return [envelopes[spec.task_id] for spec in tasks]

    async def _run_barrier_mode(
        self,
        *,
        tasks: list[SubagentTaskSpec],
        task_order: dict[str, int],
        spec_by_id: dict[str, SubagentTaskSpec],
        active_hedge_groups: dict[str, list[str]],
        task_to_group: dict[str, str],
        raw_dep_map: dict[str, list[str]],
        features: dict[str, dict[str, float]],
        is_backup: dict[str, bool],
        wave_num: int,
        synthesis_mode: str,
        wire_recorder: Callable[[dict[str, Any]], Any] | None,
        wire_sink: list[dict[str, Any]],
        parent_config: Mapping[str, Any] | None,
        metrics: SchedulerMetrics,
        now_ms: Callable[[], float],
    ) -> list[SubagentContractEnvelope]:
        """Level-by-level synchronous barrier mode with optional max_concurrency semaphore (faithful v0.4 comparator)."""
        envelopes: dict[str, SubagentContractEnvelope] = {}
        completed_ids: set[str] = set()
        remaining = list(tasks)
        events_by_tid: dict[str, TaskScheduleEvent] = {}

        def _dep_satisfied(dep_tok: str) -> bool:
            if dep_tok.startswith("hedge:"):
                grp = dep_tok[6:]
                return all(m in completed_ids for m in active_hedge_groups[grp])
            if dep_tok in active_hedge_groups:
                return all(m in completed_ids for m in active_hedge_groups[dep_tok])
            return dep_tok in completed_ids

        def _resolve_dep_env_barrier(dep_tok: str) -> SubagentContractEnvelope:
            if dep_tok.startswith("hedge:"):
                grp = dep_tok[6:]
                return self._pick_fallback_envelope(
                    [envelopes[m] for m in active_hedge_groups[grp]], task_order
                )
            if dep_tok in active_hedge_groups:
                return self._pick_fallback_envelope(
                    [envelopes[m] for m in active_hedge_groups[dep_tok]], task_order
                )
            return envelopes[dep_tok]

        while remaining:
            ready_raw = [
                spec for spec in remaining if all(_dep_satisfied(d) for d in raw_dep_map[spec.task_id])
            ]
            if not ready_raw:
                raise ValueError(
                    f"Cycle detected in barrier run_wave: {[s.task_id for s in remaining]}"
                )
            prepared_specs = [
                self._prepare_spec_with_upstream(s, raw_dep_map[s.task_id], _resolve_dep_env_barrier)
                for s in ready_raw
            ]
            ready_heap: list[tuple[tuple[float, ...], int, SubagentTaskSpec, float]] = []
            for ps in prepared_specs:
                prio = self._priority_key(ps, features, is_backup[ps.task_id])
                heapq.heappush(ready_heap, (prio, task_order[ps.task_id], ps, now_ms()))
            if len(ready_heap) > metrics.peak_queue_depth:
                metrics.peak_queue_depth = len(ready_heap)

            # Execute subwave to full completion (barrier!).
            sub_group_members: dict[str, list[str]] = defaultdict(list)
            for ps in prepared_specs:
                if ps.hedge_group is not None and ps.hedge_group in active_hedge_groups:
                    sub_group_members[ps.hedge_group].append(ps.task_id)
            sub_active_groups = {g: ms for g, ms in sub_group_members.items() if len(ms) >= 2}
            running: dict[str, asyncio.Task[tuple[SubagentContractEnvelope, int, str]]] = {}
            meta_started: dict[str, tuple[float, float, tuple[float, ...]]] = {}
            hedge_winners: dict[str, str] = {}
            cancelled_to_drain: list[asyncio.Task[Any]] = []
            sub_done: dict[str, SubagentContractEnvelope] = {}

            def _launch_from_subheap() -> None:
                while ready_heap:
                    if self._max_concurrency is not None and len(running) >= self._max_concurrency:
                        break
                    prio, _ord, ps, r_ms = heapq.heappop(ready_heap)
                    if ps.task_id in sub_done:
                        continue
                    s_ms = now_ms()
                    meta_started[ps.task_id] = (r_ms, s_ms, prio)
                    metrics.llm_tasks_launched += 1
                    running[ps.task_id] = asyncio.create_task(
                        self._run_single_subagent(
                            ps,
                            wave_num,
                            synthesis_mode,
                            wire_recorder,
                            wire_sink,
                            parent_config=parent_config,
                        ),
                        name=f"strata_barrier_{ps.task_id}",
                    )
                    if len(running) > metrics.max_concurrent_observed:
                        metrics.max_concurrent_observed = len(running)

            try:
                _launch_from_subheap()
                while running or ready_heap:
                    if not running:
                        _launch_from_subheap()
                        if not running:
                            break
                    done_set, _ = await asyncio.wait(
                        set(running.values()), return_when=asyncio.FIRST_COMPLETED
                    )
                    done_entries = []
                    for tid in list(running.keys()):
                        if running[tid] in done_set:
                            done_entries.append((tid, running.pop(tid)))
                    ok_cands: dict[str, list[SubagentContractEnvelope]] = defaultdict(list)
                    for tid, task_obj in done_entries:
                        t_now = now_ms()
                        r_ms, s_ms, prio = meta_started.pop(tid, (t_now, t_now, ()))
                        if task_obj.cancelled():
                            w_id = hedge_winners.get(task_to_group.get(tid, ""), "unknown")
                            env = SubagentContractEnvelope(
                                task_id=tid,
                                status="failed",
                                digest=f"cancelled_by_hedge_winner:{w_id}",
                                output_handles=[],
                                confidence=0.0,
                                wall_time_ms=max(0.0, t_now - s_ms),
                            )
                            sub_done[tid] = env
                            continue
                        env, turns_used, model_name = task_obj.result()
                        sub_done[tid] = env
                        metrics.llm_tasks_completed += 1
                        events_by_tid[tid] = TaskScheduleEvent(
                            task_id=tid,
                            role=spec_by_id[tid].role,
                            model_name=model_name,
                            hedge_group=spec_by_id[tid].hedge_group,
                            is_hedge_backup=is_backup[tid],
                            ready_at_ms=r_ms,
                            started_at_ms=s_ms,
                            finished_at_ms=t_now,
                            wait_ms=max(0.0, s_ms - r_ms),
                            exec_ms=max(0.0, t_now - s_ms),
                            status=env.status,
                            priority_key=prio,
                            turns_used=turns_used,
                            invoked_llm=True,
                        )
                        grp = task_to_group.get(tid)
                        if (
                            grp in sub_active_groups
                            and grp not in hedge_winners
                            and env.status == "ok"
                            and env.confidence >= self._hedge_accept_confidence
                        ):
                            ok_cands[grp].append(env)
                    for grp, cands in ok_cands.items():
                        if grp in hedge_winners:
                            continue
                        cands.sort(key=lambda e: (-e.confidence, e.wall_time_ms, task_order[e.task_id]))
                        winner = cands[0]
                        hedge_winners[grp] = winner.task_id
                        metrics.hedge_wins[grp] = winner.task_id
                        for sib_id in sub_active_groups[grp]:
                            if sib_id == winner.task_id:
                                continue
                            sib_task = running.pop(sib_id, None)
                            if sib_task is not None and not sib_task.done():
                                sib_task.cancel()
                                cancelled_to_drain.append(sib_task)
                            if sib_id not in sub_done:
                                t_now = now_ms()
                                was_started = sib_id in meta_started
                                r_ms, s_ms, prio = meta_started.pop(sib_id, (t_now, t_now, ()))
                                metrics.hedge_cancellations.append(sib_id)
                                sub_done[sib_id] = SubagentContractEnvelope(
                                    task_id=sib_id,
                                    status="failed",
                                    digest=f"cancelled_by_hedge_winner:{winner.task_id}",
                                    output_handles=[],
                                    confidence=0.0,
                                    wall_time_ms=max(0.0, t_now - s_ms) if was_started else 0.0,
                                )
                                events_by_tid[sib_id] = TaskScheduleEvent(
                                    task_id=sib_id,
                                    role=spec_by_id[sib_id].role,
                                    model_name=self.get_role_model(spec_by_id[sib_id].role)[1],
                                    hedge_group=grp,
                                    is_hedge_backup=is_backup[sib_id],
                                    ready_at_ms=r_ms,
                                    started_at_ms=s_ms if was_started else None,
                                    finished_at_ms=t_now,
                                    wait_ms=max(0.0, s_ms - r_ms) if was_started else 0.0,
                                    exec_ms=max(0.0, t_now - s_ms) if was_started else 0.0,
                                    status="failed",
                                    priority_key=prio,
                                    cancelled_by=winner.task_id,
                                    invoked_llm=was_started,
                                )
                    _launch_from_subheap()
            finally:
                t_d0 = time.perf_counter()
                pending_drain = [t for t in running.values() if not t.done()]
                for t in pending_drain:
                    t.cancel()
                all_drain = [t for t in (*cancelled_to_drain, *pending_drain) if not t.done()]
                if all_drain:
                    await asyncio.gather(*all_drain, return_exceptions=True)
                elif cancelled_to_drain:
                    await asyncio.gather(*cancelled_to_drain, return_exceptions=True)
                metrics.drain_ms += (time.perf_counter() - t_d0) * 1000.0

            envelopes.update(sub_done)
            completed_ids.update(sub_done.keys())
            remaining = [s for s in remaining if s.task_id not in completed_ids]

        metrics.events = [events_by_tid[s.task_id] for s in tasks if s.task_id in events_by_tid]
        return [envelopes[s.task_id] for s in tasks]


__all__ = [
    "PrefixCoherentSubagentPoolV05",
    "SchedulerMetrics",
    "TaskScheduleEvent",
    "compute_dag_priorities",
    "verify_pool_prefix_coherence",
]
