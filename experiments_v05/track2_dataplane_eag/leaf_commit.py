"""3-Way Adversarial Leaf Commit Policies for STRATA-ReAct v0.5.

Compares three leaf-subagent Turn-1 exit policies inside ``PrefixCoherentSubagentPool``:
1. ``v04_two_turn_standard``: Always pays a mandatory Turn-2 LLM call to format
   ``SubagentContractEnvelope`` JSON even when Turn 1 ``execute_eag`` succeeded cleanly.
2. ``naive_unconditional_1turn``: Immediately exits after Turn 1 whenever Turn 1
   ran a tool with no exception / tripped guard — ignores role, multi-wave intent,
   pending mutation/verification, truncated non-inlined handles, and ``[DIAGNOSTIC]``
   warnings. (Adversarial baseline!)
3. ``verified_1turn_auto_commit``: Role/Intent- & Guard-Verified 1-Turn Auto-Commit.
   Commits after Turn 1 ONLY when EVERY safety invariant holds:
     - Clean Turn-1 execution (no tool errors, no tripped guards, no diagnostics/fuzzy hints).
     - Role eligible (default read-only set ``explorer|analyzer|verifier``, or explicit
       ``patcher`` ONLY when BOTH a mutation op AND a downstream verification op completed
       cleanly inside the Turn-1 DAG!).
     - Objective intent check passes (no pending edit/patch/write/fix/verify step left
       unexecuted after Turn-1 read-only ops).
     - Terminal outputs are grounded & inlined (no opaque large uninspected handle left
       when extraction is needed; no ``inspect_handle`` truncated slice without full coverage).
     - Synthesis mode compatible (skips auto-commit if caller explicitly demands narrative
       synthesis prose on non-structured text unless terminal inline already summarizes it).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from strata_react.epochs import StratifiedContextManager
from strata_react.handles import looks_like_error
from strata_react.swarm_runtime import (
    PrefixCoherentSubagentPool,
    _extract_plain_text,
    _parse_final_contract,
    _render_raw_for_ablation,
    parse_eag_plan,
    render_eag_observation,
    truncate_to_tokens,
)
from strata_react.types import EAGExecutionReport, HandleDigest, SubagentContractEnvelope, SubagentTaskSpec

LeafCommitPolicy = Literal[
    "v04_two_turn_standard",
    "naive_unconditional_1turn",
    "verified_1turn_auto_commit",
]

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
class Turn1Telemetry:
    """Structured snapshot of everything executed during a leaf subagent's Turn 1."""

    role: str
    objective: str
    synthesis_mode: str
    tool_names: tuple[str, ...]
    executed_ops: tuple[str, ...]
    executed_deps: dict[str, tuple[str, ...]]
    observations: tuple[str, ...]
    reports: tuple[EAGExecutionReport, ...]
    produced_handles: dict[str, HandleDigest]
    has_tool_error: bool
    has_tripped_guard: bool
    has_diagnostic: bool
    has_inlined_terminal: bool
    has_uninspected_large_handle: bool
    has_truncated_inspect: bool
    explicit_auto_commit: bool | None = None
    requires_narrative: bool = False


@dataclass(frozen=True)
class AutoCommitDecision:
    """Decision returned by a Leaf Commit Policy after Turn 1."""

    should_commit: bool
    reason: str
    status: Literal["ok", "partial", "surprise", "failed"] = "ok"
    digest: str = ""
    confidence: float = 0.0


def _synthesize_envelope_digest(
    tel: Turn1Telemetry,
    max_tokens: int,
    encoding_name: str,
) -> str:
    """Build a compact deterministic factual digest solely from verified Turn-1 outputs."""
    snippets: list[str] = []
    for report in tel.reports:
        inlined: Mapping[str, str] = getattr(report, "_inlined_payloads", None) or {}
        for nid, payload in inlined.items():
            d = report.completed_nodes.get(nid)
            hid = f"${d.handle_id}" if (d and not d.handle_id.startswith("$")) else (d.handle_id if d else f"${nid}")
            compact = " ".join(payload.split())
            if len(compact) > 220:
                compact = compact[:217].rstrip() + "..."
            snippets.append(f"{nid}={compact} ({hid})")
    if not snippets:
        for obs in tel.observations:
            compact = " ".join(obs.split())
            if len(compact) > 260:
                compact = compact[:257].rstrip() + "..."
            snippets.append(compact)
    hids = [
        d.handle_id if d.handle_id.startswith("$") else f"${d.handle_id}"
        for d in tel.produced_handles.values()
    ]
    body = "; ".join(snippets)
    if hids and not any(h in body for h in hids):
        body = f"{body} [{','.join(hids[:4])}]"
    return truncate_to_tokens(body, max_tokens, encoding_name)


def _has_mutation_then_verify_in_dag(tel: Turn1Telemetry) -> bool:
    """Return True iff Turn-1 EAG executed both a mutation op and a downstream verify op."""
    mut_ids: set[str] = set()
    ver_ids: list[str] = []
    for nid, op in tel.executed_deps.items():
        # executed_deps maps node_id -> tuple(op_name, *depends_on)
        if not op:
            continue
        op_name = op[0]
        if _MUTATION_OP_RE.search(op_name):
            mut_ids.add(nid)
        if _VERIFY_OP_RE.search(op_name):
            ver_ids.append(nid)
    if not mut_ids or not ver_ids:
        return False
    # Check verify depends (directly or transitively) on a mutation node
    for vid in ver_ids:
        deps = set(tel.executed_deps[vid][1:])
        frontier = list(deps)
        seen = set(deps)
        while frontier:
            cur = frontier.pop()
            if cur in mut_ids:
                return True
            parent_info = tel.executed_deps.get(cur)
            if parent_info:
                for pdep in parent_info[1:]:
                    if pdep not in seen:
                        seen.add(pdep)
                        frontier.append(pdep)
    return False


def evaluate_turn1_policy(
    policy: LeafCommitPolicy,
    tel: Turn1Telemetry,
    *,
    max_digest_tokens: int = 120,
    encoding_name: str = "cl100k_base",
) -> AutoCommitDecision:
    """Evaluate whether Turn 1 can safely auto-commit under *policy*."""
    if policy == "v04_two_turn_standard":
        return AutoCommitDecision(should_commit=False, reason="policy_always_two_turn")

    if policy == "naive_unconditional_1turn":
        if tel.has_tool_error or tel.has_tripped_guard:
            return AutoCommitDecision(should_commit=False, reason="naive_skip_error_or_guard")
        if not tel.tool_names:
            return AutoCommitDecision(should_commit=False, reason="no_tool_called")
        digest = _synthesize_envelope_digest(tel, max_digest_tokens, encoding_name)
        return AutoCommitDecision(
            should_commit=True,
            reason="naive_turn1_tool_ok",
            status="ok",
            digest=digest,
            confidence=0.90,
        )

    if policy == "verified_1turn_auto_commit":
        # 1. Hard health checks
        if not tel.tool_names:
            return AutoCommitDecision(should_commit=False, reason="no_tool_called")
        if tel.has_tool_error:
            return AutoCommitDecision(should_commit=False, reason="turn1_tool_error")
        if tel.has_tripped_guard:
            return AutoCommitDecision(should_commit=False, reason="turn1_guard_tripped")
        if tel.has_diagnostic:
            return AutoCommitDecision(should_commit=False, reason="turn1_diagnostic_present")
        if tel.has_truncated_inspect:
            return AutoCommitDecision(should_commit=False, reason="truncated_inspect_slice")
        if tel.has_uninspected_large_handle and not tel.has_inlined_terminal:
            return AutoCommitDecision(should_commit=False, reason="uninspected_large_handle")

        # 2. Explicit opt-out or narrative synthesis requirement
        if tel.explicit_auto_commit is False:
            return AutoCommitDecision(should_commit=False, reason="explicit_opt_out")
        if tel.requires_narrative or (
            tel.synthesis_mode == "digest" and _PROSE_INTENT_RE.search(tel.objective)
        ):
            return AutoCommitDecision(should_commit=False, reason="narrative_synthesis_required")

        # 3. Role & Intent Gate (guards against premature exit on 2-wave read->patch->verify!)
        role_low = tel.role.strip().lower()
        wants_mutation = bool(_MUTATION_INTENT_RE.search(tel.objective))
        wants_verify = bool(_VERIFY_INTENT_RE.search(tel.objective))
        ran_mutation = any(_MUTATION_OP_RE.search(op) for op in tel.executed_ops)
        ran_verify = any(_VERIFY_OP_RE.search(op) for op in tel.executed_ops)

        if role_low in _MUTATING_ROLES or wants_mutation:
            # Mutation task may ONLY auto-commit if mutation AND (if requested) dependent verification BOTH ran!
            if not ran_mutation:
                return AutoCommitDecision(should_commit=False, reason="pending_mutation_op")
            if wants_verify and not _has_mutation_then_verify_in_dag(tel):
                return AutoCommitDecision(should_commit=False, reason="pending_post_patch_verify")
            # Even when mutation ran, verify-intentless mutators must have clean inline confirmation.
            if not tel.has_inlined_terminal:
                return AutoCommitDecision(should_commit=False, reason="mutation_output_not_inlined")
        elif role_low not in _READ_ONLY_ELIGIBLE_ROLES and tel.explicit_auto_commit is not True:
            return AutoCommitDecision(should_commit=False, reason=f"role_not_eligible:{role_low}")

        if wants_verify and not ran_verify:
            return AutoCommitDecision(should_commit=False, reason="pending_verify_op")

        # 4. Require terminal inline payload (or clean verify/dp observation) — never opaque digest-only handle.
        if not tel.has_inlined_terminal:
            return AutoCommitDecision(should_commit=False, reason="no_terminal_inline_output")

        digest = _synthesize_envelope_digest(tel, max_digest_tokens, encoding_name)
        return AutoCommitDecision(
            should_commit=True,
            reason="verified_role_intent_guard_clean",
            status="ok",
            digest=digest,
            confidence=0.88 if not ran_mutation else 0.90,
        )

    raise ValueError(f"Unknown leaf commit policy: {policy!r}")


def _extract_turn1_telemetry(
    *,
    task: SubagentTaskSpec,
    synthesis_mode: str,
    tool_calls: Sequence[Mapping[str, Any]],
    executed_ops: list[str],
    executed_deps: dict[str, tuple[str, ...]],
    observations: list[str],
    reports: list[EAGExecutionReport],
    produced_handles: dict[str, HandleDigest],
) -> Turn1Telemetry:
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
        if m_slice:
            _start, end, total = int(m_slice.group(1)), int(m_slice.group(2)), int(m_slice.group(3))
            if end < total:
                has_trunc_inspect = True

    for rep in reports:
        if rep.tripped_guard is not None:
            has_guard = True
        hints = getattr(rep, "_zero_result_hints", None) or {}
        if hints:
            has_diag = True
        inlined = getattr(rep, "_inlined_payloads", None) or {}
        if inlined:
            has_inlined = True
        for nid, d in rep.completed_nodes.items():
            if d.kind == "error":
                has_err = True
            if nid not in inlined and d.byte_size > 2048:
                has_large = True

    # Handle direct tool calls (non-execute_eag)
    if not reports and observations and not has_err and not has_trunc_inspect:
        # Check if a direct small observation was returned (e.g. verify_incident_fix)
        if all(len(o.encode("utf-8")) <= 2048 for o in observations) and not any(
            o.startswith("$h") and "schema=" in o for o in observations
        ):
            has_inlined = True

    # Ensure if an observation looks like error JSON it is flagged
    for rep in reports:
        inlined = getattr(rep, "_inlined_payloads", None) or {}
        for payload in inlined.values():
            if looks_like_error(payload):
                has_err = True

    explicit_ac = getattr(task, "_auto_commit_eligible", None)
    return Turn1Telemetry(
        role=task.role,
        objective=task.objective,
        synthesis_mode=synthesis_mode,
        tool_names=tuple(str(tc.get("name") or "") for tc in tool_calls),
        executed_ops=tuple(executed_ops),
        executed_deps=dict(executed_deps),
        observations=tuple(observations),
        reports=tuple(reports),
        produced_handles=dict(produced_handles),
        has_tool_error=has_err,
        has_tripped_guard=has_guard,
        has_diagnostic=has_diag,
        has_inlined_terminal=has_inlined,
        has_uninspected_large_handle=has_large,
        has_truncated_inspect=has_trunc_inspect,
        explicit_auto_commit=explicit_ac,
        requires_narrative=bool(_PROSE_INTENT_RE.search(task.objective)),
    )


class SubagentPoolV2(PrefixCoherentSubagentPool):
    """PrefixCoherentSubagentPool subclass supporting configurable 3-way leaf commit policy."""

    def __init__(
        self,
        *args: Any,
        leaf_commit_policy: LeafCommitPolicy = "v04_two_turn_standard",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.leaf_commit_policy: LeafCommitPolicy = leaf_commit_policy
        self.commit_decisions: dict[str, AutoCommitDecision] = {}

    async def _dispatch_subagent_tool_call_v2(
        self,
        tool_call: Mapping[str, Any],
        produced_handles: dict[str, HandleDigest],
        executed_ops: list[str],
        executed_deps: dict[str, tuple[str, ...]],
        reports: list[EAGExecutionReport],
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
                for n in plan.nodes:
                    executed_ops.append(n.op)
                    executed_deps[n.node_id] = (n.op, *n.depends_on)
                    # Also infer implicit $ref deps for mutation->verify DAG check
                    raw_arg_str = json.dumps(n.args, ensure_ascii=False, default=str)
                    inferred = [
                        other.node_id
                        for other in plan.nodes
                        if other.node_id != n.node_id and f"${other.node_id}" in raw_arg_str
                    ]
                    if inferred:
                        executed_deps[n.node_id] = (
                            n.op,
                            *dict.fromkeys([*n.depends_on, *inferred]),
                        )
                report = await self._eag_executor.execute(plan)
                reports.append(report)
            except Exception as exc:
                return f"ERROR: execute_eag failed: {type(exc).__name__}: {exc}"
            for digest in report.completed_nodes.values():
                if self._enable_handles:
                    produced_handles.setdefault(digest.handle_id, digest)
            return render_eag_observation(report, enable_handles=self._enable_handles)

        if name in self._eag_executor.tools:
            executed_ops.append(name)
        return await self._dispatch_subagent_tool_call(tool_call, produced_handles)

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
        else:
            cold_system_prompt = (
                f"You are the {task.role.upper()} subagent (task_id={task.task_id}).\n"
                f"{capsule}\n\n{self._parent_context.tier0_text}"
            )
            user_lines = [f"Task ({task.role}): {objective}"]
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
                            run_config[key] = parent_config[key]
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
                        "strata_leaf_commit_policy": self.leaf_commit_policy,
                    }
                )
                run_config["configurable"] = base_configurable
                response = await bound.ainvoke(messages, config=run_config)
                if not isinstance(response, AIMessage):
                    response = AIMessage(content=_extract_plain_text(response))

                output_text = _extract_plain_text(response.content)
                if wire_recorder is not None:
                    rec_result = wire_recorder(
                        {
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
                    )
                    if inspect.isawaitable(rec_result):
                        await rec_result

                tool_calls = list(getattr(response, "tool_calls", None) or [])
                if not tool_calls:
                    status, parsed_digest, confidence = _parse_final_contract(output_text)
                    final_digest = self._finalize_digest(
                        parsed_digest, produced_handles, synthesis_mode
                    )
                    return SubagentContractEnvelope(
                        task_id=task.task_id,
                        status=status,
                        digest=final_digest,
                        output_handles=list(produced_handles.values()),
                        confidence=confidence,
                        wall_time_ms=(time.perf_counter() - t0) * 1000.0,
                    )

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
                    obs = await self._dispatch_subagent_tool_call_v2(
                        tc, produced_handles, executed_ops, executed_deps, reports
                    )
                    last_observation = obs
                    observations.append(obs)
                    tool_msg = ToolMessage(content=obs, name=tc_name, tool_call_id=tc_id)
                    if child_ctx is not None:
                        child_ctx.append_tier2(tool_msg)
                    else:
                        cold_messages.append(tool_msg)

                if turn == 1 and self.leaf_commit_policy != "v04_two_turn_standard":
                    tel = _extract_turn1_telemetry(
                        task=task,
                        synthesis_mode=synthesis_mode,
                        tool_calls=tool_calls,
                        executed_ops=executed_ops,
                        executed_deps=executed_deps,
                        observations=observations,
                        reports=reports,
                        produced_handles=produced_handles,
                    )
                    decision = evaluate_turn1_policy(
                        self.leaf_commit_policy,
                        tel,
                        max_digest_tokens=self._max_digest_tokens,
                        encoding_name=self._parent_context.encoding_name,
                    )
                    self.commit_decisions[task.task_id] = decision
                    if decision.should_commit:
                        return SubagentContractEnvelope(
                            task_id=task.task_id,
                            status=decision.status,
                            digest=decision.digest,
                            output_handles=list(produced_handles.values()),
                            confidence=decision.confidence,
                            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
                        )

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
                digest=truncate_to_tokens(
                    err_text, self._max_digest_tokens, self._parent_context.encoding_name
                ),
                output_handles=list(produced_handles.values()),
                confidence=0.0,
                wall_time_ms=(time.perf_counter() - t0) * 1000.0,
            )


__all__ = [
    "AutoCommitDecision",
    "LeafCommitPolicy",
    "SubagentPoolV2",
    "Turn1Telemetry",
    "evaluate_turn1_policy",
]
