"""Drop-in `AgentMiddleware` + `BackendConsumer` for brownfield `deepagents`.

Allows existing ``deepagents.create_deep_agent(...)`` applications to adopt
STRATA-ReAct's symbolic handles, zero-token ``dp.*`` data-plane DAGs, and
signed-thinking-safe append-only Epoch Folding with a single line:

    agent = create_deep_agent(
        model=...,
        backend=...,
        middleware=[StrataMiddleware()],
    )
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
import json
import re
from typing import Any, Literal

from deepagents.backends.protocol import BackendConsumer, BackendProtocol
from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from strata_react.agent import make_handle_store_for_backend
from strata_react.eag import EAGExecutor
from strata_react.epochs import (
    DEFAULT_MAX_CHECKPOINT_TOKENS,
    MAX_CACHE_BREAKPOINTS,
    StructuredCheckpointResult,
    _count_breakpoints_in_messages,
    _make_cached_text_blocks,
    build_structured_checkpoint,
    count_tokens,
    is_post_verify_pass_clean,
    strip_bound_reasoning_blocks,
)
from strata_react.handles import HandleStore, looks_like_error
from strata_react.physics import (
    FoldingProviderEconomics,
    infer_observable_phase,
    resolve_provider_economics,
    should_fold_epoch_adaptive,
)
from strata_react.swarm_runtime import parse_eag_plan, render_eag_observation

_CHECKPOINT_PREFIX = "[STRATA EPOCH CHECKPOINT"
_HANDLE_ID_RE = re.compile(r"\$h(?:_[a-zA-Z0-9_]+|\d+)")
_WHITESPACE_RE = re.compile(r"\s+")

STRATA_MIDDLEWARE_PROTOCOL = (
    "[STRATA HANDLE & DATA-PLANE PROTOCOL]\n"
    "- Large tool outputs are automatically offloaded to symbolic handles (`$h1`, `$h2`, ...) "
    "with a compact schema summary and short preview.\n"
    "- Do NOT re-read large files just to filter, slice, join, or count. Chain zero-token "
    "`dp.*` operators (`dp.filter_lines`, `dp.slice`, `dp.json_select`, `dp.regex_extract`, "
    "`dp.aggregate`, `dp.join`, `dp.diff`) inside `strata_dp_dag(nodes=[...])` using `$hN` / "
    "`$node_id` references.\n"
    "- Use `inspect_handle(handle_id, query=..., start=..., limit=...)` for surgical bounded "
    "slices of an existing handle."
)

_DEFAULT_SKIP_TOOLS = frozenset({"strata_dp_dag", "inspect_handle", "write_todos"})


class _StrataDpDagInput(BaseModel):
    nodes: list[dict[str, Any]] = Field(
        ...,
        description=(
            "Zero-token `dp.*` DAG nodes with node_id, op, args (referencing '$hN' or "
            "'$upstream_node'), optional depends_on, and optional guards."
        ),
    )
    goal_note: str = Field(
        default="",
        description="Optional short note describing the data-plane query goal.",
    )


class _StrataInspectHandleInput(BaseModel):
    handle_id: str = Field(..., description="Symbolic handle ID (e.g. '$h1').")
    query: str = Field(default="", description="Optional substring, regex, or dotted JSON path.")
    start: int = Field(default=0, ge=0, description="Zero-based start line/item offset.")
    limit: int = Field(default=30, ge=1, le=500, description="Maximum lines/items to return.")


def _normalize_oneline(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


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


def _serialize_message_for_count(msg: BaseMessage) -> str:
    role = getattr(msg, "type", msg.__class__.__name__.lower())
    text = _extract_plain_text(msg.content)
    parts = [f"[{role}]"]
    if text:
        parts.append(text)
    if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
        parts.append(
            json.dumps(msg.tool_calls, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        )
    return " ".join(parts)


def _append_protocol_to_system_message(system_message: SystemMessage | None) -> SystemMessage:
    """Append the static STRATA protocol block preserving existing blocks & cache_control."""
    if system_message is None:
        return SystemMessage(content=STRATA_MIDDLEWARE_PROTOCOL)

    existing_text = _extract_plain_text(system_message.content)
    if STRATA_MIDDLEWARE_PROTOCOL in existing_text:
        return system_message

    if isinstance(system_message.content, list):
        new_blocks: list[Any] = [
            dict(b) if isinstance(b, dict) else b for b in system_message.content
        ]
        sep = "\n\n" if new_blocks else ""
        new_blocks.append({"type": "text", "text": f"{sep}{STRATA_MIDDLEWARE_PROTOCOL}"})
        return system_message.model_copy(update={"content": new_blocks})

    merged = (
        f"{system_message.content}\n\n{STRATA_MIDDLEWARE_PROTOCOL}"
        if system_message.content
        else STRATA_MIDDLEWARE_PROTOCOL
    )
    return system_message.model_copy(update={"content": merged})


def _is_checkpoint_message(msg: BaseMessage) -> bool:
    return isinstance(msg, HumanMessage) and _extract_plain_text(msg.content).lstrip().startswith(
        _CHECKPOINT_PREFIX
    )


def _run_coro_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    coro.close()
    raise RuntimeError(
        "Async data-plane DAG invoked synchronously inside a running event loop; "
        "use `await tool.ainvoke(...)` or `agent.ainvoke(...)` instead."
    )


class StrataMiddleware(AgentMiddleware, BackendConsumer):
    """Brownfield STRATA-ReAct middleware for ``deepagents.create_deep_agent``.

    Automatically offloads oversized non-error ``ToolMessage`` outputs into a
    content-addressed ``HandleStore``, attaches zero-token ``strata_dp_dag`` and
    ``inspect_handle`` tools, appends a static cache-safe protocol block to the
    system prompt, and applies signed-thinking-safe append-only Epoch Folding
    when conversation tokens exceed ``min_tier2_tokens_for_auto_fold``.
    """

    name: str = "StrataMiddleware"

    def __init__(
        self,
        *,
        handle_store: HandleStore | None = None,
        offload_threshold_bytes: int = 2048,
        preview_chars: int = 280,
        enable_data_plane_tools: bool = True,
        enable_epoch_folding: bool = True,
        min_tier2_tokens_for_auto_fold: int = 4500,
        min_turns_between_folds: int = 4,
        keep_tail_messages: int = 2,
        encoding_name: str = "cl100k_base",
        offload_subagent_outputs: bool = False,
        provider_or_model: FoldingProviderEconomics | str | None = None,
        expected_remaining_turns: int = 6,
        enable_adaptive_horizon: bool = False,
        max_turns: int = 30,
        max_checkpoint_tokens: int = DEFAULT_MAX_CHECKPOINT_TOKENS,
        safety_margin_ratio: float = 0.15,
        min_safety_margin_tokens: float = 120.0,
        min_droppable_tokens: int = 800,
        breakpoint_pinned_tier1: bool | Literal["auto"] = "auto",
        suppress_fold_after_verify_pass: bool = True,
    ) -> None:
        self._explicit_handle_store = handle_store is not None
        self.handle_store: HandleStore = handle_store if handle_store is not None else HandleStore()
        self._backend: BackendProtocol | None = None
        self.offload_threshold_bytes = max(0, int(offload_threshold_bytes))
        self.preview_chars = max(32, int(preview_chars))
        self.enable_data_plane_tools = bool(enable_data_plane_tools)
        self.enable_epoch_folding = bool(enable_epoch_folding)
        self.min_tier2_tokens_for_auto_fold = max(0, int(min_tier2_tokens_for_auto_fold))
        self.min_turns_between_folds = max(1, int(min_turns_between_folds))
        self.keep_tail_messages = max(2, int(keep_tail_messages))
        self.encoding_name = encoding_name
        self.offload_subagent_outputs = bool(offload_subagent_outputs)
        self.provider_or_model = provider_or_model
        self.expected_remaining_turns = max(1, int(expected_remaining_turns))
        self.enable_adaptive_horizon = bool(enable_adaptive_horizon)
        self.max_turns = max(1, int(max_turns))
        self.max_checkpoint_tokens = max(24, int(max_checkpoint_tokens))
        self.safety_margin_ratio = float(safety_margin_ratio)
        self.min_safety_margin_tokens = float(min_safety_margin_tokens)
        self.min_droppable_tokens = max(64, int(min_droppable_tokens))
        if breakpoint_pinned_tier1 != "auto" and not isinstance(breakpoint_pinned_tier1, bool):
            raise ValueError(
                f"breakpoint_pinned_tier1 must be bool or 'auto', got {breakpoint_pinned_tier1!r}"
            )
        self.breakpoint_pinned_tier1: bool | Literal["auto"] = breakpoint_pinned_tier1
        self.suppress_fold_after_verify_pass = bool(suppress_fold_after_verify_pass)

        # Persistent append-only epoch tape across `wrap_model_call` invocations
        # (fixes v0.4 stateless re-folding cache thrash).
        self._epochs: list[tuple[int, HumanMessage]] = []
        self._last_msg_count: int = 0
        self._anchor_fingerprint: str = ""
        self._last_fold_ai_count: int = 0
        self._carry_ids: list[str] = []
        self._carry_edits: list[str] = []
        self._carry_handles: list[str] = []
        self._carry_scalars: list[str] = []
        self.fold_decisions: list[dict[str, Any]] = []
        self.committed_checkpoints: list[StructuredCheckpointResult] = []

        self._dp_executor = self._build_dp_executor()
        self.tools: list[BaseTool] = (
            self._build_data_plane_tools() if self.enable_data_plane_tools else []
        )
        self.stats: dict[str, int] = {}
        self.reset_stats()

    def _build_dp_executor(self) -> EAGExecutor:
        return EAGExecutor(
            tools={},
            handle_store=self.handle_store,
            register_dp_ops=True,
            enable_guards=True,
            enable_parallel=True,
            enable_handles=True,
            inline_threshold_bytes=self.offload_threshold_bytes,
            wave_inline_budget_bytes=12288,
        )

    def reset_run_state(self) -> None:
        """Reset committed append-only epoch tape and fold telemetry for a new run."""
        self._epochs.clear()
        self._last_msg_count = 0
        self._anchor_fingerprint = ""
        self._last_fold_ai_count = 0
        self._carry_ids.clear()
        self._carry_edits.clear()
        self._carry_handles.clear()
        self._carry_scalars.clear()
        self.fold_decisions.clear()
        self.committed_checkpoints.clear()

    def reset_stats(self) -> None:
        """Reset all runtime telemetry counters and persistent epoch tape."""
        self.reset_run_state()
        self.stats = {
            "offloaded_tool_calls": 0,
            "raw_bytes_offloaded": 0,
            "replacement_bytes_emitted": 0,
            "dp_dag_calls": 0,
            "inspect_calls": 0,
            "epoch_folds_applied": 0,
            "handles_stored": len(self.handle_store.all_ids()),
        }

    def bind_backend(self, backend: BackendProtocol) -> None:
        """Receive the host agent's ``BackendProtocol`` from ``create_deep_agent``."""
        self._backend = backend
        if not self._explicit_handle_store and not self.handle_store.all_ids():
            self.handle_store = make_handle_store_for_backend(backend)
            self._dp_executor = self._build_dp_executor()

    def _build_data_plane_tools(self) -> list[BaseTool]:
        async def _astrata_dp_dag(nodes: list[dict[str, Any]], goal_note: str = "") -> str:
            self.stats["dp_dag_calls"] += 1
            try:
                plan = parse_eag_plan({"nodes": nodes, "goal_note": goal_note})
                report = await self._dp_executor.execute(plan)
                self.stats["handles_stored"] = len(self.handle_store.all_ids())
                return render_eag_observation(report, enable_handles=True)
            except Exception as exc:
                return f"ERROR: strata_dp_dag failed: {type(exc).__name__}: {exc}"

        def _strata_dp_dag(nodes: list[dict[str, Any]], goal_note: str = "") -> str:
            return _run_coro_sync(_astrata_dp_dag(nodes=nodes, goal_note=goal_note))

        def _inspect_handle(
            handle_id: str,
            query: str = "",
            start: int = 0,
            limit: int = 30,
        ) -> str:
            self.stats["inspect_calls"] += 1
            try:
                return self.handle_store.inspect(
                    handle_id,
                    query=query or None,
                    start=start,
                    limit=limit,
                )
            except Exception as exc:
                return f"ERROR: inspect_handle failed: {type(exc).__name__}: {exc}"

        async def _ainspect_handle(
            handle_id: str,
            query: str = "",
            start: int = 0,
            limit: int = 30,
        ) -> str:
            return _inspect_handle(handle_id=handle_id, query=query, start=start, limit=limit)

        return [
            StructuredTool(
                name="strata_dp_dag",
                description=(
                    "Execute a zero-token DAG of `dp.*` operators (`dp.filter_lines`, "
                    "`dp.slice`, `dp.json_select`, `dp.regex_extract`, `dp.aggregate`, "
                    "`dp.join`, `dp.diff`) over `$hN` symbolic handles."
                ),
                args_schema=_StrataDpDagInput,
                func=_strata_dp_dag,
                coroutine=_astrata_dp_dag,
            ),
            StructuredTool(
                name="inspect_handle",
                description=(
                    "Surgically inspect a symbolic handle (`$h1`, ...) using optional "
                    "query (substring, regex, or dotted JSON path) and bounded slice."
                ),
                args_schema=_StrataInspectHandleInput,
                func=_inspect_handle,
                coroutine=_ainspect_handle,
            ),
        ]

    def _should_skip_offload(self, tool_name: str) -> bool:
        if tool_name in _DEFAULT_SKIP_TOOLS:
            return True
        if tool_name == "task" and not self.offload_subagent_outputs:
            return True
        return False

    def _maybe_offload_tool_message(self, tool_name: str, result: Any) -> Any:
        if not isinstance(result, ToolMessage):
            return result
        if getattr(result, "status", None) == "error":
            return result
        if self._should_skip_offload(tool_name):
            return result

        raw_text = _extract_plain_text(result.content)
        if not raw_text or looks_like_error(raw_text):
            return result
        raw_bytes = len(raw_text.encode("utf-8"))
        if raw_bytes <= self.offload_threshold_bytes:
            return result

        digest = self.handle_store.put(raw_text, label=tool_name or "tool_output")
        hid = digest.handle_id if digest.handle_id.startswith("$") else f"${digest.handle_id}"
        preview = _normalize_oneline(raw_text)
        if len(preview) > self.preview_chars:
            preview = preview[: max(0, self.preview_chars - 3)].rstrip() + "..."
        replacement = (
            f"[OFFLOADED {digest.to_compact_prompt()}]\n"
            f"schema={digest.schema_summary}\n"
            f"preview={preview}\n"
            f"Use `strata_dp_dag` or `inspect_handle(\"{hid}\", ...)` to analyze "
            "without re-reading raw output."
        )
        self.stats["offloaded_tool_calls"] += 1
        self.stats["raw_bytes_offloaded"] += raw_bytes
        self.stats["replacement_bytes_emitted"] += len(replacement.encode("utf-8"))
        self.stats["handles_stored"] = len(self.handle_store.all_ids())
        return result.model_copy(update={"content": replacement})

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Any],
    ) -> Any:
        tool_name = str((request.tool_call or {}).get("name") or "")
        result = handler(request)
        return self._maybe_offload_tool_message(tool_name, result)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[Any]],
    ) -> Any:
        tool_name = str((request.tool_call or {}).get("name") or "")
        result = await handler(request)
        return self._maybe_offload_tool_message(tool_name, result)

    def _resolve_economics_for_request(self, model: Any | None) -> FoldingProviderEconomics:
        if self.provider_or_model is not None:
            return resolve_provider_economics(self.provider_or_model)
        if model is not None:
            model_id = str(getattr(model, "model", None) or getattr(model, "model_name", None) or "")
            if model_id:
                return resolve_provider_economics(model_id, default="uncached")
            return resolve_provider_economics("uncached")
        return resolve_provider_economics("anthropic_sonnet")

    def _sync_run_boundary(self, messages: Sequence[BaseMessage]) -> int:
        anchor_idx = next(
            (
                idx
                for idx, msg in enumerate(messages)
                if isinstance(msg, HumanMessage) and not _is_checkpoint_message(msg)
            ),
            -1,
        )
        anchor_fp = (
            _extract_plain_text(messages[anchor_idx].content)[:160]
            if anchor_idx >= 0
            else ""
        )
        if self._last_msg_count > 0 and (
            len(messages) < self._last_msg_count or anchor_fp != self._anchor_fingerprint
        ):
            self.reset_run_state()
        self._last_msg_count = len(messages)
        self._anchor_fingerprint = anchor_fp
        return anchor_idx

    def _resolve_tier1_pinning(
        self,
        econ: FoldingProviderEconomics,
        *,
        system_message: SystemMessage | None,
        other_messages: Sequence[BaseMessage],
    ) -> bool:
        if self.breakpoint_pinned_tier1 == "auto":
            want_pin = econ.name.startswith("anthropic")
        else:
            want_pin = bool(self.breakpoint_pinned_tier1)
        if not want_pin:
            return False
        to_scan: list[BaseMessage] = list(other_messages)
        if system_message is not None:
            to_scan.append(system_message)
        existing_cc = _count_breakpoints_in_messages(to_scan)
        return existing_cc < MAX_CACHE_BREAKPOINTS

    @staticmethod
    def _render_epoch_messages(
        epochs: Sequence[tuple[int, HumanMessage]],
        *,
        pin_latest: bool,
    ) -> list[HumanMessage]:
        rendered: list[HumanMessage] = []
        last_idx = len(epochs) - 1
        for idx, (_, cp_msg) in enumerate(epochs):
            if pin_latest and idx == last_idx:
                cp_text = _extract_plain_text(cp_msg.content)
                rendered.append(HumanMessage(content=_make_cached_text_blocks(cp_text)))
            else:
                rendered.append(cp_msg)
        return rendered

    def _maybe_fold_messages(
        self,
        messages: Sequence[BaseMessage],
        *,
        model: Any | None = None,
        system_message: SystemMessage | None = None,
    ) -> list[BaseMessage] | None:
        if not self.enable_epoch_folding or not messages:
            return None

        anchor_idx = self._sync_run_boundary(messages)
        prefix_end = anchor_idx + 1
        total_ai_turns = sum(1 for msg in messages if isinstance(msg, AIMessage))
        turn = max(1, total_ai_turns + 1)

        econ = self._resolve_economics_for_request(model)
        fold_start = self._epochs[-1][0] if self._epochs else prefix_end
        if fold_start > len(messages):
            self.reset_run_state()
            fold_start = prefix_end

        def _assemble_with_committed() -> list[BaseMessage] | None:
            if not self._epochs:
                return None
            surviving = [strip_bound_reasoning_blocks(m) for m in messages[fold_start:]]
            eff_pin = self._resolve_tier1_pinning(
                econ,
                system_message=system_message,
                other_messages=[*messages[:prefix_end], *surviving],
            )
            cp_msgs = self._render_epoch_messages(self._epochs, pin_latest=eff_pin)
            return [*messages[:prefix_end], *cp_msgs, *surviving]

        # Exclude surviving-tail AI turns from cooldown (fixes v0.4 back-to-back fold cascade).
        ai_turns_since_fold = total_ai_turns - self._last_fold_ai_count
        if ai_turns_since_fold < self.min_turns_between_folds:
            return _assemble_with_committed()

        # Suppress new folds after clean verification PASS (re-allowed after edit/FAIL/drift).
        if self.suppress_fold_after_verify_pass and is_post_verify_pass_clean(messages):
            return _assemble_with_committed()

        tail_start = max(fold_start, len(messages) - self.keep_tail_messages)
        # Never split a ToolMessage away from its preceding AIMessage(tool_calls=...).
        while tail_start > fold_start and isinstance(messages[tail_start], ToolMessage):
            tail_start -= 1
        if tail_start <= fold_start:
            return _assemble_with_committed()

        older_slice = messages[fold_start:tail_start]
        tail_slice = messages[tail_start:]
        droppable_tokens = sum(
            count_tokens(_serialize_message_for_count(m), self.encoding_name) for m in older_slice
        )
        shifted_tokens = sum(
            count_tokens(
                _serialize_message_for_count(strip_bound_reasoning_blocks(m)),
                self.encoding_name,
            )
            for m in tail_slice
        )
        prior_tier1_tokens = sum(
            count_tokens(_serialize_message_for_count(cp), self.encoding_name)
            for _, cp in self._epochs
        )
        # Respect explicit low token thresholds (e.g., unit tests passing 100) while keeping
        # high wire-shift discipline on default 4500+ sessions.
        eff_min_drop = min(self.min_droppable_tokens, self.min_tier2_tokens_for_auto_fold) if self.min_tier2_tokens_for_auto_fold > 0 else self.min_droppable_tokens
        eff_min_margin = (
            min(self.min_safety_margin_tokens, max(0.0, self.min_tier2_tokens_for_auto_fold * 0.25))
            if 0 < self.min_tier2_tokens_for_auto_fold < 800
            else self.min_safety_margin_tokens
        )
        if self.min_tier2_tokens_for_auto_fold > 0 and droppable_tokens < eff_min_drop:
            return _assemble_with_committed()

        tool_names: list[str] = []
        tool_outputs: list[str] = []
        saw_drift = False
        completed_subgoals = 0
        for msg in messages:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    name = str(tc.get("name") or "")
                    tool_names.append(name)
                    if "edit" in name.lower() or "patch" in name.lower() or "write" in name.lower():
                        completed_subgoals += 1
            elif isinstance(msg, ToolMessage):
                txt = _extract_plain_text(msg.content)
                tool_outputs.append(txt)
                low = txt.lower()
                if any(m in low for m in ("410", "deprecated", "renamed", "schema_drift", "migration", "error:")):
                    saw_drift = True
                if "test_status=pass" in low or "verify=pass" in low:
                    completed_subgoals += 1
        completed_subgoals = max(completed_subgoals, len(tool_outputs) // 2)
        phase = infer_observable_phase(tool_names, tool_outputs)
        prompt_text = _extract_plain_text(messages[anchor_idx].content) if anchor_idx >= 0 else ""

        surviving_tail = [strip_bound_reasoning_blocks(msg) for msg in tail_slice]
        eff_pin_tier1 = self._resolve_tier1_pinning(
            econ,
            system_message=system_message,
            other_messages=[*messages[:prefix_end], *surviving_tail],
        )
        decision = should_fold_epoch_adaptive(
            droppable_tokens=droppable_tokens,
            shifted_tokens=shifted_tokens,
            prior_tier1_tokens=prior_tier1_tokens,
            checkpoint_tokens=self.max_checkpoint_tokens,
            expected_remaining_turns=self.expected_remaining_turns,
            economics=econ,
            safety_margin_ratio=self.safety_margin_ratio,
            min_safety_margin_tokens=eff_min_margin,
            min_droppable_tokens=eff_min_drop,
            breakpoint_pinned_tier1=eff_pin_tier1,
            enable_adaptive_horizon=self.enable_adaptive_horizon,
            turn=turn,
            completed_subgoals=completed_subgoals,
            prompt_text=prompt_text,
            phase=phase,
            saw_error_or_drift=saw_drift,
            max_turns=self.max_turns,
        )
        self.fold_decisions.append(
            {
                "turn": turn,
                "provider": econ.name,
                "rho": econ.rho,
                "h_hat": decision.h_hat,
                "phase": phase,
                "breakpoint_pinned_tier1": eff_pin_tier1,
                "droppable_tokens": decision.droppable_tokens,
                "shifted_tokens": decision.shifted_tokens,
                "prior_tier1_tokens": decision.prior_tier1_tokens,
                "delta_c_usd": round(decision.delta_c_usd, 6),
                "delta_c_read_equiv_tokens": round(decision.delta_c_read_equiv_tokens, 1),
                "safety_margin_tokens": round(decision.safety_margin_tokens, 1),
                "should_fold": decision.should_fold,
                "reason": decision.reason,
            }
        )
        if not decision.should_fold:
            return _assemble_with_committed()

        epoch_id = len(self._epochs) + 1
        cp_res = build_structured_checkpoint(
            epoch_id=epoch_id,
            folded_messages=older_slice,
            handle_store=self.handle_store,
            original_goal=prompt_text,
            carry_forward_ids=self._carry_ids,
            carry_forward_edits=self._carry_edits,
            carry_forward_handles=self._carry_handles,
            carry_forward_scalars=self._carry_scalars,
            header_prefix=f"{_CHECKPOINT_PREFIX} {{epoch_id}}]",
            max_tokens=self.max_checkpoint_tokens,
            encoding_name=self.encoding_name,
        )
        self._carry_ids = list(dict.fromkeys([*self._carry_ids, *cp_res.pinned_ids]))[:8]
        self._carry_edits = list(dict.fromkeys([*self._carry_edits, *cp_res.edit_clues]))[-4:]
        self._carry_handles = list(dict.fromkeys([*self._carry_handles, *cp_res.handle_schemas]))[-4:]
        self._carry_scalars = list(cp_res.inline_scalars)[:6]
        self.committed_checkpoints.append(cp_res)

        checkpoint_msg = HumanMessage(content=cp_res.text)
        self._epochs.append((tail_start, checkpoint_msg))
        self._last_fold_ai_count = total_ai_turns
        self.stats["epoch_folds_applied"] += 1
        cp_msgs = self._render_epoch_messages(self._epochs, pin_latest=eff_pin_tier1)
        return [*messages[:prefix_end], *cp_msgs, *surviving_tail]

    def _prepare_model_request(self, request: ModelRequest) -> ModelRequest:
        overrides: dict[str, Any] = {}
        new_sys = _append_protocol_to_system_message(request.system_message)
        if new_sys is not request.system_message:
            overrides["system_message"] = new_sys

        folded = self._maybe_fold_messages(
            list(request.messages or ()),
            model=request.model,
            system_message=new_sys,
        )
        if folded is not None:
            overrides["messages"] = folded

        return request.override(**overrides) if overrides else request

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(self._prepare_model_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._prepare_model_request(request))


__all__ = [
    "STRATA_MIDDLEWARE_PROTOCOL",
    "StrataMiddleware",
]
