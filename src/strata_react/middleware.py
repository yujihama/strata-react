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
from typing import Any
import uuid

from deepagents.backends.protocol import BackendConsumer, BackendProtocol
from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from pydantic import BaseModel, Field

from strata_react.agent import make_handle_store_for_backend
from strata_react.eag import EAGExecutor
from strata_react.epochs import (
    count_tokens,
    resolve_epoch_folding_policy,
    strip_bound_reasoning_blocks,
)
from strata_react.handles import HandleStore, looks_like_error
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


def _ensure_message_ids(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for msg in messages:
        if getattr(msg, "id", None):
            out.append(msg)
        else:
            out.append(msg.model_copy(update={"id": str(uuid.uuid4())}))
    return out


def _mark_pre_fold(msg: BaseMessage) -> BaseMessage:
    cleaned = strip_bound_reasoning_blocks(msg)
    if isinstance(cleaned, AIMessage):
        kw = dict(getattr(cleaned, "additional_kwargs", None) or {})
        kw["strata_pre_fold"] = True
        return cleaned.model_copy(update={"additional_kwargs": kw})
    return cleaned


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
        enable_epoch_folding: bool | str = "auto",
        model: Any = None,
        max_context_tokens: int | None = 110_000,
        min_tier2_tokens_for_auto_fold: int = 4500,
        min_turns_between_folds: int = 4,
        keep_tail_messages: int = 6,
        encoding_name: str = "cl100k_base",
        offload_subagent_outputs: bool = False,
    ) -> None:
        self._explicit_handle_store = handle_store is not None
        self.handle_store: HandleStore = handle_store if handle_store is not None else HandleStore()
        self._backend: BackendProtocol | None = None
        self.offload_threshold_bytes = max(0, int(offload_threshold_bytes))
        self.preview_chars = max(32, int(preview_chars))
        self.enable_data_plane_tools = bool(enable_data_plane_tools)
        self._epoch_folding_setting: bool | str = enable_epoch_folding
        self._model: Any = model
        self._resolved_runtime_model: bool = model is not None
        self.max_context_tokens: int | None = (
            int(max_context_tokens) if max_context_tokens is not None else None
        )
        self.enable_epoch_folding: bool = resolve_epoch_folding_policy(
            model, enable_epoch_folding
        )
        self.min_tier2_tokens_for_auto_fold = max(0, int(min_tier2_tokens_for_auto_fold))
        self.min_turns_between_folds = max(1, int(min_turns_between_folds))
        self.keep_tail_messages = max(2, int(keep_tail_messages))
        self.encoding_name = encoding_name
        self.offload_subagent_outputs = bool(offload_subagent_outputs)

        self._dp_executor = self._build_dp_executor()
        self.tools: list[BaseTool] = (
            self._build_data_plane_tools() if self.enable_data_plane_tools else []
        )
        self.stats: dict[str, int] = {}
        self.reset_stats()

    def _resolve_policy_from_model(self, candidate_model: Any) -> None:
        if self._resolved_runtime_model or candidate_model is None:
            return
        self._model = candidate_model
        self._resolved_runtime_model = True
        self.enable_epoch_folding = resolve_epoch_folding_policy(
            candidate_model, self._epoch_folding_setting
        )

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

    def reset_stats(self) -> None:
        """Reset all runtime telemetry counters to zero."""
        self.stats = {
            "offloaded_tool_calls": 0,
            "raw_bytes_offloaded": 0,
            "replacement_bytes_emitted": 0,
            "dp_dag_calls": 0,
            "inspect_calls": 0,
            "epoch_folds_applied": 0,
            "emergency_folds_applied": 0,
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

    def _maybe_fold_messages(self, messages: Sequence[BaseMessage]) -> list[BaseMessage] | None:
        if len(messages) <= 2:
            return None
        if not self.enable_epoch_folding and (
            self.max_context_tokens is None or self.max_context_tokens <= 0
        ):
            return None

        total_tokens = sum(
            count_tokens(_serialize_message_for_count(m), self.encoding_name) for m in messages
        )
        is_emergency = bool(
            self.max_context_tokens is not None
            and self.max_context_tokens > 0
            and total_tokens >= self.max_context_tokens
        )
        if not self.enable_epoch_folding and not is_emergency:
            return None

        effective_keep_tail = (
            self.keep_tail_messages if not is_emergency else min(self.keep_tail_messages, 2)
        )
        if len(messages) <= effective_keep_tail:
            return None
        if not is_emergency and total_tokens < self.min_tier2_tokens_for_auto_fold:
            return None

        # Locate the pinned initial user HumanMessage (never folded or truncated).
        anchor_idx = next(
            (
                idx
                for idx, msg in enumerate(messages)
                if isinstance(msg, HumanMessage) and not _is_checkpoint_message(msg)
            ),
            -1,
        )
        prefix_end = anchor_idx + 1

        # Keep existing append-only checkpoints immediately after the pinned prompt.
        fold_start = prefix_end
        prior_checkpoints = 0
        while fold_start < len(messages) and _is_checkpoint_message(messages[fold_start]):
            prior_checkpoints += 1
            fold_start += 1

        # Count only NEW AI turns emitted after the prior checkpoint (excluding
        # retained pre-fold tail AIMessages so cooldown matches real turns elapsed).
        ai_turns_since_fold = sum(
            1
            for msg in messages[fold_start:]
            if isinstance(msg, AIMessage)
            and not (getattr(msg, "additional_kwargs", None) or {}).get("strata_pre_fold")
        )
        if not is_emergency and ai_turns_since_fold < self.min_turns_between_folds:
            return None

        tail_start = max(fold_start, len(messages) - effective_keep_tail)
        # Never split a ToolMessage away from its preceding AIMessage(tool_calls=...).
        while tail_start > fold_start and isinstance(messages[tail_start], ToolMessage):
            tail_start -= 1
        if tail_start <= fold_start:
            return None

        older_slice = messages[fold_start:tail_start]
        seen_h: set[str] = set()
        handles: list[str] = []
        facts: list[str] = []
        for msg in older_slice:
            cleaned = strip_bound_reasoning_blocks(msg)
            text = _extract_plain_text(cleaned.content)
            for match in _HANDLE_ID_RE.findall(text):
                if match not in seen_h:
                    seen_h.add(match)
                    handles.append(match)
        for msg in reversed(older_slice):
            if isinstance(msg, (AIMessage, ToolMessage)):
                cleaned = strip_bound_reasoning_blocks(msg)
                snippet = _normalize_oneline(_extract_plain_text(cleaned.content))
                if snippet:
                    if len(snippet) > 64:
                        snippet = snippet[:61].rstrip() + "..."
                    facts.append(snippet)
            if len(facts) >= 3:
                break
        facts.reverse()

        epoch_id = prior_checkpoints + 1
        handles_str = ",".join(handles[:10]) if handles else "none"
        facts_str = "; ".join(facts) if facts else "none"
        checkpoint_msg = HumanMessage(
            id=f"strata_cp_{epoch_id}_{uuid.uuid4().hex[:8]}",
            content=(
                f"{_CHECKPOINT_PREFIX} {epoch_id}] folded={len(older_slice)} msgs "
                f"| handles={handles_str} | facts={facts_str}"
            ),
        )
        surviving_tail = [_mark_pre_fold(msg) for msg in messages[tail_start:]]
        self.stats["epoch_folds_applied"] += 1
        if is_emergency:
            self.stats["emergency_folds_applied"] += 1
        return _ensure_message_ids([*messages[:fold_start], checkpoint_msg, *surviving_tail])

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        self._resolve_policy_from_model(getattr(runtime, "model", None))
        messages = list((state or {}).get("messages") or ())
        folded = self._maybe_fold_messages(messages)
        if folded is None:
            return None
        return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *folded]}

    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        return self.before_model(state, runtime)

    def _prepare_model_request(self, request: ModelRequest) -> ModelRequest:
        self._resolve_policy_from_model(getattr(request, "model", None))
        overrides: dict[str, Any] = {}
        new_sys = _append_protocol_to_system_message(request.system_message)
        if new_sys is not request.system_message:
            overrides["system_message"] = new_sys

        # In graph execution (runtime is present), folding is persisted via before_model /
        # abefore_model so post-fold calls never double-fold or re-fold raw history.
        if getattr(request, "runtime", None) is None:
            folded = self._maybe_fold_messages(list(request.messages or ()))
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
