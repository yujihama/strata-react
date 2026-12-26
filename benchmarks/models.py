"""Wire-level instrumented BaseChatModel for fair, real-execution benchmarking.

Captures every real LLM invocation emitted by LangChain `create_agent`,
LangChain `deepagents==0.7.56`, Blind ReWOO, Dynamic Tool Search, and
STRATA-ReAct in canonical `[tools_json][system_prompt][messages...]` wire order,
and evaluates every call through `strata_react.physics.CachePhysicsEngine`
across all four provider cache-physics profiles.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

_ACTIVE_CALL_CONFIG: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "_strata_bench_active_call_config", default=None
)

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableBinding
from langchain_core.runnables.config import ensure_config
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field, PrivateAttr

from strata_react.physics import (
    PROVIDER_PROFILES,
    CachePhysicsEngine,
    ProviderProfile,
    TracePhysicsSummary,
    WireInvocation,
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _strip_cache_control(obj: Any) -> tuple[Any, bool]:
    """Recursively remove volatile `cache_control` keys while reporting presence."""
    found = False
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "cache_control":
                found = True
                continue
            sub_val, sub_found = _strip_cache_control(v)
            cleaned[k] = sub_val
            if sub_found:
                found = True
        return cleaned, found
    if isinstance(obj, list):
        cleaned_list = []
        for item in obj:
            sub_val, sub_found = _strip_cache_control(item)
            cleaned_list.append(sub_val)
            if sub_found:
                found = True
        return cleaned_list, found
    return obj, False


def _extract_text_and_cache_flag(content: Any) -> tuple[str, bool]:
    """Extract canonical text content without volatile `cache_control` markers."""
    if isinstance(content, str):
        return content, False
    if isinstance(content, list):
        parts: list[str] = []
        has_cc = False
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if "cache_control" in block:
                    has_cc = True
                cleaned, sub_cc = _strip_cache_control(block)
                if sub_cc:
                    has_cc = True
                if "text" in cleaned:
                    parts.append(str(cleaned["text"]))
                else:
                    parts.append(_canonical_json(cleaned))
            else:
                parts.append(str(block))
        return "\n".join(parts), has_cc
    if content is None:
        return "", False
    if isinstance(content, dict):
        cleaned, has_cc = _strip_cache_control(content)
        if "text" in cleaned and len(cleaned) <= 2:
            return str(cleaned["text"]), has_cc
        return _canonical_json(cleaned), has_cc
    return str(content), False


def _serialize_message_canonical(message: BaseMessage) -> tuple[str, bool]:
    """Serialize a LangChain message canonically, matching `strata_react.epochs`."""
    role = getattr(message, "type", message.__class__.__name__.lower())
    text, has_cc = _extract_text_and_cache_flag(message.content)
    parts: list[str] = [f"[{role}]"]
    if isinstance(message, ToolMessage):
        meta = []
        if message.name:
            meta.append(f"name={message.name}")
        if message.tool_call_id:
            meta.append(f"id={message.tool_call_id}")
        if meta:
            parts.append(f"({','.join(meta)})")
    if text:
        parts.append(text)
    if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
        calls_json = _canonical_json(message.tool_calls)
        parts.append(f"tool_calls={calls_json}")
    return " ".join(parts), has_cc


def _serialize_output_text(message: AIMessage) -> str:
    """Serialize generated text and tool calls canonically for output-token accounting."""
    text, _ = _extract_text_and_cache_flag(message.content)
    parts: list[str] = []
    if text:
        parts.append(text)
    if getattr(message, "tool_calls", None):
        # Include exact generated tool-call JSON so larger DAG plans pay real decode cost.
        compact_calls = [
            {"name": tc.get("name", ""), "args": tc.get("args", {})}
            for tc in message.tool_calls
        ]
        parts.append(_canonical_json(compact_calls))
    return "\n".join(parts)


def _tool_sort_key(tool_schema: dict[str, Any]) -> str:
    fn = tool_schema.get("function")
    if isinstance(fn, dict) and "name" in fn:
        return str(fn["name"])
    return str(tool_schema.get("name", ""))


def canonicalize_tools_json(tools: Sequence[Any] | None) -> tuple[str, bool]:
    """Serialize bound tools into sorted OpenAI-style JSON without volatile `cache_control`."""
    if not tools:
        return "", False
    has_cc = False
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, dict):
            cleaned, cc = _strip_cache_control(tool)
            has_cc = has_cc or cc
            converted.append(cleaned)
        elif isinstance(tool, BaseTool):
            schema = convert_to_openai_tool(tool)
            cleaned, cc = _strip_cache_control(schema)
            has_cc = has_cc or cc
            converted.append(cleaned)
        elif callable(tool):
            schema = convert_to_openai_tool(tool)
            cleaned, cc = _strip_cache_control(schema)
            has_cc = has_cc or cc
            converted.append(cleaned)
        else:
            schema = convert_to_openai_tool(tool)
            cleaned, cc = _strip_cache_control(schema)
            has_cc = has_cc or cc
            converted.append(cleaned)
    converted.sort(key=_tool_sort_key)
    return _canonical_json(converted), has_cc


def extract_wire_segments(
    messages: Sequence[BaseMessage],
    tools: Sequence[Any] | None,
    *,
    explicit_breakpoints: list[int | str] | None = None,
) -> tuple[str, str, list[str], list[int | str] | None]:
    """Extract `(tools_json, system_prompt, serialized_messages, breakpoints)`."""
    tools_json, tools_has_cc = canonicalize_tools_json(tools)

    system_parts: list[str] = []
    sys_has_cc = False
    msg_texts: list[str] = []
    msg_cc_indices: list[int] = []

    leading_system = True
    for msg in messages:
        if leading_system and isinstance(msg, SystemMessage):
            txt, cc = _extract_text_and_cache_flag(msg.content)
            system_parts.append(txt)
            sys_has_cc = sys_has_cc or cc
            continue
        leading_system = False
        serialized, cc = _serialize_message_canonical(msg)
        if cc:
            msg_cc_indices.append(len(msg_texts))
        msg_texts.append(serialized)

    system_prompt = "\n\n".join(p for p in system_parts if p != "")

    if explicit_breakpoints is not None:
        return tools_json, system_prompt, msg_texts, list(explicit_breakpoints)

    if tools_has_cc or sys_has_cc or msg_cc_indices:
        bps: list[int | str] = []
        if tools_has_cc and tools_json:
            bps.append("tools")
        if sys_has_cc and system_prompt:
            bps.append("system")
        for idx in msg_cc_indices:
            bps.append(f"msg:{idx}")
        if len(bps) > 4:
            # Keep the earliest anchor(s) and latest tail breakpoint within Anthropic's 4-BP cap.
            bps = bps[:3] + [bps[-1]]
        return tools_json, system_prompt, msg_texts, bps

    return tools_json, system_prompt, msg_texts, None


@dataclass(frozen=True)
class RecordedWireCall:
    """Raw captured invocation alongside runtime timing metadata."""

    call_index: int
    invocation: WireInvocation
    tool_names: tuple[str, ...]
    ai_tool_call_names: tuple[str, ...]
    real_wall_ms: float
    tier_tag: str = ""
    raw_tool_bytes_seen: int = 0


@dataclass(frozen=True)
class PolicyContext:
    """Read-only context passed to deterministic scripted policies."""

    call_index: int
    agent_id: str
    wave_id: str | None
    agent_call_index: int
    messages: tuple[BaseMessage, ...]
    tools: tuple[Any, ...]
    tool_names: tuple[str, ...]
    serialized_tools_json: str
    system_prompt: str
    serialized_messages: tuple[str, ...]
    cache_breakpoints: list[int | str] | None
    configurable: dict[str, Any]
    model_name: str

    @property
    def last_message(self) -> BaseMessage | None:
        return self.messages[-1] if self.messages else None

    @property
    def last_tool_message(self) -> ToolMessage | None:
        for msg in reversed(self.messages):
            if isinstance(msg, ToolMessage):
                return msg
        return None

    @property
    def tool_messages(self) -> list[ToolMessage]:
        return [m for m in self.messages if isinstance(m, ToolMessage)]


@dataclass
class WireTraceRecorder:
    """Thread-safe recorder collecting exact wire invocations across parent + subagents."""

    label: str = "run"
    default_tool_wait_ms: float = 0.0
    tool_wait_fn: Callable[[str, int, Sequence[BaseMessage]], float] | None = None
    ai_wait_fn: Callable[[str, int, AIMessage], float] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _calls: list[RecordedWireCall] = field(default_factory=list, repr=False)
    _agent_counts: dict[str, int] = field(default_factory=dict, repr=False)
    _virtual_clock_ms: float = field(default=0.0, repr=False)
    _last_wave_id: str | None = field(default=None, repr=False)
    _last_wave_end_ms: float = field(default=0.0, repr=False)
    _start_perf: float = field(default_factory=time.perf_counter, repr=False)

    def reset(self) -> None:
        with self._lock:
            self._calls.clear()
            self._agent_counts.clear()
            self._virtual_clock_ms = 0.0
            self._last_wave_id = None
            self._last_wave_end_ms = 0.0
            self._start_perf = time.perf_counter()

    def next_agent_call_index(self, agent_id: str) -> int:
        with self._lock:
            idx = self._agent_counts.get(agent_id, 0)
            self._agent_counts[agent_id] = idx + 1
            return idx

    def record(
        self,
        *,
        serialized_tools_json: str,
        system_prompt: str,
        serialized_messages: list[str],
        output_text: str,
        agent_id: str,
        parallel_wave_id: str | None,
        cache_breakpoints: list[int | str] | None,
        pinned_prefix_tokens: int,
        tool_names: tuple[str, ...],
        ai_tool_call_names: tuple[str, ...],
        messages: Sequence[BaseMessage],
        explicit_tool_wait_ms: float | None = None,
        tier_tag: str = "",
    ) -> RecordedWireCall:
        with self._lock:
            call_idx = len(self._calls)
            if explicit_tool_wait_ms is not None:
                wait_ms = float(explicit_tool_wait_ms)
            elif self.tool_wait_fn is not None:
                wait_ms = float(self.tool_wait_fn(agent_id, call_idx, messages))
            else:
                wait_ms = float(self.default_tool_wait_ms)

            # Calls sharing the same parallel_wave_id start at the same virtual timestamp.
            if parallel_wave_id is not None and parallel_wave_id == self._last_wave_id:
                ts_ms = self._virtual_clock_ms
                self._last_wave_end_ms = max(self._last_wave_end_ms, ts_ms + wait_ms)
            else:
                if self._last_wave_id is not None:
                    self._virtual_clock_ms = max(self._virtual_clock_ms, self._last_wave_end_ms)
                ts_ms = self._virtual_clock_ms
                if parallel_wave_id is not None:
                    self._last_wave_id = parallel_wave_id
                    self._last_wave_end_ms = ts_ms + wait_ms
                else:
                    self._last_wave_id = None
                    self._virtual_clock_ms = ts_ms + max(wait_ms, 50.0)
                    self._last_wave_end_ms = self._virtual_clock_ms

            raw_tool_bytes = sum(
                len(str(m.content).encode("utf-8", errors="replace"))
                for m in messages
                if isinstance(m, ToolMessage)
            )

            inv = WireInvocation(
                serialized_tools_json=serialized_tools_json,
                system_prompt=system_prompt,
                serialized_messages_list=list(serialized_messages),
                output_text=output_text,
                call_timestamp_ms=ts_ms,
                parallel_wave_id=parallel_wave_id,
                agent_id=agent_id,
                tool_wait_ms=wait_ms,
                cache_breakpoints=cache_breakpoints,
                pinned_prefix_tokens=pinned_prefix_tokens,
            )
            rec = RecordedWireCall(
                call_index=call_idx,
                invocation=inv,
                tool_names=tool_names,
                ai_tool_call_names=ai_tool_call_names,
                real_wall_ms=(time.perf_counter() - self._start_perf) * 1000.0,
                tier_tag=tier_tag,
                raw_tool_bytes_seen=raw_tool_bytes,
            )
            self._calls.append(rec)
            return rec

    @property
    def calls(self) -> tuple[RecordedWireCall, ...]:
        with self._lock:
            return tuple(self._calls)

    @property
    def invocations(self) -> list[WireInvocation]:
        with self._lock:
            return [c.invocation for c in self._calls]

    def simulate(
        self,
        provider: ProviderProfile | str,
        *,
        strict_breakpoints: bool = False,
    ) -> TracePhysicsSummary:
        return CachePhysicsEngine(
            provider,
            strict_breakpoints=strict_breakpoints,
        ).simulate_trace(self.invocations)

    def evaluate_all_providers(
        self,
        *,
        provider_overrides: dict[str, ProviderProfile] | None = None,
        strict_breakpoints: bool = False,
    ) -> dict[str, TracePhysicsSummary]:
        results: dict[str, TracePhysicsSummary] = {}
        profiles: dict[str, ProviderProfile] = dict(PROVIDER_PROFILES)
        if provider_overrides:
            profiles.update(provider_overrides)
        for name, profile in profiles.items():
            results[name] = CachePhysicsEngine(
                profile,
                strict_breakpoints=strict_breakpoints,
            ).simulate_trace(self.invocations)
        return results


def _resolve_call_metadata(
    messages: Sequence[BaseMessage],
    system_prompt: str,
    run_manager: Any | None,
) -> tuple[str, str | None, list[int | str] | None, int, float | None, str, dict[str, Any]]:
    cfg = _ACTIVE_CALL_CONFIG.get()
    if cfg is None:
        cfg = ensure_config()
    configurable = dict(cfg.get("configurable") or {})
    metadata = dict(cfg.get("metadata") or {})
    if run_manager is not None and getattr(run_manager, "metadata", None):
        for k, v in run_manager.metadata.items():
            metadata.setdefault(k, v)

    # STRATA-ReAct passes exact agent/wave/breakpoint keys via configurable.
    agent_id = configurable.get("strata_agent_id")
    if not agent_id:
        ns = str(configurable.get("langgraph_checkpoint_ns") or metadata.get("langgraph_checkpoint_ns") or "")
        if "subagent" in ns.lower() or "tools:" in ns.lower():
            # Use the parent-side invocation segment (e.g. `tools:<uuid>`) so every turn
            # of the same subagent keeps a stable agent_id while concurrent mode="fork"
            # siblings receive distinct IDs even with identical system prompts.
            stable_ns = ns.split("|", 1)[0]
            sig = hashlib.sha256(f"{stable_ns}|{system_prompt}".encode("utf-8")).hexdigest()[:8]
            agent_id = f"sub_{sig}"
        elif metadata.get("lc_agent_name") and metadata.get("lc_agent_name") != "main":
            agent_id = str(metadata["lc_agent_name"])
        else:
            agent_id = "root"

    wave_id = configurable.get("strata_wave_id")
    if wave_id is None and metadata.get("strata_wave_id"):
        wave_id = str(metadata["strata_wave_id"])

    raw_bps = configurable.get("strata_cache_breakpoints")
    explicit_bps = list(raw_bps) if raw_bps is not None else None

    pinned_tokens = int(configurable.get("strata_pinned_prefix_tokens") or 0)
    raw_wait = configurable.get("strata_tool_wait_ms")
    explicit_wait = float(raw_wait) if raw_wait is not None else None
    tier_tag = str(configurable.get("strata_tier_tag") or "")

    return str(agent_id), (str(wave_id) if wave_id is not None else None), explicit_bps, pinned_tokens, explicit_wait, tier_tag, configurable


def _extract_tool_names(tools: Sequence[Any] | None) -> tuple[str, ...]:
    if not tools:
        return ()
    names: list[str] = []
    for t in tools:
        if isinstance(t, BaseTool):
            names.append(t.name)
        elif isinstance(t, dict):
            fn = t.get("function")
            if isinstance(fn, dict) and "name" in fn:
                names.append(str(fn["name"]))
            elif "name" in t:
                names.append(str(t["name"]))
        elif callable(t):
            names.append(getattr(t, "__name__", t.__class__.__name__))
    return tuple(names)


class InstrumentedChatModel(BaseChatModel):
    """BaseChatModel wrapper that records exact canonical wire calls.

    Supports either:
    - a deterministic scripted ``policy(PolicyContext) -> AIMessage | str``, OR
    - a live ``delegate: BaseChatModel`` proxied transparently.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = "instrumented-strata-bench"
    recorder: WireTraceRecorder = Field(default_factory=WireTraceRecorder)
    policy: Callable[[PolicyContext], AIMessage | str] | None = None
    delegate: BaseChatModel | None = None
    default_tools: list[Any] = Field(default_factory=list)
    profile: dict[str, Any] | None = None
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    @property
    def _llm_type(self) -> str:
        return "instrumented-chat-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name, "recorder_label": self.recorder.label}

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
        """Bind tools while preserving the raw tool list for exact byte-0 wire recording."""
        bind_kwargs: dict[str, Any] = dict(kwargs)
        bind_kwargs["tools"] = list(tools)
        if tool_choice is not None:
            bind_kwargs["tool_choice"] = tool_choice
        return RunnableBinding(bound=self, kwargs=bind_kwargs)

    def invoke(
        self,
        input: Any,
        config: Any | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        token = _ACTIVE_CALL_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return super().invoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_CALL_CONFIG.reset(token)

    async def ainvoke(
        self,
        input: Any,
        config: Any | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        token = _ACTIVE_CALL_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return await super().ainvoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_CALL_CONFIG.reset(token)

    def _build_policy_context(
        self,
        messages: list[BaseMessage],
        tools: Sequence[Any] | None,
        run_manager: Any | None,
    ) -> tuple[PolicyContext, str, str, list[str], list[int | str] | None, int, float | None, str]:
        # Peek active call config (or ensure_config) first for explicit STRATA breakpoints.
        cfg = _ACTIVE_CALL_CONFIG.get()
        if cfg is None:
            cfg = ensure_config()
        raw_bps = (cfg.get("configurable") or {}).get("strata_cache_breakpoints")
        explicit_hint = list(raw_bps) if raw_bps is not None else None

        tools_json, sys_prompt, ser_msgs, bps = extract_wire_segments(
            messages,
            tools,
            explicit_breakpoints=explicit_hint,
        )
        agent_id, wave_id, explicit_bps, pinned_tokens, explicit_wait, tier_tag, configurable = (
            _resolve_call_metadata(messages, sys_prompt, run_manager)
        )
        if explicit_bps is not None:
            bps = explicit_bps

        tool_names = _extract_tool_names(tools)
        agent_call_idx = self.recorder.next_agent_call_index(agent_id)
        call_idx = len(self.recorder.calls)

        ctx = PolicyContext(
            call_index=call_idx,
            agent_id=agent_id,
            wave_id=wave_id,
            agent_call_index=agent_call_idx,
            messages=tuple(messages),
            tools=tuple(tools or ()),
            tool_names=tool_names,
            serialized_tools_json=tools_json,
            system_prompt=sys_prompt,
            serialized_messages=tuple(ser_msgs),
            cache_breakpoints=bps,
            configurable=configurable,
            model_name=self.model_name,
        )
        return ctx, tools_json, sys_prompt, ser_msgs, bps, pinned_tokens, explicit_wait, tier_tag

    def _finalize_record(
        self,
        ai_msg: AIMessage,
        ctx: PolicyContext,
        tools_json: str,
        sys_prompt: str,
        ser_msgs: list[str],
        bps: list[int | str] | None,
        pinned_tokens: int,
        explicit_wait: float | None,
        tier_tag: str,
        messages: list[BaseMessage],
    ) -> ChatResult:
        out_text = _serialize_output_text(ai_msg)
        ai_tc_names = tuple(str(tc.get("name", "")) for tc in (ai_msg.tool_calls or []))
        wait_override = explicit_wait
        if wait_override is None and self.recorder.ai_wait_fn is not None:
            wait_override = float(
                self.recorder.ai_wait_fn(ctx.agent_id, ctx.call_index, ai_msg)
            )
        self.recorder.record(
            serialized_tools_json=tools_json,
            system_prompt=sys_prompt,
            serialized_messages=ser_msgs,
            output_text=out_text,
            agent_id=ctx.agent_id,
            parallel_wave_id=ctx.wave_id,
            cache_breakpoints=bps,
            pinned_prefix_tokens=pinned_tokens,
            tool_names=ctx.tool_names,
            ai_tool_call_names=ai_tc_names,
            messages=messages,
            explicit_tool_wait_ms=wait_override,
            tier_tag=tier_tag,
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        if tools is None and self.default_tools:
            tools = self.default_tools

        ctx, tools_json, sys_prompt, ser_msgs, bps, pinned_tokens, explicit_wait, tier_tag = (
            self._build_policy_context(messages, tools, run_manager)
        )

        if self.delegate is not None:
            forward_kwargs = {k: v for k, v in kwargs.items() if k != "tools"}
            runnable: Any = self.delegate
            if tools:
                runnable = self.delegate.bind_tools(tools)
            resp = runnable.invoke(messages, **forward_kwargs)
            ai_msg = resp if isinstance(resp, AIMessage) else AIMessage(content=str(resp))
        elif self.policy is not None:
            raw = self.policy(ctx)
            ai_msg = raw if isinstance(raw, AIMessage) else AIMessage(content=str(raw))
        else:
            raise RuntimeError("InstrumentedChatModel requires either `policy` or `delegate`.")

        return self._finalize_record(
            ai_msg,
            ctx,
            tools_json,
            sys_prompt,
            ser_msgs,
            bps,
            pinned_tokens,
            explicit_wait,
            tier_tag,
            messages,
        )

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        if tools is None and self.default_tools:
            tools = self.default_tools

        ctx, tools_json, sys_prompt, ser_msgs, bps, pinned_tokens, explicit_wait, tier_tag = (
            self._build_policy_context(messages, tools, run_manager)
        )

        if self.delegate is not None:
            forward_kwargs = {k: v for k, v in kwargs.items() if k != "tools"}
            runnable: Any = self.delegate
            if tools:
                runnable = self.delegate.bind_tools(tools)
            resp = await runnable.ainvoke(messages, **forward_kwargs)
            ai_msg = resp if isinstance(resp, AIMessage) else AIMessage(content=str(resp))
        elif self.policy is not None:
            raw = self.policy(ctx)
            if asyncio.iscoroutine(raw):
                raw = await raw
            ai_msg = raw if isinstance(raw, AIMessage) else AIMessage(content=str(raw))
        else:
            raise RuntimeError("InstrumentedChatModel requires either `policy` or `delegate`.")

        return self._finalize_record(
            ai_msg,
            ctx,
            tools_json,
            sys_prompt,
            ser_msgs,
            bps,
            pinned_tokens,
            explicit_wait,
            tier_tag,
            messages,
        )
