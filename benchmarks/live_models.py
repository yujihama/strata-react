"""Live production LLM wrappers with dual server-telemetry and wire-physics tracing.

Supports:
1. Native Anthropic API via `LiveInstrumentedChatAnthropic(ChatAnthropic)` — subclasses
   `langchain_anthropic.ChatAnthropic` directly so `deepagents`'s
   `is_anthropic_chat_model(model)` returns `True` and `AnthropicPromptCachingMiddleware`
   executes natively.
2. OpenRouter API via `LiveOpenRouterChatModel(BaseChatModel)` — calls
   `https://openrouter.ai/api/v1/chat/completions` over `httpx` with full OpenAI-format
   tool-calling and server-billed usage/cost telemetry.

SECURITY: API keys are loaded strictly in memory from `os.environ` by default and are NEVER printed, logged, serialized, or persisted anywhere.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import os
import random
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableBinding
from langchain_core.runnables.config import ensure_config
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, PrivateAttr

from benchmarks.models import (
    WireTraceRecorder,
    _extract_tool_names,
    _serialize_output_text,
    _strip_cache_control,
    extract_wire_segments,
)
from strata_react.physics import (
    CachePhysicsEngine,
    ProviderProfile,
    TracePhysicsSummary,
    get_provider_profile,
)

DEFAULT_ANTHROPIC_ENV_PATH = None
DEFAULT_OPENROUTER_ENV_PATH = None
DEFAULT_OPENAI_ENV_PATH = None

# Transparently disclosed per-1M token pricing assumptions for native Anthropic API.
# (OpenRouter uses actual server-billed `usage["cost"]` returned on every response.)
ANTHROPIC_PRICING_PER_M: dict[str, dict[str, float]] = {
    "claude-sonnet-5-6": {
        "input": 3.00,
        "cache_write": 3.75,
        "cache_read": 0.30,
        "output": 15.00,
    },
    "claude-haiku-5-5": {
        "input": 1.00,
        "cache_write": 1.25,
        "cache_read": 0.10,
        "output": 5.00,
    },
}

# Official per-1M token pricing for direct OpenAI GPT-6 models.
OPENAI_DIRECT_PRICING_PER_M: dict[str, dict[str, float]] = {
    "gpt-6.2-sol": {
        "input": 2.00,
        "cache_write": 2.50,
        "cache_read": 0.10,
        "output": 10.00,
    },
    "gpt-6.1-terra": {
        "input": 1.00,
        "cache_write": 1.25,
        "cache_read": 0.05,
        "output": 5.00,
    },
    "gpt-6-luna": {
        "input": 0.10,
        "cache_write": 0.125,
        "cache_read": 0.01,
        "output": 0.50,
    },
}

GPT6_PROVIDER_PROFILES: dict[str, ProviderProfile] = {
    "openai_gpt6_2_sol": replace(
        get_provider_profile("openai_gpt4o_class"),
        name="openai_gpt6_2_sol",
        encoding_name="o200k_base",
        min_cache_tokens=1024,
        block_size=128,
        input_price_per_m=2.00,
        cache_write_price_per_m=2.50,
        cache_hit_price_per_m=0.10,
        output_price_per_m=10.00,
    ),
    "openai_gpt6_1_terra": replace(
        get_provider_profile("openai_gpt4o_class"),
        name="openai_gpt6_1_terra",
        encoding_name="o200k_base",
        min_cache_tokens=1024,
        block_size=128,
        input_price_per_m=1.00,
        cache_write_price_per_m=1.25,
        cache_hit_price_per_m=0.05,
        output_price_per_m=5.00,
    ),
    "openai_gpt6_luna": replace(
        get_provider_profile("openai_gpt4o_class"),
        name="openai_gpt6_luna",
        encoding_name="o200k_base",
        min_cache_tokens=1024,
        block_size=128,
        input_price_per_m=0.10,
        cache_write_price_per_m=0.125,
        cache_hit_price_per_m=0.01,
        output_price_per_m=0.50,
    ),
}

_ACTIVE_LIVE_CONFIG: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "_strata_live_active_config",
    default=None,
)


def load_api_key_in_memory(env_name: str, fallback_file: Path | None = None) -> str:
    """Load a single named API key into memory without printing or logging its value."""
    direct = os.environ.get(env_name)
    if direct and direct.strip():
        return direct.strip()
    if fallback_file is not None and fallback_file.is_file():
        for line in fallback_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            if k.strip() == env_name:
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError(f"Required credential {env_name!r} is not configured in env or fallback file.")


def _extract_plain_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" or "text" in item:
                    parts.append(str(item.get("text", "")))
                else:
                    cleaned, _ = _strip_cache_control(item)
                    parts.append(json.dumps(cleaned, sort_keys=True, ensure_ascii=False, default=str))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(content, dict):
        cleaned, _ = _strip_cache_control(content)
        if "text" in cleaned and len(cleaned) <= 2:
            return str(cleaned["text"])
        return json.dumps(cleaned, sort_keys=True, ensure_ascii=False, default=str)
    return str(content)


def _resolve_live_metadata(
    system_prompt: str,
    run_manager: Any | None,
) -> tuple[str, str | None, list[int | str] | None, int, str]:
    cfg = _ACTIVE_LIVE_CONFIG.get()
    if cfg is None:
        cfg = ensure_config()
    configurable = dict(cfg.get("configurable") or {})
    metadata = dict(cfg.get("metadata") or {})
    if run_manager is not None and getattr(run_manager, "metadata", None):
        for k, v in run_manager.metadata.items():
            metadata.setdefault(k, v)

    agent_id = configurable.get("strata_agent_id")
    if not agent_id:
        ns = str(configurable.get("langgraph_checkpoint_ns") or metadata.get("langgraph_checkpoint_ns") or "")
        if "subagent" in ns.lower() or "tools:" in ns.lower():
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
    pinned = int(configurable.get("strata_pinned_prefix_tokens") or 0)
    tier_tag = str(configurable.get("strata_tier_tag") or "")
    return str(agent_id), (str(wave_id) if wave_id is not None else None), explicit_bps, pinned, tier_tag


def _resolve_max_output_tokens(default_cap: int) -> tuple[int, int | None]:
    """Read optional per-call `strata_max_output_tokens` cap from active RunnableConfig."""
    cfg = _ACTIVE_LIVE_CONFIG.get()
    if cfg is None:
        cfg = ensure_config()
    raw = (cfg.get("configurable") or {}).get("strata_max_output_tokens")
    if raw is None:
        return default_cap, None
    try:
        cap = int(raw)
    except (TypeError, ValueError):
        return default_cap, None
    if cap <= 0:
        return default_cap, None
    return min(default_cap, cap), cap


def _compute_anthropic_cost(
    model_name: str,
    uncached_input: int,
    cache_write: int,
    cache_read: int,
    output_tokens: int,
) -> float:
    rates = ANTHROPIC_PRICING_PER_M.get(model_name, ANTHROPIC_PRICING_PER_M["claude-sonnet-5-6"])
    return (
        uncached_input * rates["input"]
        + cache_write * rates["cache_write"]
        + cache_read * rates["cache_read"]
        + output_tokens * rates["output"]
    ) / 1_000_000.0


def _compute_openai_direct_cost(
    model_name: str,
    uncached_input: int,
    cache_write: int,
    cache_read: int,
    output_tokens: int,
) -> float:
    rates = OPENAI_DIRECT_PRICING_PER_M.get(model_name, OPENAI_DIRECT_PRICING_PER_M["gpt-6.1-terra"])
    return (
        uncached_input * rates["input"]
        + cache_write * rates["cache_write"]
        + cache_read * rates["cache_read"]
        + output_tokens * rates["output"]
    ) / 1_000_000.0


def _sanitize_error_text(text: str) -> str:
    """Redact any accidental bearer/key-like substrings before storing errors."""
    out = text
    for prefix in ("sk-ant-", "sk-or-", "sk-"):
        while prefix in out:
            idx = out.find(prefix)
            end = idx + len(prefix)
            while end < len(out) and (out[end].isalnum() or out[end] in "-_"):
                end += 1
            out = out[:idx] + f"{prefix}<REDACTED>" + out[end:]
    return out[:400]


@dataclass(frozen=True)
class LiveServerCallRecord:
    """Exact real server-reported usage and timing for a single LLM API call."""

    call_index: int
    provider: str
    model_name: str
    agent_id: str
    parallel_wave_id: str | None
    tier_tag: str
    uncached_input_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    total_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    server_cache_hit_rate: float
    cost_usd: float
    wall_ms: float
    start_offset_ms: float
    end_offset_ms: float
    tool_names_bound: tuple[str, ...]
    tool_schema_bytes: int
    emitted_tool_calls: tuple[str, ...]
    raw_tool_bytes_in_messages: int
    stop_reason: str = ""
    cache_creation_5m: int = 0
    cache_creation_1h: int = 0
    has_explicit_cache_control: bool = False
    cost_source: str = "pricing_table"
    max_output_tokens_cap: int | None = None
    response_id: str = ""


@dataclass
class LiveTraceRecorder:
    """Thread-safe dual recorder: real server telemetry + wire-level CachePhysicsEngine."""

    label: str
    provider: str
    model_name: str
    physics_profile_name: str = "anthropic_sonnet"
    wire_recorder: WireTraceRecorder = field(default_factory=lambda: WireTraceRecorder("live"))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _calls: list[LiveServerCallRecord] = field(default_factory=list, repr=False)
    _t0_perf: float = field(default_factory=time.perf_counter, repr=False)

    def reset(self) -> None:
        with self._lock:
            self._calls.clear()
            self._t0_perf = time.perf_counter()
        self.wire_recorder.reset()

    def clock_ms(self) -> float:
        return (time.perf_counter() - self._t0_perf) * 1000.0

    def record(
        self,
        *,
        agent_id: str,
        parallel_wave_id: str | None,
        tier_tag: str,
        uncached_input_tokens: int,
        cache_write_tokens: int,
        cache_read_tokens: int,
        output_tokens: int,
        reasoning_tokens: int,
        cost_usd: float,
        start_offset_ms: float,
        end_offset_ms: float,
        serialized_tools_json: str,
        system_prompt: str,
        serialized_messages: list[str],
        output_text: str,
        cache_breakpoints: list[int | str] | None,
        pinned_prefix_tokens: int,
        tool_names_bound: tuple[str, ...],
        emitted_tool_calls: tuple[str, ...],
        messages: Sequence[BaseMessage],
        stop_reason: str = "",
        cache_creation_5m: int = 0,
        cache_creation_1h: int = 0,
        has_explicit_cache_control: bool = False,
        cost_source: str = "pricing_table",
        max_output_tokens_cap: int | None = None,
        model_name: str | None = None,
        response_id: str = "",
    ) -> LiveServerCallRecord:
        total_in = uncached_input_tokens + cache_write_tokens + cache_read_tokens
        hit_rate = (cache_read_tokens / total_in) if total_in > 0 else 0.0
        raw_tool_bytes = sum(
            len(_extract_plain_text(m.content).encode("utf-8", errors="replace"))
            for m in messages
            if isinstance(m, ToolMessage)
        )
        self.wire_recorder.record(
            serialized_tools_json=serialized_tools_json,
            system_prompt=system_prompt,
            serialized_messages=serialized_messages,
            output_text=output_text,
            agent_id=agent_id,
            parallel_wave_id=parallel_wave_id,
            cache_breakpoints=cache_breakpoints,
            pinned_prefix_tokens=pinned_prefix_tokens,
            tool_names=tool_names_bound,
            ai_tool_call_names=emitted_tool_calls,
            messages=messages,
            explicit_tool_wait_ms=0.0,
            tier_tag=tier_tag,
        )
        with self._lock:
            idx = len(self._calls)
            rec = LiveServerCallRecord(
                call_index=idx,
                provider=self.provider,
                model_name=str(model_name or self.model_name),
                agent_id=agent_id,
                parallel_wave_id=parallel_wave_id,
                tier_tag=tier_tag,
                uncached_input_tokens=uncached_input_tokens,
                cache_write_tokens=cache_write_tokens,
                cache_read_tokens=cache_read_tokens,
                total_input_tokens=total_in,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                server_cache_hit_rate=hit_rate,
                cost_usd=cost_usd,
                wall_ms=max(0.0, end_offset_ms - start_offset_ms),
                start_offset_ms=start_offset_ms,
                end_offset_ms=end_offset_ms,
                tool_names_bound=tool_names_bound,
                tool_schema_bytes=len(serialized_tools_json),
                emitted_tool_calls=emitted_tool_calls,
                raw_tool_bytes_in_messages=raw_tool_bytes,
                stop_reason=stop_reason,
                cache_creation_5m=cache_creation_5m,
                cache_creation_1h=cache_creation_1h,
                has_explicit_cache_control=has_explicit_cache_control,
                cost_source=cost_source,
                max_output_tokens_cap=max_output_tokens_cap,
                response_id=str(response_id or ""),
            )
            self._calls.append(rec)
            return rec

    @property
    def calls(self) -> tuple[LiveServerCallRecord, ...]:
        with self._lock:
            return tuple(self._calls)

    def simulate_physics(self) -> TracePhysicsSummary:
        target: ProviderProfile | str = GPT6_PROVIDER_PROFILES.get(
            self.physics_profile_name,
            self.physics_profile_name,
        )
        return CachePhysicsEngine(
            target,
            strict_breakpoints=False,
        ).simulate_trace(self.wire_recorder.invocations)

    def aggregate(self) -> dict[str, Any]:
        calls = self.calls
        total_in = sum(c.total_input_tokens for c in calls)
        total_read = sum(c.cache_read_tokens for c in calls)
        total_write = sum(c.cache_write_tokens for c in calls)
        total_unc = sum(c.uncached_input_tokens for c in calls)
        total_out = sum(c.output_tokens for c in calls)
        total_reason = sum(c.reasoning_tokens for c in calls)
        total_cost = sum(c.cost_usd for c in calls)
        summed_wall = sum(c.wall_ms for c in calls)

        wave_max: dict[str, float] = {}
        seq_wall = 0.0
        for c in calls:
            if c.parallel_wave_id is None:
                seq_wall += c.wall_ms
            else:
                wave_max[c.parallel_wave_id] = max(wave_max.get(c.parallel_wave_id, 0.0), c.wall_ms)
        crit_wall = seq_wall + sum(wave_max.values())

        phys = self.simulate_physics()
        return {
            "call_count": len(calls),
            "models_used": sorted({c.model_name for c in calls}),
            "total_input_tokens": total_in,
            "cache_read_tokens": total_read,
            "cache_write_tokens": total_write,
            "uncached_input_tokens": total_unc,
            "output_tokens": total_out,
            "reasoning_tokens": total_reason,
            "server_cache_hit_rate": round((total_read / total_in) if total_in > 0 else 0.0, 6),
            "cost_usd": round(total_cost, 6),
            "cost_source": calls[0].cost_source if calls else "none",
            "summed_llm_wall_ms": round(summed_wall, 2),
            "critical_path_llm_wall_ms": round(crit_wall, 2),
            "tool_schema_bytes_first": calls[0].tool_schema_bytes if calls else 0,
            "tool_schema_bytes_last": calls[-1].tool_schema_bytes if calls else 0,
            "per_turn_server_cache_hits": [round(c.server_cache_hit_rate, 6) for c in calls],
            "physics_prediction": {
                "profile": phys.provider_name,
                "total_input_tokens": phys.total_input_tokens,
                "cache_hit_tokens": phys.cache_hit_tokens,
                "cache_write_tokens": phys.cache_write_tokens,
                "uncached_input_tokens": phys.uncached_input_tokens,
                "output_tokens": phys.output_tokens,
                "cache_hit_rate": round(phys.cache_hit_rate, 6),
                "total_cost_usd": round(phys.total_cost_usd, 6),
                "per_turn_cache_hits": [round(x, 6) for x in phys.per_turn_cache_hit_rates],
                "used_fallback_tokenizer": phys.used_fallback_tokenizer,
            },
            "delta_server_minus_physics": {
                "cache_hit_rate": round(
                    ((total_read / total_in) if total_in > 0 else 0.0) - phys.cache_hit_rate,
                    6,
                ),
                "cache_read_tokens": total_read - phys.cache_hit_tokens,
                "total_input_tokens": total_in - phys.total_input_tokens,
            },
            "calls": [
                {
                    "idx": c.call_index,
                    "model_name": c.model_name,
                    "response_id": c.response_id,
                    "agent_id": c.agent_id,
                    "wave_id": c.parallel_wave_id,
                    "tier_tag": c.tier_tag,
                    "uncached_in": c.uncached_input_tokens,
                    "cache_write": c.cache_write_tokens,
                    "cache_read": c.cache_read_tokens,
                    "total_in": c.total_input_tokens,
                    "out": c.output_tokens,
                    "reasoning": c.reasoning_tokens,
                    "hit_rate": round(c.server_cache_hit_rate, 6),
                    "cost_usd": round(c.cost_usd, 6),
                    "wall_ms": round(c.wall_ms, 2),
                    "start_ms": round(c.start_offset_ms, 2),
                    "end_ms": round(c.end_offset_ms, 2),
                    "tool_count": len(c.tool_names_bound),
                    "tool_schema_bytes": c.tool_schema_bytes,
                    "emitted_tool_calls": list(c.emitted_tool_calls),
                    "stop_reason": c.stop_reason,
                    "cache_creation_5m": c.cache_creation_5m,
                    "cache_creation_1h": c.cache_creation_1h,
                    "explicit_cc": c.has_explicit_cache_control,
                    "max_out_cap": c.max_output_tokens_cap,
                }
                for c in calls
            ],
        }


# ---------------------------------------------------------------------------
# 1. Native Anthropic ChatAnthropic subclass
# ---------------------------------------------------------------------------

def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if any(code in msg for code in ("429", "529", "502", "503", "overloaded", "rate_limit", "rate limit", "timeout")):
        return True
    status = getattr(exc, "status_code", None)
    if status in {429, 500, 502, 503, 529}:
        return True
    return False


class LiveInstrumentedChatAnthropic(ChatAnthropic):
    """Real `ChatAnthropic` subclass preserving native `AnthropicPromptCachingMiddleware`."""

    _recorder: LiveTraceRecorder = PrivateAttr()
    _enable_top_level_cache_control: bool = PrivateAttr(default=False)
    _drop_bound_thinking: bool = PrivateAttr(default=False)

    def __init__(
        self,
        *,
        model: str = "claude-sonnet-5-6",
        recorder: LiveTraceRecorder,
        api_key: str | None = None,
        max_tokens: int = 4096,
        timeout: float = 120.0,
        max_retries: int = 3,
        enable_top_level_cache_control: bool = False,
        drop_bound_thinking: bool = False,
        **kwargs: Any,
    ) -> None:
        # IMPORTANT: Do NOT pass `temperature` — claude-sonnet-5-6 and claude-haiku-5-5 reject it.
        if "temperature" in kwargs:
            kwargs.pop("temperature")
        key = api_key or load_api_key_in_memory("ANTHROPIC_API_KEY", DEFAULT_ANTHROPIC_ENV_PATH)
        super().__init__(
            model=model,
            anthropic_api_key=key,
            max_tokens=max_tokens,
            default_request_timeout=timeout,
            max_retries=max_retries,
            **kwargs,
        )
        self._recorder = recorder
        self._enable_top_level_cache_control = enable_top_level_cache_control
        self._drop_bound_thinking = drop_bound_thinking

    @property
    def recorder(self) -> LiveTraceRecorder:
        return self._recorder

    def invoke(
        self,
        input: Any,
        config: Any | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        token = _ACTIVE_LIVE_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return super().invoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_LIVE_CONFIG.reset(token)

    async def ainvoke(
        self,
        input: Any,
        config: Any | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        token = _ACTIVE_LIVE_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return await super().ainvoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_LIVE_CONFIG.reset(token)

    def _record_result(
        self,
        result: ChatResult,
        messages: list[BaseMessage],
        tools: Sequence[Any] | None,
        start_ms: float,
        end_ms: float,
        run_manager: Any | None,
        call_kwargs: dict[str, Any],
    ) -> None:
        ai_msg = result.generations[0].message
        if not isinstance(ai_msg, AIMessage):
            return
        # `BaseChatModel.generate` merges `result.llm_output` into `ai_msg.response_metadata`
        # AFTER `_generate` returns, so read `result.llm_output` first!
        llm_out = result.llm_output or {}
        meta = {**llm_out, **(ai_msg.response_metadata or {})}
        usage = meta.get("usage") or llm_out.get("usage") or {}
        uncached_in = int(usage.get("input_tokens") or 0)
        cache_write = int(usage.get("cache_creation_input_tokens") or 0)
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        out_details = usage.get("output_tokens_details") or {}
        thinking_tokens = int(out_details.get("thinking_tokens") or 0)
        cc_breakdown = usage.get("cache_creation") or {}
        cc_5m = int(cc_breakdown.get("ephemeral_5m_input_tokens") or 0)
        cc_1h = int(cc_breakdown.get("ephemeral_1h_input_tokens") or 0)

        cfg = _ACTIVE_LIVE_CONFIG.get() or ensure_config()
        explicit_hint = (cfg.get("configurable") or {}).get("strata_cache_breakpoints")
        tools_json, sys_prompt, ser_msgs, bps = extract_wire_segments(
            messages,
            tools,
            explicit_breakpoints=list(explicit_hint) if explicit_hint is not None else None,
        )
        agent_id, wave_id, explicit_bps, pinned, tier_tag = _resolve_live_metadata(sys_prompt, run_manager)
        if explicit_bps is not None:
            bps = explicit_bps

        has_cc = bool(call_kwargs.get("cache_control")) or bool(bps)
        cost = _compute_anthropic_cost(self.model, uncached_in, cache_write, cache_read, output_tokens)
        out_text = _serialize_output_text(ai_msg)
        emitted_tcs = tuple(str(tc.get("name", "")) for tc in (ai_msg.tool_calls or []))
        _, cap_override = _resolve_max_output_tokens(self.max_tokens)
        self._recorder.record(
            agent_id=agent_id,
            parallel_wave_id=wave_id,
            tier_tag=tier_tag,
            uncached_input_tokens=uncached_in,
            cache_write_tokens=cache_write,
            cache_read_tokens=cache_read,
            output_tokens=output_tokens,
            reasoning_tokens=thinking_tokens,
            cost_usd=cost,
            start_offset_ms=start_ms,
            end_offset_ms=end_ms,
            serialized_tools_json=tools_json,
            system_prompt=sys_prompt,
            serialized_messages=ser_msgs,
            output_text=out_text,
            cache_breakpoints=bps,
            pinned_prefix_tokens=pinned,
            tool_names_bound=_extract_tool_names(tools),
            emitted_tool_calls=emitted_tcs,
            messages=messages,
            stop_reason=str(meta.get("stop_reason") or ""),
            cache_creation_5m=cc_5m,
            cache_creation_1h=cc_1h,
            has_explicit_cache_control=has_cc,
            cost_source="anthropic_pricing_table",
            max_output_tokens_cap=cap_override,
            model_name=str(meta.get("model_name") or meta.get("model") or self.model),
            response_id=str(meta.get("id") or ""),
        )

    def _prepare_messages(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Strip prefix-bound Anthropic `thinking` blocks when Epoch Fold rewrites earlier Tier 2."""
        if not self._drop_bound_thinking:
            return messages
        cleaned: list[BaseMessage] = []
        for msg in messages:
            if isinstance(msg, AIMessage) and isinstance(msg.content, list):
                filtered = [
                    b for b in msg.content
                    if not (isinstance(b, dict) and b.get("type") in {"thinking", "redacted_thinking"})
                ]
                if len(filtered) != len(msg.content):
                    msg = msg.model_copy(update={"content": filtered})
            cleaned.append(msg)
        return cleaned

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._enable_top_level_cache_control and "cache_control" not in kwargs:
            kwargs = {**kwargs, "cache_control": {"type": "ephemeral"}}
        eff_max, cap_override = _resolve_max_output_tokens(self.max_tokens)
        if cap_override is not None:
            kwargs = {**kwargs, "max_tokens": eff_max}
        send_msgs = self._prepare_messages(messages)
        tools = kwargs.get("tools")
        last_exc: Exception | None = None
        for attempt in range(4):
            start_ms = self._recorder.clock_ms()
            try:
                result = super()._generate(send_msgs, stop=stop, run_manager=run_manager, **kwargs)
                end_ms = self._recorder.clock_ms()
                self._record_result(result, send_msgs, tools, start_ms, end_ms, run_manager, kwargs)
                return result
            except Exception as exc:
                last_exc = exc
                if attempt >= 3 or not _is_retryable_error(exc):
                    raise
                time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
        raise last_exc  # type: ignore[misc]

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._enable_top_level_cache_control and "cache_control" not in kwargs:
            kwargs = {**kwargs, "cache_control": {"type": "ephemeral"}}
        eff_max, cap_override = _resolve_max_output_tokens(self.max_tokens)
        if cap_override is not None:
            kwargs = {**kwargs, "max_tokens": eff_max}
        send_msgs = self._prepare_messages(messages)
        tools = kwargs.get("tools")
        last_exc: Exception | None = None
        for attempt in range(4):
            start_ms = self._recorder.clock_ms()
            try:
                result = await super()._agenerate(send_msgs, stop=stop, run_manager=run_manager, **kwargs)
                end_ms = self._recorder.clock_ms()
                self._record_result(result, send_msgs, tools, start_ms, end_ms, run_manager, kwargs)
                return result
            except Exception as exc:
                last_exc = exc
                if attempt >= 3 or not _is_retryable_error(exc):
                    raise
                await asyncio.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
        raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 2. OpenRouter ChatCompletions BaseChatModel wrapper
# ---------------------------------------------------------------------------

def _to_openrouter_messages(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            payload.append({"role": "system", "content": _extract_plain_text(msg.content)})
        elif isinstance(msg, HumanMessage):
            payload.append({"role": "user", "content": _extract_plain_text(msg.content)})
        elif isinstance(msg, AIMessage):
            entry: dict[str, Any] = {"role": "assistant"}
            txt = _extract_plain_text(msg.content)
            if msg.tool_calls:
                entry["content"] = txt if txt else None
                entry["tool_calls"] = [
                    {
                        "id": str(tc.get("id") or f"call_{i}"),
                        "type": "function",
                        "function": {
                            "name": str(tc["name"]),
                            "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                        },
                    }
                    for i, tc in enumerate(msg.tool_calls)
                ]
            else:
                entry["content"] = txt
            payload.append(entry)
        elif isinstance(msg, ToolMessage):
            payload.append(
                {
                    "role": "tool",
                    "tool_call_id": str(msg.tool_call_id or "call_0"),
                    "content": _extract_plain_text(msg.content),
                }
            )
        else:
            payload.append({"role": "user", "content": _extract_plain_text(msg.content)})
    return payload


def _to_openrouter_tools(tools: Sequence[Any] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, dict):
            cleaned, _ = _strip_cache_control(tool)
            if "type" in cleaned and "function" in cleaned:
                converted.append(cleaned)
            else:
                converted.append({"type": "function", "function": cleaned})
        elif isinstance(tool, BaseTool):
            schema, _ = _strip_cache_control(convert_to_openai_tool(tool))
            converted.append(schema)
        elif callable(tool):
            schema, _ = _strip_cache_control(convert_to_openai_tool(tool))
            converted.append(schema)
        else:
            schema, _ = _strip_cache_control(convert_to_openai_tool(tool))
            converted.append(schema)
    return converted


def _parse_openrouter_response(data: dict[str, Any]) -> tuple[AIMessage, dict[str, Any]]:
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content")
    text = content if isinstance(content, str) else ("" if content is None else str(content))
    raw_tcs = message.get("tool_calls") or []
    tool_calls: list[dict[str, Any]] = []
    for i, tc in enumerate(raw_tcs):
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed = json.loads(raw_args)
                args = parsed if isinstance(parsed, dict) else {"value": parsed}
            except json.JSONDecodeError:
                args = {"_raw_malformed_json": raw_args}
        else:
            args = {}
        tool_calls.append(
            {
                "id": str(tc.get("id") or f"call_{i}"),
                "name": str(fn.get("name") or ""),
                "args": args,
            }
        )

    usage = data.get("usage") or {}
    p_details = usage.get("prompt_tokens_details") or {}
    c_details = usage.get("completion_tokens_details") or {}
    finish = str(choice.get("finish_reason") or "")
    ai_msg = AIMessage(
        content=text,
        tool_calls=tool_calls,
        response_metadata={
            "model_name": data.get("model", ""),
            "response_id": data.get("id", ""),
            "stop_reason": finish,
            "usage": usage,
        },
    )
    meta = {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "cached_tokens": int(p_details.get("cached_tokens") or 0),
        "cache_write_tokens": int(p_details.get("cache_write_tokens") or 0),
        "reasoning_tokens": int(c_details.get("reasoning_tokens") or 0),
        "cost_usd": float(usage.get("cost") or 0.0),
        "stop_reason": finish,
        "model_name": str(data.get("model") or ""),
        "response_id": str(data.get("id") or ""),
    }
    return ai_msg, meta


class LiveOpenRouterChatModel(BaseChatModel):
    """Real OpenRouter Chat Completions client wrapped as a LangChain BaseChatModel."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = "openai/gpt-4.1-mini"
    max_tokens: int = 4096
    timeout_s: float = 120.0
    max_retries: int = 4
    base_url: str = "https://openrouter.ai/api/v1/chat/completions"

    _api_key: str = PrivateAttr()
    _recorder: LiveTraceRecorder = PrivateAttr()

    def __init__(
        self,
        *,
        model_name: str,
        recorder: LiveTraceRecorder,
        api_key: str | None = None,
        max_tokens: int = 4096,
        timeout_s: float = 120.0,
        max_retries: int = 4,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            max_retries=max_retries,
            **kwargs,
        )
        self._api_key = api_key or load_api_key_in_memory("OPENROUTER_API_KEY", DEFAULT_OPENROUTER_ENV_PATH)
        self._recorder = recorder

    @property
    def _llm_type(self) -> str:
        return "live-openrouter-chat-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name, "max_tokens": self.max_tokens}

    @property
    def recorder(self) -> LiveTraceRecorder:
        return self._recorder

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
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
        token = _ACTIVE_LIVE_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return super().invoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_LIVE_CONFIG.reset(token)

    async def ainvoke(
        self,
        input: Any,
        config: Any | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        token = _ACTIVE_LIVE_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return await super().ainvoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_LIVE_CONFIG.reset(token)

    def _build_payload(
        self,
        messages: list[BaseMessage],
        tools: Sequence[Any] | None,
        stop: list[str] | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        eff_max, _ = _resolve_max_output_tokens(self.max_tokens)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": _to_openrouter_messages(messages),
            "max_tokens": eff_max,
        }
        or_tools = _to_openrouter_tools(tools)
        if or_tools:
            payload["tools"] = or_tools
        if stop:
            payload["stop"] = stop
        if "tool_choice" in kwargs and kwargs["tool_choice"] is not None:
            payload["tool_choice"] = kwargs["tool_choice"]
        return payload

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://strata-react.local",
            "X-Title": "STRATA-ReAct-Live-Benchmark",
        }

    def _record_openrouter(
        self,
        ai_msg: AIMessage,
        meta: dict[str, Any],
        messages: list[BaseMessage],
        tools: Sequence[Any] | None,
        start_ms: float,
        end_ms: float,
        run_manager: Any | None,
    ) -> None:
        prompt_tok = meta["prompt_tokens"]
        cached = meta["cached_tokens"]
        c_write = meta["cache_write_tokens"]
        uncached = max(0, prompt_tok - cached - c_write)
        cfg = _ACTIVE_LIVE_CONFIG.get() or ensure_config()
        explicit_hint = (cfg.get("configurable") or {}).get("strata_cache_breakpoints")
        tools_json, sys_prompt, ser_msgs, bps = extract_wire_segments(
            messages,
            tools,
            explicit_breakpoints=list(explicit_hint) if explicit_hint is not None else None,
        )
        agent_id, wave_id, explicit_bps, pinned, tier_tag = _resolve_live_metadata(sys_prompt, run_manager)
        if explicit_bps is not None:
            bps = explicit_bps
        out_text = _serialize_output_text(ai_msg)
        emitted_tcs = tuple(str(tc.get("name", "")) for tc in (ai_msg.tool_calls or []))
        _, cap_override = _resolve_max_output_tokens(self.max_tokens)
        self._recorder.record(
            agent_id=agent_id,
            parallel_wave_id=wave_id,
            tier_tag=tier_tag,
            uncached_input_tokens=uncached,
            cache_write_tokens=c_write,
            cache_read_tokens=cached,
            output_tokens=meta["completion_tokens"],
            reasoning_tokens=meta["reasoning_tokens"],
            cost_usd=meta["cost_usd"],
            start_offset_ms=start_ms,
            end_offset_ms=end_ms,
            serialized_tools_json=tools_json,
            system_prompt=sys_prompt,
            serialized_messages=ser_msgs,
            output_text=out_text,
            cache_breakpoints=bps,
            pinned_prefix_tokens=pinned,
            tool_names_bound=_extract_tool_names(tools),
            emitted_tool_calls=emitted_tcs,
            messages=messages,
            stop_reason=meta["stop_reason"],
            cost_source="openrouter_billed",
            max_output_tokens_cap=cap_override,
            model_name=str(meta.get("model_name") or self.model_name),
            response_id=str(meta.get("response_id") or ""),
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        payload = self._build_payload(messages, tools, stop, kwargs)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            start_ms = self._recorder.clock_ms()
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(self.base_url, headers=self._headers(), json=payload)
                if resp.status_code in {429, 500, 502, 503, 529} and attempt < self.max_retries - 1:
                    time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"OpenRouter HTTP {resp.status_code} ({self.model_name}): {_sanitize_error_text(resp.text)}"
                    )
                end_ms = self._recorder.clock_ms()
                ai_msg, meta = _parse_openrouter_response(resp.json())
                self._record_openrouter(ai_msg, meta, messages, tools, start_ms, end_ms, run_manager)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_err = exc
                if attempt >= self.max_retries - 1:
                    raise
                time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
        raise last_err  # type: ignore[misc]

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        payload = self._build_payload(messages, tools, stop, kwargs)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            start_ms = self._recorder.clock_ms()
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.post(self.base_url, headers=self._headers(), json=payload)
                if resp.status_code in {429, 500, 502, 503, 529} and attempt < self.max_retries - 1:
                    await asyncio.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"OpenRouter HTTP {resp.status_code} ({self.model_name}): {_sanitize_error_text(resp.text)}"
                    )
                end_ms = self._recorder.clock_ms()
                ai_msg, meta = _parse_openrouter_response(resp.json())
                self._record_openrouter(ai_msg, meta, messages, tools, start_ms, end_ms, run_manager)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_err = exc
                if attempt >= self.max_retries - 1:
                    raise
                await asyncio.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
        raise last_err  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 4. Direct OpenAI GPT-6 Responses API (`/v1/responses`) BaseChatModel wrapper
# ---------------------------------------------------------------------------

def _to_responses_input(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain messages into OpenAI `/v1/responses` input items."""
    items: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            items.append({"role": "system", "content": _extract_plain_text(msg.content)})
        elif isinstance(msg, HumanMessage):
            items.append({"role": "user", "content": _extract_plain_text(msg.content)})
        elif isinstance(msg, AIMessage):
            txt = _extract_plain_text(msg.content)
            if txt:
                items.append({"role": "assistant", "content": txt})
            for i, tc in enumerate(msg.tool_calls or []):
                items.append(
                    {
                        "type": "function_call",
                        "call_id": str(tc.get("id") or f"call_{i}"),
                        "name": str(tc["name"]),
                        "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                    }
                )
        elif isinstance(msg, ToolMessage):
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": str(msg.tool_call_id or "call_0"),
                    "output": _extract_plain_text(msg.content),
                }
            )
        else:
            items.append({"role": "user", "content": _extract_plain_text(msg.content)})
    return items


def _to_responses_tools(tools: Sequence[Any] | None) -> list[dict[str, Any]] | None:
    """Convert LangChain tools into flat `/v1/responses` function tool schemas."""
    oa_tools = _to_openrouter_tools(tools)
    if not oa_tools:
        return None
    flat: list[dict[str, Any]] = []
    for t in oa_tools:
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        entry: dict[str, Any] = {
            "type": "function",
            "name": str(fn.get("name") or ""),
            "description": str(fn.get("description") or ""),
            "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
        }
        flat.append(entry)
    return flat


def _parse_responses_output(data: dict[str, Any]) -> tuple[AIMessage, dict[str, Any]]:
    """Parse OpenAI `/v1/responses` output items and token/reasoning usage."""
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for idx, item in enumerate(data.get("output") or []):
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "message":
            for part in item.get("content") or []:
                if isinstance(part, str):
                    text_parts.append(part)
                elif isinstance(part, dict) and (
                    part.get("type") in {"output_text", "text"} or "text" in part
                ):
                    text_parts.append(str(part.get("text") or ""))
        elif itype == "function_call":
            raw_args = item.get("arguments")
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed = json.loads(raw_args)
                    args = parsed if isinstance(parsed, dict) else {"value": parsed}
                except json.JSONDecodeError:
                    args = {"_raw_malformed_json": raw_args}
            else:
                args = {}
            tool_calls.append(
                {
                    "id": str(item.get("call_id") or item.get("id") or f"call_{idx}"),
                    "name": str(item.get("name") or ""),
                    "args": args,
                }
            )

    usage = data.get("usage") or {}
    in_details = usage.get("input_tokens_details") or {}
    out_details = usage.get("output_tokens_details") or {}
    status = str(data.get("status") or "")
    ai_msg = AIMessage(
        content="\n".join(p for p in text_parts if p),
        tool_calls=tool_calls,
        response_metadata={
            "model_name": data.get("model", ""),
            "response_id": data.get("id", ""),
            "stop_reason": status,
            "usage": usage,
        },
    )
    meta = {
        "prompt_tokens": int(usage.get("input_tokens") or 0),
        "completion_tokens": int(usage.get("output_tokens") or 0),
        "cached_tokens": int(in_details.get("cached_tokens") or 0),
        "cache_write_tokens": int(in_details.get("cache_write_tokens") or 0),
        "reasoning_tokens": int(out_details.get("reasoning_tokens") or 0),
        "stop_reason": status,
        "model_name": str(data.get("model") or ""),
        "response_id": str(data.get("id") or ""),
    }
    return ai_msg, meta


class LiveDirectOpenAIResponsesChatModel(BaseChatModel):
    """Direct OpenAI Responses API (`/v1/responses`) client for GPT-6 reasoning + tools."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = "gpt-6.1-terra"
    max_output_tokens: int = 4096
    reasoning_effort: str = "low"
    timeout_s: float = 120.0
    max_retries: int = 4
    prompt_cache_key: str | None = None
    base_url: str = "https://api.openai.com/v1/responses"

    _api_key: str = PrivateAttr()
    _recorder: LiveTraceRecorder = PrivateAttr()

    def __init__(
        self,
        *,
        model_name: str = "gpt-6.1-terra",
        recorder: LiveTraceRecorder,
        api_key: str | None = None,
        max_output_tokens: int = 4096,
        reasoning_effort: str = "low",
        prompt_cache_key: str | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 4,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("temperature", None)
        kwargs.pop("max_tokens", None)
        super().__init__(
            model_name=model_name,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            prompt_cache_key=prompt_cache_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            **kwargs,
        )
        self._api_key = api_key or load_api_key_in_memory("OPENAI_API_KEY", DEFAULT_OPENAI_ENV_PATH)
        self._recorder = recorder

    @property
    def _llm_type(self) -> str:
        return "live-direct-openai-responses-chat-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "max_output_tokens": self.max_output_tokens,
            "reasoning_effort": self.reasoning_effort,
        }

    @property
    def recorder(self) -> LiveTraceRecorder:
        return self._recorder

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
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
        token = _ACTIVE_LIVE_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return super().invoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_LIVE_CONFIG.reset(token)

    async def ainvoke(
        self,
        input: Any,
        config: Any | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        token = _ACTIVE_LIVE_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return await super().ainvoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_LIVE_CONFIG.reset(token)

    def _build_payload(
        self,
        messages: list[BaseMessage],
        tools: Sequence[Any] | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        eff_max, _ = _resolve_max_output_tokens(self.max_output_tokens)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": _to_responses_input(messages),
            "reasoning": {"effort": self.reasoning_effort},
            "max_output_tokens": eff_max,
        }
        cfg = _ACTIVE_LIVE_CONFIG.get()
        if cfg is None:
            cfg = ensure_config()
        cache_key = (cfg.get("configurable") or {}).get("strata_prompt_cache_key") or self.prompt_cache_key
        if isinstance(cache_key, str) and cache_key.strip():
            payload["prompt_cache_key"] = cache_key.strip()
        rsp_tools = _to_responses_tools(tools)
        if rsp_tools:
            payload["tools"] = rsp_tools
        if "tool_choice" in kwargs and kwargs["tool_choice"] is not None:
            payload["tool_choice"] = kwargs["tool_choice"]
        return payload

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _record_responses(
        self,
        ai_msg: AIMessage,
        meta: dict[str, Any],
        messages: list[BaseMessage],
        tools: Sequence[Any] | None,
        start_ms: float,
        end_ms: float,
        run_manager: Any | None,
    ) -> None:
        prompt_tok = meta["prompt_tokens"]
        cached = meta["cached_tokens"]
        c_write = meta["cache_write_tokens"]
        uncached = max(0, prompt_tok - cached - c_write)
        cost = _compute_openai_direct_cost(
            self.model_name,
            uncached,
            c_write,
            cached,
            meta["completion_tokens"],
        )
        cfg = _ACTIVE_LIVE_CONFIG.get() or ensure_config()
        explicit_hint = (cfg.get("configurable") or {}).get("strata_cache_breakpoints")
        tools_json, sys_prompt, ser_msgs, bps = extract_wire_segments(
            messages,
            tools,
            explicit_breakpoints=list(explicit_hint) if explicit_hint is not None else None,
        )
        agent_id, wave_id, explicit_bps, pinned, tier_tag = _resolve_live_metadata(sys_prompt, run_manager)
        if explicit_bps is not None:
            bps = explicit_bps
        out_text = _serialize_output_text(ai_msg)
        emitted_tcs = tuple(str(tc.get("name", "")) for tc in (ai_msg.tool_calls or []))
        _, cap_override = _resolve_max_output_tokens(self.max_output_tokens)
        self._recorder.record(
            agent_id=agent_id,
            parallel_wave_id=wave_id,
            tier_tag=tier_tag,
            uncached_input_tokens=uncached,
            cache_write_tokens=c_write,
            cache_read_tokens=cached,
            output_tokens=meta["completion_tokens"],
            reasoning_tokens=meta["reasoning_tokens"],
            cost_usd=cost,
            start_offset_ms=start_ms,
            end_offset_ms=end_ms,
            serialized_tools_json=tools_json,
            system_prompt=sys_prompt,
            serialized_messages=ser_msgs,
            output_text=out_text,
            cache_breakpoints=bps,
            pinned_prefix_tokens=pinned,
            tool_names_bound=_extract_tool_names(tools),
            emitted_tool_calls=emitted_tcs,
            messages=messages,
            stop_reason=meta["stop_reason"],
            cost_source="openai_gpt6_responses_pricing_table",
            max_output_tokens_cap=cap_override,
            model_name=str(meta.get("model_name") or self.model_name),
            response_id=str(meta.get("response_id") or ""),
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        payload = self._build_payload(messages, tools, kwargs)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            start_ms = self._recorder.clock_ms()
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(self.base_url, headers=self._headers(), json=payload)
                if resp.status_code in {429, 500, 502, 503, 529} and attempt < self.max_retries - 1:
                    time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"OpenAI Responses HTTP {resp.status_code} ({self.model_name}): {_sanitize_error_text(resp.text)}"
                    )
                end_ms = self._recorder.clock_ms()
                ai_msg, meta = _parse_responses_output(resp.json())
                self._record_responses(ai_msg, meta, messages, tools, start_ms, end_ms, run_manager)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_err = exc
                if attempt >= self.max_retries - 1:
                    raise
                time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
        raise last_err  # type: ignore[misc]

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        payload = self._build_payload(messages, tools, kwargs)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            start_ms = self._recorder.clock_ms()
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.post(self.base_url, headers=self._headers(), json=payload)
                if resp.status_code in {429, 500, 502, 503, 529} and attempt < self.max_retries - 1:
                    await asyncio.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"OpenAI Responses HTTP {resp.status_code} ({self.model_name}): {_sanitize_error_text(resp.text)}"
                    )
                end_ms = self._recorder.clock_ms()
                ai_msg, meta = _parse_responses_output(resp.json())
                self._record_responses(ai_msg, meta, messages, tools, start_ms, end_ms, run_manager)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_err = exc
                if attempt >= self.max_retries - 1:
                    raise
                await asyncio.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
        raise last_err  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 3. Direct OpenAI GPT-6 Chat Completions BaseChatModel wrapper
# ---------------------------------------------------------------------------

class LiveDirectOpenAIChatModel(BaseChatModel):
    """Direct OpenAI Chat Completions client tailored for GPT-6 wire semantics.

    Always sends `reasoning_effort="none"` (GPT-6 returns HTTP 400 when tools are
    bound with default reasoning effort) and `max_completion_tokens` (never
    `max_tokens` or `temperature`). Reads `OPENAI_API_KEY` strictly from
    `os.environ`.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = "gpt-6.1-terra"
    max_completion_tokens: int = 4096
    reasoning_effort: str = "none"
    timeout_s: float = 120.0
    max_retries: int = 4
    prompt_cache_key: str | None = None
    base_url: str = "https://api.openai.com/v1/chat/completions"

    _api_key: str = PrivateAttr()
    _recorder: LiveTraceRecorder = PrivateAttr()

    def __init__(
        self,
        *,
        model_name: str = "gpt-6.1-terra",
        recorder: LiveTraceRecorder,
        api_key: str | None = None,
        max_completion_tokens: int = 4096,
        reasoning_effort: str = "none",
        prompt_cache_key: str | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 4,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("temperature", None)
        kwargs.pop("max_tokens", None)
        super().__init__(
            model_name=model_name,
            max_completion_tokens=max_completion_tokens,
            reasoning_effort=reasoning_effort,
            prompt_cache_key=prompt_cache_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            **kwargs,
        )
        self._api_key = api_key or load_api_key_in_memory("OPENAI_API_KEY", DEFAULT_OPENAI_ENV_PATH)
        self._recorder = recorder

    @property
    def _llm_type(self) -> str:
        return "live-direct-openai-chat-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "max_completion_tokens": self.max_completion_tokens,
            "reasoning_effort": self.reasoning_effort,
        }

    @property
    def recorder(self) -> LiveTraceRecorder:
        return self._recorder

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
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
        token = _ACTIVE_LIVE_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return super().invoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_LIVE_CONFIG.reset(token)

    async def ainvoke(
        self,
        input: Any,
        config: Any | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        token = _ACTIVE_LIVE_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return await super().ainvoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_LIVE_CONFIG.reset(token)

    def _build_payload(
        self,
        messages: list[BaseMessage],
        tools: Sequence[Any] | None,
        stop: list[str] | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        eff_max, _ = _resolve_max_output_tokens(self.max_completion_tokens)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": _to_openrouter_messages(messages),
            "reasoning_effort": self.reasoning_effort,
            "max_completion_tokens": eff_max,
        }
        cfg = _ACTIVE_LIVE_CONFIG.get()
        if cfg is None:
            cfg = ensure_config()
        cache_key = (cfg.get("configurable") or {}).get("strata_prompt_cache_key") or self.prompt_cache_key
        if isinstance(cache_key, str) and cache_key.strip():
            payload["prompt_cache_key"] = cache_key.strip()
        oa_tools = _to_openrouter_tools(tools)
        if oa_tools:
            payload["tools"] = oa_tools
        if stop:
            payload["stop"] = stop
        if "tool_choice" in kwargs and kwargs["tool_choice"] is not None:
            payload["tool_choice"] = kwargs["tool_choice"]
        return payload

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _record_openai(
        self,
        ai_msg: AIMessage,
        meta: dict[str, Any],
        messages: list[BaseMessage],
        tools: Sequence[Any] | None,
        start_ms: float,
        end_ms: float,
        run_manager: Any | None,
    ) -> None:
        prompt_tok = meta["prompt_tokens"]
        cached = meta["cached_tokens"]
        c_write = meta["cache_write_tokens"]
        uncached = max(0, prompt_tok - cached - c_write)
        cost = _compute_openai_direct_cost(
            self.model_name,
            uncached,
            c_write,
            cached,
            meta["completion_tokens"],
        )
        cfg = _ACTIVE_LIVE_CONFIG.get() or ensure_config()
        explicit_hint = (cfg.get("configurable") or {}).get("strata_cache_breakpoints")
        tools_json, sys_prompt, ser_msgs, bps = extract_wire_segments(
            messages,
            tools,
            explicit_breakpoints=list(explicit_hint) if explicit_hint is not None else None,
        )
        agent_id, wave_id, explicit_bps, pinned, tier_tag = _resolve_live_metadata(sys_prompt, run_manager)
        if explicit_bps is not None:
            bps = explicit_bps
        out_text = _serialize_output_text(ai_msg)
        emitted_tcs = tuple(str(tc.get("name", "")) for tc in (ai_msg.tool_calls or []))
        _, cap_override = _resolve_max_output_tokens(self.max_completion_tokens)
        self._recorder.record(
            agent_id=agent_id,
            parallel_wave_id=wave_id,
            tier_tag=tier_tag,
            uncached_input_tokens=uncached,
            cache_write_tokens=c_write,
            cache_read_tokens=cached,
            output_tokens=meta["completion_tokens"],
            reasoning_tokens=meta["reasoning_tokens"],
            cost_usd=cost,
            start_offset_ms=start_ms,
            end_offset_ms=end_ms,
            serialized_tools_json=tools_json,
            system_prompt=sys_prompt,
            serialized_messages=ser_msgs,
            output_text=out_text,
            cache_breakpoints=bps,
            pinned_prefix_tokens=pinned,
            tool_names_bound=_extract_tool_names(tools),
            emitted_tool_calls=emitted_tcs,
            messages=messages,
            stop_reason=meta["stop_reason"],
            cost_source="openai_gpt6_pricing_table",
            max_output_tokens_cap=cap_override,
            model_name=str(meta.get("model_name") or self.model_name),
            response_id=str(meta.get("response_id") or ""),
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        payload = self._build_payload(messages, tools, stop, kwargs)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            start_ms = self._recorder.clock_ms()
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(self.base_url, headers=self._headers(), json=payload)
                if resp.status_code in {429, 500, 502, 503, 529} and attempt < self.max_retries - 1:
                    time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"OpenAI HTTP {resp.status_code} ({self.model_name}): {_sanitize_error_text(resp.text)}"
                    )
                end_ms = self._recorder.clock_ms()
                ai_msg, meta = _parse_openrouter_response(resp.json())
                self._record_openai(ai_msg, meta, messages, tools, start_ms, end_ms, run_manager)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_err = exc
                if attempt >= self.max_retries - 1:
                    raise
                time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
        raise last_err  # type: ignore[misc]

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        payload = self._build_payload(messages, tools, stop, kwargs)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            start_ms = self._recorder.clock_ms()
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.post(self.base_url, headers=self._headers(), json=payload)
                if resp.status_code in {429, 500, 502, 503, 529} and attempt < self.max_retries - 1:
                    await asyncio.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"OpenAI HTTP {resp.status_code} ({self.model_name}): {_sanitize_error_text(resp.text)}"
                    )
                end_ms = self._recorder.clock_ms()
                ai_msg, meta = _parse_openrouter_response(resp.json())
                self._record_openai(ai_msg, meta, messages, tools, start_ms, end_ms, run_manager)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_err = exc
                if attempt >= self.max_retries - 1:
                    raise
                await asyncio.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
        raise last_err  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 4. Direct OpenAI GPT-6 Responses API (`/v1/responses`) BaseChatModel wrapper
# ---------------------------------------------------------------------------

def _to_responses_input(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain messages into OpenAI `/v1/responses` input items."""
    items: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            items.append({"role": "system", "content": _extract_plain_text(msg.content)})
        elif isinstance(msg, HumanMessage):
            items.append({"role": "user", "content": _extract_plain_text(msg.content)})
        elif isinstance(msg, AIMessage):
            txt = _extract_plain_text(msg.content)
            if txt:
                items.append({"role": "assistant", "content": txt})
            for i, tc in enumerate(msg.tool_calls or []):
                items.append(
                    {
                        "type": "function_call",
                        "call_id": str(tc.get("id") or f"call_{i}"),
                        "name": str(tc["name"]),
                        "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                    }
                )
        elif isinstance(msg, ToolMessage):
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": str(msg.tool_call_id or "call_0"),
                    "output": _extract_plain_text(msg.content),
                }
            )
        else:
            items.append({"role": "user", "content": _extract_plain_text(msg.content)})
    return items


def _to_responses_tools(tools: Sequence[Any] | None) -> list[dict[str, Any]] | None:
    """Convert LangChain tools into flat `/v1/responses` function tool schemas."""
    oa_tools = _to_openrouter_tools(tools)
    if not oa_tools:
        return None
    flat: list[dict[str, Any]] = []
    for t in oa_tools:
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        entry: dict[str, Any] = {
            "type": "function",
            "name": str(fn.get("name") or ""),
            "description": str(fn.get("description") or ""),
            "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
        }
        flat.append(entry)
    return flat


def _parse_responses_output(data: dict[str, Any]) -> tuple[AIMessage, dict[str, Any]]:
    """Parse OpenAI `/v1/responses` output items and token/reasoning usage."""
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for idx, item in enumerate(data.get("output") or []):
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "message":
            for part in item.get("content") or []:
                if isinstance(part, str):
                    text_parts.append(part)
                elif isinstance(part, dict) and (
                    part.get("type") in {"output_text", "text"} or "text" in part
                ):
                    text_parts.append(str(part.get("text") or ""))
        elif itype == "function_call":
            raw_args = item.get("arguments")
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed = json.loads(raw_args)
                    args = parsed if isinstance(parsed, dict) else {"value": parsed}
                except json.JSONDecodeError:
                    args = {"_raw_malformed_json": raw_args}
            else:
                args = {}
            tool_calls.append(
                {
                    "id": str(item.get("call_id") or item.get("id") or f"call_{idx}"),
                    "name": str(item.get("name") or ""),
                    "args": args,
                }
            )

    usage = data.get("usage") or {}
    in_details = usage.get("input_tokens_details") or {}
    out_details = usage.get("output_tokens_details") or {}
    status = str(data.get("status") or "")
    ai_msg = AIMessage(
        content="\n".join(p for p in text_parts if p),
        tool_calls=tool_calls,
        response_metadata={
            "model_name": data.get("model", ""),
            "response_id": data.get("id", ""),
            "stop_reason": status,
            "usage": usage,
        },
    )
    meta = {
        "prompt_tokens": int(usage.get("input_tokens") or 0),
        "completion_tokens": int(usage.get("output_tokens") or 0),
        "cached_tokens": int(in_details.get("cached_tokens") or 0),
        "cache_write_tokens": int(in_details.get("cache_write_tokens") or 0),
        "reasoning_tokens": int(out_details.get("reasoning_tokens") or 0),
        "stop_reason": status,
        "model_name": str(data.get("model") or ""),
        "response_id": str(data.get("id") or ""),
    }
    return ai_msg, meta


class LiveDirectOpenAIResponsesChatModel(BaseChatModel):
    """Direct OpenAI Responses API (`/v1/responses`) client for GPT-6 reasoning + tools."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = "gpt-6.1-terra"
    max_output_tokens: int = 4096
    reasoning_effort: str = "low"
    timeout_s: float = 120.0
    max_retries: int = 4
    prompt_cache_key: str | None = None
    base_url: str = "https://api.openai.com/v1/responses"

    _api_key: str = PrivateAttr()
    _recorder: LiveTraceRecorder = PrivateAttr()

    def __init__(
        self,
        *,
        model_name: str = "gpt-6.1-terra",
        recorder: LiveTraceRecorder,
        api_key: str | None = None,
        max_output_tokens: int = 4096,
        reasoning_effort: str = "low",
        prompt_cache_key: str | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 4,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("temperature", None)
        kwargs.pop("max_tokens", None)
        super().__init__(
            model_name=model_name,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            prompt_cache_key=prompt_cache_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            **kwargs,
        )
        self._api_key = api_key or load_api_key_in_memory("OPENAI_API_KEY", DEFAULT_OPENAI_ENV_PATH)
        self._recorder = recorder

    @property
    def _llm_type(self) -> str:
        return "live-direct-openai-responses-chat-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "max_output_tokens": self.max_output_tokens,
            "reasoning_effort": self.reasoning_effort,
        }

    @property
    def recorder(self) -> LiveTraceRecorder:
        return self._recorder

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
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
        token = _ACTIVE_LIVE_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return super().invoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_LIVE_CONFIG.reset(token)

    async def ainvoke(
        self,
        input: Any,
        config: Any | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        token = _ACTIVE_LIVE_CONFIG.set(dict(config) if isinstance(config, dict) else None)
        try:
            return await super().ainvoke(input, config=config, stop=stop, **kwargs)  # type: ignore[return-value]
        finally:
            _ACTIVE_LIVE_CONFIG.reset(token)

    def _build_payload(
        self,
        messages: list[BaseMessage],
        tools: Sequence[Any] | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        eff_max, _ = _resolve_max_output_tokens(self.max_output_tokens)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": _to_responses_input(messages),
            "reasoning": {"effort": self.reasoning_effort},
            "max_output_tokens": eff_max,
        }
        cfg = _ACTIVE_LIVE_CONFIG.get()
        if cfg is None:
            cfg = ensure_config()
        cache_key = (cfg.get("configurable") or {}).get("strata_prompt_cache_key") or self.prompt_cache_key
        if isinstance(cache_key, str) and cache_key.strip():
            payload["prompt_cache_key"] = cache_key.strip()
        rsp_tools = _to_responses_tools(tools)
        if rsp_tools:
            payload["tools"] = rsp_tools
        if "tool_choice" in kwargs and kwargs["tool_choice"] is not None:
            payload["tool_choice"] = kwargs["tool_choice"]
        return payload

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _record_responses(
        self,
        ai_msg: AIMessage,
        meta: dict[str, Any],
        messages: list[BaseMessage],
        tools: Sequence[Any] | None,
        start_ms: float,
        end_ms: float,
        run_manager: Any | None,
    ) -> None:
        prompt_tok = meta["prompt_tokens"]
        cached = meta["cached_tokens"]
        c_write = meta["cache_write_tokens"]
        uncached = max(0, prompt_tok - cached - c_write)
        cost = _compute_openai_direct_cost(
            self.model_name,
            uncached,
            c_write,
            cached,
            meta["completion_tokens"],
        )
        cfg = _ACTIVE_LIVE_CONFIG.get() or ensure_config()
        explicit_hint = (cfg.get("configurable") or {}).get("strata_cache_breakpoints")
        tools_json, sys_prompt, ser_msgs, bps = extract_wire_segments(
            messages,
            tools,
            explicit_breakpoints=list(explicit_hint) if explicit_hint is not None else None,
        )
        agent_id, wave_id, explicit_bps, pinned, tier_tag = _resolve_live_metadata(sys_prompt, run_manager)
        if explicit_bps is not None:
            bps = explicit_bps
        out_text = _serialize_output_text(ai_msg)
        emitted_tcs = tuple(str(tc.get("name", "")) for tc in (ai_msg.tool_calls or []))
        _, cap_override = _resolve_max_output_tokens(self.max_output_tokens)
        self._recorder.record(
            agent_id=agent_id,
            parallel_wave_id=wave_id,
            tier_tag=tier_tag,
            uncached_input_tokens=uncached,
            cache_write_tokens=c_write,
            cache_read_tokens=cached,
            output_tokens=meta["completion_tokens"],
            reasoning_tokens=meta["reasoning_tokens"],
            cost_usd=cost,
            start_offset_ms=start_ms,
            end_offset_ms=end_ms,
            serialized_tools_json=tools_json,
            system_prompt=sys_prompt,
            serialized_messages=ser_msgs,
            output_text=out_text,
            cache_breakpoints=bps,
            pinned_prefix_tokens=pinned,
            tool_names_bound=_extract_tool_names(tools),
            emitted_tool_calls=emitted_tcs,
            messages=messages,
            stop_reason=meta["stop_reason"],
            cost_source="openai_gpt6_responses_pricing_table",
            max_output_tokens_cap=cap_override,
            model_name=str(meta.get("model_name") or self.model_name),
            response_id=str(meta.get("response_id") or ""),
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        payload = self._build_payload(messages, tools, kwargs)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            start_ms = self._recorder.clock_ms()
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(self.base_url, headers=self._headers(), json=payload)
                if resp.status_code in {429, 500, 502, 503, 529} and attempt < self.max_retries - 1:
                    time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"OpenAI Responses HTTP {resp.status_code} ({self.model_name}): {_sanitize_error_text(resp.text)}"
                    )
                end_ms = self._recorder.clock_ms()
                ai_msg, meta = _parse_responses_output(resp.json())
                self._record_responses(ai_msg, meta, messages, tools, start_ms, end_ms, run_manager)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_err = exc
                if attempt >= self.max_retries - 1:
                    raise
                time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
        raise last_err  # type: ignore[misc]

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        payload = self._build_payload(messages, tools, kwargs)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            start_ms = self._recorder.clock_ms()
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    resp = await client.post(self.base_url, headers=self._headers(), json=payload)
                if resp.status_code in {429, 500, 502, 503, 529} and attempt < self.max_retries - 1:
                    await asyncio.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"OpenAI Responses HTTP {resp.status_code} ({self.model_name}): {_sanitize_error_text(resp.text)}"
                    )
                end_ms = self._recorder.clock_ms()
                ai_msg, meta = _parse_responses_output(resp.json())
                self._record_responses(ai_msg, meta, messages, tools, start_ms, end_ms, run_manager)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_err = exc
                if attempt >= self.max_retries - 1:
                    raise
                await asyncio.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
        raise last_err  # type: ignore[misc]


def make_live_gpt6_model(
    *,
    model_name: str,
    recorder: LiveTraceRecorder,
    api_key: str | None = None,
    max_tokens: int = 4096,
    reasoning_effort: str | None = None,
    prompt_cache_key: str | None = None,
    use_responses_api: bool = False,
    timeout_s: float = 120.0,
    max_retries: int = 4,
    **kwargs: Any,
) -> LiveDirectOpenAIChatModel | LiveDirectOpenAIResponsesChatModel:
    """Auto-route direct OpenAI GPT-6 models between `/v1/responses` and `/v1/chat/completions`.

    - ``gpt-6.2-sol`` (or ``*-sol*`` / ``*-astra*``), ``use_responses_api=True``,
      or any non-``"none"`` ``reasoning_effort`` routes to
      ``LiveDirectOpenAIResponsesChatModel`` (since ``gpt-6.2-sol`` rejects
      ``/v1/chat/completions`` with bound tools across all efforts).
    - ``gpt-6.1-terra`` / ``gpt-6-luna`` with ``reasoning_effort`` unset or ``"none"``
      route to ``LiveDirectOpenAIChatModel``.
    - Never passes ``temperature``.
    """
    kwargs.pop("temperature", None)
    kwargs.pop("max_tokens", None)
    low = model_name.lower()
    is_responses_family = ("sol" in low) or ("astra" in low)
    needs_responses = bool(
        use_responses_api
        or is_responses_family
        or (reasoning_effort not in (None, "", "none"))
    )
    if needs_responses:
        eff_effort = (
            "low"
            if (reasoning_effort in (None, "", "none"))
            else str(reasoning_effort)
        )
        return LiveDirectOpenAIResponsesChatModel(
            model_name=model_name,
            recorder=recorder,
            api_key=api_key,
            max_output_tokens=max_tokens,
            reasoning_effort=eff_effort,
            prompt_cache_key=prompt_cache_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            **kwargs,
        )
    return LiveDirectOpenAIChatModel(
        model_name=model_name,
        recorder=recorder,
        api_key=api_key,
        max_completion_tokens=max_tokens,
        reasoning_effort="none",
        prompt_cache_key=prompt_cache_key,
        timeout_s=timeout_s,
        max_retries=max_retries,
        **kwargs,
    )
