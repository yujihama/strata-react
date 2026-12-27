"""Offline unit tests for Wave A4 `benchmarks/live_models.py` gpt-6.2-sol support & telemetry."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import hashlib
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableBinding
from pydantic import ConfigDict, PrivateAttr
import pytest

from benchmarks.live_models import (
    GPT6_PROVIDER_PROFILES,
    LiveDirectOpenAIChatModel,
    LiveDirectOpenAIResponsesChatModel,
    LiveTraceRecorder,
    OPENAI_DIRECT_PRICING_PER_M,
    _ACTIVE_LIVE_CONFIG,
    _compute_openai_direct_cost,
    _parse_openrouter_response,
    _parse_responses_output,
    make_live_gpt6_model,
)
from strata_react import (
    KernelABI,
    OutputContract,
    SlackGatedSpecVerifyPolicy,
    __version__,
    create_strata_agent,
    is_post_verify_pass_clean,
)


def test_gpt62_sol_pricing_and_profile() -> None:
    assert OPENAI_DIRECT_PRICING_PER_M["gpt-6.2-sol"] == {
        "input": 2.00,
        "cache_write": 2.50,
        "cache_read": 0.10,
        "output": 10.00,
    }
    cost = _compute_openai_direct_cost("gpt-6.2-sol", 1_000_000, 1_000_000, 1_000_000, 1_000_000)
    assert cost == pytest.approx(2.00 + 2.50 + 0.10 + 10.00)

    prof = GPT6_PROVIDER_PROFILES["openai_gpt6_2_sol"]
    assert prof.encoding_name == "o200k_base"
    assert prof.min_cache_tokens == 1024
    assert prof.block_size == 128
    assert prof.cache_write_price_per_m / prof.cache_hit_price_per_m == pytest.approx(25.0)


def test_make_live_gpt6_model_auto_routing_and_no_temperature() -> None:
    rec = LiveTraceRecorder(
        label="route_test",
        provider="openai_direct",
        model_name="gpt-6.2-sol",
        physics_profile_name="openai_gpt6_2_sol",
    )

    sol = make_live_gpt6_model(
        model_name="gpt-6.2-sol",
        recorder=rec,
        api_key="dummy-offline-test-key",
        max_tokens=1024,
        prompt_cache_key="pool:sol",
        temperature=0.7,  # must be stripped
    )
    assert isinstance(sol, LiveDirectOpenAIResponsesChatModel)
    assert sol.reasoning_effort == "low"
    assert sol.prompt_cache_key == "pool:sol"
    assert "temperature" not in sol._build_payload([HumanMessage(content="hi")], None, {})

    astra = make_live_gpt6_model(
        model_name="gpt-6.3-astra",
        recorder=rec,
        api_key="dummy-offline-test-key",
        reasoning_effort="none",
    )
    assert isinstance(astra, LiveDirectOpenAIResponsesChatModel)
    assert astra.reasoning_effort == "low"

    terra_resp = make_live_gpt6_model(
        model_name="gpt-6.1-terra",
        recorder=rec,
        api_key="dummy-offline-test-key",
        reasoning_effort="medium",
    )
    assert isinstance(terra_resp, LiveDirectOpenAIResponsesChatModel)
    assert terra_resp.reasoning_effort == "medium"

    terra_chat = make_live_gpt6_model(
        model_name="gpt-6.1-terra",
        recorder=rec,
        api_key="dummy-offline-test-key",
    )
    assert isinstance(terra_chat, LiveDirectOpenAIChatModel)
    assert terra_chat.reasoning_effort == "none"

    luna_chat = make_live_gpt6_model(
        model_name="gpt-6-luna",
        recorder=rec,
        api_key="dummy-offline-test-key",
        reasoning_effort="none",
        temperature=0.2,
    )
    assert isinstance(luna_chat, LiveDirectOpenAIChatModel)
    assert "temperature" not in luna_chat._build_payload([HumanMessage(content="hi")], None, None, {})


def test_responses_prompt_cache_key_and_parse_metadata() -> None:
    rec = LiveTraceRecorder(
        label="rsp_meta",
        provider="openai_direct",
        model_name="gpt-6.2-sol",
        physics_profile_name="openai_gpt6_2_sol",
    )
    model = LiveDirectOpenAIResponsesChatModel(
        model_name="gpt-6.2-sol",
        recorder=rec,
        api_key="dummy-offline-test-key",
        prompt_cache_key="default_key",
    )
    p1 = model._build_payload([SystemMessage(content="sys"), HumanMessage(content="hi")], None, {})
    assert p1["prompt_cache_key"] == "default_key"
    assert "temperature" not in p1

    tok = _ACTIVE_LIVE_CONFIG.set({"configurable": {"strata_prompt_cache_key": "pool:explorer"}})
    try:
        p2 = model._build_payload([SystemMessage(content="sys"), HumanMessage(content="hi")], None, {})
    finally:
        _ACTIVE_LIVE_CONFIG.reset(tok)
    assert p2["prompt_cache_key"] == "pool:explorer"

    ai_msg, meta = _parse_responses_output(
        {
            "id": "resp_abc123",
            "model": "gpt-6.2-sol-2026-12",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "ok"}],
                }
            ],
            "usage": {
                "input_tokens": 1200,
                "output_tokens": 100,
                "input_tokens_details": {"cached_tokens": 1024, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 30},
            },
        }
    )
    assert meta["response_id"] == "resp_abc123"
    assert meta["model_name"] == "gpt-6.2-sol-2026-12"
    assert ai_msg.response_metadata["response_id"] == "resp_abc123"

    _, chat_meta = _parse_openrouter_response(
        {
            "id": "chatcmpl_xyz",
            "model": "gpt-6-luna-2026-11",
            "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 20},
        }
    )
    assert chat_meta["response_id"] == "chatcmpl_xyz"
    assert chat_meta["model_name"] == "gpt-6-luna-2026-11"


def test_heterogeneous_recorder_per_call_model_and_response_id() -> None:
    rec = LiveTraceRecorder(
        label="hetero",
        provider="openai_direct",
        model_name="gpt-6.2-sol",
        physics_profile_name="openai_gpt6_2_sol",
    )
    rec.record(
        agent_id="parent",
        parallel_wave_id="w0",
        tier_tag="root",
        uncached_input_tokens=1000,
        cache_write_tokens=0,
        cache_read_tokens=0,
        output_tokens=100,
        reasoning_tokens=20,
        cost_usd=_compute_openai_direct_cost("gpt-6.2-sol", 1000, 0, 0, 100),
        start_offset_ms=0.0,
        end_offset_ms=500.0,
        serialized_tools_json="[]",
        system_prompt="sys",
        serialized_messages=["[human] hi"],
        output_text="delegating",
        cache_breakpoints=[],
        pinned_prefix_tokens=0,
        tool_names_bound=(),
        emitted_tool_calls=("delegate_wave",),
        messages=[HumanMessage(content="hi")],
        stop_reason="completed",
        model_name="gpt-6.2-sol",
        response_id="resp_sol_1",
    )
    rec.record(
        agent_id="exp1",
        parallel_wave_id="w1",
        tier_tag="subagent:explorer",
        uncached_input_tokens=500,
        cache_write_tokens=0,
        cache_read_tokens=0,
        output_tokens=50,
        reasoning_tokens=0,
        cost_usd=_compute_openai_direct_cost("gpt-6-luna", 500, 0, 0, 50),
        start_offset_ms=500.0,
        end_offset_ms=700.0,
        serialized_tools_json="[]",
        system_prompt="sys",
        serialized_messages=["[human] find"],
        output_text="found",
        cache_breakpoints=[],
        pinned_prefix_tokens=0,
        tool_names_bound=(),
        emitted_tool_calls=(),
        messages=[HumanMessage(content="find")],
        stop_reason="stop",
        model_name="gpt-6-luna",
        response_id="chatcmpl_luna_1",
    )
    agg = rec.aggregate()
    assert agg["models_used"] == ["gpt-6-luna", "gpt-6.2-sol"]
    assert agg["calls"][0]["model_name"] == "gpt-6.2-sol"
    assert agg["calls"][0]["response_id"] == "resp_sol_1"
    assert agg["calls"][1]["model_name"] == "gpt-6-luna"
    assert agg["calls"][1]["response_id"] == "chatcmpl_luna_1"
    assert agg["cost_usd"] == pytest.approx(0.003 + 0.000075, abs=1e-6)


class _ScriptedModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model_name: str = "fake-model"
    _handler: Any = PrivateAttr()
    _calls: int = PrivateAttr(default=0)

    def __init__(self, handler: Any, model_name: str = "fake-model", **kwargs: Any) -> None:
        super().__init__(model_name=model_name, **kwargs)
        self._handler = handler
        self._calls = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-v051-model"

    @property
    def call_count(self) -> int:
        return self._calls

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, BaseMessage]:
        return RunnableBinding(bound=self, kwargs={"tools": list(tools), **kwargs})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._calls += 1
        return ChatResult(generations=[ChatGeneration(message=self._handler(messages, self._calls))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._calls += 1
        return ChatResult(generations=[ChatGeneration(message=self._handler(messages, self._calls))])


def _make_contract_tools() -> tuple[list[Any], dict[str, str]]:
    state = {"val": "0", "verify_out": "VERIFY=PASS"}

    def read_cfg(file_path: str) -> str:
        """Read config file."""
        return f"cfg={state['val']} path={file_path}"

    def patch_cfg(file_path: str, new_val: str) -> dict[str, Any]:
        """Patch config file."""
        state["val"] = new_val
        return {"ok": True, "path": file_path, "new_val": new_val}

    def verify_cfg() -> str:
        """Verify config."""
        return state["verify_out"]

    return [read_cfg, patch_cfg, verify_cfg], state


def test_output_contract_zero_turn_finalizer_and_abi() -> None:
    assert __version__ == "0.5.1"
    assert callable(is_post_verify_pass_clean)
    abi_json = KernelABI().serialized_tools_json()
    assert len(abi_json) == 2162
    import hashlib
    assert hashlib.sha256(abi_json.encode("utf-8")).hexdigest() == (
        "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"
    )

    tools, _state = _make_contract_tools()

    def _model_fn(_msgs: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "e1",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {"node_id": "r1", "op": "read_cfg", "args": {"file_path": "/app/cfg.py"}},
                                {"node_id": "p1", "op": "patch_cfg", "args": {"file_path": "/app/cfg.py", "new_val": "76760"}, "depends_on": ["r1"]},
                                {"node_id": "v1", "op": "verify_cfg", "args": {}, "depends_on": ["p1"]},
                            ]
                        },
                    }
                ],
            )
        raise AssertionError("Should have finalized in 0 extra LLM turns!")

    contract = OutputContract(
        template="cfg={{val}} status={{status}}",
        extractors={
            "val": "$h2.new_val",
            "status": lambda store: "PASS" if "VERIFY=PASS" in str(store.get_raw("h3")) else None,
        },
        required_paths_read=["app/cfg.py"],
        require_verification_pass=True,
    )
    model = _ScriptedModel(_model_fn, model_name="gpt-6.2-sol")
    strong = _ScriptedModel(lambda _m, _t: AIMessage(content="ok"), model_name="gpt-6.2-sol")
    policy = SlackGatedSpecVerifyPolicy()
    graph = create_strata_agent(
        model=model,
        tools=tools,
        output_contract=contract,
        cascade_strong_model=strong,
        cascade_strong_model_name="gpt-6.2-sol",
        cascade_cost_ratio_min=5.0,
        slack_spec_policy=policy,
        deduplicate_identical_mutations=True,
        suppress_fold_on_verify_pass=True,
    )
    assert graph.strata_version == "0.5.1"
    assert graph.strata_subagent_pool._cascade_strong_model is strong
    assert graph.strata_subagent_pool._slack_spec_policy is policy
    assert graph.strata_context.suppress_fold_on_verify_pass is True
    assert graph.strata_eag_executor._deduplicate_identical_mutations is True

    res = asyncio.run(graph.ainvoke({"messages": [HumanMessage(content="patch & verify")]}))
    assert model.call_count == 1
    assert res["trace_meta"]["evidence_finalizer_used"] is True
    assert res["messages"][-1].content == "cfg=76760 status=PASS"


def test_output_contract_fallbacks_and_v051_wiring() -> None:
    # 1. Missing required read path -> fallback to model
    tools1, _ = _make_contract_tools()
    m1 = _ScriptedModel(
        lambda _m, t: (
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "e1",
                        "name": "execute_eag",
                        "args": {"nodes": [{"node_id": "v1", "op": "verify_cfg", "args": {}}]},
                    }
                ],
            )
            if t == 1
            else AIMessage(content="fallback_missing_read")
        )
    )
    c1 = OutputContract(
        template="x={{x}}",
        extractors={"x": lambda _s: 1},
        required_paths_read=["app/missing.py"],
        require_verification_pass=True,
    )
    g1 = create_strata_agent(model=m1, tools=tools1, output_contract=c1)
    r1 = asyncio.run(g1.ainvoke({"messages": [HumanMessage(content="go")]}))
    assert m1.call_count == 2
    assert r1["trace_meta"]["evidence_finalizer_used"] is False
    assert r1["trace_meta"]["output_contract_status"] == "missing_required_read:app/missing.py"
    assert r1["messages"][-1].content == "fallback_missing_read"

    # 2. Failed verification output -> fallback
    tools2, st2 = _make_contract_tools()
    st2["verify_out"] = "VERIFY=FAIL"
    m2 = _ScriptedModel(
        lambda _m, t: (
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "e1",
                        "name": "execute_eag",
                        "args": {"nodes": [{"node_id": "v1", "op": "verify_cfg", "args": {}}]},
                    }
                ],
            )
            if t == 1
            else AIMessage(content="fallback_failed_verify")
        )
    )
    c2 = OutputContract(template="x={{x}}", extractors={"x": lambda _s: 1}, require_verification_pass=True)
    g2 = create_strata_agent(model=m2, tools=tools2, output_contract=c2)
    r2 = asyncio.run(g2.ainvoke({"messages": [HumanMessage(content="go")]}))
    assert m2.call_count == 2
    assert r2["trace_meta"]["evidence_finalizer_used"] is False
    assert "verification_output_failed" in r2["trace_meta"]["output_contract_status"]

    # 3. Post-verify mutation invalidates earlier pass -> fallback
    tools3, _ = _make_contract_tools()
    m3 = _ScriptedModel(
        lambda _m, t: (
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "e1",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {"node_id": "v1", "op": "verify_cfg", "args": {}},
                                {"node_id": "p1", "op": "patch_cfg", "args": {"file_path": "/app/cfg.py", "new_val": "99"}, "depends_on": ["v1"]},
                            ]
                        },
                    }
                ],
            )
            if t == 1
            else AIMessage(content="fallback_post_verify_mut")
        )
    )
    g3 = create_strata_agent(model=m3, tools=tools3, output_contract=c2)
    r3 = asyncio.run(g3.ainvoke({"messages": [HumanMessage(content="go")]}))
    assert m3.call_count == 2
    assert r3["trace_meta"]["output_contract_status"] == "missing_post_mutation_verification"

    # 4. Extractor returning None -> fallback
    tools4, _ = _make_contract_tools()
    m4 = _ScriptedModel(
        lambda _m, t: (
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "e1",
                        "name": "execute_eag",
                        "args": {"nodes": [{"node_id": "v1", "op": "verify_cfg", "args": {}}]},
                    }
                ],
            )
            if t == 1
            else AIMessage(content="fallback_none_ext")
        )
    )
    c4 = OutputContract(template="x={{x}}", extractors={"x": lambda _s: None}, require_verification_pass=True)
    g4 = create_strata_agent(model=m4, tools=tools4, output_contract=c4)
    r4 = asyncio.run(g4.ainvoke({"messages": [HumanMessage(content="go")]}))
    assert m4.call_count == 2
    assert r4["trace_meta"]["output_contract_status"] == "invalid_extractor_value:x"
