"""Offline tests for the model-aware epoch folding default of ``create_strata_agent``."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableBinding
import pytest

from strata_react import create_strata_agent, resolve_epoch_folding_policy

TURNS = 14


class _ChattyModel(BaseChatModel):
    """Emits about 1,500 tokens of history per turn, then a final answer."""

    model_name: str

    @property
    def _llm_type(self) -> str:
        return "chatty"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return RunnableBinding(bound=self, kwargs={"tools": list(tools), **kwargs})

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        turn = self.metadata["turn"] = self.metadata.get("turn", 0) + 1
        msg = AIMessage(content="done") if turn > TURNS else AIMessage(
            content=f"step {turn}: " + "alpha beta gamma " * 500,
            tool_calls=[{"name": "execute_eag", "id": f"c{turn}", "args": {
                "nodes": [{"node_id": "n", "op": "probe", "args": {"i": turn}}],
                "fold_epoch_on_success": self.metadata.get("ask_fold", False),
            }}],
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def probe(i: int) -> str:
    """Read one item."""
    return f"item {i} ok"


def _run(model_name: str, *, ask_fold: bool = False, **kwargs: Any) -> tuple[list[dict[str, Any]], Any]:
    model = _ChattyModel(model_name=model_name, metadata={"ask_fold": ask_fold})
    graph = create_strata_agent(model=model, tools=[probe], **kwargs)
    out = asyncio.run(graph.ainvoke({"messages": [HumanMessage(content="Audit the items.")]},
                                    config={"recursion_limit": 100}))
    assert out["messages"][-1].content == "done"
    return list(out["trace_meta"]["fold_events"]), graph


@pytest.mark.parametrize("name", [
    "gpt-6.1-terra", "gpt-6-luna", "openai/gpt-6.1-terra", "openai:gpt-6-luna",
    "gpt-6-luna-2026-11", "openai_gpt6_1_terra", "openai_gpt6_luna",
])
def test_auto_disables_measured_gpt6_models(name: str) -> None:
    assert resolve_epoch_folding_policy(name) is False
    assert resolve_epoch_folding_policy(name, True) is True


@pytest.mark.parametrize("name", ["gpt-6.2-sol", "gpt-6.3-astra", "claude-sonnet-5-6", "", None])
def test_auto_keeps_folding_for_unmeasured_models(name: str | None) -> None:
    assert resolve_epoch_folding_policy(name) is True
    assert resolve_epoch_folding_policy(name, False) is False


def test_invalid_settings_rejected() -> None:
    with pytest.raises(ValueError):
        resolve_epoch_folding_policy("gpt-6-luna", "off")
    with pytest.raises(ValueError):
        create_strata_agent(model=_ChattyModel(model_name="gpt-6-luna"), max_context_tokens=0)


def test_default_and_explicit_override() -> None:
    events, graph = _run("gpt-6.1-terra")
    assert events == []
    assert graph.strata_ablation_flags["enable_epoch_folding"] is False
    assert graph.strata_ablation_flags["epoch_folding_setting"] == "auto"
    assert _run("gpt-6.1-terra", ask_fold=True)[0] == []
    assert _run("gpt-6.1-terra", enable_epoch_folding=True)[0]
    default_events = _run("claude-sonnet-5-6")[0]
    assert default_events and not any("context_limit" in e for e in default_events)


@pytest.mark.parametrize("ask_fold", [False, True])
def test_context_limit_folds_only_in_auto(ask_fold: bool) -> None:
    events, _ = _run("gpt-6-luna", max_context_tokens=12_000, ask_fold=ask_fold)
    assert 1 <= len(events) <= 4
    for event in events:
        assert event["context_limit"] and not event["forced"]
        assert event["dropped_tokens"] >= 4500 and event["retained_tail_tokens"] > 0
    assert _run("gpt-6-luna", max_context_tokens=None)[0] == []
    assert _run("gpt-6-luna", max_context_tokens=12_000, enable_epoch_folding=False)[0] == []


def test_oversized_prompt_does_not_fold_every_turn() -> None:
    events, _ = _run("gpt-6-luna", max_context_tokens=2_000, system_prompt="rule " * 4_000)
    assert 1 <= len(events) <= 5
    assert all(e["dropped_tokens"] >= 4500 for e in events)
