"""Unit & integration tests for STRATA-ReAct v0.5 Wave 1B.

Covers:
1. Model-aware Epoch Folding auto-OFF (`gpt-6-luna`, `gpt-6.1-terra`), explicit
   overrides, non-GPT-6 default ON, and emergency ceiling fold in both
   `create_strata_agent` and `StrataMiddleware` (including Turn-1 `request.model`).
2. Event-driven DAG subagent scheduling vs. legacy barrier wave, upstream failure
   short-circuiting (0 wasted LLM calls), hedge winner downstream binding,
   deterministic output ordering, and parent cancellation draining.
3. FutureHandle + OutputContract final root LLM call elision & clean fallbacks
   (missing evidence, stale verify, narrative prompt).
4. Adaptive critical-path sandbox speculation (non-critical skip, critical-path
   sandbox start + SHA-256 parity adopt, post-snapshot mutation discard +
   authoritative recovery, mutating/irreversible PermissionError guard).
5. Runtime-only staged escalation (`create_escalating_strata_agent`): keeps
   primary on pass, escalates on runtime verify FAIL or unverified mutation,
   rolls back dirty files byte-exact, read-only `before_rollback_observer`.
6. Concurrent `ContextVar` backend `read` SHA-256 capture with zero cross-session
   ledger leakage.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from deepagents.backends import FilesystemBackend
from langchain.agents.middleware.types import ModelRequest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import ConfigDict, Field
import pytest

from strata_react import (
    EvidenceLedger,
    FutureHandle,
    HandleSelector,
    HandleStore,
    IdempotentWriteGuard,
    KernelABI,
    OutputContract,
    PrefixCoherentSubagentPool,
    SlotExtractor,
    StrataMiddleware,
    StratifiedContextManager,
    create_escalating_strata_agent,
    create_strata_agent,
    make_backend_tools,
)
from strata_react.agent import _ACTIVE_BACKEND_CTX
from strata_react.eag import EAGExecutor
from strata_react.futures import sha256_file
from strata_react.types import SubagentTaskSpec


class _FakeModel(BaseChatModel):
    """Minimal async-capable fake chat model with configurable `model_name`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = "fake-model"
    handler: Callable[[list[BaseMessage], dict[str, Any]], Any] = Field(...)
    calls: list[dict[str, Any]] = Field(default_factory=list)
    bound_tools: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-strata-v05"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> _FakeModel:
        self.bound_tools = list(tools)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        cfg = dict(kwargs.get("config") or {})
        self.calls.append({"messages": list(messages), "config": cfg})
        msg = self.handler(list(messages), cfg)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        cfg = dict(kwargs.get("config") or {})
        self.calls.append({"messages": list(messages), "config": cfg})
        out = self.handler(list(messages), cfg)
        if asyncio.iscoroutine(out):
            out = await out
        return ChatResult(generations=[ChatGeneration(message=out)])

    async def ainvoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        cfg = dict((config or {}).get("configurable") or {})
        msgs = list(input)
        self.calls.append({"messages": msgs, "config": cfg})
        out = self.handler(msgs, cfg)
        if asyncio.iscoroutine(out):
            out = await out
        return out


def _make_subagent_role_from_messages(messages: list[BaseMessage]) -> str:
    joined = "\n".join(str(m.content) for m in messages)
    for role in ("explorer", "analyzer", "patcher", "verifier"):
        if f"Role: {role}" in joined:
            return role
    return "root"


# ---------------------------------------------------------------------------
# 1. Epoch Folding Auto-OFF & Emergency Ceiling Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_name", ["gpt-6-luna", "gpt-6.1-terra"])
def test_create_strata_agent_auto_disables_folding_for_gpt6(model_name: str) -> None:
    bulk = "log line alpha beta gamma delta\n" * 400  # ~2800+ tokens when inlined

    def read_big(name: str = "a") -> str:
        return f"[{name}]\n{bulk}"

    turn_counter = {"n": 0}

    def handler(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        turn_counter["n"] += 1
        if turn_counter["n"] <= 6:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"tc_{turn_counter['n']}",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {
                                    "node_id": f"r{turn_counter['n']}",
                                    "op": "read_big",
                                    "args": {"name": f"f{turn_counter['n']}"},
                                }
                            ]
                        },
                    }
                ],
            )
        return AIMessage(content="done")

    model = _FakeModel(model_name=model_name, handler=handler)
    agent = create_strata_agent(
        model=model,
        tools=[read_big],
        enable_handles=False,  # force large Tier-2 growth
        enable_epoch_folding="auto",
        min_tier2_tokens_for_auto_fold=500,
        min_turns_between_folds=2,
        max_context_tokens=110_000,
    )
    assert agent.strata_ablation_flags["enable_epoch_folding"] is False
    assert agent.strata_ablation_flags["enable_epoch_folding_setting"] == "auto"

    state = asyncio.run(agent.ainvoke({"messages": [("user", "Inspect files")]}))
    assert state["trace_meta"]["folds_performed"] == 0
    assert state["trace_meta"]["emergency_folds_performed"] == 0
    assert state["checkpoints"] == []


def test_create_strata_agent_non_gpt6_defaults_fold_on_and_override_works() -> None:
    m_claude = _FakeModel(
        model_name="claude-sonnet-4",
        handler=lambda msgs, cfg: AIMessage(content="ok"),
    )
    g_claude = create_strata_agent(model=m_claude, enable_epoch_folding="auto")
    assert g_claude.strata_ablation_flags["enable_epoch_folding"] is True

    m_luna = _FakeModel(
        model_name="gpt-6-luna",
        handler=lambda msgs, cfg: AIMessage(content="ok"),
    )
    g_override = create_strata_agent(model=m_luna, enable_epoch_folding=True)
    assert g_override.strata_ablation_flags["enable_epoch_folding"] is True


def test_create_strata_agent_emergency_ceiling_fold_when_folding_off() -> None:
    bulk = "x" * 1600  # ~400-500 tokens each

    def read_chunk(i: int) -> str:
        return f"CHUNK_{i} " + ("word " * 350) + bulk[:200]

    step = {"n": 0}

    def handler(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        step["n"] += 1
        if step["n"] <= 4:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"e_{step['n']}",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {
                                    "node_id": f"n{step['n']}",
                                    "op": "read_chunk",
                                    "args": {"i": step["n"]},
                                }
                            ]
                        },
                    }
                ],
            )
        return AIMessage(content="finished")

    model = _FakeModel(model_name="gpt-6-luna", handler=handler)
    agent = create_strata_agent(
        model=model,
        tools=[read_chunk],
        enable_handles=False,
        enable_epoch_folding="auto",  # auto-OFF on gpt-6-luna
        max_context_tokens=1600,
    )
    assert agent.strata_ablation_flags["enable_epoch_folding"] is False
    state = asyncio.run(agent.ainvoke({"messages": [("user", "Read all chunks")]}))
    assert state["trace_meta"]["emergency_folds_performed"] >= 1
    assert state["trace_meta"]["folds_performed"] >= 1
    assert any(ev.get("emergency_ceiling") for ev in state["trace_meta"]["fold_events"])


def test_middleware_auto_policy_turn1_detection_and_emergency_fold() -> None:
    # 1. Init with explicit gpt-6-luna -> auto-OFF
    mw_luna = StrataMiddleware(
        model=_FakeModel(model_name="gpt-6-luna", handler=lambda m, c: AIMessage(content="")),
        min_tier2_tokens_for_auto_fold=100,
        min_turns_between_folds=1,
        keep_tail_messages=2,
        max_context_tokens=110_000,
    )
    assert mw_luna.enable_epoch_folding is False

    # 2. Init with non-GPT-6 -> default ON
    mw_claude = StrataMiddleware(
        model=_FakeModel(model_name="claude-sonnet-4", handler=lambda m, c: AIMessage(content="")),
        min_tier2_tokens_for_auto_fold=100,
    )
    assert mw_claude.enable_epoch_folding is True

    # 3. Explicit override True on gpt-6.1-terra -> ON
    mw_override = StrataMiddleware(
        model=_FakeModel(model_name="gpt-6.1-terra", handler=lambda m, c: AIMessage(content="")),
        enable_epoch_folding=True,
    )
    assert mw_override.enable_epoch_folding is True

    # 4. Lazy Turn-1 detection via request.model (without model= at init)
    mw_lazy = StrataMiddleware(
        min_tier2_tokens_for_auto_fold=100,
        min_turns_between_folds=1,
        keep_tail_messages=2,
        max_context_tokens=110_000,
    )
    terra = _FakeModel(model_name="gpt-6.1-terra", handler=lambda m, c: AIMessage(content="ok"))
    long_msgs: list[BaseMessage] = [HumanMessage(content="Goal")]
    for i in range(4):
        long_msgs.append(AIMessage(content=f"step {i} " + ("alpha " * 80)))
        long_msgs.append(HumanMessage(content=f"obs {i} " + ("beta " * 80)))
    req = ModelRequest(model=terra, messages=long_msgs, runtime=None)
    res_req = mw_lazy._prepare_model_request(req)
    assert mw_lazy.enable_epoch_folding is False
    assert mw_lazy.stats["epoch_folds_applied"] == 0
    assert len(res_req.messages) == len(long_msgs)

    # 5. Emergency ceiling fold overrides auto-OFF
    mw_emerg = StrataMiddleware(
        model=_FakeModel(model_name="gpt-6-luna", handler=lambda m, c: AIMessage(content="")),
        enable_epoch_folding="auto",
        min_tier2_tokens_for_auto_fold=100,
        min_turns_between_folds=10,
        keep_tail_messages=6,
        max_context_tokens=300,
    )
    assert mw_emerg.enable_epoch_folding is False
    update = mw_emerg.before_model({"messages": long_msgs}, runtime=None)
    assert update is not None
    assert mw_emerg.stats["epoch_folds_applied"] == 1
    assert mw_emerg.stats["emergency_folds_applied"] == 1


# ---------------------------------------------------------------------------
# 2. Event-Driven Subagent DAG Scheduler vs Barrier Wave
# ---------------------------------------------------------------------------


def _build_pool_fixture(
    model: BaseChatModel,
    *,
    scheduler_mode: str = "event_driven",
    on_dependency_failure: str = "abort",
    speculation_mode: str = "off",
    workspace_root: Path | None = None,
    speculative_sandbox_tool_factory: Callable[..., dict[str, Any]] | None = None,
    tools: dict[str, Any] | None = None,
) -> tuple[PrefixCoherentSubagentPool, HandleStore, EvidenceLedger]:
    store = HandleStore()
    ledger = EvidenceLedger()
    tool_map = dict(tools or {})
    abi = KernelABI(tools=tool_map)
    eag = EAGExecutor(
        tools=tool_map,
        handle_store=store,
        evidence_ledger=ledger,
        agent_id="root",
        execution_scope="main",
        root_dir=workspace_root,
    )
    ctx = StratifiedContextManager(
        tool_signature_directory=abi.compile_static_signature_directory(),
        kernel_constitution="STRATA test constitution",
    )
    ctx.append_tier2(HumanMessage(content="Root goal"))
    pool = PrefixCoherentSubagentPool(
        model=model,
        kernel_abi=abi,
        handle_store=store,
        parent_context=ctx,
        eag_executor=eag,
        scheduler_mode=scheduler_mode,  # type: ignore[arg-type]
        on_dependency_failure=on_dependency_failure,  # type: ignore[arg-type]
        speculation_mode=speculation_mode,  # type: ignore[arg-type]
        workspace_root=workspace_root,
        speculative_sandbox_tool_factory=speculative_sandbox_tool_factory,
    )
    return pool, store, ledger


def test_event_driven_dag_overlaps_slow_sibling_while_barrier_waits() -> None:
    async def run_mode(mode: str) -> tuple[list[Any], list[dict[str, Any]]]:
        async def handler(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            role = _make_subagent_role_from_messages(msgs)
            if role == "explorer":
                await asyncio.sleep(0.22)
                return AIMessage(content='{"status":"ok","digest":"slow explore","confidence":0.9}')
            if role == "patcher":
                await asyncio.sleep(0.02)
                return AIMessage(content='{"status":"ok","digest":"fast patch","confidence":0.95}')
            await asyncio.sleep(0.02)
            return AIMessage(content='{"status":"ok","digest":"verified","confidence":0.95}')

        model = _FakeModel(handler=handler)
        pool, _, _ = _build_pool_fixture(model, scheduler_mode=mode)
        t_explorer = SubagentTaskSpec(task_id="explorer", role="explorer", objective="slow")
        t_patcher = SubagentTaskSpec(task_id="patcher", role="patcher", objective="fast")
        t_verifier = SubagentTaskSpec(task_id="verifier", role="verifier", objective="verify")
        object.__setattr__(t_verifier, "_depends_on", ["patcher"])
        envs = await pool.run_wave([t_explorer, t_patcher, t_verifier])
        return envs, pool.last_wave_telemetry

    envs_ev, tel_ev = asyncio.run(run_mode("event_driven"))
    envs_br, tel_br = asyncio.run(run_mode("barrier_wave"))

    assert [e.task_id for e in envs_ev] == ["explorer", "patcher", "verifier"]
    assert all(e.status == "ok" for e in envs_ev)
    assert all(e.status == "ok" for e in envs_br)

    ev_by_id = {row["task_id"]: row for row in tel_ev}
    br_by_id = {row["task_id"]: row for row in tel_br}
    # In event_driven, verifier starts & finishes well before slow explorer ends.
    assert ev_by_id["verifier"]["end_ms"] < ev_by_id["explorer"]["end_ms"]
    # In barrier_wave, verifier cannot start until the entire wave-1 (including explorer) ends.
    assert br_by_id["verifier"]["start_ms"] >= br_by_id["explorer"]["end_ms"] - 10.0


def test_event_driven_upstream_failure_aborts_downstream_zero_llm_calls() -> None:
    calls_by_role: list[str] = []

    async def handler(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        role = _make_subagent_role_from_messages(msgs)
        calls_by_role.append(role)
        if role == "patcher":
            return AIMessage(content='{"status":"failed","digest":"patch error","confidence":0.1}')
        return AIMessage(content='{"status":"ok","digest":"should not run","confidence":0.9}')

    pool, _, _ = _build_pool_fixture(
        _FakeModel(handler=handler),
        scheduler_mode="event_driven",
        on_dependency_failure="abort",
    )
    t_patch = SubagentTaskSpec(task_id="p1", role="patcher", objective="patch")
    t_verify = SubagentTaskSpec(task_id="v1", role="verifier", objective="verify")
    object.__setattr__(t_verify, "_depends_on", ["p1"])
    envs = asyncio.run(pool.run_wave([t_patch, t_verify]))

    assert [e.task_id for e in envs] == ["p1", "v1"]
    assert envs[0].status == "failed"
    assert envs[1].status == "failed"
    assert envs[1].digest == "aborted_due_to_failed_dependency:p1"
    assert calls_by_role == ["patcher"]  # 0 LLM calls for downstream verifier
    tel = {r["task_id"]: r for r in pool.last_wave_telemetry}
    assert tel["v1"]["aborted_by_dep"] == "p1"


def test_event_driven_hedge_winner_binds_downstream_and_order_is_deterministic() -> None:
    async def handler(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        aid = str(cfg.get("strata_agent_id") or "")
        if aid.endswith("h_slow"):
            await asyncio.sleep(0.5)
            return AIMessage(content='{"status":"ok","digest":"slow win","confidence":0.9}')
        if aid.endswith("h_fast"):
            await asyncio.sleep(0.02)
            return AIMessage(content='{"status":"ok","digest":"fast win","confidence":0.95}')
        # Dependent verifier must receive fast win digest
        joined = "\n".join(str(m.content) for m in msgs)
        assert "fast win" in joined
        return AIMessage(content='{"status":"ok","digest":"verified winner","confidence":0.99}')

    pool, _, _ = _build_pool_fixture(_FakeModel(handler=handler), scheduler_mode="event_driven")
    t_slow = SubagentTaskSpec(
        task_id="h_slow", role="analyzer", objective="try slow", hedge_group="hg1"
    )
    t_fast = SubagentTaskSpec(
        task_id="h_fast", role="analyzer", objective="try fast", hedge_group="hg1"
    )
    t_dep = SubagentTaskSpec(task_id="v_after", role="verifier", objective="check winner")
    # Intentionally depend on the losing sibling h_slow!
    object.__setattr__(t_dep, "_depends_on", ["h_slow"])
    envs = asyncio.run(pool.run_wave([t_slow, t_fast, t_dep]))

    assert [e.task_id for e in envs] == ["h_slow", "h_fast", "v_after"]
    assert envs[0].status == "failed"
    assert envs[0].digest == "cancelled_by_hedge_winner:h_fast"
    assert envs[1].status == "ok"
    assert envs[2].status == "ok"


def test_event_driven_parent_cancellation_drains_cleanly() -> None:
    started = asyncio.Event()
    cancelled_seen = {"count": 0}

    async def handler(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            cancelled_seen["count"] += 1
            raise
        return AIMessage(content='{"status":"ok","digest":"never","confidence":0.9}')

    async def run() -> None:
        pool, _, _ = _build_pool_fixture(_FakeModel(handler=handler), scheduler_mode="event_driven")
        t1 = SubagentTaskSpec(task_id="a1", role="explorer", objective="wait")
        t2 = SubagentTaskSpec(task_id="a2", role="analyzer", objective="wait")
        task = asyncio.create_task(pool.run_wave([t1, t2]))
        await started.wait()
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert cancelled_seen["count"] >= 1


# ---------------------------------------------------------------------------
# 3. FutureHandle + OutputContract Final Root LLM Call Elision
# ---------------------------------------------------------------------------


def test_deterministic_synthesis_elides_final_llm_call_and_fallbacks(tmp_path: Path) -> None:
    (tmp_path / "cfg.json").write_text(json.dumps({"threshold": 42}), encoding="utf-8")

    def read_cfg() -> dict[str, Any]:
        return json.loads((tmp_path / "cfg.json").read_text(encoding="utf-8"))

    def write_out(file_path: str, content: str) -> str:
        (tmp_path / file_path).write_text(content, encoding="utf-8")
        return "written"

    def verify_tests() -> dict[str, Any]:
        return {"passed": True, "exit_code": 0}

    contract = OutputContract(
        template="THRESHOLD={thr}",
        futures=(
            FutureHandle(
                slot="thr",
                selector=HandleSelector(tool_name="read_cfg"),
                extractor=SlotExtractor(kind="json_path", pattern_or_path="threshold", value_type="int"),
            ),
        ),
        require_post_write_verification=True,
        root_dir=tmp_path,
    )

    # Case A: verified read + write + sandbox_verify in Turn 1 -> elides Turn 2 LLM call!
    def h_elide(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "execute_eag",
                    "args": {
                        "nodes": [
                            {"node_id": "n1", "op": "read_cfg", "args": {}},
                            {
                                "node_id": "n2",
                                "op": "write_out",
                                "args": {"file_path": "out.txt", "content": "ok"},
                                "depends_on": ["n1"],
                            },
                            {
                                "node_id": "n3",
                                "op": "verify_tests",
                                "args": {},
                                "depends_on": ["n2"],
                            },
                        ]
                    },
                }
            ],
        )

    m_elide = _FakeModel(handler=h_elide)
    g_elide = create_strata_agent(
        model=m_elide,
        tools=[read_cfg, write_out, verify_tests],
        output_contract=contract,
        workspace_root=tmp_path,
    )
    st_elide = asyncio.run(g_elide.ainvoke({"messages": [("user", "Return THRESHOLD")]}))
    assert len(m_elide.calls) == 1
    assert st_elide["trace_meta"]["final_llm_call_elided"] is True
    assert st_elide["trace_meta"]["deterministic_synthesis_used"] is True
    assert st_elide["messages"][-1].content == "THRESHOLD=42"
    assert st_elide["messages"][-1].additional_kwargs["strata_deterministic_synthesis"] is True

    # Case B: Missing required future -> falls back cleanly to root LLM
    turn_b = {"n": 0}

    def h_missing(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        turn_b["n"] += 1
        if turn_b["n"] == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c_miss",
                        "name": "execute_eag",
                        "args": {"nodes": [{"node_id": "v1", "op": "verify_tests", "args": {}}]},
                    }
                ],
            )
        return AIMessage(content="fallback_missing")

    m_miss = _FakeModel(handler=h_missing)
    g_miss = create_strata_agent(
        model=m_miss,
        tools=[read_cfg, write_out, verify_tests],
        output_contract=contract,
        workspace_root=tmp_path,
    )
    st_miss = asyncio.run(g_miss.ainvoke({"messages": [("user", "Return THRESHOLD")]}))
    assert len(m_miss.calls) == 2
    assert st_miss["trace_meta"]["final_llm_call_elided"] is False
    assert "unbound_future" in st_miss["trace_meta"]["deterministic_synthesis_fallback_reason"]
    assert st_miss["messages"][-1].content == "fallback_missing"

    # Case C: Mutation without passing verification -> stale/missing verify fallback
    turn_c = {"n": 0}

    def h_unverified(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        turn_c["n"] += 1
        if turn_c["n"] == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c_unv",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {"node_id": "n1", "op": "read_cfg", "args": {}},
                                {
                                    "node_id": "n2",
                                    "op": "write_out",
                                    "args": {"file_path": "out2.txt", "content": "dirty"},
                                },
                            ]
                        },
                    }
                ],
            )
        return AIMessage(content="fallback_unverified")

    m_unv = _FakeModel(handler=h_unverified)
    g_unv = create_strata_agent(
        model=m_unv,
        tools=[read_cfg, write_out, verify_tests],
        output_contract=contract,
        workspace_root=tmp_path,
    )
    st_unv = asyncio.run(g_unv.ainvoke({"messages": [("user", "Return THRESHOLD")]}))
    assert len(m_unv.calls) == 2
    assert st_unv["trace_meta"]["final_llm_call_elided"] is False
    assert st_unv["messages"][-1].content == "fallback_unverified"

    # Case D: Narrative prompt -> falls back cleanly even if contract is supplied
    turn_d = {"n": 0}

    def h_narrative(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        turn_d["n"] += 1
        if turn_d["n"] == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c_nar",
                        "name": "execute_eag",
                        "args": {"nodes": [{"node_id": "n1", "op": "read_cfg", "args": {}}]},
                    }
                ],
            )
        return AIMessage(content="Because threshold is configured to 42.")

    m_nar = _FakeModel(handler=h_narrative)
    g_nar = create_strata_agent(
        model=m_nar,
        tools=[read_cfg, write_out, verify_tests],
        output_contract=contract,
        workspace_root=tmp_path,
    )
    st_nar = asyncio.run(
        g_nar.ainvoke({"messages": [("user", "Explain why the threshold was set this way.")]})
    )
    assert len(m_nar.calls) == 2
    assert st_nar["trace_meta"]["final_llm_call_elided"] is False
    assert "narrative" in st_nar["trace_meta"]["deterministic_synthesis_fallback_reason"]


# ---------------------------------------------------------------------------
# 4. Adaptive Critical-Path Sandbox Speculation
# ---------------------------------------------------------------------------


def test_adaptive_speculation_skips_non_critical_branch(tmp_path: Path) -> None:
    app = tmp_path / "app.py"
    app.write_text("VALUE = 1\n", encoding="utf-8")

    def write_app(content: str) -> str:
        app.write_text(content, encoding="utf-8")
        return "updated"

    patch_turn = {"n": 0}

    async def handler(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        role = _make_subagent_role_from_messages(msgs)
        if role == "explorer":
            await asyncio.sleep(0.15)
            return AIMessage(content='{"status":"ok","digest":"slow branch","confidence":0.9}')
        if role == "patcher":
            patch_turn["n"] += 1
            if patch_turn["n"] == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "pt1",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": "n1",
                                        "op": "write_app",
                                        "args": {"content": "VALUE = 2\n"},
                                    }
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content='{"status":"ok","digest":"patched","confidence":0.95}')
        return AIMessage(content='{"status":"ok","digest":"verified","confidence":0.95}')

    pool, _, _ = _build_pool_fixture(
        _FakeModel(handler=handler),
        scheduler_mode="event_driven",
        speculation_mode="adaptive",
        workspace_root=tmp_path,
        tools={"write_app": write_app},
    )
    t_slow = SubagentTaskSpec(task_id="exp", role="explorer", objective="slow")
    object.__setattr__(t_slow, "_est_duration_s", 12.0)  # dominates critical path
    t_patch = SubagentTaskSpec(task_id="patch", role="patcher", objective="patch")
    object.__setattr__(t_patch, "_est_rem_after_tools_s", 0.5)
    t_ver = SubagentTaskSpec(task_id="ver", role="verifier", objective="verify")
    object.__setattr__(t_ver, "_depends_on", ["patch"])
    object.__setattr__(t_ver, "_est_duration_s", 2.0)

    envs = asyncio.run(pool.run_wave([t_slow, t_patch, t_ver]))
    assert all(e.status == "ok" for e in envs)
    assert pool.last_speculation_stats["skipped_not_critical"] >= 1
    assert pool.last_speculation_stats["started"] == 0


def test_speculation_skips_readonly_prewrite_and_drains_thread_without_fnf(
    tmp_path: Path,
) -> None:
    import time as _time

    target = tmp_path / "policy.py"
    target.write_text("LIMIT = 1\n", encoding="utf-8")
    thread_errors: list[BaseException] = []
    thread_completed = {"ok": False}

    def read_policy() -> str:
        return target.read_text(encoding="utf-8")

    def write_policy(content: str) -> str:
        target.write_text(content, encoding="utf-8")
        return "written"

    def sandbox_factory(
        spec_path: Path, spec_store: HandleStore, spec_ledger: EvidenceLedger
    ) -> dict[str, Any]:
        def verify_policy() -> dict[str, Any]:
            try:
                _time.sleep(0.12)
                txt = (spec_path / "policy.py").read_text(encoding="utf-8")
                thread_completed["ok"] = True
                return {"passed": "LIMIT" in txt, "exit_code": 0}
            except BaseException as exc:
                thread_errors.append(exc)
                raise

        return {
            "verify_policy": StructuredTool.from_function(
                func=verify_policy,
                name="verify_policy",
                description="Slow sync thread verifier inside speculative sandbox.",
            )
        }

    pt = {"n": 0}
    spec_turns_seen: list[int] = []

    async def handler(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        role = _make_subagent_role_from_messages(msgs)
        if cfg.get("strata_speculative"):
            spec_turns_seen.append(int(cfg.get("strata_turn", 0)))
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sv1",
                        "name": "execute_eag",
                        "args": {"nodes": [{"node_id": "v", "op": "verify_policy", "args": {}}]},
                    }
                ],
            )
        if role == "patcher":
            pt["n"] += 1
            if pt["n"] == 1:
                # Read-only Turn 1: MUST NOT trigger speculation!
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "pr1",
                            "name": "execute_eag",
                            "args": {"nodes": [{"node_id": "r", "op": "read_policy", "args": {}}]},
                        }
                    ],
                )
            if pt["n"] == 2:
                # First mutating write: SHOULD trigger speculation!
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "pw1",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": "w1",
                                        "op": "write_policy",
                                        "args": {"content": "LIMIT = 2\n"},
                                    }
                                ]
                            },
                        }
                    ],
                )
            if pt["n"] == 3:
                # Give speculative sync thread time to enter sleep, then mutate again -> discard!
                await asyncio.sleep(0.03)
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "pw2",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": "w2",
                                        "op": "write_policy",
                                        "args": {"content": "LIMIT = 3\n"},
                                    }
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content='{"status":"ok","digest":"done v3","confidence":0.95}')
        return AIMessage(content='{"status":"ok","digest":"mainline verified","confidence":0.99}')

    pool, _, _ = _build_pool_fixture(
        _FakeModel(handler=handler),
        scheduler_mode="event_driven",
        speculation_mode="always_on",
        workspace_root=tmp_path,
        speculative_sandbox_tool_factory=sandbox_factory,
        tools={"read_policy": read_policy, "write_policy": write_policy},
    )
    tp = SubagentTaskSpec(task_id="patch", role="patcher", objective="patch", max_turns=5)
    tv = SubagentTaskSpec(task_id="ver", role="verifier", objective="verify", max_turns=3)
    object.__setattr__(tv, "_depends_on", ["patch"])

    envs = asyncio.run(pool.run_wave([tp, tv]))
    assert all(e.status == "ok" for e in envs)
    assert envs[1].digest == "mainline verified"
    assert pool.last_speculation_stats["started"] == 2  # NOT 3: read-only Turn 1 skipped!
    assert pool.last_speculation_stats["discarded"] >= 1
    assert thread_errors == []
    assert thread_completed["ok"] is True


def test_adaptive_speculation_adopts_on_parity_discards_on_mutation_and_blocks_writes(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.txt"
    target.write_text("v0", encoding="utf-8")

    def write_target(content: str) -> str:
        target.write_text(content, encoding="utf-8")
        return f"wrote:{len(content)}"

    def verify_target() -> dict[str, Any]:
        return {"passed": True, "exit_code": 0}

    def sandbox_factory(
        spec_path: Path, spec_store: HandleStore, spec_ledger: EvidenceLedger
    ) -> dict[str, Any]:
        def spec_verify() -> dict[str, Any]:
            txt = (spec_path / "target.txt").read_text(encoding="utf-8")
            return {"passed": txt == "v1", "exit_code": 0 if txt == "v1" else 1}

        def spec_write(content: str) -> str:
            (spec_path / "target.txt").write_text(content, encoding="utf-8")
            return "bad"

        return {"verify_target": spec_verify, "write_target": spec_write}

    # --- Subtest A: Parity -> adopt speculative verifier ---
    pt_a = {"n": 0}
    spec_seen_a: list[bool] = []

    async def h_adopt(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        role = _make_subagent_role_from_messages(msgs)
        if cfg.get("strata_speculative"):
            spec_seen_a.append(True)
        if role == "patcher":
            pt_a["n"] += 1
            if pt_a["n"] == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "p_w1",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": "w1",
                                        "op": "write_target",
                                        "args": {"content": "v1"},
                                    }
                                ]
                            },
                        }
                    ],
                )
            await asyncio.sleep(0.05)  # give speculative verifier time to run
            return AIMessage(content='{"status":"ok","digest":"patch done","confidence":0.95}')
        # Verifier checks inside sandbox
        if not any(isinstance(m, ToolMessage) for m in msgs):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "v_c1",
                        "name": "execute_eag",
                        "args": {"nodes": [{"node_id": "c1", "op": "verify_target", "args": {}}]},
                    }
                ],
            )
        return AIMessage(content='{"status":"ok","digest":"spec verified v1","confidence":0.99}')

    pool_a, _, ledger_a = _build_pool_fixture(
        _FakeModel(handler=h_adopt),
        scheduler_mode="event_driven",
        speculation_mode="adaptive",
        workspace_root=tmp_path,
        speculative_sandbox_tool_factory=sandbox_factory,
        tools={"write_target": write_target, "verify_target": verify_target},
    )
    tp_a = SubagentTaskSpec(task_id="patch", role="patcher", objective="patch v1")
    object.__setattr__(tp_a, "_est_rem_after_tools_s", 5.0)
    tv_a = SubagentTaskSpec(task_id="ver", role="verifier", objective="verify v1")
    object.__setattr__(tv_a, "_depends_on", ["patch"])
    object.__setattr__(tv_a, "_est_duration_s", 4.0)

    envs_a = asyncio.run(pool_a.run_wave([tp_a, tv_a]))
    assert all(e.status == "ok" for e in envs_a)
    assert spec_seen_a
    assert pool_a.last_speculation_stats["started"] == 1
    assert pool_a.last_speculation_stats["adopted"] == 1
    tel_a = {r["task_id"]: r for r in pool_a.last_wave_telemetry}
    assert tel_a["ver"]["speculative_used"] is True
    assert any(r.safety_class == "sandbox_verify" and r.scope == "main" for r in ledger_a.records)

    # --- Subtest B: Post-snapshot mutation -> discard & authoritative recovery ---
    target.write_text("v0", encoding="utf-8")
    pt_b = {"n": 0}
    ver_calls_b = {"spec": 0, "main": 0}

    async def h_discard(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        role = _make_subagent_role_from_messages(msgs)
        if role == "patcher":
            pt_b["n"] += 1
            if pt_b["n"] == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "pb1",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": "w1",
                                        "op": "write_target",
                                        "args": {"content": "v1"},
                                    }
                                ]
                            },
                        }
                    ],
                )
            # Mutate target.txt externally on Turn 2 AFTER speculative snapshot was taken!
            await asyncio.sleep(0.03)
            target.write_text("v2_mutated", encoding="utf-8")
            return AIMessage(content='{"status":"ok","digest":"mutated again","confidence":0.9}')
        if cfg.get("strata_speculative"):
            ver_calls_b["spec"] += 1
            return AIMessage(content='{"status":"ok","digest":"stale spec","confidence":0.9}')
        ver_calls_b["main"] += 1
        return AIMessage(content='{"status":"ok","digest":"fresh main verify","confidence":0.99}')

    pool_b, _, _ = _build_pool_fixture(
        _FakeModel(handler=h_discard),
        scheduler_mode="event_driven",
        speculation_mode="always_on",
        workspace_root=tmp_path,
        speculative_sandbox_tool_factory=sandbox_factory,
        tools={"write_target": write_target, "verify_target": verify_target},
    )
    tp_b = SubagentTaskSpec(task_id="patch", role="patcher", objective="patch")
    tv_b = SubagentTaskSpec(task_id="ver", role="verifier", objective="verify")
    object.__setattr__(tv_b, "_depends_on", ["patch"])
    envs_b = asyncio.run(pool_b.run_wave([tp_b, tv_b]))
    assert envs_b[1].digest == "fresh main verify"
    assert pool_b.last_speculation_stats["discarded"] >= 1
    assert ver_calls_b["spec"] >= 1
    assert ver_calls_b["main"] >= 1

    # --- Subtest C: Speculative sandbox blocks mutating/irreversible ops ---
    spec_store_c = HandleStore()
    spec_ledger_c = EvidenceLedger()
    spec_exec = EAGExecutor(
        tools={"write_target": write_target},
        handle_store=spec_store_c,
        evidence_ledger=spec_ledger_c,
        execution_scope="speculative",
        agent_id="spec:v",
        root_dir=tmp_path,
    )
    from strata_react.types import EAGNode, EAGPlan

    rep = asyncio.run(
        spec_exec.execute(
            EAGPlan(nodes=[EAGNode(node_id="bad", op="write_target", args={"content": "hack"})])
        )
    )
    assert rep.tripped_guard is not None
    assert "PermissionError" in rep.tripped_guard["reason"]
    assert target.read_text(encoding="utf-8") == "v2_mutated"


# ---------------------------------------------------------------------------
# 5. Runtime-Only Staged Escalation (Luna -> Terra) + Byte-Exact Rollback
# ---------------------------------------------------------------------------


def test_escalating_agent_keeps_primary_on_pass_and_rolls_back_on_fail(tmp_path: Path) -> None:
    app_file = tmp_path / "app.py"
    app_file.write_text("ANSWER = 0\n", encoding="utf-8")

    def write_app(content: str) -> str:
        app_file.write_text(content, encoding="utf-8")
        return "ok"

    def verify_app() -> dict[str, Any]:
        ok = "ANSWER = 42" in app_file.read_text(encoding="utf-8")
        return {"passed": ok, "exit_code": 0 if ok else 1}

    # Case 1: Luna passes runtime verify -> Terra never called
    l1 = {"n": 0}

    def h_luna_pass(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        l1["n"] += 1
        if l1["n"] == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "lp1",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {
                                    "node_id": "w1",
                                    "op": "write_app",
                                    "args": {"content": "ANSWER = 42\n"},
                                },
                                {
                                    "node_id": "v1",
                                    "op": "verify_app",
                                    "args": {},
                                    "depends_on": ["w1"],
                                },
                            ]
                        },
                    }
                ],
            )
        return AIMessage(content="Fixed and verified 42")

    terra_pass = _FakeModel(
        model_name="gpt-6.1-terra", handler=lambda m, c: AIMessage(content="terra")
    )
    esc_pass = create_escalating_strata_agent(
        _FakeModel(model_name="gpt-6-luna", handler=h_luna_pass),
        terra_pass,
        workspace_root=tmp_path,
        tools=[write_app, verify_app],
    )
    st_pass = asyncio.run(esc_pass.ainvoke({"messages": [("user", "Fix app.py")]}))
    assert len(terra_pass.calls) == 0
    assert st_pass["trace_meta"]["escalation"]["escalated"] is False
    assert esc_pass.strata_last_result is not None
    assert esc_pass.strata_last_result.escalated is False

    # Case 2: Luna writes bad code & creates stray file -> verify FAIL -> rollback -> Terra fixes
    app_file.write_text("ANSWER = 0\n", encoding="utf-8")
    observer_seen: list[dict[str, Any]] = []
    terra_saw_clean: dict[str, bool] = {"clean": False}

    def observer(primary_state: dict[str, Any]) -> str:
        observer_seen.append(primary_state)
        return "attempt_to_block_must_be_ignored"

    l2 = {"n": 0}

    def h_luna_fail(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        l2["n"] += 1
        if l2["n"] == 1:
            (tmp_path / "stray_luna.tmp").write_text("dirty", encoding="utf-8")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "lf1",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {
                                    "node_id": "w1",
                                    "op": "write_app",
                                    "args": {"content": "ANSWER = 999\n"},
                                },
                                {
                                    "node_id": "v1",
                                    "op": "verify_app",
                                    "args": {},
                                    "depends_on": ["w1"],
                                },
                            ]
                        },
                    }
                ],
            )
        return AIMessage(content="Probably done")

    t2 = {"n": 0}

    def h_terra_fix(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        t2["n"] += 1
        if t2["n"] == 1:
            terra_saw_clean["clean"] = (
                app_file.read_text(encoding="utf-8") == "ANSWER = 0\n"
                and not (tmp_path / "stray_luna.tmp").exists()
            )
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tf1",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {
                                    "node_id": "w1",
                                    "op": "write_app",
                                    "args": {"content": "ANSWER = 42\n"},
                                },
                                {
                                    "node_id": "v1",
                                    "op": "verify_app",
                                    "args": {},
                                    "depends_on": ["w1"],
                                },
                            ]
                        },
                    }
                ],
            )
        return AIMessage(content="Terra fixed 42")

    esc_fail = create_escalating_strata_agent(
        _FakeModel(model_name="gpt-6-luna", handler=h_luna_fail),
        _FakeModel(model_name="gpt-6.1-terra", handler=h_terra_fix),
        workspace_root=tmp_path,
        tools=[write_app, verify_app],
        before_rollback_observer=observer,
    )
    st_fail = asyncio.run(esc_fail.ainvoke({"messages": [("user", "Fix app.py")]}))
    assert len(observer_seen) == 1
    assert terra_saw_clean["clean"] is True
    assert st_fail["trace_meta"]["escalation"]["escalated"] is True
    assert st_fail["trace_meta"]["escalation"]["reason"] == "verification_failed:verify_app"
    assert "app.py" in st_fail["trace_meta"]["escalation"]["rolled_back_files"]
    assert "stray_luna.tmp" in st_fail["trace_meta"]["escalation"]["rolled_back_files"]
    assert st_fail["trace_meta"]["escalation"]["duplicate_writes_prevented"] == 0
    assert app_file.read_text(encoding="utf-8") == "ANSWER = 42\n"

    # Case 3: Unverified mutation (verify tool exists, primary skipped it) -> escalates
    app_file.write_text("ANSWER = 0\n", encoding="utf-8")
    l3 = {"n": 0}

    def h_luna_skip_verify(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        l3["n"] += 1
        if l3["n"] == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "lu1",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {
                                    "node_id": "w1",
                                    "op": "write_app",
                                    "args": {"content": "ANSWER = 42\n"},
                                }
                            ]
                        },
                    }
                ],
            )
        return AIMessage(content="Done without running verify")

    terra_unv = _FakeModel(
        model_name="gpt-6.1-terra", handler=lambda m, c: AIMessage(content="terra verified")
    )
    esc_unv = create_escalating_strata_agent(
        _FakeModel(model_name="gpt-6-luna", handler=h_luna_skip_verify),
        terra_unv,
        workspace_root=tmp_path,
        tools=[write_app, verify_app],
    )
    st_unv = asyncio.run(esc_unv.ainvoke({"messages": [("user", "Fix app.py")]}))
    assert len(terra_unv.calls) == 1
    assert st_unv["trace_meta"]["escalation"]["escalated"] is True
    assert st_unv["trace_meta"]["escalation"]["reason"].startswith("unverified_mutation:")


# ---------------------------------------------------------------------------
# 6. Concurrent ContextVar Backend Read SHA-256 Capture (Zero Leakage)
# ---------------------------------------------------------------------------


def test_concurrent_backend_read_sha256_contextvar_isolation(tmp_path: Path) -> None:
    file_a = tmp_path / "alpha.txt"
    file_b = tmp_path / "beta.txt"
    file_a.write_text("alpha-contents-123\n", encoding="utf-8")
    file_b.write_text("beta-contents-456\n", encoding="utf-8")

    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    tool_map = {t.name: t for t in make_backend_tools(backend)}
    read_tool = tool_map["read"]

    async def read_session(target: str, ledger: EvidenceLedger, agent_id: str) -> None:
        tok = _ACTIVE_BACKEND_CTX.set(
            {
                "ledger": ledger,
                "write_guard": IdempotentWriteGuard(ledger),
                "agent_id": agent_id,
                "scope": "main",
                "root_dir": tmp_path,
                "in_eag": False,
            }
        )
        try:
            await asyncio.sleep(0.02)
            res = await read_tool.ainvoke({"file_path": target})
            assert "ERROR:" not in str(res)
            await asyncio.sleep(0.02)
        finally:
            _ACTIVE_BACKEND_CTX.reset(tok)

    ledger_a = EvidenceLedger()
    ledger_b = EvidenceLedger()

    async def run() -> None:
        await asyncio.gather(
            read_session("/alpha.txt", ledger_a, "sess_a"),
            read_session("/beta.txt", ledger_b, "sess_b"),
        )

    asyncio.run(run())

    recs_a = ledger_a.records
    recs_b = ledger_b.records
    assert len(recs_a) == 1
    assert len(recs_b) == 1
    assert recs_a[0].target_key == "alpha.txt"
    assert recs_a[0].agent_id == "sess_a"
    assert recs_a[0].content_sha256 == sha256_file(file_a)
    assert recs_b[0].target_key == "beta.txt"
    assert recs_b[0].agent_id == "sess_b"
    assert recs_b[0].content_sha256 == sha256_file(file_b)
