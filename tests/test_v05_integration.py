"""End-to-end Phase 2B integration tests for STRATA-ReAct v0.5.0."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import hashlib
from pathlib import Path
from typing import Any

from deepagents.backends.filesystem import FilesystemBackend
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableBinding
from pydantic import ConfigDict, PrivateAttr

import strata_react
from strata_react import (
    AutoCommitDecision,
    CascadeDriftMonitor,
    CommitLedger,
    CoWStaggeredCascadeRunner,
    KernelABI,
    OnlineHorizonEstimator,
    SchedulerMetrics,
    SlackGatedSpecVerifyPolicy,
    TransactionalOverlayBackend,
    __version__,
    build_structured_checkpoint,
    create_strata_agent,
    evaluate_verified_turn1_commit,
    safe_ast_eval,
    should_fold_epoch_adaptive,
    verify_pool_prefix_coherence,
)
from strata_react.types import SubagentTaskSpec

EXPECTED_ABI_BYTES = 2162
EXPECTED_ABI_SHA256 = "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"


class _ScriptedModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model_name: str = "fake-model"
    _handler: Any = PrivateAttr()
    _calls: list[dict[str, Any]] = PrivateAttr(default_factory=list)

    def __init__(self, handler: Any, model_name: str = "fake-model", **kwargs: Any) -> None:
        super().__init__(model_name=model_name, **kwargs)
        self._handler = handler
        self._calls = []

    @property
    def _llm_type(self) -> str:
        return "scripted-v05-model"

    @property
    def recorded_calls(self) -> list[dict[str, Any]]:
        return list(self._calls)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, BaseMessage]:
        return RunnableBinding(bound=self, kwargs={"tools": list(tools), **kwargs})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        res = self._handler(messages, len(self._calls) + 1)
        self._calls.append({"messages": list(messages)})
        return ChatResult(generations=[ChatGeneration(message=res)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        res = self._handler(messages, len(self._calls) + 1)
        if asyncio.iscoroutine(res):
            res = await res
        self._calls.append({"messages": list(messages)})
        return ChatResult(generations=[ChatGeneration(message=res)])


def test_version_exports_and_kernel_abi_invariance() -> None:
    assert __version__ == "0.5.0"
    for sym in (
        TransactionalOverlayBackend,
        CommitLedger,
        SlackGatedSpecVerifyPolicy,
        CascadeDriftMonitor,
        CoWStaggeredCascadeRunner,
        OnlineHorizonEstimator,
        should_fold_epoch_adaptive,
        build_structured_checkpoint,
        safe_ast_eval,
        SchedulerMetrics,
        AutoCommitDecision,
        evaluate_verified_turn1_commit,
        verify_pool_prefix_coherence,
    ):
        assert sym is not None
    assert hasattr(strata_react, "create_strata_agent")

    abi_json = KernelABI().serialized_tools_json()
    assert len(abi_json) == EXPECTED_ABI_BYTES
    assert hashlib.sha256(abi_json.encode("utf-8")).hexdigest() == EXPECTED_ABI_SHA256


def test_e2e_abort_all_multi_file_rollback_and_clean_commit(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("a = 0\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("b = 0\n", encoding="utf-8")
    fs = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)

    def _root(messages: list[BaseMessage], turn: int) -> AIMessage:
        if turn == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "execute_eag",
                        "args": {
                            "goal_note": "failing_multi_edit",
                            "nodes": [
                                {"node_id": "e1", "op": "edit", "args": {"file_path": "/a.py", "old_string": "0", "new_string": "1"}},
                                {"node_id": "e2", "op": "edit", "args": {"file_path": "/b.py", "old_string": "0", "new_string": "2"}, "depends_on": ["e1"]},
                                {
                                    "node_id": "chk",
                                    "op": "read",
                                    "args": {"file_path": "/b.py"},
                                    "depends_on": ["e2"],
                                    "guards": [{"kind": "contains", "params": {"text": "EXPECTED_MISSING"}, "on_fail": "abort_all"}],
                                },
                            ],
                        },
                    }
                ],
            )
        if turn == 2:
            # Verify prior failed wave left ZERO partial edits on disk before applying valid wave.
            assert (tmp_path / "a.py").read_text(encoding="utf-8") == "a = 0\n"
            assert (tmp_path / "b.py").read_text(encoding="utf-8") == "b = 0\n"
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "execute_eag",
                        "args": {
                            "goal_note": "valid_multi_edit",
                            "nodes": [
                                {"node_id": "e1", "op": "edit", "args": {"file_path": "/a.py", "old_string": "0", "new_string": "10"}},
                                {"node_id": "e2", "op": "edit", "args": {"file_path": "/b.py", "old_string": "0", "new_string": "20"}, "depends_on": ["e1"]},
                                {
                                    "node_id": "chk",
                                    "op": "read",
                                    "args": {"file_path": "/b.py"},
                                    "depends_on": ["e2"],
                                    "guards": [{"kind": "contains", "params": {"text": "b = 20"}, "on_fail": "abort_all"}],
                                },
                            ],
                        },
                    }
                ],
            )
        return AIMessage(content="DONE")

    graph = create_strata_agent(model=_ScriptedModel(_root), backend=fs)
    assert graph.strata_version == "0.5.0"
    assert isinstance(graph.strata_commit_ledger, CommitLedger)
    assert graph.strata_ablation_flags["enable_transactions"] is True
    assert graph.strata_ablation_flags["enable_continuous_dag"] is True
    assert graph.strata_ablation_flags["fold_account_for_tail_shift"] is True
    assert graph.strata_ablation_flags["use_structured_checkpoints"] is True
    assert graph.strata_ablation_flags["enable_adaptive_horizon"] is False

    asyncio.run(graph.ainvoke({"messages": [HumanMessage(content="Patch a and b safely.")]}))
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "a = 10\n"
    assert (tmp_path / "b.py").read_text(encoding="utf-8") == "b = 20\n"
    assert graph.strata_commit_ledger.global_version >= 1


def test_concurrent_mutating_subagent_isolation_and_catalog_lookup(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text("val = 'orig'\n", encoding="utf-8")
    fs = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)

    async def _sub_handler(messages: list[BaseMessage], _global_turn: int) -> AIMessage:
        joined = " ".join(str(m.content) for m in messages)
        tool_turns = sum(1 for m in messages if m.type == "tool")
        if "CATALOG_CHECK" in joined:
            if tool_turns == 0:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "cat1", "name": "inspect_handle", "args": {"handle_id": "$h_tool_catalog", "limit": 20}}],
                )
            assert "read" in str(messages[-1].content) or "edit" in str(messages[-1].content)
            return AIMessage(content='{"status":"ok","digest":"catalog inspected","confidence":0.95}')
        if "WINNER_PATCH" in joined:
            if tool_turns == 0:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "w1",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {"node_id": "ed", "op": "edit", "args": {"file_path": "/target.py", "old_string": "orig", "new_string": "winner"}}
                                ]
                            },
                        }
                    ],
                )
            return AIMessage(content='{"status":"ok","digest":"patched winner","confidence":0.99}')
        # LOSER_PATCH modifies file inside isolated overlay, then returns failed -> must rollback!
        if tool_turns == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "l1",
                        "name": "execute_eag",
                        "args": {
                            "nodes": [
                                {"node_id": "ed", "op": "edit", "args": {"file_path": "/target.py", "old_string": "orig", "new_string": "loser_corrupt"}}
                            ]
                        },
                    }
                ],
            )
        return AIMessage(content='{"status":"failed","digest":"aborted loser","confidence":0.0}')

    model = _ScriptedModel(_sub_handler)
    graph = create_strata_agent(model=model, backend=fs)
    pool = graph.strata_subagent_pool
    specs = [
        SubagentTaskSpec(task_id="cat", role="explorer", objective="CATALOG_CHECK", max_turns=3),
        SubagentTaskSpec(task_id="win", role="patcher", objective="WINNER_PATCH", max_turns=3),
        SubagentTaskSpec(task_id="lose", role="patcher", objective="LOSER_PATCH", max_turns=3),
    ]
    envelopes = asyncio.run(pool.run_wave(specs))
    by_id = {e.task_id: e for e in envelopes}
    assert by_id["cat"].status == "ok"
    assert by_id["win"].status == "ok"
    assert by_id["lose"].status == "failed"
    assert (tmp_path / "target.py").read_text(encoding="utf-8") == "val = 'winner'\n"


def test_role_models_prefix_coherence_and_continuous_dag_ablation() -> None:
    def _simple_reply(_messages: list[BaseMessage], _turn: int) -> AIMessage:
        return AIMessage(content='{"status":"ok","digest":"done","confidence":0.95}')

    parent_m = _ScriptedModel(_simple_reply, model_name="gpt-6.1-terra")
    explorer_m = _ScriptedModel(_simple_reply, model_name="gpt-6-luna")

    graph_on = create_strata_agent(
        model=parent_m,
        role_models={"explorer": explorer_m, "patcher": parent_m},
        role_model_names={"explorer": "gpt-6-luna", "patcher": "gpt-6.1-terra"},
        enable_continuous_dag=True,
    )
    wire_records: list[dict[str, Any]] = []
    specs = [
        SubagentTaskSpec(task_id="e1", role="explorer", objective="find auth", max_turns=1),
        SubagentTaskSpec(task_id="e2", role="explorer", objective="find billing", max_turns=1),
        SubagentTaskSpec(task_id="p1", role="patcher", objective="patch cfg", max_turns=1),
    ]
    asyncio.run(
        graph_on.strata_subagent_pool.run_wave(
            specs,
            wire_recorder=lambda r: wire_records.append(r),
        )
    )
    coh = verify_pool_prefix_coherence(wire_records)
    assert coh["all_pools_coherent"] is True
    assert len(explorer_m.recorded_calls) == 2
    assert len(parent_m.recorded_calls) == 1

    graph_off = create_strata_agent(model=parent_m, enable_continuous_dag=False)
    assert graph_off.strata_ablation_flags["enable_continuous_dag"] is False
    assert graph_off.strata_subagent_pool._enable_continuous_dag is False


def test_structured_checkpoint_retention_across_fold() -> None:
    graph = create_strata_agent(
        model=_ScriptedModel(lambda _m, _t: AIMessage(content="ok")),
        use_structured_checkpoints=True,
        max_checkpoint_tokens=90,
        fold_account_for_tail_shift=True,
    )
    ctx = graph.strata_context
    assert ctx.use_structured_checkpoints is True
    assert ctx.fold_account_for_tail_shift is True
    from langchain_core.messages import ToolMessage

    h = graph.strata_handle_store.put([{"service": "auth", "latency_ms": 910}], label="metrics")
    ctx.append_tier2(HumanMessage(content="Investigate ticket GRANT-V2-8843."))
    ctx.append_tier2(ToolMessage(content="verified backoff_base=3 latency_ms=910", name="read", tool_call_id="r1"))
    cp = ctx.maybe_fold_epoch(
        completed_subgoal="Checked metrics",
        active_handles=[h.handle_id],
        next_objective="Apply patch",
        force=True,
    )
    assert cp is not None
    rendered = ctx.tier1_blocks[-1]
    assert "GRANT-V2-8843" in rendered
    assert "backoff_base=3" in rendered
    assert h.handle_id in rendered
