"""Reproduction tests for StrataMiddleware persistence & create_strata_agent isolation."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from strata_react import StrataMiddleware, create_strata_agent


def _msg_text(msg: BaseMessage) -> str:
    if isinstance(msg.content, str):
        return msg.content
    if isinstance(msg.content, list):
        parts: list[str] = []
        for b in msg.content:
            if isinstance(b, str):
                parts.append(b)
            elif isinstance(b, dict) and "text" in b:
                parts.append(str(b["text"]))
        return "\n".join(parts)
    return str(msg.content)


class _ScriptedChatModel(BaseChatModel):
    responder: Any = None
    calls: list[dict[str, Any]] = []

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "repro-scripted-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ScriptedChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        out = self.responder(list(messages), {})
        if not isinstance(out, AIMessage):
            out = AIMessage(content=str(out))
        self.calls.append({"messages": list(messages), "output": out, "configurable": {}})
        return ChatResult(generations=[ChatGeneration(message=out)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        out = self.responder(list(messages), {})
        if asyncio.iscoroutine(out):
            out = await out
        if not isinstance(out, AIMessage):
            out = AIMessage(content=str(out))
        self.calls.append({"messages": list(messages), "output": out, "configurable": {}})
        return ChatResult(generations=[ChatGeneration(message=out)])

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        msgs = list(input)
        cfg = (config or {}).get("configurable", {})
        out = self.responder(msgs, cfg)
        if not isinstance(out, AIMessage):
            out = AIMessage(content=str(out))
        self.calls.append({"messages": msgs, "output": out, "configurable": dict(cfg)})
        return out

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        msgs = list(input)
        cfg = (config or {}).get("configurable", {})
        out = self.responder(msgs, cfg)
        if asyncio.iscoroutine(out):
            out = await out
        if not isinstance(out, AIMessage):
            out = AIMessage(content=str(out))
        self.calls.append({"messages": msgs, "output": out, "configurable": dict(cfg)})
        return out


def test_repro_1_strata_middleware_post_fold_prefix_and_counter(tmp_path: Any) -> None:
    """Fold #1 persists into state; Calls 5-6 don't re-fold; Call 7 creates Fold #2."""
    big_chunk = "ROW " + ("verbose_payload_chunk_" * 45)
    (tmp_path / "big1.txt").write_text(big_chunk, encoding="utf-8")
    (tmp_path / "big2.txt").write_text("BIG2 " + ("second_fold_chunk_" * 45), encoding="utf-8")
    (tmp_path / "tiny.txt").write_text("ok_tiny", encoding="utf-8")

    turn_box = {"n": 0}

    def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        turn_box["n"] += 1
        t = turn_box["n"]
        if t == 1:
            return AIMessage(
                content=[
                    {"type": "thinking", "thinking": "internal t1", "signature": "sig_t1"},
                    {"type": "text", "text": "reading big1"},
                ],
                tool_calls=[{"id": "c1", "name": "read_file", "args": {"file_path": "/big1.txt"}}],
            )
        if t == 2:
            return AIMessage(
                content="",
                tool_calls=[{"id": "c2", "name": "read_file", "args": {"file_path": "/big1.txt"}}],
            )
        if t == 3:
            return AIMessage(
                content="",
                tool_calls=[{"id": "c3", "name": "read_file", "args": {"file_path": "/tiny.txt"}}],
            )
        if t == 4:
            return AIMessage(
                content="",
                tool_calls=[{"id": "c4", "name": "read_file", "args": {"file_path": "/tiny.txt"}}],
            )
        if t == 5:
            return AIMessage(
                content="",
                tool_calls=[{"id": "c5", "name": "read_file", "args": {"file_path": "/tiny.txt"}}],
            )
        if t == 6:
            return AIMessage(
                content="",
                tool_calls=[{"id": "c6", "name": "read_file", "args": {"file_path": "/big2.txt"}}],
            )
        return AIMessage(content="done repro 1")

    fs = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    mw = StrataMiddleware(
        offload_threshold_bytes=100_000,  # Keep raw bytes in messages to force folding.
        min_tier2_tokens_for_auto_fold=160,
        min_turns_between_folds=3,
        keep_tail_messages=2,
    )
    model = _ScriptedChatModel(responder=responder, calls=[])
    agent = create_deep_agent(model=model, backend=fs, middleware=[mw])
    res = agent.invoke({"messages": [("user", "Analyze big1 and big2")]})
    assert res["messages"][-1].content == "done repro 1"
    assert len(model.calls) == 7

    def non_sys(idx: int) -> list[BaseMessage]:
        return [m for m in model.calls[idx]["messages"] if not isinstance(m, SystemMessage)]

    c4 = non_sys(3)
    c5 = non_sys(4)
    c6 = non_sys(5)
    c7 = non_sys(6)

    # Call 4 triggered Fold #1: [pinned_user, CHECKPOINT 1, ...tail]
    assert "[STRATA EPOCH CHECKPOINT 1]" in _msg_text(c4[1])
    cp1_text = _msg_text(c4[1])
    assert "internal t1" not in cp1_text

    # Calls 5 and 6 must NOT re-fold: Checkpoint 1 stays byte-identical & Call 5 starts with Call 4's exact prefix.
    assert _msg_text(c5[1]) == cp1_text
    assert _msg_text(c6[1]) == cp1_text
    assert [_msg_text(m) for m in c5[: len(c4)]] == [_msg_text(m) for m in c4]
    assert not any("[STRATA EPOCH CHECKPOINT 2]" in _msg_text(m) for m in c6)

    # Call 7 triggers Fold #2 (3 AI turns since Fold #1 + big2 exceeds threshold).
    assert _msg_text(c7[1]) == cp1_text
    assert "[STRATA EPOCH CHECKPOINT 2]" in _msg_text(c7[2])
    assert mw.stats["epoch_folds_applied"] == 2


def test_repro_2a_strata_agent_checkpointer_followup_and_max_turns() -> None:
    """Follow-up invocation on same thread_id must see follow-up and complete 2 tool waves."""
    def echo_tool(val: str) -> str:
        """Echo value."""
        return f"ECHO:{val}"

    def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        texts = [_msg_text(m) for m in msgs]
        joined = "\n".join(texts)
        if "Follow-up task: run 2 tool waves" in joined:
            tool_ids = [
                m.tool_call_id
                for m in msgs
                if isinstance(m, ToolMessage)
            ]
            if "fu_1" not in tool_ids:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "fu_1",
                            "name": "execute_eag",
                            "args": {"nodes": [{"node_id": "a", "op": "echo_tool", "args": {"val": "F1"}}]},
                        }
                    ],
                )
            if "fu_2" not in tool_ids:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "fu_2",
                            "name": "execute_eag",
                            "args": {"nodes": [{"node_id": "b", "op": "echo_tool", "args": {"val": "F2"}}]},
                        }
                    ],
                )
            return AIMessage(content="followup completed both waves")

        # Invocation 1: 1 tool wave + final answer = 2 model turns.
        if not any(isinstance(m, ToolMessage) for m in msgs):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "inv1_1",
                        "name": "execute_eag",
                        "args": {"nodes": [{"node_id": "i1", "op": "echo_tool", "args": {"val": "I1"}}]},
                    }
                ],
            )
        return AIMessage(content="inv1 done")

    ckpt = InMemorySaver()
    model = _ScriptedChatModel(responder=responder, calls=[])
    agent = create_strata_agent(model=model, tools=[echo_tool], checkpointer=ckpt, max_turns=3)
    thread_cfg = {"configurable": {"thread_id": "thread_2a"}}

    r1 = agent.invoke({"messages": [("user", "Initial task")]}, config=thread_cfg)
    assert r1["messages"][-1].content == "inv1 done"
    assert r1["turn_count"] == 2

    calls_before = len(model.calls)
    r2 = agent.invoke(
        {"messages": [("user", "Follow-up task: run 2 tool waves")]},
        config=thread_cfg,
    )
    inv2_calls = model.calls[calls_before:]
    assert len(inv2_calls) == 3, f"Expected 3 model calls in follow-up, got {len(inv2_calls)}"
    for c in inv2_calls:
        assert "Follow-up task: run 2 tool waves" in "\n".join(_msg_text(m) for m in c["messages"])
    assert r2["messages"][-1].content == "followup completed both waves"


def test_repro_2b_strata_agent_concurrent_asyncio_gather_isolation(tmp_path: Any) -> None:
    """Concurrent asyncio.gather on ONE shared agent must have zero cross-contamination."""
    async def _run() -> None:
        fs = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
        sub_wire_log: list[tuple[str, str, str]] = []

        async def responder(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
            await asyncio.sleep(0.01)
            aid = cfg.get("strata_agent_id", "root")
            joined = "\n".join(_msg_text(m) for m in msgs)
            is_alpha = "TASK_ALPHA" in joined
            is_beta = "TASK_BETA" in joined
            assert not (is_alpha and is_beta), f"Cross-contamination seen by {aid}: {joined[:400]}"
            tag = "ALPHA" if is_alpha else "BETA"
            other = "BETA" if tag == "ALPHA" else "ALPHA"

            if aid != "root":
                sub_wire_log.append((aid, tag, joined))
                return AIMessage(
                    content=json.dumps(
                        {"status": "ok", "confidence": 0.95, "digest": f"sub_{tag}_ok"}
                    )
                )

            turn = int(cfg.get("strata_turn", 1))
            if turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"w1_{tag}",
                            "name": "execute_eag",
                            "args": {
                                "nodes": [
                                    {
                                        "node_id": f"wr_{tag}",
                                        "op": "write",
                                        "args": {
                                            "file_path": f"/{tag.lower()}.txt",
                                            "content": f"SECRET_{tag}_CONTENT",
                                        },
                                    }
                                ],
                                "goal_note": f"Delegate {tag}",
                                "completed_subgoal": f"Wrote {tag} file",
                                "fold_epoch_on_success": True,
                            },
                        }
                    ],
                )
            if turn == 2:
                assert f"SECRET_{other}" not in joined
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"w2_{tag}",
                            "name": "delegate_wave",
                            "args": {
                                "tasks": [
                                    {
                                        "task_id": f"sub_{tag}",
                                        "role": "verifier",
                                        "objective": f"Verify {tag}",
                                    }
                                ]
                            },
                        }
                    ],
                )
            assert f"sub_{other}_ok" not in joined
            return AIMessage(content=f"DONE_{tag}")

        model = _ScriptedChatModel(responder=responder, calls=[])
        agent = create_strata_agent(model=model, backend=fs)
        res_a, res_b = await asyncio.gather(
            agent.ainvoke({"messages": [("user", "TASK_ALPHA: process alpha only")]}),
            agent.ainvoke({"messages": [("user", "TASK_BETA: process beta only")]}),
        )

        assert res_a["messages"][-1].content == "DONE_ALPHA"
        assert res_b["messages"][-1].content == "DONE_BETA"
        assert "ALPHA" in res_a["progress"] and "BETA" not in res_a["progress"]
        assert "BETA" in res_b["progress"] and "ALPHA" not in res_b["progress"]
        assert len(res_a["checkpoints"]) == 1
        assert len(res_b["checkpoints"]) == 1
        assert "ALPHA" in res_a["checkpoints"][0].completed_subgoal
        assert "BETA" not in res_a["checkpoints"][0].completed_subgoal
        assert "BETA" in res_b["checkpoints"][0].completed_subgoal
        assert "ALPHA" not in res_b["checkpoints"][0].completed_subgoal
        assert all("BETA" not in f for f in res_a["checkpoints"][0].verified_facts)
        assert all("ALPHA" not in f for f in res_b["checkpoints"][0].verified_facts)
        a_hids = {h.handle_id for h in res_a["handles"]}
        b_hids = {h.handle_id for h in res_b["handles"]}
        assert a_hids and b_hids and a_hids.isdisjoint(b_hids)
        # Subagent prefixes stayed isolated.
        for aid, tag, joined in sub_wire_log:
            other = "BETA" if tag == "ALPHA" else "ALPHA"
            assert other not in joined

    asyncio.run(_run())


def test_repro_2c_strata_agent_process_restart_checkpoint_resume(tmp_path: Any) -> None:
    """Fresh agent instance resuming from checkpointer preserves history, epochs, and handles."""
    def make_payload_tool() -> str:
        """Emit persistent payload."""
        return "PERSISTED_PAYLOAD_SECRET_999 " + ("x" * 2500)

    def responder_1(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        joined = "\n".join(_msg_text(m) for m in msgs)
        if "[EPOCH 1]" in joined or any(isinstance(m, ToolMessage) for m in msgs):
            return AIMessage(content="checkpointed phase 1")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "p1_eag",
                    "name": "execute_eag",
                    "args": {
                        "nodes": [{"node_id": "raw_doc", "op": "make_payload_tool"}],
                        "completed_subgoal": "Stored persistent doc",
                        "fold_epoch_on_success": True,
                    },
                }
            ],
        )

    def responder_2(msgs: list[BaseMessage], cfg: dict[str, Any]) -> AIMessage:
        if not any(
            isinstance(m, ToolMessage) and m.name == "inspect_handle" for m in msgs
        ):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "p2_insp",
                        "name": "inspect_handle",
                        "args": {"handle_id": "$h1", "start": 0, "limit": 5},
                    }
                ],
            )
        insp_text = _msg_text(
            next(m for m in msgs if isinstance(m, ToolMessage) and m.name == "inspect_handle")
        )
        return AIMessage(content=f"resumed_obs={insp_text}")

    # Case 1: with persistent FilesystemBackend
    fs = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    ckpt_fs = InMemorySaver()
    cfg_fs = {"configurable": {"thread_id": "thread_2c_fs"}}
    m1 = _ScriptedChatModel(responder=responder_1, calls=[])
    agent1 = create_strata_agent(model=m1, tools=[make_payload_tool], backend=fs, checkpointer=ckpt_fs)
    r1 = agent1.invoke({"messages": [("user", "Start persistent job")]}, config=cfg_fs)
    assert r1["messages"][-1].content == "checkpointed phase 1"
    assert len(r1["checkpoints"]) == 1
    assert any(h.handle_id == "h1" for h in r1["handles"])
    del agent1

    m2 = _ScriptedChatModel(responder=responder_2, calls=[])
    agent2 = create_strata_agent(model=m2, tools=[make_payload_tool], backend=fs, checkpointer=ckpt_fs)
    r2 = agent2.invoke({"messages": [("user", "Resume and inspect $h1")]}, config=cfg_fs)
    c0_text = "\n".join(_msg_text(m) for m in m2.calls[0]["messages"])
    assert "Start persistent job" in c0_text
    assert "[EPOCH 1]" in c0_text
    assert "Resume and inspect $h1" in c0_text
    assert "PERSISTED_PAYLOAD_SECRET_999" in r2["messages"][-1].content

    # Case 2: without persistent backend (backend=None)
    ckpt_mem = InMemorySaver()
    cfg_mem = {"configurable": {"thread_id": "thread_2c_mem"}}
    m3 = _ScriptedChatModel(responder=responder_1, calls=[])
    agent3 = create_strata_agent(model=m3, tools=[make_payload_tool], backend=None, checkpointer=ckpt_mem)
    r3 = agent3.invoke({"messages": [("user", "Start mem job")]}, config=cfg_mem)
    assert r3["messages"][-1].content == "checkpointed phase 1"
    del agent3

    m4 = _ScriptedChatModel(responder=responder_2, calls=[])
    agent4 = create_strata_agent(model=m4, tools=[make_payload_tool], backend=None, checkpointer=ckpt_mem)
    r4 = agent4.invoke({"messages": [("user", "Resume mem and inspect $h1")]}, config=cfg_mem)
    c0_mem_text = "\n".join(_msg_text(m) for m in m4.calls[0]["messages"])
    assert "Start mem job" in c0_mem_text
    assert "[EPOCH 1]" in c0_mem_text
    assert any(h.handle_id == "h1" for h in r4["handles"])
    assert "ERROR:" in r4["messages"][-1].content
    assert "backend" in r4["messages"][-1].content.lower()
