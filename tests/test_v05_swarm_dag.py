"""Phase-2A production tests for STRATA-ReAct v0.5 swarm DAG runtime upgrades."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableBinding
from pydantic import ConfigDict, PrivateAttr

from strata_react.abi import KernelABI
from strata_react.eag import EAGExecutor
from strata_react.epochs import StratifiedContextManager
from strata_react.handles import HandleStore
from strata_react.swarm_runtime import (
    PrefixCoherentSubagentPool,
    compute_dag_priorities,
    evaluate_verified_turn1_commit,
    parse_subagent_tasks,
    verify_pool_prefix_coherence,
)
from strata_react.types import EpochCheckpoint


class _FakeAsyncModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model_name: str = "fake-model"
    _handler: Any = PrivateAttr()
    _calls: list[dict[str, Any]] = PrivateAttr(default_factory=list)

    def __init__(self, model_name: str, handler: Any) -> None:
        super().__init__(model_name=model_name)
        self._handler = handler
        self._calls = []

    @property
    def _llm_type(self) -> str:
        return "fake-async-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Runnable[Any, BaseMessage]:
        return RunnableBinding(bound=self, kwargs={"tools": list(tools), **kwargs})

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def _agenerate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        cfg = dict((config or {}).get("configurable") or {})
        self._calls.append({"model": self.model_name, "cfg": cfg, "msgs": list(input)})
        res = self._handler(list(input), cfg, self.model_name)
        if asyncio.iscoroutine(res):
            res = await res
        return res


def _build_env(tools: dict[str, Any] | None = None, *, inline_threshold_bytes: int = 2048):
    tools = tools or {}
    abi = KernelABI(tools=tools)
    store = HandleStore()
    ctx = StratifiedContextManager(tool_signature_directory=abi.compile_static_signature_directory())
    ctx.append_checkpoint(
        EpochCheckpoint(
            epoch_id=1,
            completed_subgoal="init",
            verified_facts=["ready"],
            active_handles=[],
            next_objective="run v0.5 wave",
        )
    )
    eag = EAGExecutor(
        tools=tools,
        handle_store=store,
        inline_threshold_bytes=inline_threshold_bytes,
    )
    return abi, store, ctx, eag


def test_default_flags_and_kernel_abi_invariance():
    abi, store, ctx, eag = _build_env()
    m = _FakeAsyncModel("m", lambda *_: AIMessage(content='{"status":"ok","digest":"ok","confidence":0.9}'))
    pool = PrefixCoherentSubagentPool(m, abi, store, ctx, eag)
    assert pool._enable_continuous_dag is True
    assert pool._short_circuit_on_failure is True
    assert pool._enable_one_turn_leaf_commit is True
    assert pool._max_concurrency is None
    assert pool._priority_policy == "critical_path"
    assert not hasattr(pool, "_hedge_slot_policy")
    assert len(abi.serialized_tools_json().encode("utf-8")) == 2162
    assert abi.serialized_tools_sha256() == "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"


def test_continuous_dag_overlaps_branches_and_legacy_barrier_opt_out():
    async def _run():
        delays = {"f1": 0.03, "f2": 0.04, "f3": 0.04, "s1": 0.14, "join": 0.02}

        async def handler(msgs, cfg, _m):
            await asyncio.sleep(delays[cfg["strata_agent_id"]])
            return AIMessage(content=json.dumps({"status": "ok", "digest": cfg["strata_agent_id"], "confidence": 0.95}))

        tasks = parse_subagent_tasks([
            {"task_id": "f1", "role": "explorer", "objective": "f1"},
            {"task_id": "f2", "role": "analyzer", "objective": "f2", "depends_on": ["f1"]},
            {"task_id": "f3", "role": "patcher", "objective": "f3", "depends_on": ["f2"]},
            {"task_id": "s1", "role": "explorer", "objective": "s1"},
            {"task_id": "join", "role": "verifier", "objective": "join", "depends_on": ["f3", "s1"]},
        ])

        a1, s1, c1, e1 = _build_env()
        p_cont = PrefixCoherentSubagentPool(_FakeAsyncModel("m", handler), a1, s1, c1, e1)
        envs_cont, met_cont = await p_cont.run_wave_with_metrics(tasks)

        a2, s2, c2, e2 = _build_env()
        p_bar = PrefixCoherentSubagentPool(
            _FakeAsyncModel("m", handler), a2, s2, c2, e2, enable_continuous_dag=False
        )
        envs_bar, met_bar = await p_bar.run_wave_with_metrics(tasks)

        assert [e.status for e in envs_cont] == ["ok"] * 5
        assert [e.status for e in envs_bar] == ["ok"] * 5
        assert met_cont.continuous_dag is True
        assert met_bar.continuous_dag is False
        assert met_cont.total_wall_ms < met_bar.total_wall_ms - 35.0

    asyncio.run(_run())


def test_hedge_early_unblock_redirect_and_group_name_dep():
    async def _run():
        seen_prompts: dict[str, str] = {}

        async def handler(msgs, cfg, _m):
            tid = cfg["strata_agent_id"]
            seen_prompts[tid] = "\n".join(str(m.content) for m in msgs)
            if tid == "h_slow":
                await asyncio.sleep(0.25)
                return AIMessage(content='{"status":"ok","digest":"slow_bad","confidence":0.9}')
            if tid == "h_fast":
                await asyncio.sleep(0.02)
                return AIMessage(content='{"status":"ok","digest":"winner_fact","confidence":0.95}')
            if tid == "unrelated_slow":
                await asyncio.sleep(0.18)
                return AIMessage(content='{"status":"ok","digest":"unrelated","confidence":0.9}')
            await asyncio.sleep(0.03)
            return AIMessage(content=json.dumps({"status": "ok", "digest": f"{tid}_ok", "confidence": 0.9}))

        tasks = parse_subagent_tasks([
            {"task_id": "h_slow", "role": "explorer", "objective": "scan", "hedge_group": "g_auth"},
            {"task_id": "h_fast", "role": "explorer", "objective": "scan", "hedge_group": "g_auth"},
            {"task_id": "unrelated_slow", "role": "explorer", "objective": "other"},
            {"task_id": "down_sib", "role": "analyzer", "objective": "use sibling", "depends_on": ["h_slow"]},
            {"task_id": "down_grp", "role": "analyzer", "objective": "use group", "depends_on": ["g_auth"]},
            {"task_id": "final", "role": "verifier", "objective": "join", "depends_on": ["down_sib", "down_grp", "unrelated_slow"]},
        ])
        a, s, c, e = _build_env()
        pool = PrefixCoherentSubagentPool(_FakeAsyncModel("m", handler), a, s, c, e)
        envs, met = await pool.run_wave_with_metrics(tasks)
        assert met.hedge_wins["g_auth"] == "h_fast"
        assert "winner_fact" in seen_prompts["down_sib"]
        assert "cancelled_by_hedge_winner" not in seen_prompts["down_sib"]
        assert "winner_fact" in seen_prompts["down_grp"]
        ev_map = {ev.task_id: ev for ev in met.events}
        assert ev_map["down_sib"].started_at_ms < ev_map["unrelated_slow"].finished_at_ms
        assert {e.task_id: e.status for e in envs}["final"] == "ok"

    asyncio.run(_run())


def test_short_circuit_failure_cascade_and_hedge_safe():
    async def _run():
        called: set[str] = set()

        async def handler(msgs, cfg, _m):
            tid = cfg["strata_agent_id"]
            called.add(tid)
            if tid in ("a_root", "h1"):
                await asyncio.sleep(0.02)
                return AIMessage(content='{"status":"failed","digest":"boom","confidence":0.0}')
            await asyncio.sleep(0.03)
            return AIMessage(content='{"status":"ok","digest":"healthy","confidence":0.9}')

        tasks = parse_subagent_tasks([
            {"task_id": "a_root", "role": "explorer", "objective": "a_root"},
            {"task_id": "a_child", "role": "analyzer", "objective": "a_child", "depends_on": ["a_root"]},
            {"task_id": "a_grand", "role": "patcher", "objective": "a_grand", "depends_on": ["a_child"]},
            {"task_id": "b_root", "role": "explorer", "objective": "b_root"},
            {"task_id": "b_child", "role": "analyzer", "objective": "b_child", "depends_on": ["b_root"]},
            {"task_id": "h1", "role": "explorer", "objective": "h1", "hedge_group": "hg"},
            {"task_id": "h2", "role": "explorer", "objective": "h2", "hedge_group": "hg"},
            {"task_id": "h_down", "role": "verifier", "objective": "h_down", "depends_on": ["h1"]},
        ])
        a, s, c, e = _build_env()
        pool = PrefixCoherentSubagentPool(_FakeAsyncModel("m", handler), a, s, c, e)
        envs, met = await pool.run_wave_with_metrics(tasks)
        assert set(met.short_circuited_tasks) == {"a_child", "a_grand"}
        assert "a_child" not in called and "a_grand" not in called
        by_id = {x.task_id: x for x in envs}
        assert by_id["b_child"].status == "ok"
        assert by_id["h_down"].status == "ok"

    asyncio.run(_run())


def test_critical_path_priority_max_concurrency_and_hetero_role_models():
    async def _run():
        async def handler(msgs, cfg, model_name):
            await asyncio.sleep(0.04)
            return AIMessage(content=json.dumps({"status": "ok", "digest": f"{model_name}:{cfg['strata_agent_id']}", "confidence": 0.95}))

        terra = _FakeAsyncModel("gpt-6.1-terra", handler)
        luna = _FakeAsyncModel("gpt-6-luna", handler)
        # Leaves declared BEFORE critical chain c0->c1->c2!
        tasks = parse_subagent_tasks([
            {"task_id": "leaf1", "role": "explorer", "objective": "leaf1"},
            {"task_id": "leaf2", "role": "explorer", "objective": "leaf2"},
            {"task_id": "c0", "role": "explorer", "objective": "c0"},
            {"task_id": "c1", "role": "analyzer", "objective": "c1", "depends_on": ["c0"]},
            {"task_id": "c2", "role": "patcher", "objective": "c2", "depends_on": ["c1"]},
            {"task_id": "v1", "role": "verifier", "objective": "v1", "depends_on": ["c2"]},
        ])
        prios = compute_dag_priorities(tasks)
        assert prios["c0"]["remaining_hops"] == 3.0
        assert prios["leaf1"]["remaining_hops"] == 0.0

        wire_recs: list[dict[str, Any]] = []
        a, s, c, e = _build_env()
        pool = PrefixCoherentSubagentPool(
            terra,
            a,
            s,
            c,
            e,
            max_concurrency=2,
            role_models={"explorer": luna, "verifier": luna, "analyzer": terra, "patcher": terra},
            prompt_cache_key_prefix="p2a_run",
        )
        envs, met = await pool.run_wave_with_metrics(tasks, wire_recorder=wire_recs.append)
        assert all(ev.status == "ok" for ev in envs)
        assert met.max_concurrent_observed == 2
        ev_map = {ev.task_id: ev for ev in met.events}
        assert ev_map["c0"].started_at_ms < ev_map["leaf2"].started_at_ms

        coh = verify_pool_prefix_coherence(wire_recs)
        assert coh["all_pools_coherent"] is True
        assert coh["pool_count"] == 2
        assert all(x["cfg"]["strata_prompt_cache_key"] == "p2a_run_gpt-6-luna" for x in luna._calls)
        assert all(x["cfg"]["strata_prompt_cache_key"] == "p2a_run_gpt-6.1-terra" for x in terra._calls)

    asyncio.run(_run())


def test_verified_one_turn_leaf_commit_and_catalog_readthrough():
    async def _run():
        def small_lookup(key: str) -> str:
            return f"value={key}:42"

        def apply_patch(target: str) -> str:
            return f"patched {target}"

        def handler(msgs, cfg, _m):
            tid = cfg["strata_agent_id"]
            turn = int(cfg["strata_turn"])
            if tid == "exp_ok" and turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c1", "name": "execute_eag", "args": {"nodes": [{"node_id": "n1", "op": "small_lookup", "args": {"key": "k"}}]}}
                    ],
                )
            if tid == "exp_cat" and turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "c2", "name": "inspect_handle", "args": {"handle_id": "$h_tool_catalog", "query": "small_lookup"}}],
                )
            if tid == "pat_unverified" and turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "c3", "name": "execute_eag", "args": {"nodes": [{"node_id": "p1", "op": "apply_patch", "args": {"target": "a.py"}}]}}],
                )
            if tid == "mislabeled_patch" and turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "c4", "name": "execute_eag", "args": {"nodes": [{"node_id": "r1", "op": "small_lookup", "args": {"key": "k"}}]}}],
                )
            return AIMessage(content=json.dumps({"status": "ok", "digest": f"{tid}_turn2", "confidence": 0.9}))

        tools = {"small_lookup": small_lookup, "apply_patch": apply_patch}
        a, s, c, e = _build_env(tools=tools)
        cat_store = HandleStore()
        cat_store.put(a.build_full_catalog_payload(), label="tool_catalog")
        model = _FakeAsyncModel("m", handler)
        pool = PrefixCoherentSubagentPool(model, a, s, c, e, catalog_store=cat_store)
        tasks = parse_subagent_tasks([
            {"task_id": "exp_ok", "role": "explorer", "objective": "Fetch small key k"},
            {"task_id": "exp_cat", "role": "explorer", "objective": "Inspect catalog for small_lookup"},
            {"task_id": "pat_unverified", "role": "patcher", "objective": "Patch a.py"},
            {"task_id": "mislabeled_patch", "role": "analyzer", "objective": "Read k and fix the bug in a.py"},
        ])
        envs, met = await pool.run_wave_with_metrics(tasks)
        assert all(ev.status == "ok" for ev in envs)
        assert "exp_ok" in met.auto_committed_tasks
        assert "pat_unverified" not in met.auto_committed_tasks
        assert "mislabeled_patch" not in met.auto_committed_tasks
        assert pool.last_commit_decisions["pat_unverified"].reason == "mutating_role_unverified"
        assert pool.last_commit_decisions["mislabeled_patch"].reason == "pending_mutation_op"
        # Catalog inspection hit catalog_store cleanly and auto-committed on Turn 1!
        assert "exp_cat" in met.auto_committed_tasks
        cat_env = next(e_item for e_item in envs if e_item.task_id == "exp_cat")
        assert "small_lookup" in cat_env.digest
        assert "ERROR:" not in cat_env.digest

        # Without terminal inlining (inline_threshold_bytes=0), safe gate holds back to Turn 2.
        a0, s0, c0, e0 = _build_env(tools=tools, inline_threshold_bytes=0)
        pool0 = PrefixCoherentSubagentPool(_FakeAsyncModel("m", handler), a0, s0, c0, e0)
        _envs0, met0 = await pool0.run_wave_with_metrics(
            parse_subagent_tasks([{"task_id": "exp_ok", "role": "explorer", "objective": "Fetch small key k"}])
        )
        assert met0.auto_committed_tasks == []
        assert pool0.last_commit_decisions["exp_ok"].reason == "no_terminal_inline_output"

        # verify_pool_prefix_coherence detects divergent system prompts cleanly.
        bad_coh = verify_pool_prefix_coherence([
            {"model_name": "m1", "serialized_tools_json": "[]", "system_prompt": "A", "serialized_messages_list": []},
            {"model_name": "m1", "serialized_tools_json": "[]", "system_prompt": "B", "serialized_messages_list": []},
        ])
        assert bad_coh["all_pools_coherent"] is False

    asyncio.run(_run())


def test_cow_overlay_factory_commits_winner_and_rolls_back_loser_and_conflict():
    async def _run():
        class _FakeOverlay:
            def __init__(self, tid: str, fail_commit: bool = False):
                self.tid = tid
                self.fail_commit = fail_commit
                self.committed = 0
                self.rolled_back = 0

            def commit(self):
                if self.fail_commit:
                    return {"ok": False, "error": "sha_mismatch"}
                self.committed += 1
                return {"ok": True}

            def rollback(self):
                self.rolled_back += 1

        ovs: dict[str, _FakeOverlay] = {}

        def factory(tid: str):
            ov = _FakeOverlay(tid, fail_commit=(tid == "bad_commit"))
            ovs[tid] = ov
            return ov

        async def handler(msgs, cfg, _m):
            tid = cfg["strata_agent_id"]
            assert cfg["strata_overlay"] is ovs[tid]
            if tid == "h_slow":
                await asyncio.sleep(0.20)
                return AIMessage(content='{"status":"ok","digest":"slow","confidence":0.9}')
            if tid == "h_fast":
                await asyncio.sleep(0.02)
                return AIMessage(content='{"status":"ok","digest":"fast","confidence":0.95}')
            if tid == "fail_task":
                return AIMessage(content='{"status":"failed","digest":"oops","confidence":0.0}')
            return AIMessage(content='{"status":"ok","digest":"ok","confidence":0.9}')

        a, s, c, e = _build_env()
        pool = PrefixCoherentSubagentPool(_FakeAsyncModel("m", handler), a, s, c, e, overlay_factory=factory)
        tasks = parse_subagent_tasks([
            {"task_id": "h_slow", "role": "patcher", "objective": "fix A", "hedge_group": "hg"},
            {"task_id": "h_fast", "role": "patcher", "objective": "fix B", "hedge_group": "hg"},
            {"task_id": "fail_task", "role": "patcher", "objective": "bad"},
            {"task_id": "bad_commit", "role": "patcher", "objective": "conflict"},
        ])
        envs = await pool.run_wave(tasks)
        by_id = {x.task_id: x for x in envs}
        assert by_id["h_fast"].status == "ok"
        assert ovs["h_fast"].committed == 1 and ovs["h_fast"].rolled_back == 0
        assert ovs["h_slow"].committed == 0 and ovs["h_slow"].rolled_back >= 1
        assert ovs["fail_task"].committed == 0 and ovs["fail_task"].rolled_back == 1
        assert by_id["bad_commit"].status == "failed"
        assert "overlay_commit_conflict" in by_id["bad_commit"].digest
        assert ovs["bad_commit"].rolled_back == 1

    asyncio.run(_run())


def test_cycle_through_hedge_group_rejected():
    async def _run():
        a, s, c, e = _build_env()
        pool = PrefixCoherentSubagentPool(
            _FakeAsyncModel("m", lambda *_: AIMessage(content="ok")), a, s, c, e
        )
        tasks = parse_subagent_tasks([
            {"task_id": "h1", "role": "explorer", "objective": "h1", "hedge_group": "hg", "depends_on": ["x"]},
            {"task_id": "h2", "role": "explorer", "objective": "h2", "hedge_group": "hg"},
            {"task_id": "x", "role": "analyzer", "objective": "x", "depends_on": ["h2"]},
        ])
        with pytest.raises(ValueError, match="Cycle detected"):
            await pool.run_wave(tasks)

    asyncio.run(_run())


def test_cow_cascade_luna_to_sol_escalation_and_commit_conflict():
    async def _run():
        class _FakeOverlay:
            def __init__(self, label: str, fail_commit: bool = False):
                self.label = label
                self.fail_commit = fail_commit
                self.committed = 0
                self.rolled_back = 0

            def commit(self):
                if self.fail_commit:
                    return {"ok": False, "error": "sha_conflict"}
                self.committed += 1
                return {"ok": True}

            def rollback(self):
                self.rolled_back += 1

        ovs: dict[str, _FakeOverlay] = {}

        def factory(label: str):
            ov = _FakeOverlay(label, fail_commit=(label == "conflict_task"))
            ovs[label] = ov
            return ov

        def handler(msgs, cfg, model_name):
            tid = cfg["strata_agent_id"]
            assert cfg["strata_served_model_name"] == model_name
            if tid == "fail_patch" and model_name == "gpt-6-luna":
                return AIMessage(content='{"status":"partial","digest":"luna_incomplete","confidence":0.4}')
            if tid == "fail_patch" and model_name == "gpt-6.2-sol":
                assert cfg.get("strata_escalated_retry") is True
                return AIMessage(content='{"status":"ok","digest":"sol_fixed","confidence":0.97}')
            if tid == "conflict_task" and model_name == "gpt-6-luna":
                return AIMessage(content='{"status":"ok","digest":"luna_stale","confidence":0.9}')
            if tid == "conflict_task" and model_name == "gpt-6.2-sol":
                return AIMessage(content='{"status":"ok","digest":"sol_rebased","confidence":0.98}')
            return AIMessage(content=json.dumps({"status": "ok", "digest": f"{model_name}:{tid}", "confidence": 0.92}))

        luna = _FakeAsyncModel("gpt-6-luna", handler)
        sol = _FakeAsyncModel("gpt-6.2-sol", handler)
        wire_recs: list[dict[str, Any]] = []
        a, s, c, e = _build_env()
        pool = PrefixCoherentSubagentPool(
            sol,
            a,
            s,
            c,
            e,
            role_models={"patcher": luna, "explorer": luna},
            cascade_strong_model=sol,
            cascade_strong_model_name="gpt-6.2-sol",
            cascade_cost_ratio_min=5.0,
            overlay_factory=factory,
            prompt_cache_key_prefix="v051_cas",
        )
        tasks = parse_subagent_tasks([
            {"task_id": "fail_patch", "role": "patcher", "objective": "Fix retry bug"},
            {"task_id": "conflict_task", "role": "patcher", "objective": "Apply rebase fix"},
            {"task_id": "ok_exp", "role": "explorer", "objective": "Quick check"},
        ])
        envs, met = await pool.run_wave_with_metrics(tasks, wire_recorder=wire_recs.append)
        by_id = {ev.task_id: ev for ev in envs}

        assert by_id["fail_patch"].status == "ok" and by_id["fail_patch"].digest == "sol_fixed"
        assert by_id["conflict_task"].status == "ok" and by_id["conflict_task"].digest == "sol_rebased"
        assert by_id["ok_exp"].status == "ok" and "gpt-6-luna" in by_id["ok_exp"].digest
        assert set(met.escalated_task_ids) == {"fail_patch", "conflict_task"}

        # Cheap overlays rolled back; fresh strong overlays committed.
        assert ovs["fail_patch"].committed == 0 and ovs["fail_patch"].rolled_back == 1
        assert ovs["fail_patch:strong"].committed == 1 and ovs["fail_patch:strong"].rolled_back == 0
        assert ovs["conflict_task"].committed == 0 and ovs["conflict_task"].rolled_back == 1
        assert ovs["conflict_task:strong"].committed == 1 and ovs["conflict_task:strong"].rolled_back == 0
        assert ovs["ok_exp"].committed == 1 and ovs["ok_exp"].rolled_back == 0

        # Per-call served model name & per-pool prefix coherence verified!
        assert all(x["cfg"]["strata_served_model_name"] == "gpt-6-luna" for x in luna._calls)
        assert all(x["cfg"]["strata_served_model_name"] == "gpt-6.2-sol" for x in sol._calls)
        assert all(x["cfg"]["strata_prompt_cache_key"] == "v051_cas_gpt-6-luna" for x in luna._calls)
        assert all(x["cfg"]["strata_prompt_cache_key"] == "v051_cas_gpt-6.2-sol" for x in sol._calls)
        assert verify_pool_prefix_coherence(wire_recs)["all_pools_coherent"] is True

    asyncio.run(_run())


def test_cow_cascade_auto_disabled_below_5x_ratio_anthropic():
    async def _run():
        def handler(msgs, cfg, model_name):
            assert cfg["strata_served_model_name"] == model_name
            if model_name == "claude-haiku-5-5":
                return AIMessage(content='{"status":"failed","digest":"haiku_err","confidence":0.0}')
            return AIMessage(content='{"status":"ok","digest":"sonnet_should_not_run","confidence":0.95}')

        haiku = _FakeAsyncModel("claude-haiku-5-5", handler)
        sonnet = _FakeAsyncModel("claude-sonnet-5-6", handler)
        a, s, c, e = _build_env()
        pool = PrefixCoherentSubagentPool(
            sonnet,
            a,
            s,
            c,
            e,
            role_models={"explorer": haiku},
            cascade_strong_model=sonnet,
            cascade_strong_model_name="claude-sonnet-5-6",
            cascade_cost_ratio_min=5.0,
        )
        envs, met = await pool.run_wave_with_metrics(
            parse_subagent_tasks([{"task_id": "t_haiku", "role": "explorer", "objective": "Scan logs"}])
        )
        # 3.0x ratio ($3.00 / $1.00) < 5.0x -> escalation MUST stay disabled!
        assert envs[0].status == "failed" and envs[0].digest == "haiku_err"
        assert met.escalated_task_ids == []
        assert len(sonnet._calls) == 0
        assert len(haiku._calls) == 1

    asyncio.run(_run())


def test_runtime_slack_spec_policy_gating_and_metrics():
    from strata_react.transactional import SlackGatedSpecVerifyPolicy

    async def _run():
        policy = SlackGatedSpecVerifyPolicy(
            max_slack_ms=-1.0,
            min_free_slots=3,
            min_hit_rate=0.55,
            ev_margin_ms=0.5,
        )
        a, s, c, e = _build_env()
        pool = PrefixCoherentSubagentPool(
            _FakeAsyncModel("gpt-6.2-sol", lambda *_: AIMessage(content='{"status":"ok","digest":"ok","confidence":0.95}')),
            a,
            s,
            c,
            e,
            max_concurrency=4,
            slack_spec_policy=policy,
        )
        # Run a tiny wave first so last_metrics is populated.
        envs, met = await pool.run_wave_with_metrics(
            parse_subagent_tasks([{"task_id": "seed", "role": "explorer", "objective": "seed"}])
        )
        assert envs[0].status == "ok"

        # 1. Negative slack + 4 free slots + high hit rate -> ALLOW.
        d_allow = pool.should_launch_speculative_dependent(
            "spec_ver_1",
            estimated_dep_ms=10.0,
            estimated_sibling_remaining_ms=4.0,
            estimated_verify_ms=6.0,
            estimated_lead_ms=5.0,
            hit_rate=0.90,
            active_running_count=0,
        )
        assert d_allow["allow"] is True and d_allow["reason"] == "ok" and d_allow["free_slots"] == 4

        # 2. Non-negative slack (W5 case) -> DENY.
        d_slack = pool.should_launch_speculative_dependent(
            "spec_ver_2",
            estimated_dep_ms=5.0,
            estimated_sibling_remaining_ms=25.0,
            estimated_verify_ms=5.0,
            estimated_lead_ms=3.0,
            hit_rate=0.90,
            active_running_count=0,
        )
        assert d_slack["allow"] is False and d_slack["reason"] == "non_negative_slack"

        # 3. Tight concurrency (free_slots = 4 - 2 = 2 < 3) -> DENY.
        d_cong = pool.should_launch_speculative_dependent(
            "spec_ver_3",
            estimated_dep_ms=10.0,
            estimated_sibling_remaining_ms=4.0,
            estimated_verify_ms=6.0,
            estimated_lead_ms=5.0,
            hit_rate=0.90,
            active_running_count=2,
        )
        assert d_cong["allow"] is False and d_cong["reason"] == "slot_congestion" and d_cong["free_slots"] == 2

        assert [r["task_id"] for r in met.slack_spec_decisions] == [
            "spec_ver_1",
            "spec_ver_2",
            "spec_ver_3",
        ]

    asyncio.run(_run())
