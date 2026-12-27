"""Unit & invariance test suite for STRATA-ReAct v0.5 Track 1 DAG runtime prototype."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableBinding
from pydantic import ConfigDict, PrivateAttr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from strata_react.abi import KernelABI
from strata_react.eag import EAGExecutor
from strata_react.epochs import StratifiedContextManager
from strata_react.handles import HandleStore
from strata_react.swarm_runtime import PrefixCoherentSubagentPool, parse_subagent_tasks
from strata_react.types import EpochCheckpoint

from experiments_v05.track1_dag_runtime.scheduler import (
    PrefixCoherentSubagentPoolV05,
    compute_dag_priorities,
    verify_pool_prefix_coherence,
)
from experiments_v05.track1_dag_runtime.stats import (
    bootstrap_ci_mean,
    paired_comparison,
    sign_test_two_sided,
    wilcoxon_signed_rank,
)


class ScriptedDelayModel(BaseChatModel):
    """Deterministic async mock model that sleeps per task_id and returns JSON envelopes."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    model_name: str = "mock-model"
    _schedule: dict[str, dict[str, Any]] = PrivateAttr(default_factory=dict)
    _seen_configs: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _seen_prompts: dict[str, str] = PrivateAttr(default_factory=dict)
    _call_count: int = PrivateAttr(default=0)

    def __init__(self, model_name: str, schedule: dict[str, dict[str, Any]]) -> None:
        super().__init__(model_name=model_name)
        self._schedule = dict(schedule)
        self._seen_configs = []
        self._seen_prompts = {}
        self._call_count = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-delay-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Runnable[Any, BaseMessage]:
        return RunnableBinding(bound=self, kwargs={"tools": list(tools), **kwargs})

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("Use async ainvoke")

    async def _agenerate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("Called via ainvoke")

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        cfg = dict((config or {}).get("configurable") or {})
        tid = str(cfg.get("strata_agent_id", "unknown"))
        self._seen_configs.append({"tid": tid, "model": self.model_name, **cfg})
        prompt_text = "\n".join(str(m.content) for m in input)
        self._seen_prompts[tid] = prompt_text
        self._call_count += 1
        spec = self._schedule.get(tid, {"delay_s": 0.02, "status": "ok", "confidence": 0.95})
        if spec.get("raise"):
            raise RuntimeError(spec["raise"])
        delay_s = float(spec.get("delay_s", 0.02))
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        digest = spec.get("digest", f"{self.model_name}:{tid}:ok")
        status = spec.get("status", "ok")
        conf = spec.get("confidence", 0.95)
        payload = json.dumps({"status": status, "digest": digest, "confidence": conf})
        return AIMessage(content=payload)


def _make_runtime():
    abi = KernelABI()
    store = HandleStore()
    ctx = StratifiedContextManager(tool_signature_directory="(none)")
    ctx.append_checkpoint(
        EpochCheckpoint(
            epoch_id=1,
            completed_subgoal="init",
            verified_facts=["service_map_loaded"],
            active_handles=[],
            next_objective="run wave",
        )
    )
    eag = EAGExecutor(tools={}, handle_store=store)
    return abi, store, ctx, eag


def test_kernel_abi_2162_bytes_invariant():
    abi = KernelABI()
    raw = abi.serialized_tools_json().encode("utf-8")
    assert len(raw) == 2162
    assert abi.serialized_tools_sha256() == "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"


def test_event_driven_beats_barrier_on_asymmetric_fork_join():
    async def _run():
        schedule = {
            "f1": {"delay_s": 0.03},
            "f2": {"delay_s": 0.04},
            "f3": {"delay_s": 0.04},
            "s1": {"delay_s": 0.14},
            "join": {"delay_s": 0.02},
        }
        tasks = parse_subagent_tasks([
            {"task_id": "f1", "role": "explorer", "objective": "f1"},
            {"task_id": "f2", "role": "analyzer", "objective": "f2", "depends_on": ["f1"]},
            {"task_id": "f3", "role": "patcher", "objective": "f3", "depends_on": ["f2"]},
            {"task_id": "s1", "role": "explorer", "objective": "s1"},
            {"task_id": "join", "role": "verifier", "objective": "join", "depends_on": ["f3", "s1"]},
        ])

        abi1, s1, c1, e1 = _make_runtime()
        v04 = PrefixCoherentSubagentPool(ScriptedDelayModel("m", schedule), abi1, s1, c1, e1, enable_continuous_dag=False, enable_one_turn_leaf_commit=False)
        t0 = time.perf_counter()
        env_v04 = await v04.run_wave(tasks)
        wall_v04 = (time.perf_counter() - t0) * 1000.0

        abi2, s2, c2, e2 = _make_runtime()
        v05 = PrefixCoherentSubagentPoolV05(ScriptedDelayModel("m", schedule), abi2, s2, c2, e2, scheduler_mode="event_driven")
        env_v05, metrics = await v05.run_wave_with_metrics(tasks)

        assert [e.status for e in env_v04] == ["ok"] * 5
        assert [e.status for e in env_v05] == ["ok"] * 5
        assert [e.task_id for e in env_v05] == ["f1", "f2", "f3", "s1", "join"]
        # Event-driven should overlap f2->f3 inside s1, saving meaningfully over barrier.
        assert metrics.total_wall_ms < wall_v04 - 40.0

    asyncio.run(_run())


def test_hedge_early_unblock_and_sibling_redirect():
    async def _run():
        schedule = {
            "auth_primary": {"delay_s": 0.25, "digest": "slow_primary"},
            "auth_hedge": {"delay_s": 0.03, "digest": "fast_winner"},
            "billing_slow": {"delay_s": 0.20, "digest": "billing_done"},
            "auth_corr": {"delay_s": 0.04, "digest": "corr_done"},
            "final": {"delay_s": 0.02, "digest": "final_done"},
        }
        tasks = parse_subagent_tasks([
            {"task_id": "auth_primary", "role": "explorer", "objective": "scan", "hedge_group": "g_auth"},
            {"task_id": "auth_hedge", "role": "explorer", "objective": "scan", "hedge_group": "g_auth"},
            {"task_id": "billing_slow", "role": "explorer", "objective": "billing"},
            {"task_id": "auth_corr", "role": "analyzer", "objective": "correlate", "depends_on": ["auth_primary"]},
            {"task_id": "final", "role": "verifier", "objective": "verify", "depends_on": ["auth_corr", "billing_slow"]},
        ])

        # Unmodified v0.4 passes cancelled loser envelope to auth_corr!
        m_v04 = ScriptedDelayModel("m", schedule)
        abi1, s1, c1, e1 = _make_runtime()
        v04 = PrefixCoherentSubagentPool(m_v04, abi1, s1, c1, e1, enable_continuous_dag=False, enable_one_turn_leaf_commit=False)
        env_v04 = await v04.run_wave(tasks)
        assert env_v04[0].digest == "cancelled_by_hedge_winner:auth_hedge"
        assert "cancelled_by_hedge_winner:auth_hedge" in m_v04._seen_prompts["auth_corr"]

        # v0.5 redirects auth_corr to winning envelope AND starts auth_corr BEFORE billing_slow finishes!
        m_v05 = ScriptedDelayModel("m", schedule)
        abi2, s2, c2, e2 = _make_runtime()
        v05 = PrefixCoherentSubagentPoolV05(m_v05, abi2, s2, c2, e2, scheduler_mode="event_driven", hedge_redirect=True)
        env_v05, metrics = await v05.run_wave_with_metrics(tasks)

        assert env_v05[0].digest == "cancelled_by_hedge_winner:auth_hedge"
        assert env_v05[1].status == "ok" and env_v05[1].digest == "fast_winner"
        assert "fast_winner" in m_v05._seen_prompts["auth_corr"]
        assert "cancelled_by_hedge_winner" not in m_v05._seen_prompts["auth_corr"]
        ev_map = {e.task_id: e for e in metrics.events}
        assert ev_map["auth_corr"].started_at_ms is not None
        assert ev_map["auth_corr"].started_at_ms < ev_map["billing_slow"].finished_at_ms
        assert metrics.hedge_wins["g_auth"] == "auth_hedge"

    asyncio.run(_run())


def test_hedge_group_name_dependency_and_all_fail_fallback():
    async def _run():
        schedule = {
            "h1": {"delay_s": 0.03, "status": "failed", "confidence": 0.0, "digest": "err1"},
            "h2": {"delay_s": 0.06, "status": "partial", "confidence": 0.6, "digest": "best_partial"},
            "down": {"delay_s": 0.02, "status": "ok", "confidence": 0.9, "digest": "used_partial"},
        }
        tasks = parse_subagent_tasks([
            {"task_id": "h1", "role": "explorer", "objective": "h1", "hedge_group": "g1"},
            {"task_id": "h2", "role": "explorer", "objective": "h2", "hedge_group": "g1"},
            {"task_id": "down", "role": "analyzer", "objective": "down", "depends_on": ["g1"]},
        ])
        m = ScriptedDelayModel("m", schedule)
        abi, s, c, e = _make_runtime()
        pool = PrefixCoherentSubagentPoolV05(m, abi, s, c, e, failure_policy="short_circuit")
        envs, metrics = await pool.run_wave_with_metrics(tasks)
        assert envs[2].status == "ok"
        assert "best_partial" in m._seen_prompts["down"]
        assert metrics.hedge_wins["g1"] == "fallback:h2"

    asyncio.run(_run())


def test_upstream_failure_short_circuit_vs_continue_and_healthy_isolation():
    async def _run():
        schedule = {
            "a_root": {"delay_s": 0.03, "status": "failed", "confidence": 0.0, "digest": "boom"},
            "a_mid": {"delay_s": 0.06},
            "a_leaf": {"delay_s": 0.06},
            "b_root": {"delay_s": 0.03, "status": "ok", "digest": "b_ok"},
            "b_mid": {"delay_s": 0.03, "status": "ok", "digest": "b_mid_ok"},
            "h1": {"delay_s": 0.02, "status": "failed", "confidence": 0.0},
            "h2": {"delay_s": 0.04, "status": "ok", "confidence": 0.9, "digest": "h2_saved_day"},
            "h_down": {"delay_s": 0.02, "status": "ok", "digest": "h_down_ok"},
        }
        tasks = parse_subagent_tasks([
            {"task_id": "a_root", "role": "explorer", "objective": "a_root"},
            {"task_id": "a_mid", "role": "analyzer", "objective": "a_mid", "depends_on": ["a_root"]},
            {"task_id": "a_leaf", "role": "patcher", "objective": "a_leaf", "depends_on": ["a_mid"]},
            {"task_id": "b_root", "role": "explorer", "objective": "b_root"},
            {"task_id": "b_mid", "role": "analyzer", "objective": "b_mid", "depends_on": ["b_root"]},
            {"task_id": "h1", "role": "explorer", "objective": "h1", "hedge_group": "hg"},
            {"task_id": "h2", "role": "explorer", "objective": "h2", "hedge_group": "hg"},
            {"task_id": "h_down", "role": "verifier", "objective": "h_down", "depends_on": ["h1"]},
        ])

        m_cont = ScriptedDelayModel("m", schedule)
        abi1, s1, c1, e1 = _make_runtime()
        pool_cont = PrefixCoherentSubagentPoolV05(m_cont, abi1, s1, c1, e1, failure_policy="continue")
        env_cont, met_cont = await pool_cont.run_wave_with_metrics(tasks)
        assert met_cont.short_circuited_tasks == []
        assert "a_mid" in m_cont._seen_prompts and "a_leaf" in m_cont._seen_prompts

        m_sc = ScriptedDelayModel("m", schedule)
        abi2, s2, c2, e2 = _make_runtime()
        pool_sc = PrefixCoherentSubagentPoolV05(m_sc, abi2, s2, c2, e2, failure_policy="short_circuit")
        env_sc, met_sc = await pool_sc.run_wave_with_metrics(tasks)
        assert set(met_sc.short_circuited_tasks) == {"a_mid", "a_leaf"}
        assert "a_mid" not in m_sc._seen_prompts and "a_leaf" not in m_sc._seen_prompts
        # Healthy sibling and hedged-backup branch must NOT be short-circuited!
        env_map = {e.task_id: e for e in env_sc}
        assert env_map["b_mid"].status == "ok"
        assert env_map["h_down"].status == "ok"
        assert env_map["a_mid"].digest.startswith("skipped_upstream_failed:")
        assert env_map["a_leaf"].digest.startswith("skipped_upstream_failed:")

    asyncio.run(_run())


def test_critical_path_priority_and_max_concurrency_cap():
    async def _run():
        schedule = {
            "leaf1": {"delay_s": 0.05},
            "leaf2": {"delay_s": 0.05},
            "c0": {"delay_s": 0.05},
            "c1": {"delay_s": 0.05},
            "c2": {"delay_s": 0.05},
            "c3": {"delay_s": 0.05},
        }
        # Put leaves FIRST so FIFO starves c0!
        tasks = parse_subagent_tasks([
            {"task_id": "leaf1", "role": "explorer", "objective": "leaf1"},
            {"task_id": "leaf2", "role": "explorer", "objective": "leaf2"},
            {"task_id": "c0", "role": "explorer", "objective": "c0"},
            {"task_id": "c1", "role": "analyzer", "objective": "c1", "depends_on": ["c0"]},
            {"task_id": "c2", "role": "patcher", "objective": "c2", "depends_on": ["c1"]},
            {"task_id": "c3", "role": "verifier", "objective": "c3", "depends_on": ["c2"]},
        ])
        prios = compute_dag_priorities(tasks)
        assert prios["c0"]["remaining_hops"] == 3.0
        assert prios["c0"]["transitive_descendants"] == 3.0
        assert prios["leaf1"]["remaining_hops"] == 0.0

        abi, s, c, e = _make_runtime()
        pool = PrefixCoherentSubagentPoolV05(
            ScriptedDelayModel("m", schedule),
            abi,
            s,
            c,
            e,
            scheduler_mode="event_driven",
            priority_policy="critical_path",
            max_concurrency=2,
        )
        envs, metrics = await pool.run_wave_with_metrics(tasks)
        assert all(ev.status == "ok" for ev in envs)
        assert metrics.max_concurrent_observed == 2
        ev_map = {ev.task_id: ev for ev in metrics.events}
        # c0 MUST start in the very first batch (wait_ms ~0, before leaf2!).
        assert ev_map["c0"].started_at_ms < ev_map["leaf2"].started_at_ms

    asyncio.run(_run())


def test_heterogeneous_role_models_prefix_coherence_per_pool():
    async def _run():
        terra = ScriptedDelayModel("gpt-6.1-terra", {})
        luna = ScriptedDelayModel("gpt-6-luna", {})
        tasks = parse_subagent_tasks([
            {"task_id": "e1", "role": "explorer", "objective": "explore 1"},
            {"task_id": "e2", "role": "explorer", "objective": "explore 2"},
            {"task_id": "a1", "role": "analyzer", "objective": "analyze", "depends_on": ["e1"]},
            {"task_id": "p1", "role": "patcher", "objective": "patch", "depends_on": ["a1"]},
            {"task_id": "v1", "role": "verifier", "objective": "verify", "depends_on": ["p1", "e2"]},
        ])
        abi, s, c, e = _make_runtime()
        pool = PrefixCoherentSubagentPoolV05(
            terra,
            abi,
            s,
            c,
            e,
            role_models={"explorer": luna, "verifier": luna, "analyzer": terra, "patcher": terra},
            prompt_cache_key_prefix="unit_run_1",
        )
        envs, metrics = await pool.run_wave_with_metrics(tasks)
        assert all(env.status == "ok" for env in envs)
        assert luna._call_count == 3  # e1, e2, v1
        assert terra._call_count == 2  # a1, p1
        coherence = verify_pool_prefix_coherence(metrics.wire_records)
        assert coherence["all_pools_coherent"] is True
        assert coherence["pool_count"] == 2
        assert coherence["pools"]["gpt-6-luna"]["call_count"] == 3
        assert coherence["pools"]["gpt-6.1-terra"]["call_count"] == 2
        # Cache keys must be scoped per model pool.
        assert all(c["strata_prompt_cache_key"] == "unit_run_1_gpt-6-luna" for c in luna._seen_configs)
        assert all(c["strata_prompt_cache_key"] == "unit_run_1_gpt-6.1-terra" for c in terra._seen_configs)

    asyncio.run(_run())


def test_cycle_through_hedge_group_and_duplicate_id_rejected():
    async def _run():
        abi, s, c, e = _make_runtime()
        pool = PrefixCoherentSubagentPoolV05(ScriptedDelayModel("m", {}), abi, s, c, e)
        cyc_tasks = parse_subagent_tasks([
            {"task_id": "h1", "role": "explorer", "objective": "h1", "hedge_group": "hg", "depends_on": ["x"]},
            {"task_id": "h2", "role": "explorer", "objective": "h2", "hedge_group": "hg"},
            {"task_id": "x", "role": "analyzer", "objective": "x", "depends_on": ["h2"]},
        ])
        with pytest.raises(ValueError, match="Cycle"):
            await pool.run_wave(cyc_tasks)

        dup_tasks = parse_subagent_tasks([
            {"task_id": "t1", "role": "explorer", "objective": "a"},
            {"task_id": "t1", "role": "explorer", "objective": "b"},
        ])
        with pytest.raises(ValueError, match="Duplicate"):
            await pool.run_wave(dup_tasks)

    asyncio.run(_run())


def test_stats_exactness():
    b = [10.0, 12.0, 14.0, 11.0, 13.0, 15.0, 12.0, 16.0]
    t = [7.0, 8.0, 9.0, 8.0, 9.0, 10.0, 8.0, 11.0]
    res = paired_comparison(b, t, n_resamples=2000, seed=42)
    assert res["mean_savings"] > 0
    assert res["savings_ci95_low"] > 0
    assert res["wilcoxon_p"] < 0.02
    assert res["sign_p"] < 0.01
    assert sign_test_two_sided([1, 1, 1, 1, 1, 1, 1, 1])["p_value"] == pytest.approx(2.0 / 256.0)
    assert wilcoxon_signed_rank([1, 2, 3, 4, 5, 6])["method"] == "exact"
    mean_v, lo, hi = bootstrap_ci_mean([5.0, 5.0, 5.0], n_resamples=500)
    assert mean_v == lo == hi == 5.0
