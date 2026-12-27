"""High-power paired AB/BA order-balanced stress benchmarks for Track 1 DAG Runtime.

Runs N=48 paired trials per topology/regime using REAL asyncio execution (no discrete-event
fake simulator) against unmodified src.strata_react.swarm_runtime.PrefixCoherentSubagentPool
(where unbounded) and PrefixCoherentSubagentPoolV05. Zero oracle latency leakage: scheduler
receives only DAG structure and static task specs.

Outputs inside experiments_v05/track1_dag_runtime/:
  - stress_raw.jsonl
  - stress_summary.json
  - stress_summary.csv
"""

from __future__ import annotations

import asyncio
import csv
import itertools
import json
import math
import random
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableBinding
from pydantic import ConfigDict, PrivateAttr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.live_models import GPT6_PROVIDER_PROFILES
from strata_react.abi import KernelABI
from strata_react.eag import EAGExecutor
from strata_react.epochs import StratifiedContextManager
from strata_react.handles import HandleStore
from strata_react.physics import (
    CachePhysicsEngine,
    PROVIDER_PROFILES,
    ProviderProfile,
    WireInvocation,
)
from strata_react.swarm_runtime import PrefixCoherentSubagentPool, parse_subagent_tasks
from strata_react.types import EpochCheckpoint

from experiments_v05.track1_dag_runtime.scheduler import (
    PrefixCoherentSubagentPoolV05,
    verify_pool_prefix_coherence,
)
from experiments_v05.track1_dag_runtime.stats import paired_comparison

OUT_DIR = Path(__file__).resolve().parent
N_PAIRS = 48
BASE_SEED = 20261227

# Calibrated pricing profiles matching benchmarks/live_models.py.
PROFILES: dict[str, ProviderProfile] = {
    "gpt-6.1-terra": GPT6_PROVIDER_PROFILES["openai_gpt6_1_terra"],
    "gpt-6-luna": GPT6_PROVIDER_PROFILES["openai_gpt6_luna"],
    "claude-sonnet-5-6": PROVIDER_PROFILES["anthropic_sonnet"],
    "claude-haiku-5-5": replace(
        PROVIDER_PROFILES["anthropic_sonnet"],
        name="claude-haiku-5-5",
        input_price_per_m=1.00,
        cache_write_price_per_m=1.25,
        cache_hit_price_per_m=0.10,
        output_price_per_m=5.00,
    ),
}

# Fixed token estimates for stress cost accounting (no live calls in stress suite).
ROLE_BASE_COST_USD = {
    "explorer": 0.0005,
    "analyzer": 0.0032,
    "patcher": 0.0038,
    "verifier": 0.0006,
}


class StressMockModel(BaseChatModel):
    """Real async delay model emitting valid contract JSON and tracking poison receipts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    model_name: str = "stress-mock"
    _trial_plan: dict[str, dict[str, Any]] = PrivateAttr(default_factory=dict)
    _invocations: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _poisoned_tasks: list[str] = PrivateAttr(default_factory=list)

    def __init__(self, model_name: str, trial_plan: dict[str, dict[str, Any]]) -> None:
        super().__init__(model_name=model_name)
        self._trial_plan = dict(trial_plan)
        self._invocations = []
        self._poisoned_tasks = []

    @property
    def _llm_type(self) -> str:
        return "stress-mock-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Runnable[Any, BaseMessage]:
        return RunnableBinding(bound=self, kwargs={"tools": list(tools), **kwargs})

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def _agenerate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        cfg = dict((config or {}).get("configurable") or {})
        tid = str(cfg.get("strata_agent_id", "unknown"))
        role = str(cfg.get("strata_role", "analyzer"))
        prompt_text = "\n".join(str(m.content) for m in input)
        if "cancelled_by_hedge_winner" in prompt_text:
            self._poisoned_tasks.append(tid)
        self._invocations.append({"tid": tid, "role": role, "model": self.model_name})
        spec = self._trial_plan[tid]
        delay_s = float(spec["delay_ms"]) / 1000.0
        t0 = time.perf_counter()
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        # Emit realistic compact prose for physics modeling when requested.
        digest = spec.get("digest", f"{tid}_fact_ok")
        status = spec.get("status", "ok")
        conf = float(spec.get("confidence", 0.95))
        _ = (time.perf_counter() - t0) * 1000.0
        return AIMessage(content=json.dumps({"status": status, "digest": digest, "confidence": conf}))


def _make_ctx(rich_tier0: bool = False, with_handle_payload: bool = False) -> tuple[KernelABI, HandleStore, StratifiedContextManager, EAGExecutor]:
    abi = KernelABI()
    store = HandleStore()
    if with_handle_payload:
        big = "\n".join(
            f'{{"ts":"2026-12-27T00:{i%60:02d}:00Z","svc":"checkout_api","status":{500 if i%17==0 else 200},"latency_ms":{40+(i*13)%900},"trace_id":"tr_{i:04d}"}}'
            for i in range(180)
        )
        store.put(big, label="checkout_trace")
    sig_dir = (
        "edge_read_log(svc:str,window:str)->h: Read edge gateway access logs.\n"
        "token_get_keys(env:str)->h: Fetch JWT signing key rotation ledger.\n"
        "policy_list_rules(svc:str)->h: List IAM and egress firewall rules.\n"
        "checkout_query_trace(start:str,end:str)->h: Query checkout API trace JSONL.\n"
        "audit_get_drops(window:str)->h: Fetch audit sink dropped-event counters.\n"
        "remediate_stage_patch(rule_id:str,action:str)->h: Stage IAM/egress remediation.\n"
    ) if rich_tier0 else "(none)"
    shared_digest = (
        "Cluster=prod-us-east-1; Services=[edge_gateway,token_broker,checkout_api,audit_sink,policy_bundle]; "
        "Zero-day credential-leak playbook: isolate compromised principal, verify leaked KID revocation, "
        "quantify checkout burst errors and audit sink drop counts, confirm minimal remediation diff."
        * (4 if rich_tier0 else 0)
    )
    ctx = StratifiedContextManager(
        tool_signature_directory=sig_dir,
        shared_project_digest=shared_digest,
    )
    ctx.append_checkpoint(
        EpochCheckpoint(
            epoch_id=1,
            completed_subgoal="cluster_bootstrap",
            verified_facts=[
                "5 services mapped across prod-us-east-1",
                "incident window pinned to 00:00Z-00:30Z",
                "handle store initialized with read-only telemetry",
            ],
            active_handles=["$h1"] if with_handle_payload else [],
            next_objective="execute incident investigation DAG",
        )
    )
    eag = EAGExecutor(tools={}, handle_store=store)
    return abi, store, ctx, eag


def _lognormal_ms(rng: random.Random, median_ms: float, sigma: float, lo: float = 20.0, hi: float = 350.0) -> float:
    val = math.exp(math.log(median_ms) + rng.gauss(0.0, sigma))
    return max(lo, min(hi, val))


def _sample_topology(topo: str, rng: random.Random) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    meta: dict[str, Any] = {}
    if topo == "T1_asymmetric_fork_join":
        tasks = [
            {"task_id": "f1", "role": "explorer", "objective": "f1"},
            {"task_id": "f2", "role": "analyzer", "objective": "f2", "depends_on": ["f1"]},
            {"task_id": "f3", "role": "patcher", "objective": "f3", "depends_on": ["f2"]},
            {"task_id": "s1", "role": "explorer", "objective": "s1"},
            {"task_id": "join", "role": "verifier", "objective": "join", "depends_on": ["f3", "s1"]},
        ]
        plan = {
            "f1": {"delay_ms": rng.uniform(28, 42)},
            "f2": {"delay_ms": rng.uniform(35, 52)},
            "f3": {"delay_ms": rng.uniform(35, 50)},
            "s1": {"delay_ms": _lognormal_ms(rng, 135.0, 0.22, 95.0, 220.0)},
            "join": {"delay_ms": rng.uniform(24, 34)},
        }
        return tasks, plan, meta

    if topo == "T2_wide_asymmetric_diamond":
        tasks = [
            {"task_id": "e_fast", "role": "explorer", "objective": "e_fast"},
            {"task_id": "e_med", "role": "explorer", "objective": "e_med"},
            {"task_id": "e_slow", "role": "explorer", "objective": "e_slow"},
            {"task_id": "a_fast", "role": "analyzer", "objective": "a_fast", "depends_on": ["e_fast"]},
            {"task_id": "a_med", "role": "analyzer", "objective": "a_med", "depends_on": ["e_med"]},
            {"task_id": "a_slow", "role": "analyzer", "objective": "a_slow", "depends_on": ["e_slow"]},
            {"task_id": "p_fast", "role": "patcher", "objective": "p_fast", "depends_on": ["a_fast"]},
            {"task_id": "x_merge", "role": "analyzer", "objective": "x_merge", "depends_on": ["p_fast", "a_med"]},
            {"task_id": "p_med", "role": "patcher", "objective": "p_med", "depends_on": ["a_med"]},
            {"task_id": "verify", "role": "verifier", "objective": "verify", "depends_on": ["x_merge", "p_med", "a_slow"]},
        ]
        plan = {
            "e_fast": {"delay_ms": rng.uniform(22, 34)},
            "e_med": {"delay_ms": rng.uniform(55, 80)},
            "e_slow": {"delay_ms": _lognormal_ms(rng, 135.0, 0.18, 100.0, 210.0)},
            "a_fast": {"delay_ms": rng.uniform(26, 38)},
            "a_med": {"delay_ms": rng.uniform(35, 50)},
            "a_slow": {"delay_ms": rng.uniform(24, 38)},
            "p_fast": {"delay_ms": rng.uniform(30, 44)},
            "x_merge": {"delay_ms": rng.uniform(24, 36)},
            "p_med": {"delay_ms": rng.uniform(30, 44)},
            "verify": {"delay_ms": rng.uniform(24, 34)},
        }
        return tasks, plan, meta

    if topo == "T3_hedged_early_unblock":
        tasks = [
            {"task_id": "auth_primary", "role": "explorer", "objective": "auth_primary", "hedge_group": "g_auth"},
            {"task_id": "auth_hedge", "role": "explorer", "objective": "auth_hedge", "hedge_group": "g_auth"},
            {"task_id": "billing_scan", "role": "explorer", "objective": "billing_scan"},
            {"task_id": "auth_corr", "role": "analyzer", "objective": "auth_corr", "depends_on": ["auth_primary"]},
            {"task_id": "auth_patch", "role": "patcher", "objective": "auth_patch", "depends_on": ["auth_corr"]},
            {"task_id": "final_verify", "role": "verifier", "objective": "final_verify", "depends_on": ["auth_patch", "billing_scan"]},
        ]
        tail_spike = rng.random() < 0.25
        plan = {
            "auth_primary": {"delay_ms": rng.uniform(180, 240) if tail_spike else rng.uniform(85, 118), "digest": "winner_primary"},
            "auth_hedge": {"delay_ms": rng.uniform(125, 155) if rng.random() < 0.20 else rng.uniform(48, 78), "digest": "winner_hedge"},
            "billing_scan": {"delay_ms": rng.uniform(130, 175)},
            "auth_corr": {"delay_ms": rng.uniform(42, 58)},
            "auth_patch": {"delay_ms": rng.uniform(35, 50)},
            "final_verify": {"delay_ms": rng.uniform(24, 34)},
        }
        meta["primary_tail_spike"] = tail_spike
        return tasks, plan, meta

    if topo == "T4_congested_fanout_12":
        # Worst-case declaration order: independent leaves FIRST, then medium branch, then 5-hop critical chain!
        tasks = [
            {"task_id": "leaf_0", "role": "explorer", "objective": "leaf_0"},
            {"task_id": "leaf_1", "role": "explorer", "objective": "leaf_1"},
            {"task_id": "leaf_2", "role": "explorer", "objective": "leaf_2"},
            {"task_id": "leaf_3", "role": "explorer", "objective": "leaf_3"},
            {"task_id": "m0", "role": "explorer", "objective": "m0"},
            {"task_id": "m1", "role": "analyzer", "objective": "m1", "depends_on": ["m0"]},
            {"task_id": "m2", "role": "verifier", "objective": "m2", "depends_on": ["m1"]},
            {"task_id": "c0", "role": "explorer", "objective": "c0"},
            {"task_id": "c1", "role": "analyzer", "objective": "c1", "depends_on": ["c0"]},
            {"task_id": "c2", "role": "analyzer", "objective": "c2", "depends_on": ["c1"]},
            {"task_id": "c3", "role": "patcher", "objective": "c3", "depends_on": ["c2"]},
            {"task_id": "c4", "role": "verifier", "objective": "c4", "depends_on": ["c3"]},
        ]
        plan = {t["task_id"]: {"delay_ms": rng.uniform(34, 52)} for t in tasks}
        return tasks, plan, meta

    if topo == "T5_upstream_failure_cascade":
        a_fails = rng.random() < 0.70
        h1_fails = rng.random() < 0.60
        tasks = [
            {"task_id": "a_root", "role": "explorer", "objective": "a_root"},
            {"task_id": "a_parse", "role": "analyzer", "objective": "a_parse", "depends_on": ["a_root"]},
            {"task_id": "a_patch", "role": "patcher", "objective": "a_patch", "depends_on": ["a_parse"]},
            {"task_id": "a_verify", "role": "verifier", "objective": "a_verify", "depends_on": ["a_patch"]},
            {"task_id": "b_root", "role": "explorer", "objective": "b_root"},
            {"task_id": "b_parse", "role": "analyzer", "objective": "b_parse", "depends_on": ["b_root"]},
            {"task_id": "b_patch", "role": "patcher", "objective": "b_patch", "depends_on": ["b_parse"]},
            {"task_id": "h1", "role": "explorer", "objective": "h1", "hedge_group": "hg"},
            {"task_id": "h2", "role": "explorer", "objective": "h2", "hedge_group": "hg"},
            {"task_id": "h_down", "role": "analyzer", "objective": "h_down", "depends_on": ["h1"]},
            {"task_id": "c_join", "role": "verifier", "objective": "c_join", "depends_on": ["a_verify", "b_patch", "h_down"]},
        ]
        plan = {
            "a_root": {"delay_ms": rng.uniform(28, 42), "status": "failed" if a_fails else "ok", "confidence": 0.0 if a_fails else 0.95},
            "a_parse": {"delay_ms": rng.uniform(48, 68)},
            "a_patch": {"delay_ms": rng.uniform(48, 68)},
            "a_verify": {"delay_ms": rng.uniform(48, 68)},
            "b_root": {"delay_ms": rng.uniform(28, 42)},
            "b_parse": {"delay_ms": rng.uniform(28, 42)},
            "b_patch": {"delay_ms": rng.uniform(28, 42)},
            "h1": {"delay_ms": rng.uniform(22, 34), "status": "failed" if h1_fails else "ok", "confidence": 0.0 if h1_fails else 0.95},
            "h2": {"delay_ms": rng.uniform(40, 56)},
            "h_down": {"delay_ms": rng.uniform(28, 40)},
            "c_join": {"delay_ms": rng.uniform(24, 34)},
        }
        meta = {"a_root_fails": a_fails, "h1_fails": h1_fails}
        return tasks, plan, meta

    if topo == "T6_congested_hedge_hetero":
        # 11 tasks: hedge pair declared FIRST to stress eager vs defer_backups under tight slots=2!
        tasks = [
            {"task_id": "edge_a", "role": "explorer", "objective": "edge_a", "hedge_group": "g_edge"},
            {"task_id": "edge_b", "role": "explorer", "objective": "edge_b", "hedge_group": "g_edge"},
            {"task_id": "leaf_1", "role": "explorer", "objective": "leaf_1"},
            {"task_id": "leaf_2", "role": "explorer", "objective": "leaf_2"},
            {"task_id": "leaf_3", "role": "explorer", "objective": "leaf_3"},
            {"task_id": "m_exp", "role": "explorer", "objective": "m_exp"},
            {"task_id": "m_ana", "role": "analyzer", "objective": "m_ana", "depends_on": ["m_exp"]},
            {"task_id": "m_ver", "role": "verifier", "objective": "m_ver", "depends_on": ["m_ana"]},
            {"task_id": "correlate", "role": "analyzer", "objective": "correlate", "depends_on": ["edge_a"]},
            {"task_id": "patch", "role": "patcher", "objective": "patch", "depends_on": ["correlate"]},
            {"task_id": "verify", "role": "verifier", "objective": "verify", "depends_on": ["patch", "m_ver"]},
        ]
        tail_a = rng.random() < 0.25
        plan = {
            "edge_a": {"delay_ms": rng.uniform(135, 175) if tail_a else rng.uniform(45, 72)},
            "edge_b": {"delay_ms": rng.uniform(45, 72)},
            "leaf_1": {"delay_ms": rng.uniform(35, 50)},
            "leaf_2": {"delay_ms": rng.uniform(35, 50)},
            "leaf_3": {"delay_ms": rng.uniform(35, 50)},
            "m_exp": {"delay_ms": rng.uniform(35, 50)},
            "m_ana": {"delay_ms": rng.uniform(38, 54)},
            "m_ver": {"delay_ms": rng.uniform(26, 38)},
            "correlate": {"delay_ms": rng.uniform(38, 54)},
            "patch": {"delay_ms": rng.uniform(38, 54)},
            "verify": {"delay_ms": rng.uniform(26, 38)},
        }
        meta["edge_a_tail"] = tail_a
        return tasks, plan, meta

    if topo == "T7_symmetric_null_control":
        tasks = [
            {"task_id": "e0", "role": "explorer", "objective": "e0"},
            {"task_id": "e1", "role": "explorer", "objective": "e1"},
            {"task_id": "e2", "role": "explorer", "objective": "e2"},
            {"task_id": "e3", "role": "explorer", "objective": "e3"},
            {"task_id": "a0", "role": "analyzer", "objective": "a0", "depends_on": ["e0"]},
            {"task_id": "a1", "role": "analyzer", "objective": "a1", "depends_on": ["e1"]},
            {"task_id": "a2", "role": "analyzer", "objective": "a2", "depends_on": ["e2"]},
            {"task_id": "a3", "role": "analyzer", "objective": "a3", "depends_on": ["e3"]},
            {"task_id": "join", "role": "verifier", "objective": "join", "depends_on": ["a0", "a1", "a2", "a3"]},
        ]
        plan = {t["task_id"]: {"delay_ms": rng.uniform(44, 52)} for t in tasks}
        return tasks, plan, meta

    raise KeyError(f"Unknown topology {topo!r}")


async def _run_arm(
    arm: str,
    raw_tasks: list[dict[str, Any]],
    plan: dict[str, dict[str, Any]],
    *,
    max_concurrency: int | None = None,
) -> dict[str, Any]:
    tasks = parse_subagent_tasks(raw_tasks)
    model = StressMockModel("stress-mock", plan)
    abi, store, ctx, eag = _make_ctx()
    t0 = time.perf_counter()

    if arm == "v04_barrier":
        pool = PrefixCoherentSubagentPool(model, abi, store, ctx, eag, enable_continuous_dag=False, enable_one_turn_leaf_commit=False)
        envs = await pool.run_wave(tasks)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        launched = len(model._invocations)
        est_cost = sum(ROLE_BASE_COST_USD.get(x["role"], 0.002) for x in model._invocations)
        env_map = {e.task_id: e for e in envs}
        return {
            "wall_ms": wall_ms,
            "launched": launched,
            "short_circuited": 0,
            "poisoned": len(model._poisoned_tasks),
            "est_cost_usd": est_cost,
            "max_conc": None,
            "drain_ms": 0.0,
            "b_patch_ok": env_map["b_patch"].status == "ok" if "b_patch" in env_map else True,
            "h_down_ok": env_map["h_down"].status == "ok" if "h_down" in env_map else True,
        }

    cfg_map: dict[str, dict[str, Any]] = {
        "v05_event": dict(scheduler_mode="event_driven", failure_policy="short_circuit", priority_policy="critical_path", hedge_redirect=True, hedge_slot_policy="defer_backups"),
        "v05_event_no_redirect": dict(scheduler_mode="event_driven", failure_policy="continue", priority_policy="critical_path", hedge_redirect=False, hedge_slot_policy="eager"),
        "v05_event_redirect": dict(scheduler_mode="event_driven", failure_policy="short_circuit", priority_policy="critical_path", hedge_redirect=True, hedge_slot_policy="eager"),
        "barrier_fifo": dict(scheduler_mode="barrier", failure_policy="continue", priority_policy="fifo", hedge_redirect=False, hedge_slot_policy="eager"),
        "event_fifo": dict(scheduler_mode="event_driven", failure_policy="continue", priority_policy="fifo", hedge_redirect=True, hedge_slot_policy="eager"),
        "event_outdeg": dict(scheduler_mode="event_driven", failure_policy="continue", priority_policy="out_degree", hedge_redirect=True, hedge_slot_policy="eager"),
        "event_cp": dict(scheduler_mode="event_driven", failure_policy="continue", priority_policy="critical_path", hedge_redirect=True, hedge_slot_policy="eager"),
        "v05_event_short_circuit": dict(scheduler_mode="event_driven", failure_policy="short_circuit", priority_policy="critical_path", hedge_redirect=True, hedge_slot_policy="eager"),
        "barrier_fifo_eager": dict(scheduler_mode="barrier", failure_policy="continue", priority_policy="fifo", hedge_redirect=False, hedge_slot_policy="eager"),
        "event_cp_eager": dict(scheduler_mode="event_driven", failure_policy="short_circuit", priority_policy="critical_path", hedge_redirect=True, hedge_slot_policy="eager"),
        "event_cp_defer": dict(scheduler_mode="event_driven", failure_policy="short_circuit", priority_policy="critical_path", hedge_redirect=True, hedge_slot_policy="defer_backups"),
    }
    kw = cfg_map[arm]
    pool_v5 = PrefixCoherentSubagentPoolV05(model, abi, store, ctx, eag, max_concurrency=max_concurrency, **kw)
    envs, met = await pool_v5.run_wave_with_metrics(tasks)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    est_cost = sum(ROLE_BASE_COST_USD.get(x["role"], 0.002) for x in model._invocations)
    env_map = {e.task_id: e for e in envs}
    return {
        "wall_ms": wall_ms,
        "launched": met.llm_tasks_launched,
        "short_circuited": len(met.short_circuited_tasks),
        "poisoned": len(model._poisoned_tasks),
        "est_cost_usd": est_cost,
        "max_conc": met.max_concurrent_observed,
        "drain_ms": met.drain_ms,
        "b_patch_ok": env_map["b_patch"].status == "ok" if "b_patch" in env_map else True,
        "h_down_ok": env_map["h_down"].status == "ok" if "h_down" in env_map else True,
    }


async def _run_hetero_physics_suite(raw_f: Any) -> dict[str, Any]:
    """Dual-vendor CachePhysicsEngine prefix-coherence & heterogeneous routing cost study (N=48)."""
    vendor_pairs = [
        ("openai_gpt6", "gpt-6.1-terra", "gpt-6-luna"),
        ("anthropic_claude5", "claude-sonnet-5-6", "claude-haiku-5-5"),
    ]
    results: dict[str, Any] = {}

    for vendor_label, strong_name, cheap_name in vendor_pairs:
        arm_costs: dict[str, list[float]] = defaultdict(list)
        arm_hits: dict[str, list[float]] = defaultdict(list)
        arm_coh: dict[str, bool] = {}

        for pair_idx in range(N_PAIRS):
            rng = random.Random(BASE_SEED + 900_000 + pair_idx)
            raw_tasks, plan, _ = _sample_topology("T6_congested_hedge_hetero", rng)
            # Zero sleep for pure wire-physics measurement across 48 randomized task objectives!
            for tid in plan:
                plan[tid]["delay_ms"] = 0.0
                plan[tid]["digest"] = f"{tid}_seed{pair_idx}_verdict_ok"
            # Give each task unique objective text so tasks aren't artificially identical.
            for t in raw_tasks:
                t["objective"] = f"Incident INC-{pair_idx:04d} investigate {t['task_id']} across prod-us-east-1 services."
                if t["role"] in ("explorer", "analyzer"):
                    t["input_handles"] = ["$h1"]

            arms = ["homo_expensive_coherent", "hetero_cold_ablation", "hetero_prefix_coherent"]
            order = list(itertools.permutations(arms))[pair_idx % 6]

            for arm in order:
                tasks = parse_subagent_tasks(raw_tasks)
                abi, store, ctx, eag = _make_ctx(rich_tier0=True, with_handle_payload=True)
                strong_m = StressMockModel(strong_name, plan)
                cheap_m = StressMockModel(cheap_name, plan)
                if arm == "homo_expensive_coherent":
                    role_models = {r: strong_m for r in ("explorer", "analyzer", "patcher", "verifier")}
                    enable_prefix = True
                elif arm == "hetero_cold_ablation":
                    role_models = {"explorer": cheap_m, "verifier": cheap_m, "analyzer": strong_m, "patcher": strong_m}
                    enable_prefix = False
                else:
                    role_models = {"explorer": cheap_m, "verifier": cheap_m, "analyzer": strong_m, "patcher": strong_m}
                    enable_prefix = True

                pool = PrefixCoherentSubagentPoolV05(
                    strong_m,
                    abi,
                    store,
                    ctx,
                    eag,
                    role_models=role_models,
                    enable_prefix_subagents=enable_prefix,
                    include_cache_control=True,
                )
                _, met = await pool.run_wave_with_metrics(tasks)
                coh = verify_pool_prefix_coherence(met.wire_records)
                arm_coh[arm] = bool(coh["all_pools_coherent"])

                # Simulate KV-cache per model pool independently (isolated HBM/cache pool per model!).
                by_model: dict[str, list[WireInvocation]] = defaultdict(list)
                for idx, rec in enumerate(met.wire_records):
                    by_model[rec["model_name"]].append(
                        WireInvocation(
                            serialized_tools_json=rec["serialized_tools_json"],
                            system_prompt=rec["system_prompt"],
                            serialized_messages_list=rec["serialized_messages_list"],
                            output_text=rec["output_text"],
                            call_timestamp_ms=float(idx * 50),
                            parallel_wave_id=None,  # sequential arrival after cold write in same pool
                            agent_id=rec["agent_id"],
                            cache_breakpoints=rec["cache_breakpoints"],
                            pinned_prefix_tokens=rec["pinned_prefix_tokens"],
                        )
                    )
                tot_cost = 0.0
                tot_in = 0
                tot_hit = 0
                for mname, invs in by_model.items():
                    phys = CachePhysicsEngine(PROFILES[mname], strict_breakpoints=False).simulate_trace(invs)
                    tot_cost += phys.total_cost_usd
                    tot_in += phys.total_input_tokens
                    tot_hit += phys.cache_hit_tokens
                hit_rate = (tot_hit / tot_in) if tot_in > 0 else 0.0
                arm_costs[arm].append(tot_cost)
                arm_hits[arm].append(hit_rate)
                raw_f.write(
                    json.dumps(
                        {
                            "topology": f"HETERO_PHYSICS_{vendor_label}",
                            "max_concurrency": None,
                            "pair_idx": pair_idx,
                            "order": list(order),
                            "arm": arm,
                            "cost_usd": round(tot_cost, 8),
                            "cache_hit_rate": round(hit_rate, 6),
                            "all_pools_coherent": coh["all_pools_coherent"],
                        }
                    )
                    + "\n"
                )

        results[vendor_label] = {
            "strong_model": strong_name,
            "cheap_model": cheap_name,
            "coherence_flags": arm_coh,
            "cost_vs_homo_expensive": paired_comparison(
                arm_costs["homo_expensive_coherent"], arm_costs["hetero_prefix_coherent"], seed=BASE_SEED + 1
            ),
            "cost_vs_hetero_cold": paired_comparison(
                arm_costs["hetero_cold_ablation"], arm_costs["hetero_prefix_coherent"], seed=BASE_SEED + 2
            ),
            "cache_hit_vs_hetero_cold": paired_comparison(
                arm_hits["hetero_cold_ablation"],
                arm_hits["hetero_prefix_coherent"],
                seed=BASE_SEED + 3,
                higher_is_better=True,
            ),
        }
    return results


async def main() -> None:
    raw_path = OUT_DIR / "stress_raw.jsonl"
    summary_json_path = OUT_DIR / "stress_summary.json"
    summary_csv_path = OUT_DIR / "stress_summary.csv"

    experiments: list[tuple[str, int | None, list[str]]] = [
        ("T1_asymmetric_fork_join", None, ["v04_barrier", "v05_event"]),
        ("T2_wide_asymmetric_diamond", None, ["v04_barrier", "v05_event"]),
        ("T3_hedged_early_unblock", None, ["v04_barrier", "v05_event_no_redirect", "v05_event_redirect"]),
        ("T4_congested_fanout_12", 2, ["barrier_fifo", "event_fifo", "event_outdeg", "event_cp"]),
        ("T4_congested_fanout_12", 4, ["barrier_fifo", "event_fifo", "event_outdeg", "event_cp"]),
        ("T4_congested_fanout_12", 8, ["barrier_fifo", "event_fifo", "event_outdeg", "event_cp"]),
        ("T5_upstream_failure_cascade", None, ["v04_barrier", "v05_event_short_circuit"]),
        ("T6_congested_hedge_hetero", 2, ["barrier_fifo_eager", "event_cp_eager", "event_cp_defer"]),
        ("T6_congested_hedge_hetero", 4, ["barrier_fifo_eager", "event_cp_eager", "event_cp_defer"]),
        ("T7_symmetric_null_control", None, ["v04_barrier", "v05_event"]),
    ]

    all_summaries: list[dict[str, Any]] = []
    t_all0 = time.perf_counter()

    with raw_path.open("w", encoding="utf-8") as raw_f:
        for exp_idx, (topo, slots, arms) in enumerate(experiments):
            t_exp0 = time.perf_counter()
            perms = list(itertools.permutations(arms))
            arm_data: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
            pair_meta: list[dict[str, Any]] = []

            for pair_idx in range(N_PAIRS):
                rng = random.Random(BASE_SEED + exp_idx * 10_000 + pair_idx)
                raw_tasks, plan, meta = _sample_topology(topo, rng)
                pair_meta.append(meta)
                order = perms[pair_idx % len(perms)]
                for arm in order:
                    res = await _run_arm(arm, raw_tasks, plan, max_concurrency=slots)
                    arm_data[arm].append(res)
                    raw_f.write(
                        json.dumps(
                            {
                                "topology": topo,
                                "max_concurrency": slots,
                                "pair_idx": pair_idx,
                                "order": list(order),
                                "arm": arm,
                                "meta": meta,
                                **res,
                            }
                        )
                        + "\n"
                    )
            raw_f.flush()

            comparisons: dict[str, Any] = {}
            base_arm = arms[0]
            for trt_arm in arms[1:]:
                comparisons[f"{base_arm}__vs__{trt_arm}__wall_ms"] = paired_comparison(
                    [r["wall_ms"] for r in arm_data[base_arm]],
                    [r["wall_ms"] for r in arm_data[trt_arm]],
                    seed=BASE_SEED + exp_idx * 100 + 1,
                )
            # Extra focused contrasts.
            if topo == "T3_hedged_early_unblock":
                comparisons["v05_event_no_redirect__vs__v05_event_redirect__wall_ms"] = paired_comparison(
                    [r["wall_ms"] for r in arm_data["v05_event_no_redirect"]],
                    [r["wall_ms"] for r in arm_data["v05_event_redirect"]],
                    seed=BASE_SEED + exp_idx * 100 + 2,
                )
            if topo == "T4_congested_fanout_12":
                comparisons["event_fifo__vs__event_cp__wall_ms"] = paired_comparison(
                    [r["wall_ms"] for r in arm_data["event_fifo"]],
                    [r["wall_ms"] for r in arm_data["event_cp"]],
                    seed=BASE_SEED + exp_idx * 100 + 3,
                )
                comparisons["event_outdeg__vs__event_cp__wall_ms"] = paired_comparison(
                    [r["wall_ms"] for r in arm_data["event_outdeg"]],
                    [r["wall_ms"] for r in arm_data["event_cp"]],
                    seed=BASE_SEED + exp_idx * 100 + 4,
                )
                comparisons["event_fifo__vs__event_outdeg__wall_ms"] = paired_comparison(
                    [r["wall_ms"] for r in arm_data["event_fifo"]],
                    [r["wall_ms"] for r in arm_data["event_outdeg"]],
                    seed=BASE_SEED + exp_idx * 100 + 5,
                )
            if topo == "T5_upstream_failure_cascade":
                comparisons["v04_barrier__vs__v05_event_short_circuit__launched"] = paired_comparison(
                    [float(r["launched"]) for r in arm_data["v04_barrier"]],
                    [float(r["launched"]) for r in arm_data["v05_event_short_circuit"]],
                    seed=BASE_SEED + exp_idx * 100 + 6,
                )
                comparisons["v04_barrier__vs__v05_event_short_circuit__est_cost_usd"] = paired_comparison(
                    [r["est_cost_usd"] for r in arm_data["v04_barrier"]],
                    [r["est_cost_usd"] for r in arm_data["v05_event_short_circuit"]],
                    seed=BASE_SEED + exp_idx * 100 + 7,
                )
            if topo == "T6_congested_hedge_hetero":
                comparisons["event_cp_eager__vs__event_cp_defer__wall_ms"] = paired_comparison(
                    [r["wall_ms"] for r in arm_data["event_cp_eager"]],
                    [r["wall_ms"] for r in arm_data["event_cp_defer"]],
                    seed=BASE_SEED + exp_idx * 100 + 8,
                )

            extra_rates = {
                a: {
                    "poison_rate": sum(1 for r in arm_data[a] if r["poisoned"] > 0) / N_PAIRS,
                    "mean_launched": sum(r["launched"] for r in arm_data[a]) / N_PAIRS,
                    "mean_short_circuited": sum(r["short_circuited"] for r in arm_data[a]) / N_PAIRS,
                    "false_skip_b_patch": sum(1 for r in arm_data[a] if not r["b_patch_ok"]) / N_PAIRS,
                    "false_skip_h_down": sum(1 for r in arm_data[a] if not r["h_down_ok"]) / N_PAIRS,
                    "max_conc_seen": max((r["max_conc"] or 0) for r in arm_data[a]),
                    "mean_drain_ms": sum(r["drain_ms"] for r in arm_data[a]) / N_PAIRS,
                }
                for a in arms
            }

            summary_entry = {
                "topology": topo,
                "max_concurrency": slots,
                "n_pairs": N_PAIRS,
                "elapsed_s": round(time.perf_counter() - t_exp0, 2),
                "arms": arms,
                "extra_rates": extra_rates,
                "comparisons": comparisons,
            }
            all_summaries.append(summary_entry)
            first_key = next(iter(comparisons))
            c0 = comparisons[first_key]
            print(
                f"[{topo} slots={slots}] {first_key}: "
                f"base_p50={c0['baseline_p50']:.1f} p95={c0['baseline_p95']:.1f} | "
                f"trt_p50={c0['treatment_p50']:.1f} p95={c0['treatment_p95']:.1f} | "
                f"save={c0['mean_savings']:.1f}ms [{c0['savings_ci95_low']:.1f}, {c0['savings_ci95_high']:.1f}] "
                f"({c0['savings_ratio_pct']:.1f}%) p_w={c0['wilcoxon_p']:.3e} ({summary_entry['elapsed_s']}s)",
                flush=True,
            )

        hetero_phys = await _run_hetero_physics_suite(raw_f)

    # Save summary JSON and flat CSV.
    payload = {
        "n_pairs": N_PAIRS,
        "base_seed": BASE_SEED,
        "total_elapsed_s": round(time.perf_counter() - t_all0, 2),
        "topologies": all_summaries,
        "hetero_routing_physics": hetero_phys,
    }
    summary_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with summary_csv_path.open("w", newline="", encoding="utf-8") as csv_f:
        writer = csv.DictWriter(
            csv_f,
            fieldnames=[
                "topology",
                "max_concurrency",
                "contrast",
                "n_pairs",
                "baseline_p50",
                "baseline_p95",
                "treatment_p50",
                "treatment_p95",
                "mean_savings",
                "savings_ci95_low",
                "savings_ci95_high",
                "savings_ratio_pct",
                "wilcoxon_p",
                "sign_p",
                "ci_excludes_zero",
            ],
        )
        writer.writeheader()
        for entry in all_summaries:
            for key, comp in entry["comparisons"].items():
                writer.writerow(
                    {
                        "topology": entry["topology"],
                        "max_concurrency": entry["max_concurrency"] if entry["max_concurrency"] is not None else "unbounded",
                        "contrast": key,
                        "n_pairs": comp["n_pairs"],
                        "baseline_p50": round(comp["baseline_p50"], 3),
                        "baseline_p95": round(comp["baseline_p95"], 3),
                        "treatment_p50": round(comp["treatment_p50"], 3),
                        "treatment_p95": round(comp["treatment_p95"], 3),
                        "mean_savings": round(comp["mean_savings"], 3),
                        "savings_ci95_low": round(comp["savings_ci95_low"], 3),
                        "savings_ci95_high": round(comp["savings_ci95_high"], 3),
                        "savings_ratio_pct": round(comp["savings_ratio_pct"], 2),
                        "wilcoxon_p": f"{comp['wilcoxon_p']:.4e}",
                        "sign_p": f"{comp['sign_p']:.4e}",
                        "ci_excludes_zero": comp["ci_excludes_zero"],
                    }
                )
        for vlabel, vdata in hetero_phys.items():
            for cname in ("cost_vs_homo_expensive", "cost_vs_hetero_cold", "cache_hit_vs_hetero_cold"):
                comp = vdata[cname]
                writer.writerow(
                    {
                        "topology": f"HETERO_PHYSICS_{vlabel}",
                        "max_concurrency": "unbounded",
                        "contrast": cname,
                        "n_pairs": comp["n_pairs"],
                        "baseline_p50": round(comp["baseline_p50"], 6),
                        "baseline_p95": round(comp["baseline_p95"], 6),
                        "treatment_p50": round(comp["treatment_p50"], 6),
                        "treatment_p95": round(comp["treatment_p95"], 6),
                        "mean_savings": round(comp["mean_savings"], 6),
                        "savings_ci95_low": round(comp["savings_ci95_low"], 6),
                        "savings_ci95_high": round(comp["savings_ci95_high"], 6),
                        "savings_ratio_pct": round(comp["savings_ratio_pct"], 2),
                        "wilcoxon_p": f"{comp['wilcoxon_p']:.4e}",
                        "sign_p": f"{comp['sign_p']:.4e}",
                        "ci_excludes_zero": comp["ci_excludes_zero"],
                    }
                )

    print(f"\nSaved stress results in {payload['total_elapsed_s']}s -> {summary_json_path}")
    for vlabel, vdata in hetero_phys.items():
        c_homo = vdata["cost_vs_homo_expensive"]
        c_cold = vdata["cost_vs_hetero_cold"]
        h_cold = vdata["cache_hit_vs_hetero_cold"]
        print(
            f"[HETERO {vlabel}] coherent={vdata['coherence_flags']} | "
            f"vs_homo_exp={c_homo['savings_ratio_pct']:.1f}% (p={c_homo['wilcoxon_p']:.2e}) | "
            f"vs_cold={c_cold['savings_ratio_pct']:.1f}% (p={c_cold['wilcoxon_p']:.2e}) | "
            f"hit_gain=+{h_cold['mean_savings']*100:.1f}pp"
        )


if __name__ == "__main__":
    asyncio.run(main())
