"""Real production LLM API experiment runner for STRATA-ReAct vs. LangChain/deepagents.

Executes:
- Suite A (claude-sonnet-5-6, native Anthropic API): W1, W2, W3, W4 (incl. ToolSearchMiddleware), W5 (4-service parallel delegation: isolated, mode="fork", STRATA delegate_wave).
- Suite B (cross-model / cross-provider generalization on W1, W2, W4):
    - claude-haiku-5-5 (native Anthropic API)
    - qwen/qwen3.6-flash (OpenRouter live API)
    - openai/gpt-4.1-mini (OpenRouter live API)

Saves incremental checkpoints after every run to:
    benchmarks/results/live_summary.json
    benchmarks/results/live_comparison.csv

Usage:
    .\\.venv\\Scripts\\python.exe -m benchmarks.run_live_experiments --suite all --resume
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import tempfile
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.middleware._utils import is_anthropic_chat_model
from langchain.agents import create_agent
from langchain.agents.middleware import ToolSearchMiddleware
from langchain.agents.middleware.tool_search import BM25ToolRetriever
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import StructuredTool

from benchmarks.live_models import (
    ANTHROPIC_PRICING_PER_M,
    LiveInstrumentedChatAnthropic,
    LiveOpenRouterChatModel,
    LiveTraceRecorder,
)
from benchmarks.workloads import WorkloadSpec, build_workload
from strata_react import create_strata_agent

warnings.filterwarnings("ignore", message=".*is in beta.*")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
LIVE_SUMMARY_PATH = RESULTS_DIR / "live_summary.json"
LIVE_CSV_PATH = RESULTS_DIR / "live_comparison.csv"

# Shared realistic operations runbook & service topology context (~1,200 cl100k tokens)
# passed IDENTICALLY to deepagents (system_prompt) and STRATA (project_digest) in W5
# so both frameworks sit above Anthropic's minimum cacheable token threshold on Turn 1.
SHARED_W5_INCIDENT_RUNBOOK = (
    "=== PRODUCTION INCIDENT RESPONSE HANDBOOK (v4.2) ===\n"
    "Platform: Core Checkout & Identity Stack (us-east-1 / eu-central-1 / ap-northeast-1)\n"
    "On-call severity policy: SEV-1 when payment p99 > 600ms, auth 401 spike > 200 events/5m, "
    "cache eviction > 40%, or queue retry storm active (backoff_base == 0 or DLQ_ENABLED == False).\n\n"
    + "\n".join(
        f"[SOP-{i:02d}] Subsystem Check Rule {i}: Inspect structured incident.log lines carefully; "
        f"preserve exact metric units (counts, ms, percentages, boolean flags). "
        f"Correlate downstream backpressure across auth_svc -> billing_svc -> cache_svc -> queue_svc. "
        f"Never guess or interpolate missing metrics from memory; read the actual artifact on disk "
        f"before declaring completion. Validate every code mutation by re-running the verification tool "
        f"and quoting the exact PASS/FAIL status returned by disk state."
        for i in range(1, 21)
    )
    + "\n\n=== SERVICE TOPOLOGY & METRIC DICTIONARY ===\n"
    "- auth_svc: JWT/JWKS edge verification gateway. Key metric: spike_events (integer count of 401 bursts).\n"
    "- billing_svc: Stripe/ledger settlement RPC. Key metric: p99_ms (tail latency in milliseconds, formatted '<N>ms').\n"
    "- cache_svc: Regional L2 Redis/HBM cache tier. Key metric: eviction_pct (percentage formatted '<N>%').\n"
    "- queue_svc: Async webhook & retry dispatcher. Config file: queue_svc/retry.py "
    "(required safe values: backoff_base = 2 and DLQ_ENABLED = True).\n"
    "Final report checklist: report exact auth spike count, billing p99ms, cache eviction %, "
    "exact patch applied to queue_svc/retry.py, and verification PASS status.\n"
)


# ---------------------------------------------------------------------------
# Live workload builders (removing any answer hint from W1/W2 prompts!)
# ---------------------------------------------------------------------------

def _build_live_workload(workload_id: str, base_dir: Path) -> WorkloadSpec:
    if workload_id == "W5_live_parallel_incident_4subagents":
        return _build_w5_live(base_dir)
    spec = build_workload(workload_id, base_dir)
    if workload_id == "W1_repo_bug_hunt_12hop":
        spec.user_prompt = (
            "Investigate the failing enterprise discount test in this billing repository "
            "(trace test_billing.py -> service.py -> router.py -> billing.py -> validators.py "
            "-> tax.py -> ledger.py -> discounts.py), patch the exact root cause in discounts.py, "
            "re-run test_billing.py, and report the buggy file name, function name, patched enterprise "
            "net total in cents for a 20000-cent invoice, and test PASS/FAIL status."
        )
    elif workload_id == "W2_log_triage_200kb":
        spec.user_prompt = (
            "Analyze telemetry.jsonl (~206KB structured JSONL). Report the exact total count of "
            "HTTP 5xx ERROR entries and list the top 3 failing endpoints with their exact error counts."
        )
    elif workload_id == "W3_epistemic_surprise_drift":
        spec.user_prompt = (
            "Locate the token exchange endpoint (historically under legacy_token_endpoint / /v1/token), "
            "fetch a live grant token, handle any renamed config keys or HTTP 410 schema migration, "
            "submit the verified migration report using submit_migration_report, and state the final "
            "config key, endpoint path, payload field name, and exact grant ID."
        )
    return spec


def _build_w5_live(base_dir: Path) -> WorkloadSpec:
    m_dir = base_dir / "w5_live_incident"
    m_dir.mkdir(parents=True, exist_ok=True)
    subsystems = {
        "auth_svc": (
            "\n".join(
                f"2026-12-26T05:00:{i:02d}Z svc=auth_svc status={'401' if i < 4 else '200'} spike_events=412 detail=jwks_refresh_{i}"
                for i in range(40)
            ),
            "AUTH_JWKS_TTL = 300\n",
        ),
        "billing_svc": (
            "\n".join(
                f"2026-12-26T05:01:{i:02d}Z svc=billing_svc p99_ms=845 pool_wait={12 + i} ok=true"
                for i in range(40)
            ),
            "BILLING_POOL_SIZE = 32\n",
        ),
        "cache_svc": (
            "\n".join(
                f"2026-12-26T05:02:{i:02d}Z svc=cache_svc eviction_pct=63 hbm_used_mb={3200 + i}"
                for i in range(40)
            ),
            "CACHE_MAX_MB = 4096\n",
        ),
        "queue_svc": (
            "\n".join(
                f"2026-12-26T05:03:{i:02d}Z svc=queue_svc retry_storm=true backoff_base=0 dlq_enabled=false"
                for i in range(40)
            ),
            "backoff_base = 0\nDLQ_ENABLED = False\n",
        ),
    }
    for svc, (log_txt, code_txt) in subsystems.items():
        svc_dir = m_dir / svc
        svc_dir.mkdir(exist_ok=True)
        (svc_dir / "incident.log").write_text(log_txt + "\n", encoding="utf-8")
        ext = "retry.py" if svc == "queue_svc" else "config.py"
        (svc_dir / ext).write_text(code_txt, encoding="utf-8")

    def read_subsystem_artifact(rel_path: str) -> str:
        """Read a subsystem log or config file (e.g. 'auth_svc/incident.log')."""
        target = (m_dir / rel_path.lstrip("/\\")).resolve()
        if not target.is_file():
            return f"Error: missing {rel_path}"
        return target.read_text(encoding="utf-8")

    def patch_queue_retry(backoff_base: int = 2, dlq_enabled: bool = True) -> str:
        """Patch queue_svc/retry.py with safe exponential backoff and DLQ settings."""
        target = m_dir / "queue_svc" / "retry.py"
        target.write_text(
            f"backoff_base = {backoff_base}\nDLQ_ENABLED = {'True' if dlq_enabled else 'False'}\n",
            encoding="utf-8",
        )
        return f"Patched queue_svc/retry.py: backoff_base={backoff_base}, DLQ_ENABLED={dlq_enabled}"

    def verify_incident_fix() -> str:
        """Verify queue_svc/retry.py on disk passes retry-storm safety checks."""
        target = m_dir / "queue_svc" / "retry.py"
        txt = target.read_text(encoding="utf-8")
        ok = ("backoff_base = 2" in txt) and ("DLQ_ENABLED = True" in txt)
        return f"VERIFY={'PASS' if ok else 'FAIL'} contents={txt.strip()}"

    tools = [
        StructuredTool.from_function(read_subsystem_artifact, name="read_subsystem_artifact"),
        StructuredTool.from_function(patch_queue_retry, name="patch_queue_retry"),
        StructuredTool.from_function(verify_incident_fix, name="verify_incident_fix"),
    ]

    role_capsules = {
        "explorer": "Role: explorer. Read auth_svc/incident.log and billing_svc/incident.log and report exact spike_events and p99_ms.",
        "analyzer": "Role: analyzer. Read cache_svc/incident.log and queue_svc/incident.log and report exact eviction_pct and retry storm flags.",
        "patcher": "Role: patcher. Call patch_queue_retry(backoff_base=2, dlq_enabled=True) to remediate queue_svc/retry.py.",
        "verifier": "Role: verifier. Call verify_incident_fix() and report the exact VERIFY status on disk.",
    }

    def verify(final_text: str, root: Path) -> tuple[bool, list[str]]:
        low = final_text.lower()
        failures: list[str] = []
        if "412" not in low:
            failures.append("missing:412")
        if "845" not in low:
            failures.append("missing:845")
        if "63%" not in low and "63" not in low:
            failures.append("missing:63%")
        if "backoff_base" not in low or "2" not in low:
            failures.append("missing:backoff_base=2")
        if "dlq_enabled" not in low or "true" not in low:
            failures.append("missing:dlq_enabled=true")
        if "pass" not in low:
            failures.append("missing:PASS")
        retry_py = (root / "queue_svc" / "retry.py").read_text(encoding="utf-8")
        if "backoff_base = 2" not in retry_py or "DLQ_ENABLED = True" not in retry_py:
            failures.append("queue_retry_not_patched")
        return (len(failures) == 0, failures)

    return WorkloadSpec(
        workload_id="W5_live_parallel_incident_4subagents",
        title="Live 4-Service Parallel Incident Audit & Remediation",
        root_dir=m_dir,
        user_prompt=(
            "Audit all 4 subsystems (auth_svc, billing_svc, cache_svc, queue_svc) by delegating "
            "parallel specialist subagents (explorer for auth+billing, analyzer for cache+queue, "
            "patcher to fix queue_svc/retry.py with backoff_base=2 and DLQ_ENABLED=True), then run "
            "verifier to verify_incident_fix(). Report exact auth spike_events, billing p99_ms (as 845ms), "
            "cache eviction_pct (as 63%), exact patch (backoff_base = 2, DLQ_ENABLED=True), and PASS status."
        ),
        tools=tools,
        ground_truth={
            "auth_spike": "412",
            "billing_p99": "845ms",
            "cache_eviction": "63%",
            "patch": "backoff_base = 2, DLQ_ENABLED=True",
            "verify": "PASS",
        },
        verifier=verify,
        subagent_roles=role_capsules,
        metadata={"subagent_count": 4},
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_final_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, BaseMessage):
        return _content_to_str(result.content)
    if isinstance(result, dict):
        msgs = result.get("messages") or []
        for m in reversed(msgs):
            if isinstance(m, AIMessage):
                txt = _content_to_str(m.content)
                if txt.strip():
                    return txt
    return str(result)


def _content_to_str(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for b in content:
            if isinstance(b, str):
                parts.append(b)
            elif isinstance(b, dict) and b.get("type") == "text":
                parts.append(str(b.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _summarize_emergent_behavior(result: Any, recorder: LiveTraceRecorder) -> dict[str, Any]:
    """Capture how a zero-shot live LLM actually used STRATA / framework tools."""
    tc_counter: Counter[str] = Counter()
    eag_dp_ops: Counter[str] = Counter()
    eag_guards: Counter[str] = Counter()
    eag_node_counts: list[int] = []
    ref_uses = 0
    handle_inspections = 0
    delegate_calls = 0
    delegate_tasks_total = 0

    msgs = result.get("messages") or [] if isinstance(result, dict) else []
    for m in msgs:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                name = str(tc.get("name") or "")
                args = tc.get("args") or {}
                tc_counter[name] += 1
                if name == "execute_eag":
                    nodes = args.get("nodes") or []
                    if isinstance(nodes, list):
                        eag_node_counts.append(len(nodes))
                        for n in nodes:
                            if not isinstance(n, dict):
                                continue
                            op = str(n.get("op") or n.get("tool") or n.get("action") or "")
                            if op.startswith("dp.") or op in {
                                "filter_lines", "slice", "json_select", "regex_extract", "aggregate", "join", "diff"
                            }:
                                eag_dp_ops[op] += 1
                            raw_a = json.dumps(n.get("args") or {}, default=str)
                            if re.search(r"\$[A-Za-z_][A-Za-z0-9_-]*", raw_a):
                                ref_uses += 1
                            for g in (n.get("guards") or []):
                                if isinstance(g, str):
                                    eag_guards[g] += 1
                                elif isinstance(g, dict):
                                    eag_guards[str(g.get("kind") or "unknown")] += 1
                elif name == "inspect_handle":
                    handle_inspections += 1
                elif name == "delegate_wave":
                    delegate_calls += 1
                    tasks = args.get("tasks") or []
                    if isinstance(tasks, list):
                        delegate_tasks_total += len(tasks)

    # Also count subagent calls inside recorder
    agent_call_counts = Counter(c.agent_id for c in recorder.calls)
    return {
        "tool_calls": dict(tc_counter),
        "eag_node_counts": eag_node_counts,
        "eag_dp_ops": dict(eag_dp_ops),
        "eag_guards": dict(eag_guards),
        "eag_ref_uses": ref_uses,
        "handle_inspections": handle_inspections,
        "delegate_calls": delegate_calls,
        "delegate_tasks_total": delegate_tasks_total,
        "agent_call_counts": dict(agent_call_counts),
    }


def _make_model(
    provider: str,
    model_name: str,
    recorder: LiveTraceRecorder,
    *,
    max_tokens: int = 4096,
    enable_top_level_cache_control: bool = False,
    drop_bound_thinking: bool = False,
) -> Any:
    if provider == "anthropic":
        return LiveInstrumentedChatAnthropic(
            model=model_name,
            recorder=recorder,
            max_tokens=max_tokens,
            enable_top_level_cache_control=enable_top_level_cache_control,
            drop_bound_thinking=drop_bound_thinking,
        )
    if provider == "openrouter":
        return LiveOpenRouterChatModel(
            model_name=model_name,
            recorder=recorder,
            max_tokens=max_tokens,
        )
    raise ValueError(f"Unknown provider {provider!r}")


def _physics_profile_for(provider: str, model_name: str) -> str:
    if provider == "anthropic":
        return "anthropic_sonnet"
    if "openai/" in model_name:
        return "openai_gpt4o_class"
    return "gemini_pro_class"


def _fair_subagent_wave_tagger(recorder: LiveTraceRecorder) -> None:
    """Group concurrent deepagents `task()` subagent Turn k calls into a shared wave_id."""
    from dataclasses import replace

    with recorder._lock:
        sub_turns: dict[str, int] = {}
        new_calls = []
        for rec in recorder._calls:
            if rec.agent_id != "root" and rec.parallel_wave_id is None:
                turn = sub_turns.get(rec.agent_id, 0)
                sub_turns[rec.agent_id] = turn + 1
                new_calls.append(replace(rec, parallel_wave_id=f"da_sub_t{turn}"))
            else:
                new_calls.append(rec)
        recorder._calls = new_calls


def _sanitize_exc(exc: Exception) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    for prefix in ("sk-ant-", "sk-or-", "sk-"):
        while prefix in msg:
            idx = msg.find(prefix)
            end = idx + len(prefix)
            while end < len(msg) and (msg[end].isalnum() or msg[end] in "-_"):
                end += 1
            msg = msg[:idx] + f"{prefix}<REDACTED>" + msg[end:]
    return msg[:400]


# ---------------------------------------------------------------------------
# Single-experiment executor
# ---------------------------------------------------------------------------

def execute_single_experiment(
    *,
    suite: str,
    provider: str,
    model_name: str,
    workload_id: str,
    architecture: str,
    max_turns: int = 20,
    recursion_limit: int = 44,
) -> dict[str, Any]:
    run_key = f"{suite}|{provider}|{model_name}|{workload_id}|{architecture}"
    phys_profile = _physics_profile_for(provider, model_name)
    recorder = LiveTraceRecorder(
        label=run_key,
        provider=provider,
        model_name=model_name,
        physics_profile_name=phys_profile,
    )

    with tempfile.TemporaryDirectory() as td:
        spec = _build_live_workload(workload_id, Path(td))
        backend = FilesystemBackend(root_dir=spec.root_dir, virtual_mode=True)

        # Native Anthropic caching flag:
        # - deepagents gets native AnthropicPromptCachingMiddleware automatically (is_anthropic_chat_model=True).
        # - strata_full emits explicit Tier 0/1/1.5 cache_control markers + top-level tail BP for parity.
        # - vanilla_react uses authentic bare create_agent (no prompt-caching middleware).
        top_cc = (provider == "anthropic" and architecture == "strata_full")
        drop_think = (provider == "anthropic" and architecture == "strata_full")
        model = _make_model(
            provider,
            model_name,
            recorder,
            max_tokens=4096,
            enable_top_level_cache_control=top_cc,
            drop_bound_thinking=drop_think,
        )
        is_anth = bool(is_anthropic_chat_model(model)) if provider == "anthropic" else False

        result: Any = None
        error_str = ""
        strata_meta: dict[str, Any] = {}
        raw_bytes_offloaded = 0
        final_text = ""
        task_success = False
        failures: list[str] = []

        t0 = time.perf_counter()
        try:
            if architecture == "vanilla_react":
                agent = create_agent(
                    model=model,
                    tools=spec.tools,
                    system_prompt="You are a precise engineering assistant. Solve the user task accurately using the provided tools.",
                )
                result = agent.invoke(
                    {"messages": [("user", spec.user_prompt)]},
                    config={"recursion_limit": recursion_limit},
                )

            elif architecture in {"deepagents_default", "deepagents_tool_search_bind", "deepagents_isolated", "deepagents_fork"}:
                mw: list[Any] = []
                subagents: list[dict[str, Any]] | None = None
                sys_prompt: str | None = None
                if architecture == "deepagents_tool_search_bind":
                    mw.append(
                        ToolSearchMiddleware(
                            retriever=BM25ToolRetriever(k=3),
                            searchable_tools=spec.tools,
                            loading="bind",
                        )
                    )
                elif architecture == "deepagents_isolated":
                    sys_prompt = SHARED_W5_INCIDENT_RUNBOOK
                    subagents = [
                        {"name": role, "description": desc, "system_prompt": desc, "mode": "isolated"}
                        for role, desc in spec.subagent_roles.items()
                    ]
                elif architecture == "deepagents_fork":
                    sys_prompt = SHARED_W5_INCIDENT_RUNBOOK
                    subagents = [
                        {"name": role, "description": desc, "system_prompt": desc, "mode": "fork"}
                        for role, desc in spec.subagent_roles.items()
                    ]
                agent = create_deep_agent(
                    model=model,
                    tools=spec.tools,
                    system_prompt=sys_prompt,
                    backend=backend,
                    subagents=subagents,
                    middleware=mw,
                )
                result = agent.invoke(
                    {"messages": [("user", spec.user_prompt)]},
                    config={"recursion_limit": recursion_limit},
                )
                if architecture in {"deepagents_isolated", "deepagents_fork"}:
                    _fair_subagent_wave_tagger(recorder)

            elif architecture == "strata_full":
                proj_digest = SHARED_W5_INCIDENT_RUNBOOK if workload_id == "W5_live_parallel_incident_4subagents" else ""
                agent = create_strata_agent(
                    model=model,
                    tools=spec.tools,
                    backend=backend,
                    project_digest=proj_digest,
                    role_capsules=spec.subagent_roles or None,
                    max_turns=max_turns,
                    # Disable aggressive 167-tok per-turn auto-fold oscillation discovered in canary
                    # while keeping explicit fold_epoch_on_success=True active (see docs/04).
                    fold_expected_remaining_turns=0,
                    include_cache_control=(provider == "anthropic"),
                    enable_handles=True,
                    enable_eag=True,
                    enable_constant_abi=True,
                    enable_epoch_folding=True,
                    enable_prefix_subagents=True,
                    enable_fast_path=True,
                )
                result = asyncio.run(
                    agent.ainvoke(
                        {"messages": [("user", spec.user_prompt)]},
                        config={"recursion_limit": max(recursion_limit, max_turns * 3 + 6)},
                    )
                )
                hs = getattr(agent, "strata_handle_store", None)
                ctx_mgr = getattr(agent, "strata_context", None)
                todo = getattr(agent, "strata_todo_tracker", None)
                meta = getattr(agent, "strata_trace_meta", None) or {}
                raw_bytes_offloaded = int(getattr(hs, "raw_bytes_offloaded", 0)) if hs is not None else 0
                strata_meta = {
                    "epoch_count": len(ctx_mgr.tier1_checkpoints) if ctx_mgr is not None else 0,
                    "handle_count": len(hs.list_digests()) if hs is not None and hasattr(hs, "list_digests") else 0,
                    "raw_bytes_offloaded": raw_bytes_offloaded,
                    "todo_steps_zero_turn": int(getattr(todo, "step_count", 0)) if todo is not None else 0,
                    "folds_performed": int(meta.get("folds_performed", 0)) if isinstance(meta, dict) else 0,
                    "tier0_cl100k_tokens": ctx_mgr.tier0_tokens() if ctx_mgr is not None else 0,
                    "fold_expected_remaining_turns": 0,
                }
            else:
                raise ValueError(f"Unknown architecture {architecture!r}")

            final_text = _extract_final_text(result)
            task_success, failures = spec.verifier(final_text, spec.root_dir)
        except Exception as exc:
            error_str = _sanitize_exc(exc)
            failures = [f"exception:{error_str[:120]}"]
            task_success = False

        wall_total_ms = (time.perf_counter() - t0) * 1000.0

    agg = recorder.aggregate()
    behavior = _summarize_emergent_behavior(result, recorder)
    return {
        "run_key": run_key,
        "suite": suite,
        "provider": provider,
        "model_name": model_name,
        "workload_id": workload_id,
        "architecture": architecture,
        "isinstance_chat_anthropic": is_anth,
        "task_success": task_success,
        "verification_failures": failures,
        "error": error_str,
        "wall_total_ms": round(wall_total_ms, 2),
        "raw_bytes_offloaded": raw_bytes_offloaded,
        "strata_meta": strata_meta,
        "behavior": behavior,
        "final_text_excerpt": final_text[:1200],
        **agg,
    }


def _build_experiment_plan(suite: str) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    if suite in {"A", "all"}:
        # Suite A: Primary live deep-dive on claude-sonnet-5-6 (native Anthropic API)
        for arch in ("vanilla_react", "deepagents_default", "strata_full"):
            plan.append({"suite": "A", "provider": "anthropic", "model_name": "claude-sonnet-5-6", "workload_id": "W1_repo_bug_hunt_12hop", "architecture": arch, "max_turns": 20, "recursion_limit": 44})
        for arch in ("deepagents_default", "strata_full"):
            plan.append({"suite": "A", "provider": "anthropic", "model_name": "claude-sonnet-5-6", "workload_id": "W2_log_triage_200kb", "architecture": arch, "max_turns": 15, "recursion_limit": 36})
        for arch in ("deepagents_default", "strata_full"):
            plan.append({"suite": "A", "provider": "anthropic", "model_name": "claude-sonnet-5-6", "workload_id": "W3_epistemic_surprise_drift", "architecture": arch, "max_turns": 15, "recursion_limit": 36})
        for arch in ("deepagents_default", "deepagents_tool_search_bind", "strata_full"):
            plan.append({"suite": "A", "provider": "anthropic", "model_name": "claude-sonnet-5-6", "workload_id": "W4_enterprise_50_tools", "architecture": arch, "max_turns": 20, "recursion_limit": 46})
        for arch in ("deepagents_isolated", "deepagents_fork", "strata_full"):
            plan.append({"suite": "A", "provider": "anthropic", "model_name": "claude-sonnet-5-6", "workload_id": "W5_live_parallel_incident_4subagents", "architecture": arch, "max_turns": 20, "recursion_limit": 60})

    if suite in {"B", "all"}:
        # Suite B: Cross-model & cross-provider generalization
        models = [
            ("anthropic", "claude-haiku-5-5"),
            ("openrouter", "qwen/qwen3.6-flash"),
            ("openrouter", "openai/gpt-4.1-mini"),
        ]
        for prov, mname in models:
            for wid in ("W1_repo_bug_hunt_12hop", "W2_log_triage_200kb", "W4_enterprise_50_tools"):
                for arch in ("deepagents_default", "strata_full"):
                    plan.append({"suite": "B", "provider": prov, "model_name": mname, "workload_id": wid, "architecture": arch, "max_turns": 20, "recursion_limit": 46})
    return plan


def _save_outputs(runs: list[dict[str, Any]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    total_cost = round(sum(float(r.get("cost_usd", 0.0)) for r in runs), 6)
    payload = {
        "schema_version": 1,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "anthropic_pricing_table_per_m": ANTHROPIC_PRICING_PER_M,
        "openrouter_pricing_note": "Actual server-billed usage.cost returned per response.",
        "run_count": len(runs),
        "total_cost_usd": total_cost,
        "runs": runs,
    }
    LIVE_SUMMARY_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "suite",
        "provider",
        "model_name",
        "workload_id",
        "architecture",
        "task_success",
        "call_count",
        "total_input_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "uncached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "server_cache_hit_rate",
        "physics_cache_hit_rate",
        "delta_hit_rate_server_minus_phys",
        "cost_usd",
        "cost_source",
        "wall_total_ms",
        "critical_path_llm_wall_ms",
        "raw_bytes_offloaded",
        "tool_schema_bytes_first",
        "tool_schema_bytes_last",
        "isinstance_chat_anthropic",
        "error",
    ]
    with LIVE_CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in runs:
            phys = r.get("physics_prediction") or {}
            delta = r.get("delta_server_minus_physics") or {}
            w.writerow(
                {
                    "suite": r["suite"],
                    "provider": r["provider"],
                    "model_name": r["model_name"],
                    "workload_id": r["workload_id"],
                    "architecture": r["architecture"],
                    "task_success": r["task_success"],
                    "call_count": r["call_count"],
                    "total_input_tokens": r["total_input_tokens"],
                    "cache_read_tokens": r["cache_read_tokens"],
                    "cache_write_tokens": r["cache_write_tokens"],
                    "uncached_input_tokens": r["uncached_input_tokens"],
                    "output_tokens": r["output_tokens"],
                    "reasoning_tokens": r["reasoning_tokens"],
                    "server_cache_hit_rate": r["server_cache_hit_rate"],
                    "physics_cache_hit_rate": phys.get("cache_hit_rate", 0.0),
                    "delta_hit_rate_server_minus_phys": delta.get("cache_hit_rate", 0.0),
                    "cost_usd": r["cost_usd"],
                    "cost_source": r["cost_source"],
                    "wall_total_ms": r["wall_total_ms"],
                    "critical_path_llm_wall_ms": r["critical_path_llm_wall_ms"],
                    "raw_bytes_offloaded": r["raw_bytes_offloaded"],
                    "tool_schema_bytes_first": r["tool_schema_bytes_first"],
                    "tool_schema_bytes_last": r["tool_schema_bytes_last"],
                    "isinstance_chat_anthropic": r["isinstance_chat_anthropic"],
                    "error": r.get("error", ""),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["A", "B", "all"], default="all")
    parser.add_argument("--resume", action="store_true", help="Skip run_keys already saved in live_summary.json")
    parser.add_argument("--only", default="", help="Optional substring filter on run_key")
    args = parser.parse_args()

    existing: dict[str, dict[str, Any]] = {}
    if args.resume and LIVE_SUMMARY_PATH.is_file():
        data = json.loads(LIVE_SUMMARY_PATH.read_text(encoding="utf-8"))
        for r in data.get("runs") or []:
            existing[r["run_key"]] = r

    plan = _build_experiment_plan(args.suite)
    if args.only:
        plan = [
            p for p in plan
            if args.only in f"{p['suite']}|{p['provider']}|{p['model_name']}|{p['workload_id']}|{p['architecture']}"
        ]

    runs_by_key: dict[str, dict[str, Any]] = dict(existing)
    print(f"Live experiment plan: {len(plan)} runs (resume loaded: {len(existing)})", flush=True)

    for idx, spec in enumerate(plan, start=1):
        rk = f"{spec['suite']}|{spec['provider']}|{spec['model_name']}|{spec['workload_id']}|{spec['architecture']}"
        if args.resume and rk in existing:
            r = existing[rk]
            print(f"[{idx}/{len(plan)}] SKIP (cached) {rk} ok={r['task_success']} cost=${r['cost_usd']:.4f}", flush=True)
            continue

        print(f"[{idx}/{len(plan)}] RUN  {rk} ...", flush=True)
        res = execute_single_experiment(**spec)
        runs_by_key[rk] = res
        # Save incrementally after every run in canonical order!
        ordered = list(runs_by_key.values())
        _save_outputs(ordered)
        phys_hit = res["physics_prediction"]["cache_hit_rate"]
        print(
            f"    -> ok={str(res['task_success']):5s} | calls={res['call_count']:2d} | "
            f"in={res['total_input_tokens']:6d} | cr={res['cache_read_tokens']:6d} "
            f"(srv={res['server_cache_hit_rate']:5.1%} vs phys={phys_hit:5.1%}) | "
            f"out={res['output_tokens']:4d} (reas={res['reasoning_tokens']:4d}) | "
            f"cost=${res['cost_usd']:.4f} | wall={res['wall_total_ms']/1000:.1f}s | "
            f"off={res['raw_bytes_offloaded']}B",
            flush=True,
        )
        if res["verification_failures"]:
            print(f"    -> FAILURES: {res['verification_failures']}", flush=True)
        if res["error"]:
            print(f"    -> ERROR: {res['error']}", flush=True)

    final_runs = list(runs_by_key.values())
    total_cost = sum(float(r.get("cost_usd", 0.0)) for r in final_runs)
    print(f"\nDONE: {len(final_runs)} runs saved to {LIVE_SUMMARY_PATH} & {LIVE_CSV_PATH} (total=${total_cost:.4f})", flush=True)


if __name__ == "__main__":
    main()
