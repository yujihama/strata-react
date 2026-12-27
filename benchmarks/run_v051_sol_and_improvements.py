"""Wave C live evaluation suite & HTML dashboard for `gpt-6.2-sol` + `STRATA-ReAct v0.5.1`.

Executes 5 campaigns (C1-C5) against real live APIs inside a hard cumulative
USD budget guard (`--budget-usd 1.65`):
- C1: Full `W5_live_parallel_incident_4subagents` on `gpt-6.2-sol` (order-balanced
      Latin-square blocks x 4 arms: v0.4 barrier, v0.5.1 homo, sol+luna hetero
      cascade, sol+luna hetero + declarative `OutputContract`).
- C2: `W5_multi_agent_marathon_35step` (all 10 logs provenance audit) & `V5-5`
      (248KB 6-shard SHA-8 + 2 bugs) on `gpt-6.2-sol`.
- C3: Architecture-neutral `V5-2-Neutral` (252KB telemetry + 60-row FX, 50-tool
      ABI, ZERO `dp.*` hint in prompt).
- C4: Hard 3-file bug-fix COW staggered cascade (`gpt-6-luna` -> `gpt-6.2-sol`,
      20.0x cost ratio) on Track 4 `ledger_settlement` & `ttl_lru_cache`.
- C5: `V5-3b` Brownfield `StrataMiddleware` v0.5.1 regression check under the
      exact aggressive `1800/2/400` kwargs (`recursion_limit=34`) that crashed
      `v0.5.0` (`$0.290251`, `GraphRecursionError@34`).

Invariants:
- Uses `make_live_gpt6_model(...)` (auto-routes `gpt-6.2-sol` to `/v1/responses`
  with `reasoning_effort="low"` and `prompt_cache_key`).
- NEVER passes `temperature` to GPT-6 or Claude 5.5+.
- NEVER prints, logs, or persists API keys.
- Verifies `KernelABI` = 2,162 B / `sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf`.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import html
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.messages import HumanMessage, SystemMessage

import strata_react
from benchmarks.live_models import (
    ANTHROPIC_PRICING_PER_M,
    OPENAI_DIRECT_PRICING_PER_M,
    LiveInstrumentedChatAnthropic,
    LiveTraceRecorder,
    _sanitize_error_text,
    make_live_gpt6_model,
)
from benchmarks.run_live_experiments import (
    SHARED_W5_INCIDENT_RUNBOOK,
    _build_live_workload,
    _content_to_str,
    _extract_final_text,
)
from benchmarks.run_v03_live_experiments import compute_normalized_task_success
from benchmarks.workloads_v05 import (
    CowBugfixSpec,
    build_v5_2_skewed_telemetry_and_fx,
    build_v5_3b_middleware_marathon,
    build_v5_5_multishard_marathon,
)
from experiments_v05.track4_cow_hedging.workloads import TASKS as TRACK4_TASKS
from strata_react import (
    CommitLedger,
    CoWStaggeredCascadeRunner,
    KernelABI,
    OutputContract,
    StrataMiddleware,
    TransactionalOverlayBackend,
    create_strata_agent,
)

warnings.filterwarnings("ignore", message=".*is in beta.*")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SUMMARY_PATH = RESULTS_DIR / "live_v051_sol_summary.json"
CSV_PATH = RESULTS_DIR / "live_v051_sol_comparison.csv"
HTML_PATH = RESULTS_DIR / "v051_sol_comparison.html"

WHOLE_SUMMARY_CSV = REPO_ROOT / "whole" / "data" / "summary.csv"
V05_SUMMARY_JSON = RESULTS_DIR / "live_v05_summary.json"

EXPECTED_ABI_BYTES = 2162
EXPECTED_ABI_SHA256 = "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"

W5_LOG_PATHS = (
    "auth_svc/incident.log",
    "billing_svc/incident.log",
    "cache_svc/incident.log",
    "queue_svc/incident.log",
)
W5_MARATHON_10_PATHS = W5_LOG_PATHS + tuple(f"ops_shard_{k}.log" for k in range(1, 7))


def _physics_profile(provider: str, model_name: str) -> str:
    if provider == "anthropic":
        return "anthropic_sonnet"
    low = model_name.lower()
    if "sol" in low:
        return "openai_gpt6_2_sol"
    if "luna" in low:
        return "openai_gpt6_luna"
    return "openai_gpt6_1_terra"


def _make_model(
    provider: str,
    model_name: str,
    recorder: LiveTraceRecorder,
    *,
    max_tokens: int = 3072,
    prompt_cache_key: str | None = None,
    reasoning_effort: str | None = None,
) -> Any:
    if provider == "anthropic":
        # NEVER pass temperature to Claude 5.5+.
        return LiveInstrumentedChatAnthropic(
            model=model_name,
            recorder=recorder,
            max_tokens=max_tokens,
            enable_top_level_cache_control=False,
            drop_bound_thinking=False,
        )
    if provider == "openai_direct":
        # Auto-routes gpt-6.2-sol -> /v1/responses (effort='low') and terra/luna -> /v1/chat/completions (effort='none').
        return make_live_gpt6_model(
            model_name=model_name,
            recorder=recorder,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            prompt_cache_key=prompt_cache_key,
        )
    raise ValueError(f"Unsupported provider: {provider}")


def _latest_provenance_raw(store: Any, *, path_match: str | None = None, op_match: str | None = None) -> str | None:
    """Return raw string payload from the latest matching provenance entry (strictly grounded)."""
    for entry in reversed(list(store.provenance_entries)):
        if entry.get("status") != "ok":
            continue
        if op_match is not None and entry.get("op") != op_match:
            continue
        if path_match is not None and path_match not in (entry.get("paths") or ()):
            continue
        hid = str(entry.get("handle_id") or "")
        if hid and store.has(hid):
            raw = store.get_raw(hid)
            return raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
    return None


def _regex_from_handle(store: Any, pattern: str, *, path_match: str | None = None, op_match: str | None = None) -> str | None:
    txt = _latest_provenance_raw(store, path_match=path_match, op_match=op_match)
    if not txt:
        return None
    m = re.search(pattern, txt)
    return m.group(1) if m else None


def _build_w5_output_contract() -> OutputContract:
    """Declarative OutputContract extracting strictly from real W5 HandleStore entries."""
    return OutputContract(
        template=(
            "auth_svc spike_events={{auth_spike}}, "
            "billing_svc p99_ms={{billing_p99}}ms, "
            "cache_svc eviction_pct={{cache_eviction}}%, "
            "queue_svc/retry.py patched: backoff_base = {{backoff_base}}, "
            "DLQ_ENABLED={{dlq_enabled}}, "
            "VERIFY={{verify_status}}"
        ),
        extractors={
            "auth_spike": lambda st: _regex_from_handle(st, r"spike_events=(\d+)", path_match="auth_svc/incident.log"),
            "billing_p99": lambda st: _regex_from_handle(st, r"p99_ms=(\d+)", path_match="billing_svc/incident.log"),
            "cache_eviction": lambda st: _regex_from_handle(st, r"eviction_pct=(\d+)", path_match="cache_svc/incident.log"),
            "backoff_base": lambda st: _regex_from_handle(st, r"backoff_base\s*=\s*(\d+)", op_match="verify_incident_fix"),
            "dlq_enabled": lambda st: _regex_from_handle(st, r"DLQ_ENABLED\s*=\s*(True|False)", op_match="verify_incident_fix"),
            "verify_status": lambda st: _regex_from_handle(st, r"VERIFY=(PASS|FAIL)", op_match="verify_incident_fix"),
        },
        required_paths_read=W5_LOG_PATHS,
        require_verification_pass=True,
        verification_op_prefixes=("verify",),
    )


def _norm_ws_marathon_check(final_text: str, root_dir: Path) -> tuple[bool, list[str]]:
    """Whitespace-insensitive audit matching whole/REPORT.md auxiliary check."""
    low = re.sub(r"\s+", "", final_text.lower())
    fails: list[str] = []
    for tok in ("412", "845ms", "63%", "backoff_base=2", "dlq_enabled=true", "pass"):
        if tok not in low:
            fails.append(f"missing_ws_norm:{tok}")
    retry_py = (root_dir / "queue_svc" / "retry.py").read_text(encoding="utf-8")
    if "backoff_base = 2" not in retry_py or "DLQ_ENABLED = True" not in retry_py:
        fails.append("queue_retry_not_patched")
    return (len(fails) == 0, fails)


def _extract_tool_call_paths(messages: list[Any]) -> set[str]:
    """Best-effort audit of paths requested via tool calls (used only for vanilla deepagents)."""
    found: set[str] = set()
    for m in messages:
        tcs = getattr(m, "tool_calls", None) or []
        for tc in tcs:
            args = tc.get("args") or {}
            if not isinstance(args, dict):
                continue
            for k in ("rel_path", "file_path", "path"):
                v = args.get(k)
                if isinstance(v, str) and v.strip():
                    cleaned = v.strip().replace("\\", "/").lstrip("./").lstrip("/")
                    found.add(cleaned)
            sid = args.get("shard_id")
            if sid is not None and str(sid).isdigit():
                found.add(f"ops_shard_{int(sid)}.log")
    return found


def _build_v5_2_neutral_spec(base_dir: Path, seed: int = 7) -> Any:
    """Architecture-neutral V5-2: strip ALL mention of `dp.*` so deepagents gets a fair test."""
    spec = build_v5_2_skewed_telemetry_and_fx(base_dir, seed=seed)
    neutral_prompt = spec.user_prompt.replace(
        "Use `dp.aggregate(op='stats'|'sum', group_by='currency', where=...)` and `dp.compute` — do NOT do mental math!",
        "Compute exact arithmetic across ALL rows (do NOT estimate or sample only the first few lines). Report every exact value clearly.",
    )
    assert "dp." not in neutral_prompt and "dp_aggregate" not in neutral_prompt
    spec.workload_id = "V5_2_neutral_telemetry_250kb_and_fx"
    spec.user_prompt = neutral_prompt
    return spec


def _build_track4_bugfix_spec(base_dir: Path, task_id: str) -> CowBugfixSpec:
    match = [t for t in TRACK4_TASKS if t.task_id == task_id]
    if not match:
        raise ValueError(f"Unknown Track 4 task_id: {task_id}")
    t = match[0]
    root = base_dir / f"t4_{task_id}"
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in {**t.repo_files, **t.public_tests}.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    pub_file = next(iter(t.public_tests.keys()))
    holdout_code = next(iter(t.holdout_tests.values()))
    return CowBugfixSpec(
        task_id=task_id,
        root_dir=root,
        prompt=t.issue_prompt,
        pub_test_file=pub_file,
        holdout_test_code=holdout_code,
    )


def _run_unittest_in_dir(cwd: Path, test_filename: str, holdout_code: str | None = None) -> tuple[bool, str]:
    target = test_filename.replace("\\", "/")
    if holdout_code is not None:
        hold_path = cwd / "_tmp_holdout.py"
        hold_path.write_text(holdout_code, encoding="utf-8")
        target = "_tmp_holdout.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(cwd) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", target, "-v"],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return (proc.returncode == 0, out[:900])
    finally:
        if holdout_code is not None:
            hp = cwd / "_tmp_holdout.py"
            if hp.exists():
                hp.unlink()


def _parse_file_blocks(text: str) -> dict[str, str]:
    files: dict[str, str] = {}
    for m in re.finditer(r"(?:^|\n)#{0,3}\s*`?([A-Za-z0-9_./-]+\.py)`?\s*\n```(?:python)?\n(.*?)```", text, re.S):
        files[m.group(1).lstrip("./")] = m.group(2)
    for m in re.finditer(r"```(?:python)?\s+(?:file|path)=([^\s`]+)\n(.*?)```", text, re.S):
        files[m.group(1).lstrip("./")] = m.group(2)
    return files


async def _attempt_cow_patch(
    *,
    model_name: str,
    spec: CowBugfixSpec,
    overlay: TransactionalOverlayBackend,
    feedback: str,
    recorder: LiveTraceRecorder,
    prompt_cache_key: str,
) -> tuple[dict[str, str], str]:
    py_files = sorted(p.name for p in spec.root_dir.glob("*.py") if not p.name.startswith("test_"))
    sources = []
    for name in py_files:
        res = overlay.read(f"/{name}", offset=0, limit=250)
        body = (res.file_data or {}).get("content", "") if getattr(res, "error", None) is None else ""
        sources.append(f"### `{name}`\n```python\n{body}\n```")
    sys_msg = (
        "You are a precision Python patcher. Output ONLY updated full file blocks in the exact format:\n"
        "### `filename.py`\n```python\n<full corrected code>\n```\n"
        "Do NOT omit unchanged lines or functions. No prose."
    )
    user_msg = f"{spec.prompt}\n\n" + "\n\n".join(sources)
    if feedback:
        user_msg += f"\n\nPrevious attempt failed public test:\n{feedback}\nFix ALL root causes."
    model = _make_model(
        "openai_direct",
        model_name,
        recorder,
        max_tokens=2048,
        prompt_cache_key=prompt_cache_key,
    )
    resp = await model.ainvoke([SystemMessage(content=sys_msg), HumanMessage(content=user_msg)])
    txt = _content_to_str(resp.content)
    parsed = _parse_file_blocks(txt)
    applied: dict[str, str] = {}
    for fname, code in parsed.items():
        if fname in py_files:
            overlay.write(f"/{fname}", code)
            applied[fname] = code
    return applied, txt


def _eval_overlay_tests(overlay: TransactionalOverlayBackend, spec: CowBugfixSpec) -> tuple[bool, bool, str]:
    with overlay.materialize_to_tempdir(prefix="strata_c4_") as tmp_dir:
        pub_ok, pub_out = _run_unittest_in_dir(tmp_dir, spec.pub_test_file, holdout_code=None)
        hold_ok, _hold_out = _run_unittest_in_dir(tmp_dir, spec.pub_test_file, holdout_code=spec.holdout_test_code)
    return pub_ok, hold_ok, pub_out


def _norm_check(workload_id: str, final_text: str, strict_ok: bool, fails: list[str]) -> bool:
    if strict_ok:
        return True
    norm_id = workload_id.replace("_neutral_", "_")
    return bool(compute_normalized_task_success(norm_id, final_text, strict_ok, fails))


async def _run_graph_agent(
    *,
    run_id: str,
    campaign: str,
    workload_id: str,
    architecture: str,
    provider: str,
    model_name: str,
    spec: Any,
    agent_builder: Any,
    recursion_limit: int = 36,
    extra_meta: dict[str, Any] | None = None,
    check_10_log_provenance: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache_key = f"v051_{re.sub(r'[^A-Za-z0-9_-]', '_', run_id)[:48]}"
    recorder = LiveTraceRecorder(
        label=run_id,
        provider=provider,
        model_name=model_name,
        physics_profile_name=_physics_profile(provider, model_name),
    )
    model = _make_model(provider, model_name, recorder, prompt_cache_key=cache_key)
    backend = FilesystemBackend(root_dir=str(spec.root_dir), virtual_mode=True)
    http_400 = False
    err = ""
    final_text = ""
    agent_obj: Any = None
    mw_obj: Any = None
    res_messages: list[Any] = []
    try:
        agent_obj, mw_obj = agent_builder(model, backend, recorder, cache_key)
        res = await agent_obj.ainvoke(
            {"messages": [HumanMessage(content=spec.user_prompt)]},
            config={"recursion_limit": recursion_limit},
        )
        res_messages = list(res.get("messages") or []) if isinstance(res, dict) else []
        final_text = _extract_final_text(res)
        strict_ok, fails = spec.verifier(final_text, spec.root_dir)
        norm_ok = _norm_check(workload_id, final_text, strict_ok, fails)
    except Exception as exc:
        err = _sanitize_error_text(f"{type(exc).__name__}: {exc}")
        http_400 = "400" in err
        strict_ok = False
        norm_ok = False
        fails = [f"exception:{err[:160]}"]

    agg = recorder.aggregate()
    calls = agg.get("calls") or []
    extra: dict[str, Any] = dict(extra_meta or {})
    if mw_obj is not None:
        extra["middleware_stats"] = dict(getattr(mw_obj, "stats", {}) or {})
        extra["committed_checkpoints"] = len(getattr(mw_obj, "committed_checkpoints", ()) or ())
        extra["fold_decisions_count"] = len(getattr(mw_obj, "fold_decisions", ()) or ())
        extra["fold_decisions"] = list(getattr(mw_obj, "fold_decisions", ()) or ())[:12]

    if agent_obj is not None and hasattr(agent_obj, "strata_trace_meta"):
        tmeta = dict(getattr(agent_obj, "strata_trace_meta", {}) or {})
        extra["evidence_finalizer_used"] = bool(tmeta.get("evidence_finalizer_used", False))
        extra["output_contract_status"] = tmeta.get("output_contract_status", "")
        extra["delegation_waves"] = int(tmeta.get("delegation_waves", 0))
        extra["eag_calls"] = int(tmeta.get("eag_calls", 0))
        extra["folds_performed"] = int(tmeta.get("folds_performed", 0))

    if agent_obj is not None and hasattr(agent_obj, "strata_handle_store"):
        st = getattr(agent_obj, "strata_handle_store")
        vpaths = sorted(set(st.verified_paths_read()))
        extra["verified_paths_read"] = vpaths
        extra["provenance_count"] = len(st.provenance_entries)
        extra["mutation_count"] = sum(1 for e in st.provenance_entries if e.get("is_mutation") and e.get("status") == "ok")
        extra["verification_count"] = sum(1 for e in st.provenance_entries if e.get("is_verification") and e.get("status") == "ok")
        if check_10_log_provenance:
            missing_10 = [p for p in W5_MARATHON_10_PATHS if p not in vpaths]
            extra["provenance_10_log_source"] = "handle_store_provenance"
            extra["provenance_10_logs_missing"] = missing_10
            extra["provenance_10_logs_ok"] = len(missing_10) == 0
    elif check_10_log_provenance:
        tc_paths = _extract_tool_call_paths(res_messages)
        missing_10 = [p for p in W5_MARATHON_10_PATHS if p not in tc_paths]
        extra["provenance_10_log_source"] = "tool_call_args_only"
        extra["provenance_10_logs_missing"] = missing_10
        extra["provenance_10_logs_ok"] = len(missing_10) == 0
        extra["verified_paths_read"] = sorted(tc_paths)

    if check_10_log_provenance:
        ws_ok, ws_fails = _norm_ws_marathon_check(final_text, spec.root_dir)
        extra["ws_norm_task_success"] = bool(ws_ok)
        extra["ws_norm_failures"] = ws_fails

    if agent_obj is not None and hasattr(agent_obj, "strata_scheduler_metrics"):
        sm = getattr(agent_obj, "strata_scheduler_metrics")
        if sm is not None:
            extra["escalated_task_ids"] = list(getattr(sm, "escalated_task_ids", ()) or ())
            extra["slack_spec_decisions"] = list(getattr(sm, "slack_spec_decisions", ()) or ())

    # Record parent vs subagent call breakdown
    parent_calls = sum(1 for c in calls if str(c.get("agent_id", "")).lower() in {"", "parent", "root", "main"})
    return {
        "run_id": run_id,
        "campaign": campaign,
        "workload_id": workload_id,
        "architecture": architecture,
        "provider": provider,
        "model_name": model_name,
        "models_used": agg.get("models_used", [model_name]),
        "strict_task_success": bool(strict_ok),
        "normalized_task_success": bool(norm_ok),
        "verification_failures": fails,
        "call_count": agg["call_count"],
        "parent_call_count": parent_calls,
        "total_input_tokens": agg["total_input_tokens"],
        "uncached_input_tokens": agg["uncached_input_tokens"],
        "cache_read_tokens": agg["cache_read_tokens"],
        "cache_write_tokens": agg["cache_write_tokens"],
        "output_tokens": agg["output_tokens"],
        "reasoning_tokens": agg["reasoning_tokens"],
        "server_cache_hit_rate": agg["server_cache_hit_rate"],
        "cost_usd": agg["cost_usd"],
        "cost_source": agg["cost_source"],
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "tool_schema_bytes_first": agg["tool_schema_bytes_first"],
        "tool_schema_bytes_last": agg["tool_schema_bytes_last"],
        "http_400": http_400,
        "error": err,
        "final_excerpt": final_text[:360].replace("\n", " "),
        "calls": calls,
        **extra,
    }


async def _run_c4_arm(*, run_id: str, task_name: str, arm: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        spec = _build_track4_bugfix_spec(Path(td), task_name)
        base_backend = FilesystemBackend(root_dir=str(spec.root_dir), virtual_mode=True)
        ledger = CommitLedger()
        parent_ov = TransactionalOverlayBackend(base_backend, ledger=ledger, label=f"c4_{arm}")
        orig_snapshot = {p.name: p.read_bytes() for p in spec.root_dir.glob("*.py")}

        rec_luna = LiveTraceRecorder(
            label=f"{run_id}_luna",
            provider="openai_direct",
            model_name="gpt-6-luna",
            physics_profile_name="openai_gpt6_luna",
        )
        rec_sol = LiveTraceRecorder(
            label=f"{run_id}_sol",
            provider="openai_direct",
            model_name="gpt-6.2-sol",
            physics_profile_name="openai_gpt6_2_sol",
        )
        pub_ok = False
        hold_ok = False
        route = arm
        err = ""
        escalated = False

        try:
            if arm == "pure_luna":
                child = parent_ov.fork(label="luna")
                await _attempt_cow_patch(
                    model_name="gpt-6-luna",
                    spec=spec,
                    overlay=child,
                    feedback="",
                    recorder=rec_luna,
                    prompt_cache_key=f"c4_{task_name}_luna",
                )
                pub_ok, hold_ok, _ = _eval_overlay_tests(child, spec)
                if pub_ok:
                    child.commit()
                    parent_ov.commit()
                else:
                    child.rollback()
                    parent_ov.rollback()
            elif arm == "pure_sol":
                child = parent_ov.fork(label="sol")
                await _attempt_cow_patch(
                    model_name="gpt-6.2-sol",
                    spec=spec,
                    overlay=child,
                    feedback="",
                    recorder=rec_sol,
                    prompt_cache_key=f"c4_{task_name}_sol",
                )
                pub_ok, hold_ok, _ = _eval_overlay_tests(child, spec)
                if pub_ok:
                    child.commit()
                    parent_ov.commit()
                else:
                    child.rollback()
                    parent_ov.rollback()
            elif arm == "cow_staggered_cascade":
                runner = CoWStaggeredCascadeRunner(
                    cheap_cost_per_unit=0.10,
                    strong_cost_per_unit=2.00,
                    stagger_timeout_s=12.0,
                    cost_ratio_min=5.0,
                )

                async def _cheap_fn(ov: TransactionalOverlayBackend) -> dict[str, Any]:
                    await _attempt_cow_patch(
                        model_name="gpt-6-luna",
                        spec=spec,
                        overlay=ov,
                        feedback="",
                        recorder=rec_luna,
                        prompt_cache_key=f"c4_{task_name}_casc_l",
                    )
                    p_ok, h_ok, p_out = _eval_overlay_tests(ov, spec)
                    return {"pub_ok": p_ok, "hold_ok": h_ok, "feedback": p_out}

                async def _strong_fn(ov: TransactionalOverlayBackend, fb: str) -> dict[str, Any]:
                    nonlocal escalated
                    escalated = True
                    await _attempt_cow_patch(
                        model_name="gpt-6.2-sol",
                        spec=spec,
                        overlay=ov,
                        feedback=fb,
                        recorder=rec_sol,
                        prompt_cache_key=f"c4_{task_name}_casc_s",
                    )
                    p_ok, h_ok, p_out = _eval_overlay_tests(ov, spec)
                    return {"pub_ok": p_ok, "hold_ok": h_ok, "feedback": p_out}

                def _guard_fn(_ov: TransactionalOverlayBackend, out: dict[str, Any]) -> tuple[bool, str]:
                    return (bool(out.get("pub_ok")), str(out.get("feedback", "")))

                res = await runner.run(parent_ov, cheap_fn=_cheap_fn, strong_fn=_strong_fn, guard_fn=_guard_fn)
                route = f"{res.mode_used}:{res.winner_role}"
                if res.committed and res.winner_payload is not None:
                    pub_ok = bool(res.winner_payload.get("pub_ok"))
                    hold_ok = bool(res.winner_payload.get("hold_ok"))
                    parent_ov.commit()
                else:
                    parent_ov.rollback()
            else:
                raise ValueError(arm)
        except Exception as exc:
            err = _sanitize_error_text(f"{type(exc).__name__}: {exc}")
            parent_ov.rollback()

        after_snapshot = {p.name: p.read_bytes() for p in spec.root_dir.glob("*.py")}
        rollback_clean = True if pub_ok else (after_snapshot == orig_snapshot)

        agg_l = rec_luna.aggregate()
        agg_s = rec_sol.aggregate()
        all_calls = list(agg_l.get("calls") or []) + list(agg_s.get("calls") or [])
        total_in = agg_l["total_input_tokens"] + agg_s["total_input_tokens"]
        cache_r = agg_l["cache_read_tokens"] + agg_s["cache_read_tokens"]
        models_used = sorted(set(agg_l.get("models_used", []) + agg_s.get("models_used", [])))
        total_cost = round(agg_l["cost_usd"] + agg_s["cost_usd"], 6)
        return {
            "run_id": run_id,
            "campaign": "C4_cow_cascade",
            "workload_id": f"C4_t4_{task_name}",
            "architecture": arm,
            "route": route,
            "escalated": escalated,
            "provider": "openai_direct",
            "model_name": "gpt-6-luna+gpt-6.2-sol" if arm == "cow_staggered_cascade" else ("gpt-6-luna" if "luna" in arm else "gpt-6.2-sol"),
            "models_used": models_used,
            "strict_task_success": bool(pub_ok and hold_ok),
            "normalized_task_success": bool(pub_ok and hold_ok),
            "public_pass": bool(pub_ok),
            "holdout_pass": bool(hold_ok),
            "rollback_clean": rollback_clean,
            "verification_failures": ([] if (pub_ok and hold_ok) else [f"pub={pub_ok}", f"hold={hold_ok}"]),
            "call_count": agg_l["call_count"] + agg_s["call_count"],
            "parent_call_count": agg_l["call_count"] + agg_s["call_count"],
            "total_input_tokens": total_in,
            "uncached_input_tokens": agg_l["uncached_input_tokens"] + agg_s["uncached_input_tokens"],
            "cache_read_tokens": cache_r,
            "cache_write_tokens": agg_l["cache_write_tokens"] + agg_s["cache_write_tokens"],
            "output_tokens": agg_l["output_tokens"] + agg_s["output_tokens"],
            "reasoning_tokens": agg_l["reasoning_tokens"] + agg_s["reasoning_tokens"],
            "server_cache_hit_rate": round((cache_r / total_in) if total_in > 0 else 0.0, 6),
            "cost_usd": total_cost,
            "cost_source": "openai_gpt6_pricing_table",
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "tool_schema_bytes_first": 0,
            "tool_schema_bytes_last": 0,
            "http_400": "400" in err,
            "error": err,
            "final_excerpt": f"route={route} pub={pub_ok} hold={hold_ok} rb={rollback_clean}",
            "calls": all_calls,
        }


def _load_historical_references() -> dict[str, Any]:
    """Read exact historical baseline numbers from `whole/data/summary.csv` and `live_v05_summary.json`."""
    refs: dict[str, Any] = {"whole_main": [], "v05_runs": []}
    if WHOLE_SUMMARY_CSV.is_file():
        with WHOLE_SUMMARY_CSV.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("stage") in {"main", "long"}:
                    refs["whole_main"].append(row)
    if V05_SUMMARY_JSON.is_file():
        data = json.loads(V05_SUMMARY_JSON.read_text(encoding="utf-8"))
        for r in data.get("runs") or []:
            refs["v05_runs"].append({
                "run_id": r["run_id"],
                "workload_id": r["workload_id"],
                "architecture": r["architecture"],
                "model_name": r["model_name"],
                "strict_task_success": r["strict_task_success"],
                "normalized_task_success": r["normalized_task_success"],
                "call_count": r["call_count"],
                "cost_usd": r["cost_usd"],
                "wall_ms": r["wall_ms"],
                "server_cache_hit_rate": r["server_cache_hit_rate"],
                "error": r.get("error", ""),
            })
    return refs


def _svg_bar_chart(
    title: str,
    subtitle: str,
    items: list[tuple[str, float, str, str]],
    unit_fmt: str = "{:.2f}",
    width: int = 560,
    bar_h: int = 24,
) -> str:
    """Render a crisp inline SVG horizontal bar chart (zero external deps)."""
    if not items:
        return f"<div class='card'><h3>{html.escape(title)}</h3><p class='muted'>No data yet.</p></div>"
    max_val = max((v for _, v, _, _ in items), default=1.0) or 1.0
    label_w = 215
    val_w = 88
    plot_w = width - label_w - val_w - 20
    gap = 8
    h = 18 + len(items) * (bar_h + gap)
    bars: list[str] = []
    for idx, (lbl, val, color, note) in enumerate(items):
        y = 10 + idx * (bar_h + gap)
        bw = max(2.0, (val / max_val) * plot_w)
        lbl_s = html.escape(lbl)
        val_s = html.escape(unit_fmt.format(val) + (f" {note}" if note else ""))
        bars.append(
            f"<text x='{label_w - 8}' y='{y + bar_h * 0.68:.1f}' text-anchor='end' "
            f"font-size='11.5' fill='#cbd5e1'>{lbl_s}</text>"
            f"<rect x='{label_w}' y='{y}' width='{plot_w}' height='{bar_h}' rx='4' fill='#1e293b'/>"
            f"<rect x='{label_w}' y='{y}' width='{bw:.1f}' height='{bar_h}' rx='4' fill='{color}'/>"
            f"<text x='{label_w + plot_w + 8}' y='{y + bar_h * 0.68:.1f}' "
            f"font-size='11.5' fill='#f8fafc' font-weight='600'>{val_s}</text>"
        )
    return (
        f"<div class='card'>"
        f"<h3>{html.escape(title)}</h3>"
        f"<p class='sub'>{html.escape(subtitle)}</p>"
        f"<svg viewBox='0 0 {width} {h}' width='100%' role='img' aria-label='{html.escape(title)}'>"
        + "".join(bars)
        + "</svg></div>"
    )


def _generate_html_dashboard(summary: dict[str, Any]) -> None:
    runs: list[dict[str, Any]] = list(summary.get("runs") or [])
    refs = _load_historical_references()

    # Palette by model family
    def _col(model: str, arch: str) -> str:
        low = model.lower()
        if "sol" in low and "luna" in low:
            return "#38bdf8"  # hetero cyan
        if "sol" in low:
            return "#818cf8"  # indigo
        if "terra" in low:
            return "#fbbf24"  # amber
        if "sonnet" in low:
            return "#f472b6"  # pink
        if "luna" in low:
            return "#34d399"  # emerald
        return "#94a3b8"

    # C1 aggregates
    c1_by_arch: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        if r.get("campaign") == "C1_W5_sol":
            c1_by_arch.setdefault(r["architecture"], []).append(r)

    c1_lat_items: list[tuple[str, float, str, str]] = []
    c1_cost_items: list[tuple[str, float, str, str]] = []
    c1_hit_items: list[tuple[str, float, str, str]] = []

    # Add historical Terra / Luna references from whole/data/summary.csv
    for hr in refs.get("whole_main", []):
        if hr.get("stage") == "main" and hr.get("mode") in {"off", "ready"}:
            mlbl = f"[hist] {hr['model']} {hr['mode']}"
            c1_lat_items.append((mlbl, float(hr["mean"]), "#64748b", f"(n={hr['n']})"))
            c1_cost_items.append((mlbl, float(hr["usd"]) / max(1, int(hr["n"])), "#64748b", ""))
            tot_in = float(hr["input"] or 0)
            hit_p = (float(hr["cache_read"] or 0) / tot_in * 100.0) if tot_in > 0 else 0.0
            c1_hit_items.append((mlbl, hit_p, "#64748b", ""))

    for arch in ("sol_v04_barrier", "sol_v051_homo", "sol_luna_v051_hetero", "sol_luna_v051_contract"):
        grp = c1_by_arch.get(arch) or []
        if not grp:
            continue
        mean_s = sum(r["wall_ms"] for r in grp) / len(grp) / 1000.0
        mean_c = sum(r["cost_usd"] for r in grp) / len(grp)
        mean_h = sum(r["server_cache_hit_rate"] for r in grp) / len(grp) * 100.0
        ok_n = sum(1 for r in grp if r["strict_task_success"])
        col = _col(grp[0]["model_name"], arch)
        c1_lat_items.append((arch, mean_s, col, f"({ok_n}/{len(grp)})"))
        c1_cost_items.append((arch, mean_c, col, ""))
        c1_hit_items.append((arch, mean_h, col, ""))

    # Strict pass rate by campaign/model group
    pass_items: list[tuple[str, float, str, str]] = []
    camp_order = ("C1_W5_sol", "C2_marathon", "C3_V5_2_neutral", "C4_cow_cascade", "C5_V5_3b_mw")
    for camp in camp_order:
        cr = [r for r in runs if r.get("campaign") == camp]
        if not cr:
            continue
        ok = sum(1 for r in cr if r["strict_task_success"])
        pass_items.append((f"{camp} (v0.5.1)", 100.0 * ok / len(cr), "#38bdf8", f"({ok}/{len(cr)})"))
    v05_runs = refs.get("v05_runs", [])
    if v05_runs:
        ok05 = sum(1 for r in v05_runs if r["strict_task_success"])
        pass_items.append(("[hist] v0.5.0 suite", 100.0 * ok05 / len(v05_runs), "#64748b", f"({ok05}/{len(v05_runs)})"))

    # C5 Sonnet regression comparison
    c5_cost_items: list[tuple[str, float, str, str]] = []
    for vr in v05_runs:
        if vr["run_id"] in {"V5_3b_marathon|sonnet|strata_middleware_v05", "V5_3b_marathon|terra|strata_middleware_v05", "V5_3b_marathon|terra|deepagents_vanilla"}:
            st = "PASS" if vr["strict_task_success"] else "CRASH"
            c5_cost_items.append((f"[v0.5.0] {vr['model_name']} ({vr['architecture'].split('_')[0]})", float(vr["cost_usd"]), "#ef4444" if st == "CRASH" else "#64748b", st))
    for r in runs:
        if r.get("campaign") == "C5_V5_3b_mw":
            st = "PASS" if r["strict_task_success"] else "FAIL"
            c5_cost_items.append((f"[v0.5.1] {r['model_name']}", float(r["cost_usd"]), "#22c55e" if st == "PASS" else "#f97316", st))

    # Build flat table rows
    trows: list[str] = []
    for r in runs:
        badge = (
            "<span class='pill pass'>PASS</span>"
            if r["strict_task_success"]
            else ("<span class='pill norm'>NORM</span>" if r["normalized_task_success"] else "<span class='pill fail'>FAIL</span>")
        )
        models_str = html.escape(", ".join(r.get("models_used") or [r["model_name"]]))
        extra_bits = []
        if r.get("evidence_finalizer_used"):
            extra_bits.append("0-turn contract")
        if r.get("escalated_task_ids"):
            extra_bits.append(f"esc={len(r['escalated_task_ids'])}")
        if r.get("escalated"):
            extra_bits.append("escalated")
        if r.get("provenance_10_logs_ok") is True:
            extra_bits.append("10/10 logs")
        elif r.get("provenance_10_logs_missing"):
            extra_bits.append(f"miss={len(r['provenance_10_logs_missing'])} logs")
        if r.get("error"):
            extra_bits.append(html.escape(r["error"][:48]))
        trows.append(
            "<tr>"
            f"<td><code>{html.escape(r['run_id'])}</code></td>"
            f"<td>{html.escape(r.get('campaign',''))}</td>"
            f"<td>{models_str}</td>"
            f"<td>{badge}</td>"
            f"<td class='num'>{r['call_count']}</td>"
            f"<td class='num'>{r['reasoning_tokens']}</td>"
            f"<td class='num'>{r['server_cache_hit_rate']*100:.1f}%</td>"
            f"<td class='num'>${r['cost_usd']:.5f}</td>"
            f"<td class='num'>{r['wall_ms']/1000:.2f}s</td>"
            f"<td class='muted'>{'; '.join(extra_bits)}</td>"
            "</tr>"
        )

    abi = summary.get("kernel_abi_invariance") or {}
    total_cost = float(summary.get("all_in_billed_cost_usd", summary.get("total_cost_usd", 0.0)))
    strict_ok_all = int(summary.get("strict_pass_count", 0))
    n_runs = int(summary.get("run_count", len(runs)))
    http_400s = int(summary.get("http_400_total", 0))
    total_reason = sum(int(r.get("reasoning_tokens", 0)) for r in runs)

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>STRATA-ReAct v0.5.1 &amp; gpt-6.2-sol Live Evaluation</title>
<style>
  body {{ margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:#0b1120; color:#e2e8f0; }}
  .wrap {{ max-width:1280px; margin:0 auto; padding:28px 24px 60px; }}
  h1 {{ margin:0 0 6px; font-size:26px; letter-spacing:-0.02em; }}
  h2 {{ margin:28px 0 12px; font-size:18px; color:#f8fafc; }}
  h3 {{ margin:0 0 4px; font-size:15px; color:#f8fafc; }}
  .sub {{ margin:0 0 12px; font-size:12.5px; color:#94a3b8; }}
  .muted {{ color:#94a3b8; font-size:12px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin:18px 0 24px; }}
  .kpi {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:14px 16px; }}
  .kpi .k {{ font-size:11.5px; color:#94a3b8; text-transform:uppercase; letter-spacing:0.05em; }}
  .kpi .v {{ font-size:22px; font-weight:700; margin-top:4px; color:#f8fafc; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; }}
  .card {{ background:#111827; border:1px solid #1f2937; border-radius:12px; padding:16px 18px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; background:#111827; border:1px solid #1f2937; border-radius:10px; overflow:hidden; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #1e293b; text-align:left; vertical-align:top; }}
  th {{ background:#0f172a; color:#94a3b8; font-size:11.5px; text-transform:uppercase; letter-spacing:0.04em; }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size:11.5px; color:#bae6fd; }}
  .pill {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:700; }}
  .pill.pass {{ background:#064e3b; color:#6ee7b7; }}
  .pill.norm {{ background:#78350f; color:#fcd34d; }}
  .pill.fail {{ background:#7f1d1d; color:#fca5a5; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>STRATA-ReAct v0.5.1 &amp; <code>gpt-6.2-sol</code> Live Evaluation</h1>
  <p class="sub">Self-contained report &middot; KernelABI: <code>{html.escape(str(abi.get('bytes')))} B</code> / <code>{html.escape(str(abi.get('sha256',''))[:16])}...</code> &middot; Historical refs labeled <code>[hist]</code> from <code>whole/data/summary.csv</code> &amp; <code>live_v05_summary.json</code>.</p>
  <div class="kpis">
    <div class="kpi"><div class="k">Total Runs</div><div class="v">{n_runs}</div></div>
    <div class="kpi"><div class="k">Strict Pass Rate</div><div class="v">{strict_ok_all}/{n_runs} ({(100.0*strict_ok_all/n_runs if n_runs else 0):.1f}%)</div></div>
    <div class="kpi"><div class="k">All-In Cost USD</div><div class="v">${total_cost:.4f}</div></div>
    <div class="kpi"><div class="k">Budget Cap USD</div><div class="v">${float(summary.get('budget_cap_usd', 1.65)):.2f}</div></div>
    <div class="kpi"><div class="k">HTTP 400 Errors</div><div class="v">{http_400s}</div></div>
    <div class="kpi"><div class="k">Reasoning Tokens</div><div class="v">{total_reason:,}</div></div>
  </div>
  <div class="grid">
    {_svg_bar_chart("W5 Wall Latency (s) — C1 vs [hist]", "Lower is better; gpt-6.2-sol uses /v1/responses effort=low", c1_lat_items, "{:.2f}s")}
    {_svg_bar_chart("W5 Cost per Run (USD) — C1 vs [hist]", "Sol pricing: $2.00/$2.50/$0.10/$10.00 per M; Luna: 20x cheaper", c1_cost_items, "${:.4f}")}
    {_svg_bar_chart("W5 Server Cache Hit Rate (%) — C1 vs [hist]", "Higher is better; prompt_cache_key scoped per run", c1_hit_items, "{:.1f}%")}
    {_svg_bar_chart("Strict Pass Rate (%) by Campaign", "v0.5.1 campaigns vs [hist] v0.5.0 live suite", pass_items, "{:.1f}%")}
    {_svg_bar_chart("C5 V5-3b StrataMiddleware Regression (USD)", "Aggressive 1800/2/400 kwargs, recursion_limit=34", c5_cost_items, "${:.4f}")}
  </div>
  <h2>All Live Runs (C1&ndash;C5)</h2>
  <table>
    <thead>
      <tr>
        <th>Run ID</th><th>Campaign</th><th>Models Used</th><th>Status</th>
        <th class="num">Calls</th><th class="num">Reason Tok</th><th class="num">Cache Hit</th>
        <th class="num">Cost USD</th><th class="num">Wall</th><th>Notes</th>
      </tr>
    </thead>
    <tbody>
      {"".join(trows)}
    </tbody>
  </table>
</div>
</body>
</html>
"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(page, encoding="utf-8")


def _save_outputs(
    runs: list[dict[str, Any]],
    abi_info: dict[str, Any],
    budget_cap: float,
    replaced_cost_usd: float = 0.0,
    c1_blocks_executed: int = 0,
) -> dict[str, Any]:
    active_cost = round(sum(float(r.get("cost_usd", 0.0)) for r in runs), 6)
    summary = {
        "schema_version": "0.5.1-sol-wave-c-live-suite",
        "strata_react_version": strata_react.__version__,
        "kernel_abi_invariance": abi_info,
        "budget_cap_usd": budget_cap,
        "c1_blocks_executed": c1_blocks_executed,
        "openai_direct_pricing_per_m": OPENAI_DIRECT_PRICING_PER_M,
        "anthropic_pricing_per_m": ANTHROPIC_PRICING_PER_M,
        "run_count": len(runs),
        "total_cost_usd": active_cost,
        "replaced_runs_cost_usd": round(replaced_cost_usd, 6),
        "all_in_billed_cost_usd": round(active_cost + replaced_cost_usd, 6),
        "http_400_total": sum(1 for r in runs if r.get("http_400")),
        "strict_pass_count": sum(1 for r in runs if r.get("strict_task_success")),
        "normalized_pass_count": sum(1 for r in runs if r.get("normalized_task_success")),
        "runs": runs,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cols = [
        "run_id", "campaign", "workload_id", "architecture", "provider", "model_name",
        "models_used", "strict_task_success", "normalized_task_success", "call_count",
        "parent_call_count", "total_input_tokens", "uncached_input_tokens",
        "cache_read_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens",
        "server_cache_hit_rate", "cost_usd", "wall_ms", "tool_schema_bytes_first",
        "evidence_finalizer_used", "provenance_10_logs_ok", "ws_norm_task_success",
        "http_400", "error",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in runs:
            row = {c: r.get(c, "") for c in cols}
            if isinstance(row["models_used"], list):
                row["models_used"] = ";".join(row["models_used"])
            w.writerow(row)
    _generate_html_dashboard(summary)
    return summary


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-usd", type=float, default=1.65)
    parser.add_argument("--c1-max-blocks", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rerun-ids", type=str, default="")
    parser.add_argument("--html-only", action="store_true")
    args = parser.parse_args()

    abi = KernelABI()
    abi_bytes = len(abi.serialized_tools_json().encode("utf-8"))
    abi_sha = abi.serialized_tools_sha256()
    assert abi_bytes == EXPECTED_ABI_BYTES and abi_sha == EXPECTED_ABI_SHA256, (
        f"KernelABI drift: {abi_bytes} {abi_sha}"
    )
    abi_info = {"bytes": abi_bytes, "sha256": abi_sha, "match": True, "version": strata_react.__version__}

    if args.html_only and SUMMARY_PATH.is_file():
        prev = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        _generate_html_dashboard(prev)
        print(f"Regenerated {HTML_PATH}")
        return

    existing_runs: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    replaced_cost_usd = 0.0
    rerun_set = {x.strip() for x in args.rerun_ids.split(",") if x.strip()}
    if args.resume and SUMMARY_PATH.is_file():
        prev = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        replaced_cost_usd = float(prev.get("replaced_runs_cost_usd") or 0.0)
        for r in prev.get("runs") or []:
            if r["run_id"] in rerun_set:
                replaced_cost_usd += float(r.get("cost_usd") or 0.0)
            else:
                existing_runs.append(r)
        done_ids = {r["run_id"] for r in existing_runs}

    runs = list(existing_runs)
    cum_cost = sum(float(r["cost_usd"]) for r in runs) + replaced_cost_usd
    c1_blocks_executed = 0

    def _can_spend(est_usd: float) -> bool:
        if cum_cost + est_usd > args.budget_usd:
            print(f"BUDGET GUARD: cum=${cum_cost:.4f} + est=${est_usd:.4f} > cap=${args.budget_usd:.2f}")
            return False
        return True

    def _record(rec: dict[str, Any]) -> None:
        nonlocal cum_cost
        runs.append(rec)
        done_ids.add(rec["run_id"])
        cum_cost += float(rec["cost_usd"])
        _save_outputs(runs, abi_info, args.budget_usd, replaced_cost_usd=replaced_cost_usd, c1_blocks_executed=c1_blocks_executed)
        status = "PASS" if rec["strict_task_success"] else ("NORM" if rec["normalized_task_success"] else "FAIL")
        extra = ""
        if rec.get("evidence_finalizer_used"):
            extra += " contract=0turn"
        if rec.get("escalated"):
            extra += " esc=1"
        if rec.get("provenance_10_logs_ok") is True:
            extra += " logs=10/10"
        if rec.get("error"):
            extra += f" err={rec['error'][:70]}"
        print(
            f"[{status}] {rec['run_id']} | calls={rec['call_count']} rtok={rec['reasoning_tokens']} "
            f"hit={rec['server_cache_hit_rate']:.1%} cost=${rec['cost_usd']:.5f} (cum=${cum_cost:.4f}) "
            f"wall={rec['wall_ms']:.0f}ms{extra}",
            flush=True,
        )

    c1_arms = ("sol_v04_barrier", "sol_v051_homo", "sol_luna_v051_hetero", "sol_luna_v051_contract")

    async def _run_c1_block(block_idx: int) -> None:
        nonlocal c1_blocks_executed
        # Cyclic Latin-square rotation for order balance across blocks.
        shift = (block_idx - 1) % len(c1_arms)
        ordered = c1_arms[shift:] + c1_arms[:shift]
        for order_idx, arm in enumerate(ordered):
            rid = f"C1_b{block_idx}|{arm}"
            if rid in done_ids:
                continue
            est = 0.05 if arm in {"sol_v04_barrier", "sol_v051_homo"} else 0.03
            if not _can_spend(est):
                return
            with tempfile.TemporaryDirectory() as td:
                spec = _build_live_workload("W5_live_parallel_incident_4subagents", Path(td))

                def _mk_c1(arm_name: str, sp: Any):
                    def _build(model: Any, backend: Any, rec: LiveTraceRecorder, ckey: str):
                        is_v04 = arm_name == "sol_v04_barrier"
                        is_hetero = arm_name in {"sol_luna_v051_hetero", "sol_luna_v051_contract"}
                        use_contract = arm_name == "sol_luna_v051_contract"
                        role_models = None
                        role_names = None
                        casc_model = None
                        casc_name = None
                        if is_hetero:
                            luna = _make_model("openai_direct", "gpt-6-luna", rec, max_tokens=1536, prompt_cache_key=f"{ckey}_luna")
                            role_models = {"explorer": luna, "verifier": luna}
                            role_names = {"explorer": "gpt-6-luna", "verifier": "gpt-6-luna"}
                            casc_model = _make_model("openai_direct", "gpt-6.2-sol", rec, max_tokens=2048, prompt_cache_key=f"{ckey}_casc")
                            casc_name = "gpt-6.2-sol"
                        ag = create_strata_agent(
                            enable_epoch_folding=True,  # default when these runs were recorded
                            model=model,
                            tools=sp.tools,
                            backend=backend,
                            project_digest=SHARED_W5_INCIDENT_RUNBOOK,
                            role_capsules=sp.subagent_roles,
                            provider_or_model="gpt-6.2-sol",
                            enable_continuous_dag=not is_v04,
                            short_circuit_on_failure=not is_v04,
                            enable_one_turn_leaf_commit=not is_v04,
                            deduplicate_identical_mutations=not is_v04,
                            suppress_fold_on_verify_pass=not is_v04,
                            role_models=role_models,
                            role_model_names=role_names,
                            cascade_strong_model=casc_model,
                            cascade_strong_model_name=casc_name,
                            cascade_cost_ratio_min=5.0,
                            prompt_cache_key_prefix=(ckey if not is_v04 else None),
                            subagent_max_output_tokens=1024,
                            output_contract=(_build_w5_output_contract() if use_contract else None),
                            max_turns=16,
                        )
                        return ag, None
                    return _build

                rec = await _run_graph_agent(
                    run_id=rid,
                    campaign="C1_W5_sol",
                    workload_id=spec.workload_id,
                    architecture=arm,
                    provider="openai_direct",
                    model_name="gpt-6.2-sol",
                    spec=spec,
                    agent_builder=_mk_c1(arm, spec),
                    recursion_limit=44,
                    extra_meta={"block": block_idx, "order_idx": order_idx},
                )
                _record(rec)
        c1_blocks_executed = max(c1_blocks_executed, block_idx)

    # --- 1. Pilot C1 Block 1 ---
    print("\n=== C1 Block 1 (Pilot) ===", flush=True)
    await _run_c1_block(1)

    # --- 2. C4: Hard Track 4 Bug-Fix COW Staggered Cascade (luna -> sol, 20.0x) ---
    print("\n=== C4: Track 4 COW Staggered Cascade (luna -> sol) ===", flush=True)
    for tname in ("ledger_settlement", "ttl_lru_cache"):
        for arm, est in (("pure_luna", 0.004), ("pure_sol", 0.02), ("cow_staggered_cascade", 0.025)):
            rid = f"C4|{tname}|{arm}"
            if rid in done_ids or not _can_spend(est):
                continue
            rec = await _run_c4_arm(run_id=rid, task_name=tname, arm=arm)
            _record(rec)

    # --- 3. C3: Architecture-Neutral V5-2-Neutral (NO dp.* hint!) ---
    print("\n=== C3: V5-2-Neutral (50-tool ABI, no dp.* hint) ===", flush=True)
    for prov, mn, short_m, kind, est in (
        ("openai_direct", "gpt-6.2-sol", "sol", "strata_v051", 0.05),
        ("openai_direct", "gpt-6.2-sol", "sol", "deepagents", 0.12),
        ("openai_direct", "gpt-6-luna", "luna", "strata_v051", 0.01),
    ):
        rid = f"C3_V5_2_neutral|{short_m}|{kind}"
        if rid in done_ids or not _can_spend(est):
            continue
        with tempfile.TemporaryDirectory() as td:
            spec = _build_v5_2_neutral_spec(Path(td), seed=7)
            if kind == "strata_v051":
                def _mk_c3_s(sp: Any, mn_v: str):
                    def _build(m: Any, b: Any, _r: Any, ckey: str):
                        return create_strata_agent(model=m, tools=sp.tools, backend=b, enable_epoch_folding=True, provider_or_model=mn_v, prompt_cache_key_prefix=ckey, max_turns=14), None
                    return _build
                b_fn = _mk_c3_s(spec, mn)
            else:
                b_fn = lambda m, b, _r, _ck, sp=spec: (create_deep_agent(model=m, tools=sp.tools, backend=b), None)
            rec = await _run_graph_agent(
                run_id=rid,
                campaign="C3_V5_2_neutral",
                workload_id=spec.workload_id,
                architecture=kind,
                provider=prov,
                model_name=mn,
                spec=spec,
                agent_builder=b_fn,
                recursion_limit=30,
            )
            _record(rec)

    # --- 4. C5: V5-3b Brownfield StrataMiddleware v0.5.1 Regression Fix (1800/2/400, rec_limit=34) ---
    print("\n=== C5: V5-3b StrataMiddleware v0.5.1 (1800/2/400, rec_limit=34) ===", flush=True)
    for prov, mn, short_m, est in (
        ("anthropic", "claude-sonnet-5-6", "sonnet", 0.22),
        ("openai_direct", "gpt-6.2-sol", "sol", 0.12),
    ):
        rid = f"C5_V5_3b|{short_m}|strata_middleware_v051"
        if rid in done_ids or not _can_spend(est):
            continue
        with tempfile.TemporaryDirectory() as td:
            spec = build_v5_3b_middleware_marathon(Path(td))

            def _mk_c5(sp: Any, mn_v: str):
                def _build(m: Any, b: Any, _r: Any, _ck: str):
                    mw = StrataMiddleware(
                        provider_or_model=mn_v,
                        min_tier2_tokens_for_auto_fold=1800,
                        min_turns_between_folds=2,
                        min_droppable_tokens=400,
                        breakpoint_pinned_tier1="auto",
                        suppress_fold_after_verify_pass=True,
                    )
                    return create_deep_agent(model=m, tools=sp.tools, backend=b, middleware=[mw]), mw
                return _build

            rec = await _run_graph_agent(
                run_id=rid,
                campaign="C5_V5_3b_mw",
                workload_id=spec.workload_id,
                architecture="strata_middleware_v051",
                provider=prov,
                model_name=mn,
                spec=spec,
                agent_builder=_mk_c5(spec, mn),
                recursion_limit=34,
            )
            _record(rec)

    # --- 5. C2: 35-Step Marathon (10-log provenance) + V5-5 (248KB 6-shard) ---
    print("\n=== C2: W5_multi_agent_marathon_35step & V5-5 on gpt-6.2-sol ===", flush=True)
    for arch, est in (("strata_v051_homo", 0.10), ("strata_v051_hetero", 0.06), ("deepagents", 0.15)):
        rid = f"C2_marathon|sol|{arch}"
        if rid in done_ids or not _can_spend(est):
            continue
        with tempfile.TemporaryDirectory() as td:
            spec = _build_live_workload("W5_multi_agent_marathon_35step", Path(td))
            if arch == "deepagents":
                def _mk_m_da(sp: Any):
                    def _build(m: Any, b: Any, _r: Any, _ck: str):
                        subs = [
                            {"name": role, "description": desc, "system_prompt": desc}
                            for role, desc in (sp.subagent_roles or {}).items()
                        ]
                        return create_deep_agent(model=m, tools=sp.tools, backend=b, subagents=subs), None
                    return _build
                b_fn = _mk_m_da(spec)
            else:
                def _mk_m_st(sp: Any, is_het: bool):
                    def _build(m: Any, b: Any, rec: LiveTraceRecorder, ckey: str):
                        rm = None
                        rn = None
                        cm = None
                        cn = None
                        if is_het:
                            luna = _make_model("openai_direct", "gpt-6-luna", rec, max_tokens=1536, prompt_cache_key=f"{ckey}_luna")
                            rm = {"explorer": luna, "verifier": luna}
                            rn = {"explorer": "gpt-6-luna", "verifier": "gpt-6-luna"}
                            cm = _make_model("openai_direct", "gpt-6.2-sol", rec, max_tokens=2048, prompt_cache_key=f"{ckey}_casc")
                            cn = "gpt-6.2-sol"
                        ag = create_strata_agent(
                            enable_epoch_folding=True,  # default when these runs were recorded
                            model=m,
                            tools=sp.tools,
                            backend=b,
                            role_capsules=sp.subagent_roles,
                            provider_or_model="gpt-6.2-sol",
                            role_models=rm,
                            role_model_names=rn,
                            cascade_strong_model=cm,
                            cascade_strong_model_name=cn,
                            cascade_cost_ratio_min=5.0,
                            prompt_cache_key_prefix=ckey,
                            subagent_max_output_tokens=1024,
                            max_turns=24,
                        )
                        return ag, None
                    return _build
                b_fn = _mk_m_st(spec, arch == "strata_v051_hetero")
            rec = await _run_graph_agent(
                run_id=rid,
                campaign="C2_marathon",
                workload_id=spec.workload_id,
                architecture=arch,
                provider="openai_direct",
                model_name="gpt-6.2-sol",
                spec=spec,
                agent_builder=b_fn,
                recursion_limit=64,
                check_10_log_provenance=True,
            )
            _record(rec)

    for kind, est in (("strata_v051", 0.06), ("deepagents", 0.25)):
        rid = f"C2_V5_5|sol|{kind}"
        if rid in done_ids or not _can_spend(est):
            continue
        with tempfile.TemporaryDirectory() as td:
            spec = build_v5_5_multishard_marathon(Path(td))
            if kind == "strata_v051":
                def _mk_v55(sp: Any):
                    def _build(m: Any, b: Any, _r: Any, ckey: str):
                        return create_strata_agent(model=m, tools=sp.tools, backend=b, enable_epoch_folding=True, provider_or_model="gpt-6.2-sol", prompt_cache_key_prefix=ckey, max_turns=18), None
                    return _build
                b_fn = _mk_v55(spec)
            else:
                b_fn = lambda m, b, _r, _ck, sp=spec: (create_deep_agent(model=m, tools=sp.tools, backend=b), None)
            rec = await _run_graph_agent(
                run_id=rid,
                campaign="C2_marathon",
                workload_id=spec.workload_id,
                architecture=kind,
                provider="openai_direct",
                model_name="gpt-6.2-sol",
                spec=spec,
                agent_builder=b_fn,
                recursion_limit=36,
            )
            _record(rec)

    # --- 6. Remaining C1 Latin-square blocks (up to --c1-max-blocks inside budget) ---
    b1_cost = sum(float(r["cost_usd"]) for r in runs if r.get("campaign") == "C1_W5_sol" and r.get("block") == 1)
    for b_idx in range(2, args.c1_max_blocks + 1):
        est_block = max(0.08, b1_cost * 1.05)
        if not _can_spend(est_block):
            print(f"Stopping C1 at {b_idx - 1} block(s) to respect budget cap ${args.budget_usd:.2f} (est_block=${est_block:.4f}).", flush=True)
            break
        print(f"\n=== C1 Block {b_idx} (Latin-square rotated) ===", flush=True)
        await _run_c1_block(b_idx)

    final_sum = _save_outputs(runs, abi_info, args.budget_usd, replaced_cost_usd=replaced_cost_usd, c1_blocks_executed=c1_blocks_executed)
    print(
        f"\n=== WAVE C DONE: {final_sum['run_count']} runs | strict={final_sum['strict_pass_count']}/{final_sum['run_count']} "
        f"norm={final_sum['normalized_pass_count']} | active=${final_sum['total_cost_usd']:.6f} "
        f"all_in=${final_sum['all_in_billed_cost_usd']:.6f} | 400s={final_sum['http_400_total']} ===",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
