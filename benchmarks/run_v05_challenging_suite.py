"""Phase 3 end-to-end live benchmark suite for STRATA-ReAct v0.5.0.

Executes all 5 challenging workloads (V5-1 through V5-5) against the real
production `STRATA-ReAct v0.5.0` codebase (`create_strata_agent`,
`StrataMiddleware`, `TransactionalOverlayBackend`, `CoWStaggeredCascadeRunner`)
versus v0.4.0 ablations and vanilla `deepagents` baselines.

Security & rigor invariants:
- NEVER passes `temperature` to GPT-6 or Claude 5.5+.
- NEVER prints, logs, or persists API keys.
- Hard cumulative USD budget guard (`--budget-usd`, default `$1.28`, strictly `<= $1.40`).
- Verifies `KernelABI` = `2,162 B` / `sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf`.
- Writes per-call server telemetry to `benchmarks/results/live_v05_summary.json`
  and flat summary rows to `benchmarks/results/live_v05_comparison.csv`.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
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
from deepagents.middleware._utils import is_anthropic_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import strata_react
from strata_react import (
    CommitLedger,
    CoWStaggeredCascadeRunner,
    KernelABI,
    StrataMiddleware,
    TransactionalOverlayBackend,
    create_strata_agent,
)
from benchmarks.live_models import (
    ANTHROPIC_PRICING_PER_M,
    OPENAI_DIRECT_PRICING_PER_M,
    LiveDirectOpenAIChatModel,
    LiveInstrumentedChatAnthropic,
    LiveOpenRouterChatModel,
    LiveTraceRecorder,
    _sanitize_error_text,
)
from benchmarks.run_live_experiments import _build_live_workload, _content_to_str, _extract_final_text
from benchmarks.run_v03_live_experiments import compute_normalized_task_success
from benchmarks.workloads_v05 import (
    CowBugfixSpec,
    build_v5_1_asymmetric_incident_dag,
    build_v5_2_skewed_telemetry_and_fx,
    build_v5_3b_middleware_marathon,
    build_v5_4_cow_bugfix,
    build_v5_5_multishard_marathon,
)

warnings.filterwarnings("ignore", message=".*is in beta.*")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SUMMARY_PATH = RESULTS_DIR / "live_v05_summary.json"
CSV_PATH = RESULTS_DIR / "live_v05_comparison.csv"
EXPECTED_ABI_BYTES = 2162
EXPECTED_ABI_SHA256 = "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"


def _physics_profile(provider: str, model_name: str) -> str:
    if provider == "anthropic":
        return "anthropic_sonnet"
    if provider == "openai_direct":
        return "openai_gpt6_luna" if "luna" in model_name else "openai_gpt6_1_terra"
    if "openai/" in model_name:
        return "openai_gpt4o_class"
    return "gemini_pro_class"


def _make_model(provider: str, model_name: str, recorder: LiveTraceRecorder, *, max_tokens: int = 3072) -> Any:
    if provider == "anthropic":
        # NEVER pass temperature to Claude 5.5+; zero-workaround invariant!
        return LiveInstrumentedChatAnthropic(
            model=model_name,
            recorder=recorder,
            max_tokens=max_tokens,
            enable_top_level_cache_control=False,
            drop_bound_thinking=False,
        )
    if provider == "openai_direct":
        # NEVER pass temperature to GPT-6; reasoning_effort="none" for tool calling!
        return LiveDirectOpenAIChatModel(
            model_name=model_name,
            recorder=recorder,
            max_completion_tokens=max_tokens,
            reasoning_effort="none",
        )
    if provider == "openrouter":
        return LiveOpenRouterChatModel(
            model_name=model_name,
            recorder=recorder,
            max_tokens=max_tokens,
        )
    raise ValueError(provider)


def _norm_check(workload_id: str, final_text: str, strict_ok: bool, fails: list[str]) -> bool:
    if strict_ok:
        return True
    return bool(compute_normalized_task_success(workload_id, final_text, strict_ok, fails))


async def _run_graph_agent(
    *,
    run_id: str,
    workload_id: str,
    architecture: str,
    provider: str,
    model_name: str,
    spec: Any,
    agent_builder: Any,
    recursion_limit: int = 32,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    recorder = LiveTraceRecorder(
        label=run_id,
        provider=provider,
        model_name=model_name,
        physics_profile_name=_physics_profile(provider, model_name),
    )
    model = _make_model(provider, model_name, recorder)
    backend = FilesystemBackend(root_dir=str(spec.root_dir), virtual_mode=True)
    http_400 = False
    err = ""
    final_text = ""
    mw_obj: Any = None
    try:
        agent, mw_obj = agent_builder(model, backend, recorder)
        res = await agent.ainvoke(
            {"messages": [HumanMessage(content=spec.user_prompt)]},
            config={"recursion_limit": recursion_limit},
        )
        final_text = _extract_final_text(res)
        strict_ok, fails = spec.verifier(final_text, spec.root_dir)
        norm_ok = _norm_check(workload_id, final_text, strict_ok, fails)
    except Exception as exc:
        err = _sanitize_error_text(f"{type(exc).__name__}: {exc}")
        http_400 = "400" in err
        strict_ok = False
        norm_ok = False
        fails = [f"exception:{err[:140]}"]

    agg = recorder.aggregate()
    calls = agg.get("calls") or []
    warm_cache_c0 = bool(calls and calls[0].get("cache_read", 0) > 0)
    extra: dict[str, Any] = {}
    if mw_obj is not None:
        extra["middleware_stats"] = dict(getattr(mw_obj, "stats", {}) or {})
        extra["committed_checkpoints"] = len(getattr(mw_obj, "committed_checkpoints", ()) or ())
        extra["fold_decisions_count"] = len(getattr(mw_obj, "fold_decisions", ()) or ())
    return {
        "run_id": run_id,
        "workload_id": workload_id,
        "architecture": architecture,
        "provider": provider,
        "model_name": model_name,
        "isinstance_chat_anthropic": bool(is_anthropic_chat_model(model)) if provider == "anthropic" else False,
        "strict_task_success": bool(strict_ok),
        "normalized_task_success": bool(norm_ok),
        "verification_failures": fails,
        "call_count": agg["call_count"],
        "total_input_tokens": agg["total_input_tokens"],
        "cache_read_tokens": agg["cache_read_tokens"],
        "cache_write_tokens": agg["cache_write_tokens"],
        "output_tokens": agg["output_tokens"],
        "server_cache_hit_rate": agg["server_cache_hit_rate"],
        "cost_usd": agg["cost_usd"],
        "cost_source": agg["cost_source"],
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "tool_schema_bytes_first": agg["tool_schema_bytes_first"],
        "tool_schema_bytes_last": agg["tool_schema_bytes_last"],
        "warm_cache_call0": warm_cache_c0,
        "call0_cache_read": calls[0].get("cache_read", 0) if calls else 0,
        "http_400": http_400,
        "error": err,
        "final_excerpt": final_text[:300].replace("\n", " "),
        "calls": calls,
        **extra,
    }


def _run_unittest_in_dir(cwd: Path, test_filename: str, holdout_code: str | None = None) -> tuple[bool, str]:
    target = test_filename
    if holdout_code is not None:
        hold_path = cwd / "_tmp_holdout.py"
        hold_path.write_text(holdout_code, encoding="utf-8")
        target = "_tmp_holdout.py"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", target, "-v"],
            cwd=str(cwd),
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
    """Extract ```python path=foo.py ... ``` or === FILE: foo.py === blocks."""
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
) -> tuple[dict[str, str], str]:
    """Single-shot or 1-edit LLM patch attempt operating strictly inside `overlay`."""
    py_files = sorted(p.name for p in spec.root_dir.glob("*.py") if not p.name.startswith("test_"))
    sources = []
    for name in py_files:
        res = overlay.read(f"/{name}", offset=0, limit=200)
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
    model = _make_model("openai_direct", model_name, recorder, max_tokens=2048)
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
    """Materialize overlay into isolated tempdir and run public + holdout unittests."""
    with overlay.materialize_to_tempdir(prefix="strata_v5_4_") as tmp_dir:
        pub_ok, pub_out = _run_unittest_in_dir(tmp_dir, spec.pub_test_file, holdout_code=None)
        hold_ok, _hold_out = _run_unittest_in_dir(tmp_dir, spec.pub_test_file, holdout_code=spec.holdout_test_code)
    return pub_ok, hold_ok, pub_out


async def _run_v5_4_arm(
    *,
    run_id: str,
    task_name: str,
    arm: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        spec = build_v5_4_cow_bugfix(Path(td), task_name)
        base_backend = FilesystemBackend(root_dir=str(spec.root_dir), virtual_mode=True)
        ledger = CommitLedger()
        parent_ov = TransactionalOverlayBackend(base_backend, ledger=ledger, label=f"v54_{arm}")
        # Capture original bytes to verify rollback leaves disk untouched on failure!
        orig_snapshot = {p.name: p.read_bytes() for p in spec.root_dir.glob("*.py")}

        rec_luna = LiveTraceRecorder(label=f"{run_id}_luna", provider="openai_direct", model_name="gpt-6-luna", physics_profile_name="openai_gpt6_luna")
        rec_terra = LiveTraceRecorder(label=f"{run_id}_terra", provider="openai_direct", model_name="gpt-6.1-terra", physics_profile_name="openai_gpt6_1_terra")
        pub_ok = False
        hold_ok = False
        route = arm
        err = ""

        try:
            if arm == "pure_luna":
                child = parent_ov.fork(label="luna")
                await _attempt_cow_patch(model_name="gpt-6-luna", spec=spec, overlay=child, feedback="", recorder=rec_luna)
                pub_ok, hold_ok, _ = _eval_overlay_tests(child, spec)
                if pub_ok:
                    child.commit()
                    parent_ov.commit()
                else:
                    child.rollback()
                    parent_ov.rollback()
            elif arm == "pure_terra":
                child = parent_ov.fork(label="terra")
                await _attempt_cow_patch(model_name="gpt-6.1-terra", spec=spec, overlay=child, feedback="", recorder=rec_terra)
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
                    strong_cost_per_unit=1.00,
                    stagger_timeout_s=14.5,
                    cost_ratio_min=5.0,
                )
                last_eval: dict[str, tuple[bool, bool, str]] = {}

                async def _cheap_fn(ov: TransactionalOverlayBackend) -> dict[str, Any]:
                    await _attempt_cow_patch(model_name="gpt-6-luna", spec=spec, overlay=ov, feedback="", recorder=rec_luna)
                    p_ok, h_ok, p_out = _eval_overlay_tests(ov, spec)
                    last_eval["cheap"] = (p_ok, h_ok, p_out)
                    return {"pub_ok": p_ok, "hold_ok": h_ok, "feedback": p_out}

                async def _strong_fn(ov: TransactionalOverlayBackend, fb: str) -> dict[str, Any]:
                    await _attempt_cow_patch(model_name="gpt-6.1-terra", spec=spec, overlay=ov, feedback=fb, recorder=rec_terra)
                    p_ok, h_ok, p_out = _eval_overlay_tests(ov, spec)
                    last_eval["strong"] = (p_ok, h_ok, p_out)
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
        agg_t = rec_terra.aggregate()
        all_calls = list(agg_l.get("calls") or []) + list(agg_t.get("calls") or [])
        total_cost = round(agg_l["cost_usd"] + agg_t["cost_usd"], 6)
        return {
            "run_id": run_id,
            "workload_id": f"V5_4_cow_{task_name}",
            "architecture": arm,
            "route": route,
            "provider": "openai_direct",
            "model_name": "gpt-6-luna+gpt-6.1-terra" if arm == "cow_staggered_cascade" else ("gpt-6-luna" if "luna" in arm else "gpt-6.1-terra"),
            "strict_task_success": bool(pub_ok and hold_ok),
            "normalized_task_success": bool(pub_ok and hold_ok),
            "public_pass": bool(pub_ok),
            "holdout_pass": bool(hold_ok),
            "rollback_clean": rollback_clean,
            "verification_failures": ([] if (pub_ok and hold_ok) else [f"pub={pub_ok}", f"hold={hold_ok}"]),
            "call_count": agg_l["call_count"] + agg_t["call_count"],
            "total_input_tokens": agg_l["total_input_tokens"] + agg_t["total_input_tokens"],
            "cache_read_tokens": agg_l["cache_read_tokens"] + agg_t["cache_read_tokens"],
            "cache_write_tokens": agg_l["cache_write_tokens"] + agg_t["cache_write_tokens"],
            "output_tokens": agg_l["output_tokens"] + agg_t["output_tokens"],
            "server_cache_hit_rate": 0.0,
            "cost_usd": total_cost,
            "cost_source": "openai_gpt6_pricing_table",
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "tool_schema_bytes_first": 0,
            "tool_schema_bytes_last": 0,
            "http_400": "400" in err,
            "error": err,
            "calls": all_calls,
        }


def _verify_deterministic_abort_all_rollback() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "a.txt").write_text("orig_a", encoding="utf-8")
        (root / "b.txt").write_text("orig_b", encoding="utf-8")
        backend = FilesystemBackend(root_dir=str(root), virtual_mode=True)
        ledger = CommitLedger()
        ov = TransactionalOverlayBackend(backend, ledger=ledger, label="rb_test")
        ov.write("/a.txt", "mutated_a")
        ov.write("/b.txt", "mutated_b")
        ov.rollback()
        a_ok = (root / "a.txt").read_text(encoding="utf-8") == "orig_a"
        b_ok = (root / "b.txt").read_text(encoding="utf-8") == "orig_b"
        return {"rollback_clean": bool(a_ok and b_ok), "a_ok": a_ok, "b_ok": b_ok}


def _save_outputs(
    runs: list[dict[str, Any]],
    abi_info: dict[str, Any],
    rb_check: dict[str, Any],
    budget_cap: float,
    replaced_cost_usd: float = 0.0,
) -> dict[str, Any]:
    active_cost = round(sum(r["cost_usd"] for r in runs), 6)
    summary = {
        "schema_version": "0.5.0-live-production-suite",
        "strata_react_version": strata_react.__version__,
        "kernel_abi_invariance": abi_info,
        "deterministic_cow_rollback_check": rb_check,
        "budget_cap_usd": budget_cap,
        "openai_direct_pricing_per_m": OPENAI_DIRECT_PRICING_PER_M,
        "anthropic_pricing_per_m": ANTHROPIC_PRICING_PER_M,
        "run_count": len(runs),
        "total_cost_usd": active_cost,
        "replaced_harness_bug_runs_cost_usd": round(replaced_cost_usd, 6),
        "all_in_billed_cost_usd": round(active_cost + replaced_cost_usd, 6),
        "http_400_total": sum(1 for r in runs if r.get("http_400")),
        "strict_pass_count": sum(1 for r in runs if r.get("strict_task_success")),
        "normalized_pass_count": sum(1 for r in runs if r.get("normalized_task_success")),
        "runs": runs,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cols = [
        "run_id", "workload_id", "architecture", "provider", "model_name",
        "strict_task_success", "normalized_task_success", "call_count",
        "total_input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens",
        "server_cache_hit_rate", "cost_usd", "wall_ms", "tool_schema_bytes_first",
        "warm_cache_call0", "http_400", "verification_failures",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in runs:
            w.writerow({c: r.get(c, "") for c in cols})
    return summary


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-usd", type=float, default=1.28)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rerun-ids", type=str, default="", help="Comma-separated run_ids to replace cleanly.")
    args = parser.parse_args()

    abi = KernelABI()
    abi_bytes = len(abi.serialized_tools_json().encode("utf-8"))
    abi_sha = abi.serialized_tools_sha256()
    assert abi_bytes == EXPECTED_ABI_BYTES and abi_sha == EXPECTED_ABI_SHA256
    abi_info = {"bytes": abi_bytes, "sha256": abi_sha, "match": True, "version": strata_react.__version__}
    rb_check = _verify_deterministic_abort_all_rollback()
    assert rb_check["rollback_clean"]

    existing_runs: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    replaced_cost_usd = 0.0
    rerun_set = {x.strip() for x in args.rerun_ids.split(",") if x.strip()}
    if args.resume and SUMMARY_PATH.is_file():
        prev = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        replaced_cost_usd = float(prev.get("replaced_harness_bug_runs_cost_usd") or 0.0)
        for r in (prev.get("runs") or []):
            if r["run_id"] in rerun_set:
                replaced_cost_usd += float(r.get("cost_usd") or 0.0)
            else:
                existing_runs.append(r)
        done_ids = {r["run_id"] for r in existing_runs}

    runs = list(existing_runs)
    cum_cost = sum(r["cost_usd"] for r in runs) + replaced_cost_usd

    def _record(rec: dict[str, Any]) -> None:
        nonlocal cum_cost
        runs.append(rec)
        done_ids.add(rec["run_id"])
        cum_cost += rec["cost_usd"]
        _save_outputs(runs, abi_info, rb_check, args.budget_usd, replaced_cost_usd=replaced_cost_usd)
        status = "PASS" if rec["strict_task_success"] else ("NORM" if rec["normalized_task_success"] else "FAIL")
        print(
            f"[{status}] {rec['run_id']} | calls={rec['call_count']} cost=${rec['cost_usd']:.5f} "
            f"(cum=${cum_cost:.4f}) wall={rec['wall_ms']:.0f}ms hit={rec['server_cache_hit_rate']:.2%}"
            + (f" fails={rec['verification_failures']}" if not rec["strict_task_success"] else "")
            + (f" warm0={rec.get('call0_cache_read', 0)}" if rec.get("warm_cache_call0") else "")
        )

    def _can_spend(est_usd: float) -> bool:
        if cum_cost + est_usd > args.budget_usd:
            print(f"BUDGET GUARD: cum=${cum_cost:.4f} + est=${est_usd:.4f} > cap=${args.budget_usd:.2f}")
            return False
        return True

    # Build ordered suite (cheap OpenAI first so V5-1/V5-2/V5-4/V5-5 all finish cleanly before heavy Claude runs)
    # --- V5-1: Asymmetric KMS/Tokenizer DAG ---
    for rid, arch, is_v05 in (
        ("V5_1|v05_hetero_event", "strata_v05_hetero_event", True),
        ("V5_1|v04_homo_barrier", "strata_v04_homo_barrier", False),
    ):
        if rid in done_ids or not _can_spend(0.03):
            continue
        with tempfile.TemporaryDirectory() as td:
            spec = build_v5_1_asymmetric_incident_dag(Path(td))
            def _mk_v51(v05_flag: bool, sp: Any):
                def _build(model: Any, backend: Any, rec: LiveTraceRecorder):
                    rm = {"explorer": _make_model("openai_direct", "gpt-6-luna", rec, max_tokens=1536), "verifier": _make_model("openai_direct", "gpt-6-luna", rec, max_tokens=1536)} if v05_flag else None
                    ag = create_strata_agent(
                        enable_epoch_folding=True,  # default when these runs were recorded
                        model=model,
                        tools=sp.tools,
                        backend=backend,
                        role_capsules=sp.subagent_roles,
                        enable_continuous_dag=v05_flag,
                        short_circuit_on_failure=v05_flag,
                        enable_one_turn_leaf_commit=v05_flag,
                        role_models=rm,
                        role_model_names=({"explorer": "gpt-6-luna", "verifier": "gpt-6-luna"} if v05_flag else None),
                        prompt_cache_key_prefix=("v51_v05" if v05_flag else None),
                        subagent_max_output_tokens=1024,
                        max_turns=16,
                    )
                    return ag, None
                return _build
            rec = await _run_graph_agent(run_id=rid, workload_id=spec.workload_id, architecture=arch, provider="openai_direct", model_name="gpt-6.1-terra", spec=spec, agent_builder=_mk_v51(is_v05, spec), recursion_limit=40)
            _record(rec)

    # --- V5-2: 250KB Skewed Telemetry + 60-Row Multi-Currency FX (3 models x STRATA v0.5 vs deepagents) ---
    for prov, mn, short_m, est_s, est_d in (
        ("openai_direct", "gpt-6.1-terra", "terra", 0.02, 0.04),
        ("openai_direct", "gpt-6-luna", "luna", 0.006, 0.015),
        ("openrouter", "openai/gpt-4.1-mini", "41mini", 0.015, 0.03),
    ):
        for kind, est in (("strata_v05", est_s), ("deepagents", est_d)):
            rid = f"V5_2|{short_m}|{kind}"
            if rid in done_ids or not _can_spend(est):
                continue
            with tempfile.TemporaryDirectory() as td:
                spec = build_v5_2_skewed_telemetry_and_fx(Path(td), seed=7)
                if kind == "strata_v05":
                    b_fn = lambda m, b, _r, sp=spec: (create_strata_agent(model=m, tools=sp.tools, backend=b, enable_epoch_folding=True, max_turns=14), None)
                else:
                    b_fn = lambda m, b, _r, sp=spec: (create_deep_agent(model=m, tools=sp.tools, backend=b), None)
                rec = await _run_graph_agent(run_id=rid, workload_id=spec.workload_id, architecture=kind, provider=prov, model_name=mn, spec=spec, agent_builder=b_fn, recursion_limit=30)
                _record(rec)

    # --- V5-4: COW Rollback & Staggered Cascade (2 unseen 3-file bugfixes x 3 arms) ---
    for tname in ("token_bucket", "subscription_proration"):
        for arm, est in (("pure_luna", 0.004), ("pure_terra", 0.02), ("cow_staggered_cascade", 0.02)):
            rid = f"V5_4|{tname}|{arm}"
            if rid in done_ids or not _can_spend(est):
                continue
            rec = await _run_v5_4_arm(run_id=rid, task_name=tname, arm=arm)
            _record(rec)

    # --- V5-5: Multi-Shard 4-Service Marathon (6 shards ~240KB + 2 bugs + unittest) ---
    for prov, mn, short_m, kind, est in (
        ("openai_direct", "gpt-6.1-terra", "terra", "strata_v05", 0.03),
        ("openai_direct", "gpt-6-luna", "luna", "strata_v05", 0.01),
        ("openai_direct", "gpt-6.1-terra", "terra", "deepagents", 0.06),
    ):
        rid = f"V5_5|{short_m}|{kind}"
        if rid in done_ids or not _can_spend(est):
            continue
        with tempfile.TemporaryDirectory() as td:
            spec = build_v5_5_multishard_marathon(Path(td))
            if kind == "strata_v05":
                b_fn = lambda m, b, _r, sp=spec: (create_strata_agent(model=m, tools=sp.tools, backend=b, enable_epoch_folding=True, max_turns=18), None)
            else:
                b_fn = lambda m, b, _r, sp=spec: (create_deep_agent(model=m, tools=sp.tools, backend=b), None)
            rec = await _run_graph_agent(run_id=rid, workload_id=spec.workload_id, architecture=kind, provider=prov, model_name=mn, spec=spec, agent_builder=b_fn, recursion_limit=36)
            _record(rec)

    # --- V5-3: Brownfield StrataMiddleware Acid Test (W2 regression check + Marathon) ---
    # Run v0.5.0 COLD FIRST on Sonnet W2 so warm cache never artificially favors v0.5.0!
    for prov, mn, short_m, kind, est in (
        ("openai_direct", "gpt-6.1-terra", "terra", "strata_middleware_v05", 0.02),
        ("openai_direct", "gpt-6.1-terra", "terra", "deepagents_vanilla", 0.04),
        ("anthropic", "claude-sonnet-5-6", "sonnet", "strata_middleware_v05", 0.14),
        ("anthropic", "claude-sonnet-5-6", "sonnet", "deepagents_vanilla", 0.14),
    ):
        rid = f"V5_3a_W2|{short_m}|{kind}"
        if rid in done_ids or not _can_spend(est):
            continue
        with tempfile.TemporaryDirectory() as td:
            spec = _build_live_workload("W2_log_triage_200kb", Path(td))
            if kind == "strata_middleware_v05":
                def _mk_mw(m: Any, b: Any, _r: Any, sp: Any = spec, mn_val: str = mn):
                    mw = StrataMiddleware(provider_or_model=mn_val)
                    return create_deep_agent(model=m, tools=sp.tools, backend=b, middleware=[mw]), mw
                b_fn = _mk_mw
            else:
                b_fn = lambda m, b, _r, sp=spec: (create_deep_agent(model=m, tools=sp.tools, backend=b), None)
            rec = await _run_graph_agent(run_id=rid, workload_id=spec.workload_id, architecture=kind, provider=prov, model_name=mn, spec=spec, agent_builder=b_fn, recursion_limit=24)
            _record(rec)

    for prov, mn, short_m, kind, est in (
        ("openai_direct", "gpt-6.1-terra", "terra", "strata_middleware_v05", 0.05),
        ("openai_direct", "gpt-6.1-terra", "terra", "deepagents_vanilla", 0.08),
        ("anthropic", "claude-sonnet-5-6", "sonnet", "strata_middleware_v05", 0.25),
    ):
        rid = f"V5_3b_marathon|{short_m}|{kind}"
        if rid in done_ids or not _can_spend(est):
            continue
        with tempfile.TemporaryDirectory() as td:
            spec = build_v5_3b_middleware_marathon(Path(td))
            if kind == "strata_middleware_v05":
                def _mk_mw_m(m: Any, b: Any, _r: Any, sp: Any = spec, mn_val: str = mn):
                    mw = StrataMiddleware(provider_or_model=mn_val, min_tier2_tokens_for_auto_fold=1800, min_turns_between_folds=2, min_droppable_tokens=400)
                    return create_deep_agent(model=m, tools=sp.tools, backend=b, middleware=[mw]), mw
                b_fn = _mk_mw_m
            else:
                b_fn = lambda m, b, _r, sp=spec: (create_deep_agent(model=m, tools=sp.tools, backend=b), None)
            rec = await _run_graph_agent(run_id=rid, workload_id=spec.workload_id, architecture=kind, provider=prov, model_name=mn, spec=spec, agent_builder=b_fn, recursion_limit=34)
            _record(rec)

    final_sum = _save_outputs(runs, abi_info, rb_check, args.budget_usd, replaced_cost_usd=replaced_cost_usd)
    print(f"\n=== V0.5.0 LIVE SUITE DONE: {final_sum['run_count']} runs | strict={final_sum['strict_pass_count']} norm={final_sum['normalized_pass_count']} | active=${final_sum['total_cost_usd']:.6f} all_in=${final_sum['all_in_billed_cost_usd']:.6f} | 400s={final_sum['http_400_total']} ===")


if __name__ == "__main__":
    asyncio.run(main())
