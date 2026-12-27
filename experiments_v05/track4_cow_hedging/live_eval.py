"""Live paired AB/BA multi-file API evaluation for Track 4 (S3 + Cross-Provider).

Uses `benchmarks/live_models.py` (`LiveDirectOpenAIChatModel` and
`LiveInstrumentedChatAnthropic` — NO temperature on GPT-6 / Claude 5.5+; NO key
logging; strict cumulative USD budget cap <= $0.48 hard stop under $0.55 ceiling).

Every agent runs real `make_backend_tools(overlay)` (`ls`, `read`, `write`, `edit`,
`grep`, `glob`) inside an isolated `TransactionalOverlayBackend` wrapping a real
temp `FilesystemBackend`. Public `unittest` tests act as the EpistemicGuard;
hidden `holdout_tests` are NEVER exposed to the LLM or guard and run strictly
post-hoc to measure true accuracy and false-pass guard escapes!

Modes:
  python -m experiments_v05.track4_cow_hedging.live_eval pilot
  python -m experiments_v05.track4_cow_hedging.live_eval main --stagger-openai-ms 6000 --stagger-anthropic-ms 8000
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any
import uuid

from deepagents.backends.filesystem import FilesystemBackend
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from benchmarks.live_models import (
    LiveDirectOpenAIChatModel,
    LiveInstrumentedChatAnthropic,
    LiveTraceRecorder,
)
from experiments_v05.track4_cow_hedging.overlay import (
    CommitLedger,
    TransactionalOverlayBackend,
)
from experiments_v05.track4_cow_hedging.workloads import (
    MultiFileTask,
    TASKS,
    run_unittest_suite,
    write_task_repo,
)
from strata_react.agent import make_backend_tools

OUT_DIR = Path(__file__).resolve().parent / "data"
MAX_TOTAL_BUDGET_USD = 0.48  # Strict hard stop below $0.55 assignment cap.

SYSTEM_PROMPT = (
    "You are an expert Python engineer fixing bugs in a small multi-file repository.\n"
    "Use the provided file tools (`ls`, `read`, `edit`, `write`, `grep`, `glob`) to inspect "
    "the source files and `tests/test_public.py`, then apply minimal, exact fixes across ALL "
    "affected files so every requirement and edge case in the issue holds.\n"
    "Batch independent read calls or multi-file edits in parallel tool calls when possible to "
    "minimize turns. Do NOT change public function/class signatures. Do NOT edit test files.\n"
    "Once all edits are complete, reply briefly with `DONE`."
)


class BudgetGuard:
    """Thread-safe cumulative USD spend tracker preventing budget overrun."""

    def __init__(self, max_usd: float) -> None:
        self.max_usd = max_usd
        self._lock = threading.Lock()
        self._spent_usd = 0.0

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    def add(self, amount_usd: float) -> None:
        with self._lock:
            self._spent_usd += max(0.0, float(amount_usd))

    def check_can_spend(self, reserve_usd: float = 0.0) -> None:
        with self._lock:
            if self._spent_usd + reserve_usd > self.max_usd:
                raise RuntimeError(
                    f"BudgetGuard halted: spent=${self._spent_usd:.6f} + "
                    f"reserve=${reserve_usd:.6f} > cap=${self.max_usd:.6f}"
                )


def _assert_no_secrets(text: str) -> None:
    for prefix in ("sk-ant-", "sk-or-", "sk-proj-", "ANTHROPIC_API_KEY=", "OPENAI_API_KEY="):
        if prefix in text:
            raise RuntimeError(f"Secret substring guard triggered for {prefix!r}")


def _make_model(
    provider: str,
    model_name: str,
    label: str,
    max_output_tokens: int = 2048,
) -> tuple[Any, LiveTraceRecorder]:
    if provider == "openai":
        profile = (
            "openai_gpt6_luna" if "luna" in model_name else "openai_gpt6_1_terra"
        )
        rec = LiveTraceRecorder(
            label=label,
            provider="openai_direct",
            model_name=model_name,
            physics_profile_name=profile,
        )
        # NO temperature passed to GPT-6!
        model = LiveDirectOpenAIChatModel(
            model_name=model_name,
            recorder=rec,
            max_completion_tokens=max_output_tokens,
            reasoning_effort="none",
            timeout_s=60.0,
            max_retries=2,
        )
        return model, rec
    if provider == "anthropic":
        profile = "anthropic_sonnet"  # pricing always uses ANTHROPIC_PRICING_PER_M[model_name]
        rec = LiveTraceRecorder(
            label=label,
            provider="anthropic_native",
            model_name=model_name,
            physics_profile_name=profile,
        )
        # NO temperature passed to Claude 5.5+! Enable prompt caching for realistic multi-turn cost.
        model = LiveInstrumentedChatAnthropic(
            model=model_name,
            recorder=rec,
            max_tokens=max_output_tokens,
            timeout=60.0,
            max_retries=2,
            enable_top_level_cache_control=True,
        )
        return model, rec
    raise ValueError(f"Unknown provider: {provider!r}")


@dataclass
class AttemptOutcome:
    run_id: str
    role: str
    provider: str
    model_name: str
    wall_ms: float
    guard_ms: float
    total_ms: float
    turns: int
    guard_ok: bool
    guard_excerpt: str
    cost_usd: float
    input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int
    calls: list[dict[str, Any]]
    overlay: TransactionalOverlayBackend
    error: str | None = None
    committed: bool = False
    rolled_back: bool = False


async def _run_model_in_overlay(
    *,
    role: str,
    provider: str,
    model_name: str,
    task: MultiFileTask,
    overlay: TransactionalOverlayBackend,
    budget: BudgetGuard,
    max_turns: int = 6,
    extra_feedback: str = "",
) -> AttemptOutcome:
    """Run a real multi-turn tool-calling bug-fix loop strictly inside `overlay`."""
    run_id = f"{task.task_id}_{role}_{uuid.uuid4().hex[:8]}"
    budget.check_can_spend(reserve_usd=0.005 if provider == "openai" else 0.015)

    model, recorder = _make_model(provider, model_name, label=run_id, max_output_tokens=2048)
    tools = make_backend_tools(overlay)
    tool_map = {t.name: t for t in tools}
    bound = model.bind_tools(tools)

    user_parts = [task.issue_prompt]
    # List repo files up front to avoid wasting Turn 1 just discovering filenames.
    repo_listing = sorted(list(task.repo_files.keys()) + list(task.public_tests.keys()))
    user_parts.append(f"\nRepository files: {', '.join('/' + f for f in repo_listing)}")
    if extra_feedback:
        user_parts.append(
            "\nA previous attempt failed the repository public unittest guard with:\n"
            f"```\n{extra_feedback[:900]}\n```\n"
            "Fix the repository cleanly from the current unpatched files."
        )

    messages: list[Any] = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content="\n".join(user_parts)),
    ]

    t0 = time.perf_counter()
    turns = 0
    err_str: str | None = None
    try:
        for turn in range(1, max_turns + 1):
            turns = turn
            resp = await bound.ainvoke(
                messages,
                config={
                    "configurable": {
                        "strata_agent_id": run_id,
                        "strata_wave_id": f"{run_id}_t{turn}",
                        "strata_tier_tag": f"track4:{role}",
                    }
                },
            )
            if not isinstance(resp, AIMessage):
                resp = AIMessage(content=str(resp))
            messages.append(resp)
            tcs = list(getattr(resp, "tool_calls", None) or [])
            if not tcs:
                break
            for idx, tc in enumerate(tcs):
                tc_name = str(tc.get("name") or "")
                tc_id = str(tc.get("id") or f"{run_id}_t{turn}_c{idx}")
                raw_args = tc.get("args") or {}
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args = {}
                else:
                    args = dict(raw_args)
                tool = tool_map.get(tc_name)
                if tool is None:
                    obs = f"ERROR: unknown tool {tc_name!r}"
                else:
                    # Block edits to test files so models cannot reward-hack the public guard!
                    fpath = str(args.get("file_path") or "").replace("\\", "/")
                    if tc_name in ("write", "edit") and "test" in fpath.lower():
                        obs = "ERROR: modifying test files is forbidden; fix the source modules."
                    else:
                        try:
                            out = await tool.ainvoke(args)
                            obs = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
                        except Exception as exc:
                            obs = f"ERROR: {type(exc).__name__}: {exc}"
                messages.append(ToolMessage(content=obs[:12000], name=tc_name, tool_call_id=tc_id))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        err_str = f"{type(exc).__name__}: {str(exc)[:300]}"

    llm_ms = (time.perf_counter() - t0) * 1000.0

    # Run real subprocess unittest EpistemicGuard against materialized overlay state.
    g0 = time.perf_counter()
    guard_ok = False
    guard_excerpt = ""
    if err_str is None:
        with overlay.materialize_to_tempdir(prefix=f"t4g_{role}_") as mat_dir:
            guard_ok, guard_excerpt = await asyncio.to_thread(
                run_unittest_suite, mat_dir, task.public_tests
            )
    guard_ms = (time.perf_counter() - g0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    agg = recorder.aggregate()
    cost = float(agg["cost_usd"])
    budget.add(cost)

    calls_clean = []
    for c in agg["calls"]:
        calls_clean.append(
            {
                "call_uid": f"{run_id}_#{c['idx']}",
                "run_id": run_id,
                "role": role,
                "provider": provider,
                "model_name": model_name,
                "turn": c["idx"] + 1,
                "uncached_in": c["uncached_in"],
                "cache_write": c["cache_write"],
                "cache_read": c["cache_read"],
                "total_in": c["total_in"],
                "out": c["out"],
                "cost_usd": c["cost_usd"],
                "wall_ms": c["wall_ms"],
                "stop_reason": c["stop_reason"],
            }
        )

    return AttemptOutcome(
        run_id=run_id,
        role=role,
        provider=provider,
        model_name=model_name,
        wall_ms=round(llm_ms, 2),
        guard_ms=round(guard_ms, 2),
        total_ms=round(total_ms, 2),
        turns=turns,
        guard_ok=guard_ok,
        guard_excerpt=guard_excerpt[:500],
        cost_usd=cost,
        input_tokens=int(agg["total_input_tokens"]),
        cache_read_tokens=int(agg["cache_read_tokens"]),
        cache_write_tokens=int(agg["cache_write_tokens"]),
        output_tokens=int(agg["output_tokens"]),
        calls=calls_clean,
        overlay=overlay,
        error=err_str,
    )


def _evaluate_holdout(base_dir: Path, task: MultiFileTask) -> tuple[bool, bool, str]:
    """Run public + hidden holdout tests strictly post-hoc against base_dir."""
    pub_ok, _ = run_unittest_suite(base_dir, task.public_tests)
    hold_ok, hold_msg = run_unittest_suite(base_dir, task.holdout_tests)
    return pub_ok, hold_ok, hold_msg[:400]


async def run_arm(
    *,
    arm: str,
    provider: str,
    cheap_model: str,
    strong_model: str,
    task: MultiFileTask,
    stagger_ms: float,
    budget: BudgetGuard,
    order_tag: str,
    phase: str,
) -> dict[str, Any]:
    """Execute one live arm inside a clean temp repo wrapped by TransactionalOverlayBackend."""
    with tempfile.TemporaryDirectory(prefix=f"t4_{arm}_{task.task_id}_") as td:
        root = Path(td)
        write_task_repo(task, root, include_public_tests=True)
        # Snapshot initial repo hashes to prove rollback leaves zero leaked bytes!
        orig_snapshot = {
            rel: (root / rel).read_bytes() for rel in task.repo_files
        }
        fs = FilesystemBackend(root_dir=root, virtual_mode=True)
        ledger = CommitLedger()
        parent = TransactionalOverlayBackend(fs, ledger=ledger, label=f"parent:{arm}")

        t0 = time.perf_counter()
        attempts: list[AttemptOutcome] = []
        winner_role: str | None = None
        commit_ok = False
        rollback_count = 0
        escalated = False
        stagger_triggered = False
        drain_extra_ms = 0.0
        wall_to_commit_ms = 0.0

        if arm == "pure_cheap":
            ov = parent.fork(label="cheap")
            a = await _run_model_in_overlay(
                role="cheap", provider=provider, model_name=cheap_model,
                task=task, overlay=ov, budget=budget,
            )
            attempts.append(a)
            if a.guard_ok:
                cres = ov.commit()
                if cres.ok and parent.commit().ok:
                    a.committed = True
                    commit_ok = True
                    winner_role = "cheap"
                else:
                    ov.rollback(); a.rolled_back = True; rollback_count += 1
            else:
                ov.rollback(); a.rolled_back = True; rollback_count += 1
            wall_to_commit_ms = (time.perf_counter() - t0) * 1000.0

        elif arm == "pure_strong":
            ov = parent.fork(label="strong")
            a = await _run_model_in_overlay(
                role="strong", provider=provider, model_name=strong_model,
                task=task, overlay=ov, budget=budget,
            )
            attempts.append(a)
            if a.guard_ok:
                cres = ov.commit()
                if cres.ok and parent.commit().ok:
                    a.committed = True
                    commit_ok = True
                    winner_role = "strong"
                else:
                    ov.rollback(); a.rolled_back = True; rollback_count += 1
            else:
                ov.rollback(); a.rolled_back = True; rollback_count += 1
            wall_to_commit_ms = (time.perf_counter() - t0) * 1000.0

        elif arm == "simultaneous_hedge":
            escalated = True
            ov_c = parent.fork(label="sim_cheap")
            ov_s = parent.fork(label="sim_strong")
            task_c = asyncio.create_task(
                _run_model_in_overlay(
                    role="cheap", provider=provider, model_name=cheap_model,
                    task=task, overlay=ov_c, budget=budget,
                )
            )
            task_s = asyncio.create_task(
                _run_model_in_overlay(
                    role="strong", provider=provider, model_name=strong_model,
                    task=task, overlay=ov_s, budget=budget,
                )
            )
            pending = {task_c, task_s}
            winner_task: asyncio.Task[AttemptOutcome] | None = None
            while pending and winner_task is None:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for dt in done:
                    out = dt.result()
                    attempts.append(out)
                    if out.guard_ok and winner_task is None:
                        cres = out.overlay.commit()
                        if cres.ok and parent.commit().ok:
                            out.committed = True
                            commit_ok = True
                            winner_role = out.role
                            winner_task = dt
                            wall_to_commit_ms = (time.perf_counter() - t0) * 1000.0
                        else:
                            out.overlay.rollback(); out.rolled_back = True; rollback_count += 1
                    else:
                        out.overlay.rollback(); out.rolled_back = True; rollback_count += 1
            if not wall_to_commit_ms:
                wall_to_commit_ms = (time.perf_counter() - t0) * 1000.0
            # Honestly drain any still-running HTTP request so we account for 100% of billed tokens!
            if pending:
                d0 = time.perf_counter()
                rem_results = await asyncio.gather(*pending, return_exceptions=True)
                drain_extra_ms = (time.perf_counter() - d0) * 1000.0
                for rem in rem_results:
                    if isinstance(rem, AttemptOutcome):
                        rem.overlay.rollback(); rem.rolled_back = True; rollback_count += 1
                        attempts.append(rem)

        elif arm == "cow_staggered_cascade":
            ov_c = parent.fork(label="casc_cheap")
            task_c = asyncio.create_task(
                _run_model_in_overlay(
                    role="cheap", provider=provider, model_name=cheap_model,
                    task=task, overlay=ov_c, budget=budget,
                )
            )
            done, _ = await asyncio.wait({task_c}, timeout=stagger_ms / 1000.0)
            if done:
                a_c = task_c.result()
                attempts.append(a_c)
                if a_c.guard_ok:
                    cres = ov_c.commit()
                    if cres.ok and parent.commit().ok:
                        a_c.committed = True
                        commit_ok = True
                        winner_role = "cheap"
                        wall_to_commit_ms = (time.perf_counter() - t0) * 1000.0
                    else:
                        ov_c.rollback(); a_c.rolled_back = True; rollback_count += 1
                else:
                    # Immediate rollback & guard-triggered escalation to strong!
                    ov_c.rollback(); a_c.rolled_back = True; rollback_count += 1
                    escalated = True
                    ov_s = parent.fork(label="casc_strong")
                    a_s = await _run_model_in_overlay(
                        role="strong", provider=provider, model_name=strong_model,
                        task=task, overlay=ov_s, budget=budget,
                        extra_feedback=a_c.guard_excerpt,
                    )
                    attempts.append(a_s)
                    if a_s.guard_ok:
                        cres = ov_s.commit()
                        if cres.ok and parent.commit().ok:
                            a_s.committed = True
                            commit_ok = True
                            winner_role = "strong"
                        else:
                            ov_s.rollback(); a_s.rolled_back = True; rollback_count += 1
                    else:
                        ov_s.rollback(); a_s.rolled_back = True; rollback_count += 1
                    wall_to_commit_ms = (time.perf_counter() - t0) * 1000.0
            else:
                # Stagger timeout Delta elapsed while cheap still running -> race strong in parallel!
                stagger_triggered = True
                escalated = True
                ov_s = parent.fork(label="stag_strong")
                task_s = asyncio.create_task(
                    _run_model_in_overlay(
                        role="strong", provider=provider, model_name=strong_model,
                        task=task, overlay=ov_s, budget=budget,
                    )
                )
                pending = {task_c, task_s}
                winner_task = None
                while pending and winner_task is None:
                    done_set, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for dt in done_set:
                        out = dt.result()
                        attempts.append(out)
                        if out.guard_ok and winner_task is None:
                            cres = out.overlay.commit()
                            if cres.ok and parent.commit().ok:
                                out.committed = True
                                commit_ok = True
                                winner_role = out.role
                                winner_task = dt
                                wall_to_commit_ms = (time.perf_counter() - t0) * 1000.0
                            else:
                                out.overlay.rollback(); out.rolled_back = True; rollback_count += 1
                        else:
                            out.overlay.rollback(); out.rolled_back = True; rollback_count += 1
                if not wall_to_commit_ms:
                    wall_to_commit_ms = (time.perf_counter() - t0) * 1000.0
                if pending:
                    d0 = time.perf_counter()
                    rem_results = await asyncio.gather(*pending, return_exceptions=True)
                    drain_extra_ms = (time.perf_counter() - d0) * 1000.0
                    for rem in rem_results:
                        if isinstance(rem, AttemptOutcome):
                            rem.overlay.rollback(); rem.rolled_back = True; rollback_count += 1
                            attempts.append(rem)
        else:
            raise ValueError(f"Unknown arm: {arm!r}")

        # Verify rollback safety: if nothing committed, disk MUST be byte-identical to orig_snapshot!
        rollback_clean = True
        if not commit_ok:
            rollback_clean = all(
                (root / rel).read_bytes() == orig_bytes for rel, orig_bytes in orig_snapshot.items()
            )

        # Post-hoc evaluation against BOTH public and hidden holdout test suites
        pub_ok, hold_ok, hold_msg = _evaluate_holdout(root, task)
        guard_escape = bool(commit_ok and pub_ok and not hold_ok)

        total_cost = round(sum(a.cost_usd for a in attempts), 6)
        all_calls = [c for a in attempts for c in a.calls]

        record = {
            "phase": phase,
            "provider": provider,
            "cheap_model": cheap_model,
            "strong_model": strong_model,
            "task_id": task.task_id,
            "arm": arm,
            "order_tag": order_tag,
            "stagger_ms": stagger_ms,
            "wall_to_commit_ms": round(wall_to_commit_ms, 2),
            "drain_extra_ms": round(drain_extra_ms, 2),
            "total_cost_usd": total_cost,
            "committed": commit_ok,
            "winner_role": winner_role,
            "escalated": escalated,
            "stagger_triggered": stagger_triggered,
            "rollback_count": rollback_count,
            "rollback_clean": rollback_clean,
            "public_pass": pub_ok,
            "holdout_pass": hold_ok,
            "guard_escape": guard_escape,
            "holdout_msg": "" if hold_ok else hold_msg,
            "attempts": [
                {
                    "run_id": a.run_id,
                    "role": a.role,
                    "model_name": a.model_name,
                    "wall_ms": a.wall_ms,
                    "guard_ms": a.guard_ms,
                    "total_ms": a.total_ms,
                    "turns": a.turns,
                    "guard_ok": a.guard_ok,
                    "committed": a.committed,
                    "rolled_back": a.rolled_back,
                    "cost_usd": round(a.cost_usd, 6),
                    "input_tokens": a.input_tokens,
                    "cache_read_tokens": a.cache_read_tokens,
                    "cache_write_tokens": a.cache_write_tokens,
                    "output_tokens": a.output_tokens,
                    "error": a.error,
                }
                for a in attempts
            ],
            "calls": all_calls,
        }
        _assert_no_secrets(json.dumps(record))
        return record


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


async def run_pilot(budget: BudgetGuard) -> None:
    out_path = OUT_DIR / "live_pilot.jsonl"
    if out_path.exists():
        out_path.unlink()
    pilot_tasks = [TASKS[0], TASKS[3]]  # ledger_settlement, ttl_lru_cache
    for idx, task in enumerate(pilot_tasks):
        order = ("pure_cheap", "pure_strong") if idx % 2 == 0 else ("pure_strong", "pure_cheap")
        for arm in order:
            rec = await run_arm(
                arm=arm,
                provider="openai",
                cheap_model="gpt-6-luna",
                strong_model="gpt-6.1-terra",
                task=task,
                stagger_ms=6000.0,
                budget=budget,
                order_tag="->".join(order),
                phase="pilot",
            )
            _append_jsonl(out_path, rec)
            print(
                f"[PILOT] {task.task_id:18s} {arm:12s} "
                f"wall={rec['wall_to_commit_ms']:7.0f}ms "
                f"pub={rec['public_pass']} hold={rec['holdout_pass']} "
                f"turns={rec['attempts'][0]['turns']} cost=${rec['total_cost_usd']:.6f}"
            )
    print(f"Pilot total spend: ${budget.spent_usd:.6f}")


async def run_main(
    budget: BudgetGuard,
    stagger_openai_ms: float,
    stagger_anthropic_ms: float,
) -> None:
    out_path = OUT_DIR / "live_main.jsonl"
    if out_path.exists():
        out_path.unlink()

    arms = ["pure_cheap", "pure_strong", "simultaneous_hedge", "cow_staggered_cascade"]

    # 1. OpenAI GPT-6 paired Latin-square evaluation across ALL 6 multi-file tasks (24 runs)
    for idx, task in enumerate(TASKS):
        rot = arms[idx % 4 :] + arms[: idx % 4]
        if idx % 2 == 1:
            rot = list(reversed(rot))
        order_tag = f"rot{idx}:{'->'.join(a[:4] for a in rot)}"
        for arm in rot:
            rec = await run_arm(
                arm=arm,
                provider="openai",
                cheap_model="gpt-6-luna",
                strong_model="gpt-6.1-terra",
                task=task,
                stagger_ms=stagger_openai_ms,
                budget=budget,
                order_tag=order_tag,
                phase="main_openai",
            )
            _append_jsonl(out_path, rec)
            print(
                f"[OAI] {task.task_id:18s} {arm:21s} "
                f"wall={rec['wall_to_commit_ms']:7.0f}ms drain={rec['drain_extra_ms']:6.0f}ms "
                f"win={str(rec['winner_role']):6s} esc={int(rec['escalated'])} "
                f"pub={int(rec['public_pass'])} hold={int(rec['holdout_pass'])} "
                f"ge={int(rec['guard_escape'])} rb_ok={int(rec['rollback_clean'])} "
                f"${rec['total_cost_usd']:.6f} cum=${budget.spent_usd:.5f}"
            )
            await asyncio.sleep(0.5)

    # 2. Cross-provider Anthropic paired evaluation across 2 tricky tasks (8 runs; stops early if budget nears cap)
    anth_tasks = [TASKS[3], TASKS[4]]  # ttl_lru_cache, semver_resolver
    for idx, task in enumerate(anth_tasks):
        rot = arms[idx % 4 :] + arms[: idx % 4]
        if idx % 2 == 1:
            rot = list(reversed(rot))
        order_tag = f"anth_rot{idx}:{'->'.join(a[:4] for a in rot)}"
        for arm in rot:
            if budget.spent_usd > MAX_TOTAL_BUDGET_USD - 0.05:
                print(f"[ANTH] Stopping early for budget headroom: cum=${budget.spent_usd:.5f}")
                return
            rec = await run_arm(
                arm=arm,
                provider="anthropic",
                cheap_model="claude-haiku-5-5",
                strong_model="claude-sonnet-5-6",
                task=task,
                stagger_ms=stagger_anthropic_ms,
                budget=budget,
                order_tag=order_tag,
                phase="main_anthropic",
            )
            _append_jsonl(out_path, rec)
            print(
                f"[ANT] {task.task_id:18s} {arm:21s} "
                f"wall={rec['wall_to_commit_ms']:7.0f}ms drain={rec['drain_extra_ms']:6.0f}ms "
                f"win={str(rec['winner_role']):6s} esc={int(rec['escalated'])} "
                f"pub={int(rec['public_pass'])} hold={int(rec['holdout_pass'])} "
                f"ge={int(rec['guard_escape'])} rb_ok={int(rec['rollback_clean'])} "
                f"${rec['total_cost_usd']:.6f} cum=${budget.spent_usd:.5f}"
            )
            await asyncio.sleep(0.8)

    print(f"Main live total spend: ${budget.spent_usd:.6f}")


async def run_anthropic_only(
    budget: BudgetGuard,
    stagger_anthropic_ms: float,
) -> None:
    out_path = OUT_DIR / "live_main.jsonl"
    arms = ["pure_cheap", "pure_strong", "simultaneous_hedge", "cow_staggered_cascade"]
    anth_tasks = [TASKS[3], TASKS[4]]  # ttl_lru_cache, semver_resolver
    for idx, task in enumerate(anth_tasks):
        rot = arms[idx % 4 :] + arms[: idx % 4]
        if idx % 2 == 1:
            rot = list(reversed(rot))
        order_tag = f"anth_rot{idx}:{'->'.join(a[:4] for a in rot)}"
        for arm in rot:
            if budget.spent_usd > MAX_TOTAL_BUDGET_USD - 0.05:
                print(f"[ANTH] Stopping early for budget headroom: cum=${budget.spent_usd:.5f}")
                return
            rec = await run_arm(
                arm=arm,
                provider="anthropic",
                cheap_model="claude-haiku-5-5",
                strong_model="claude-sonnet-5-6",
                task=task,
                stagger_ms=stagger_anthropic_ms,
                budget=budget,
                order_tag=order_tag,
                phase="main_anthropic",
            )
            _append_jsonl(out_path, rec)
            print(
                f"[ANT] {task.task_id:18s} {arm:21s} "
                f"wall={rec['wall_to_commit_ms']:7.0f}ms drain={rec['drain_extra_ms']:6.0f}ms "
                f"win={str(rec['winner_role']):6s} esc={int(rec['escalated'])} "
                f"pub={int(rec['public_pass'])} hold={int(rec['holdout_pass'])} "
                f"ge={int(rec['guard_escape'])} rb_ok={int(rec['rollback_clean'])} "
                f"${rec['total_cost_usd']:.6f} cum=${budget.spent_usd:.5f}"
            )
            await asyncio.sleep(0.8)
    print(f"Anthropic live total cum: ${budget.spent_usd:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "main", "anthropic"])
    parser.add_argument("--stagger-openai-ms", type=float, default=14500.0)
    parser.add_argument("--stagger-anthropic-ms", type=float, default=16000.0)
    parser.add_argument("--prior-spent-usd", type=float, default=0.0)
    args = parser.parse_args()

    budget = BudgetGuard(max_usd=MAX_TOTAL_BUDGET_USD)
    budget.add(args.prior_spent_usd)
    if args.mode == "pilot":
        asyncio.run(run_pilot(budget))
    elif args.mode == "anthropic":
        asyncio.run(run_anthropic_only(budget, stagger_anthropic_ms=args.stagger_anthropic_ms))
    else:
        asyncio.run(
            run_main(
                budget,
                stagger_openai_ms=args.stagger_openai_ms,
                stagger_anthropic_ms=args.stagger_anthropic_ms,
            )
        )


if __name__ == "__main__":
    main()
