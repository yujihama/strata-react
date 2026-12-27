"""Runtime-only staged escalation (e.g. Luna -> Terra) with safe workspace rollback.

STRATA-ReAct v0.5 Feature #5:
- Zero hidden oracle or evaluator access — triggers strictly from runtime
  observable evidence (`EvidenceLedger`, verification outcomes, guard states,
  turn limits, subagent contract envelopes, or an optional public structural
  ``runtime_validator``).
- Captures an in-memory workspace snapshot before primary execution and rolls
  back modified/created files cleanly before retrying on the fallback model.
- Supports a read-only ``before_rollback_observer`` hook (return value discarded)
  strictly for offline shadow diagnostics such as unnecessary-escalation audits.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from strata_react.agent import create_strata_agent
from strata_react.futures import EvidenceLedger, classify_tool_safety

_SKIP_DIR_NAMES = frozenset({"__pycache__", ".git"})
_SKIP_SUFFIXES = (".pyc", ".pyo")


def _extract_plain_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "\n".join(parts)
    if content is None:
        return ""
    if isinstance(content, Mapping):
        return json.dumps(dict(content), sort_keys=True, ensure_ascii=False)
    return str(content)


class WorkspaceSnapshotter:
    """In-memory byte-exact workspace snapshotter and rollback utility."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self._snapshot: dict[str, bytes] = {}
        self._captured = False

    def _iter_files(self) -> list[tuple[str, Path]]:
        if not self.root_dir.exists():
            return []
        entries: list[tuple[str, Path]] = []
        for p in sorted(self.root_dir.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(self.root_dir).parts
            if any(part in _SKIP_DIR_NAMES for part in rel_parts):
                continue
            if p.suffix.lower() in _SKIP_SUFFIXES:
                continue
            entries.append((p.relative_to(self.root_dir).as_posix(), p))
        return entries

    def capture(self) -> dict[str, bytes]:
        """Capture all regular workspace files into memory."""
        snap: dict[str, bytes] = {}
        for rel, full in self._iter_files():
            snap[rel] = full.read_bytes()
        self._snapshot = snap
        self._captured = True
        return dict(snap)

    def rollback(self) -> list[str]:
        """Restore modified/deleted files and remove files created after ``capture()``."""
        if not self._captured:
            raise RuntimeError("WorkspaceSnapshotter.capture() must be called before rollback()")

        rolled_back: set[str] = set()
        current_files = dict(self._iter_files())

        # Remove files created after capture (including stale .strata_handles artifacts)
        for rel, full in current_files.items():
            if rel not in self._snapshot:
                try:
                    full.unlink(missing_ok=True)
                    rolled_back.add(rel)
                except OSError:
                    pass

        # Restore modified or deleted files
        for rel, orig_bytes in self._snapshot.items():
            target = self.root_dir / rel
            if not target.is_file() or target.read_bytes() != orig_bytes:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(orig_bytes)
                rolled_back.add(rel)

        # Clean up empty directories created after capture (e.g., .strata_handles)
        if self.root_dir.exists():
            for d in sorted(self.root_dir.rglob("*"), key=lambda x: len(x.parts), reverse=True):
                if d.is_dir() and d.name not in _SKIP_DIR_NAMES:
                    try:
                        if not any(d.iterdir()):
                            shutil.rmtree(d, ignore_errors=True)
                    except OSError:
                        pass

        return sorted(rolled_back)


@dataclass
class EscalationPolicy:
    """Strictly runtime-observable triggers controlling primary -> fallback escalation."""

    require_post_write_verification: bool = True
    escalate_on_conflicting_writes: bool = True
    escalate_on_incomplete_turn_limit: bool = True
    escalate_on_subagent_non_ok: bool = True
    escalate_on_abort_all_guard: bool = True
    runtime_validator: Callable[[Mapping[str, Any]], tuple[bool, str]] | None = None


@dataclass
class EscalationRunResult:
    """Full audit record for a staged-escalation invocation."""

    escalated: bool
    reason: str
    primary_turns: int
    rolled_back_files: list[str]
    duplicate_writes_prevented: int
    primary_evidence_summary: dict[str, Any]
    primary_state: dict[str, Any]
    final_state: dict[str, Any] = field(default_factory=dict)


def _has_verification_tool(tools: Sequence[Any] | None) -> bool:
    for tool in tools or ():
        name = getattr(tool, "name", None) or getattr(tool, "__name__", "")
        if classify_tool_safety(str(name), tool) == "sandbox_verify":
            return True
    return False


def _load_ledger_from_state(state: Mapping[str, Any]) -> EvidenceLedger:
    session = state.get("_strata_session")
    if isinstance(session, Mapping) and isinstance(session.get("evidence_ledger"), Mapping):
        return EvidenceLedger.from_dict(session["evidence_ledger"])
    return EvidenceLedger()


def evaluate_escalation_triggers(
    state: Mapping[str, Any],
    *,
    tools: Sequence[Any] | None = None,
    max_turns: int = 40,
    policy: EscalationPolicy | None = None,
) -> tuple[bool, str, EvidenceLedger]:
    """Evaluate strictly runtime-observable escalation triggers on primary output."""
    pol = policy if policy is not None else EscalationPolicy()
    ledger = _load_ledger_from_state(state)
    meta = dict(state.get("trace_meta") or {})
    messages: list[BaseMessage] = list(state.get("messages") or ())
    last_msg = messages[-1] if messages else None
    final_text = _extract_plain_text(getattr(last_msg, "content", "")) if last_msg else ""

    # 1. Unremediated verification failure in EvidenceLedger
    ver_records = [
        r for r in ledger.records if r.scope == "main" and r.safety_class == "sandbox_verify"
    ]
    if ver_records:
        latest_ver = ver_records[-1]
        if latest_ver.passed_verification is False:
            return True, f"verification_failed:{latest_ver.tool_name}", ledger
        if not latest_ver.ok:
            return True, f"verification_error:{latest_ver.tool_name}", ledger

    # 2. Conflicting writes or mutated files lacking fresh passing post-write verification
    if pol.escalate_on_conflicting_writes and ledger.conflicting_writes_count > 0:
        return True, f"conflicting_writes:{ledger.conflicting_writes_count}", ledger

    has_any_mutation = any(
        r.scope == "main" and r.safety_class == "mutating" and r.ok
        for r in ledger.records
    )
    if pol.require_post_write_verification and has_any_mutation:
        if _has_verification_tool(tools):
            ok_ver, ver_reason = ledger.has_valid_post_write_verification(scope="main")
            if not ok_ver:
                return True, f"unverified_mutation:{ver_reason}", ledger

    # 3. Hit turn limit with pending tool calls, or empty final assistant response
    turn_count = int(state.get("turn_count") or 0)
    pending_tc = bool(getattr(last_msg, "tool_calls", None)) if last_msg else False
    if pol.escalate_on_incomplete_turn_limit:
        if turn_count >= max_turns and pending_tc:
            return True, "turn_limit_exhausted_with_pending_tool_calls", ledger
        if not final_text.strip():
            return True, "empty_final_response", ledger

    # 4. Non-hedged subagent contract envelope with non-ok status
    if pol.escalate_on_subagent_non_ok:
        envelopes = list(meta.get("last_wave_envelopes") or ())
        for env in envelopes:
            if not isinstance(env, Mapping):
                continue
            digest = str(env.get("digest") or "")
            if digest.startswith("cancelled_by_hedge_winner:"):
                continue
            status = str(env.get("status") or "")
            if status in {"failed", "partial", "surprise"}:
                tid = str(env.get("task_id") or "unknown")
                return True, f"subagent_{status}:{tid}", ledger

    # 5. Unresolved abort_all guard without subsequent clean EAG wave
    if pol.escalate_on_abort_all_guard and meta.get("unresolved_abort_all_guard"):
        return True, "unresolved_abort_all_guard", ledger

    # 6. Optional public structural runtime validator
    if pol.runtime_validator is not None:
        ok, val_reason = pol.runtime_validator(state)
        if not ok:
            return True, f"runtime_validator_failed:{val_reason}", ledger

    return False, "ok", ledger


class _EscalatingStrataAgent:
    """Two-tier runtime-escalating agent wrapper (e.g. Luna -> Terra)."""

    def __init__(
        self,
        primary_model: BaseChatModel,
        fallback_model: BaseChatModel,
        *,
        workspace_root: str | Path | None = None,
        escalation_policy: EscalationPolicy | None = None,
        before_rollback_observer: Callable[[dict[str, Any]], Any] | None = None,
        agent_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._primary_model = primary_model
        self._fallback_model = fallback_model
        self._workspace_root = Path(workspace_root) if workspace_root is not None else None
        self._policy = escalation_policy if escalation_policy is not None else EscalationPolicy()
        self._before_rollback_observer = before_rollback_observer
        self._agent_kwargs = dict(agent_kwargs or {})
        self.strata_last_result: EscalationRunResult | None = None
        self.strata_primary_agent: Any = None
        self.strata_fallback_agent: Any = None

    def _effective_workspace_root(self) -> Path | None:
        if self._workspace_root is not None:
            return self._workspace_root
        kw_root = self._agent_kwargs.get("workspace_root")
        if kw_root is not None:
            return Path(kw_root)
        backend = self._agent_kwargs.get("backend")
        b_root = getattr(backend, "root_dir", None)
        return Path(b_root) if b_root is not None else None

    async def ainvoke(
        self,
        input_state: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        ws_root = self._effective_workspace_root()
        snapshotter: WorkspaceSnapshotter | None = None
        if ws_root is not None:
            snapshotter = WorkspaceSnapshotter(ws_root)
            snapshotter.capture()

        kwargs = dict(self._agent_kwargs)
        if ws_root is not None and "workspace_root" not in kwargs:
            kwargs["workspace_root"] = ws_root
        max_turns = int(kwargs.get("max_turns", 40))
        tools = kwargs.get("tools")

        primary_agent = create_strata_agent(model=self._primary_model, **kwargs)
        self.strata_primary_agent = primary_agent
        self.strata_fallback_agent = None
        primary_state = await primary_agent.ainvoke(input_state, config=config)

        escalated, reason, primary_ledger = evaluate_escalation_triggers(
            primary_state,
            tools=tools,
            max_turns=max_turns,
            policy=self._policy,
        )
        primary_summary = primary_ledger.export_summary()
        primary_turns = int(primary_state.get("turn_count") or 0)

        if not escalated:
            meta = dict(primary_state.get("trace_meta") or {})
            meta["escalation"] = {
                "escalated": False,
                "reason": reason,
                "primary_turns": primary_turns,
                "rolled_back_files": [],
                "duplicate_writes_prevented": primary_ledger.duplicate_writes_prevented,
                "primary_evidence_summary": primary_summary,
            }
            primary_state = dict(primary_state)
            primary_state["trace_meta"] = meta
            self.strata_last_result = EscalationRunResult(
                escalated=False,
                reason=reason,
                primary_turns=primary_turns,
                rolled_back_files=[],
                duplicate_writes_prevented=primary_ledger.duplicate_writes_prevented,
                primary_evidence_summary=primary_summary,
                primary_state=primary_state,
                final_state=primary_state,
            )
            return primary_state

        # Strictly read-only shadow observer (return value discarded; cannot steer execution)
        if self._before_rollback_observer is not None:
            _ = self._before_rollback_observer(primary_state)

        rolled_back: list[str] = snapshotter.rollback() if snapshotter is not None else []

        fallback_agent = create_strata_agent(model=self._fallback_model, **kwargs)
        self.strata_fallback_agent = fallback_agent
        fallback_state = await fallback_agent.ainvoke(input_state, config=config)

        fb_meta = dict(fallback_state.get("trace_meta") or {})
        fb_meta["escalation"] = {
            "escalated": True,
            "reason": reason,
            "primary_turns": primary_turns,
            "rolled_back_files": rolled_back,
            "duplicate_writes_prevented": primary_ledger.duplicate_writes_prevented,
            "primary_evidence_summary": primary_summary,
        }
        fallback_state = dict(fallback_state)
        fallback_state["trace_meta"] = fb_meta
        self.strata_last_result = EscalationRunResult(
            escalated=True,
            reason=reason,
            primary_turns=primary_turns,
            rolled_back_files=rolled_back,
            duplicate_writes_prevented=primary_ledger.duplicate_writes_prevented,
            primary_evidence_summary=primary_summary,
            primary_state=primary_state,
            final_state=fallback_state,
        )
        return fallback_state

    def invoke(
        self,
        input_state: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.ainvoke(input_state, config=config))
        raise RuntimeError(
            "Cannot call escalating agent .invoke() inside a running event loop; "
            "use `await agent.ainvoke(...)` instead."
        )


def create_escalating_strata_agent(
    primary_model: BaseChatModel,
    fallback_model: BaseChatModel,
    *,
    workspace_root: str | Path | None = None,
    escalation_policy: EscalationPolicy | None = None,
    before_rollback_observer: Callable[[dict[str, Any]], Any] | None = None,
    **agent_kwargs: Any,
) -> _EscalatingStrataAgent:
    """Create a runtime-only staged-escalation STRATA agent (e.g. Luna -> Terra)."""
    return _EscalatingStrataAgent(
        primary_model=primary_model,
        fallback_model=fallback_model,
        workspace_root=workspace_root,
        escalation_policy=escalation_policy,
        before_rollback_observer=before_rollback_observer,
        agent_kwargs=agent_kwargs,
    )


__all__ = [
    "EscalationPolicy",
    "EscalationRunResult",
    "WorkspaceSnapshotter",
    "create_escalating_strata_agent",
    "evaluate_escalation_triggers",
]
