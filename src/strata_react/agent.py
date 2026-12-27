"""LangGraph engine and `deepagents` BackendProtocol integration for STRATA-ReAct.

Provides:
- ``make_handle_store_for_backend(backend)``: wires a ``HandleStore`` to any
  ``deepagents`` ``BackendProtocol`` (failing gracefully on runtime-gated
  backends like ``StateBackend`` outside graph context).
- ``make_backend_tools(backend)``: wraps ``ls``, ``read``, ``write``, ``edit``,
  ``grep``, and ``glob`` as ``StructuredTool``s compatible with both
  ``EAGExecutor`` and ``KernelABI``.
- ``create_strata_agent(...)``: ergonomic counterpart to
  ``deepagents.create_deep_agent`` returning a LangGraph ``CompiledStateGraph``
  with single-pillar boolean ablation flags for faithful wire benchmarking.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
import inspect
import json
from pathlib import Path, PurePosixPath
import time
from typing import Annotated, Any, Literal, TypedDict

from deepagents.backends.protocol import BackendProtocol
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
    message_to_dict,
    messages_from_dict,
    messages_to_dict,
)
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from strata_react.abi import KernelABI, TodoTracker, TurnProgressEntry
from strata_react.eag import EAGExecutor
from strata_react.epochs import (
    DEFAULT_KERNEL_CONSTITUTION,
    StratifiedContextManager,
    _serialize_message,
    count_tokens,
    resolve_epoch_folding_policy,
    strip_bound_reasoning_blocks,
)
from strata_react.futures import (
    EvidenceLedger,
    IdempotentWriteGuard,
    OutputContract,
    infer_prompt_output_contract,
    is_narrative_prompt,
    normalize_target_key,
    sha256_file,
    sha256_text,
)
from strata_react.handles import HandleStore, normalize_handle_id
from strata_react.swarm_runtime import (
    PrefixCoherentSubagentPool,
    format_wave_envelopes,
    parse_eag_plan,
    parse_subagent_tasks,
    render_eag_observation,
)
from strata_react.types import EpochCheckpoint, HandleDigest, SubagentContractEnvelope

_MAX_INLINE_CHARS = 100_000
_CATALOG_HANDLE_ID = "h_tool_catalog"
_ACTIVE_BACKEND_CTX: ContextVar[dict[str, Any] | None] = ContextVar(
    "_strata_backend_ctx", default=None
)


class StrataAgentState(TypedDict, total=False):
    """LangGraph state emitted by ``create_strata_agent``."""

    messages: Annotated[list[AnyMessage], add_messages]
    checkpoints: list[EpochCheckpoint]
    handles: list[HandleDigest]
    progress: str
    trace_meta: dict[str, Any]
    turn_count: int
    _strata_session: dict[str, Any]


class _SessionHandleStore(HandleStore):
    """Per-invocation write-through handle view sharing a monotonic ID allocator."""

    def __init__(
        self,
        base_store: HandleStore,
        rehydrate: Sequence[HandleDigest] = (),
    ) -> None:
        super().__init__(
            backend=base_store._backend,
            persist_fn=base_store._persist_fn,
            load_fn=base_store._load_fn,
            namespace=base_store._namespace,
            max_preview_chars=base_store._max_preview_chars,
        )
        self._base_store = base_store
        if rehydrate:
            self.rehydrate_digests(rehydrate)
            if self._counter > base_store._counter:
                base_store._counter = self._counter

    def allocate_next_handle_number(self) -> int:
        return self._base_store.allocate_next_handle_number()

    def put(
        self,
        content: Any,
        kind: str = "auto",
        uri: str = "",
        label: str = "",
    ) -> HandleDigest:
        digest = super().put(content, kind=kind, uri=uri, label=label)
        # Retain raw bytes in-process under this session's globally unique handle ID
        # so multi-turn backend=None sessions preserve raw handles across node transitions.
        if digest.handle_id in self._raw and digest.handle_id not in self._base_store._raw:
            self._base_store._raw[digest.handle_id] = self._raw[digest.handle_id]
        return digest

    def _load(self, handle_id: str) -> tuple[bool, Any]:
        # Only consult in-process base_store._raw for handles already authorized in
        # this session's own rehydrated digest set (prevents cross-session leakage).
        if handle_id in self._digests and handle_id in self._base_store._raw:
            return True, self._base_store._raw[handle_id]
        return super()._load(handle_id)


def _serialize_session(
    ctx: StratifiedContextManager,
    todo: TodoTracker,
    edited_files: Sequence[str],
    original_goal: str,
    synced_message_count: int,
    *,
    evidence_ledger: EvidenceLedger | None = None,
    last_wave_envelopes: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    pinned = ctx.pinned_task_message
    return {
        "synced_message_count": int(synced_message_count),
        "pinned_task_message": message_to_dict(pinned) if pinned is not None else None,
        "tier2_messages": messages_to_dict(list(ctx.tier2_messages)),
        "ai_turns_in_epoch": int(ctx.ai_turns_in_epoch),
        "original_goal": str(original_goal),
        "edited_files": list(edited_files),
        "todo_current_goal": todo.current_goal,
        "todo_completed_subgoals": list(todo.completed_subgoals),
        "todo_history": [
            {
                "step": int(entry.step),
                "goal_note": entry.goal_note,
                "completed_subgoal": entry.completed_subgoal,
            }
            for entry in todo.history
        ],
        "todo_step": int(todo.step_count),
        "evidence_ledger": evidence_ledger.to_dict() if evidence_ledger is not None else None,
        "last_wave_envelopes": [dict(env) for env in last_wave_envelopes],
    }


def _restore_todo_tracker(session: Mapping[str, Any]) -> TodoTracker:
    todo = TodoTracker()
    todo.current_goal = str(session.get("todo_current_goal") or "")
    todo.completed_subgoals = [str(s) for s in (session.get("todo_completed_subgoals") or ())]
    todo.history = [
        TurnProgressEntry(
            step=int(item.get("step", idx + 1)),
            goal_note=str(item.get("goal_note") or ""),
            completed_subgoal=str(item.get("completed_subgoal") or ""),
        )
        for idx, item in enumerate(session.get("todo_history") or ())
        if isinstance(item, Mapping)
    ]
    todo._step = int(session.get("todo_step") or len(todo.history))
    return todo


class _LsInput(BaseModel):
    path: str = Field(default="/", description="Directory path to list.")


class _ReadInput(BaseModel):
    file_path: str = Field(..., description="File path to read.")
    offset: int = Field(default=0, ge=0, description="Line offset to start reading from.")
    limit: int = Field(default=2000, ge=1, description="Maximum number of lines to read.")


class _WriteInput(BaseModel):
    file_path: str = Field(..., description="Destination file path.")
    content: str = Field(..., description="Full text content to write.")


class _EditInput(BaseModel):
    file_path: str = Field(..., description="File path to edit.")
    old_string: str = Field(..., description="Exact text snippet to replace.")
    new_string: str = Field(..., description="Replacement text snippet.")
    replace_all: bool = Field(default=False, description="Replace all occurrences if True.")


class _GrepInput(BaseModel):
    pattern: str = Field(..., description="Search pattern.")
    path: str | None = Field(default=None, description="Optional directory/file scope.")
    glob: str | None = Field(default=None, description="Optional glob filter.")
    max_count: int | None = Field(default=None, description="Optional maximum match count.")
    ignore_case: bool = Field(default=False, description="Case-insensitive matching.")


class _GlobInput(BaseModel):
    pattern: str = Field(..., description="Glob pattern to match.")
    path: str | None = Field(default=None, description="Optional root directory scope.")


def make_handle_store_for_backend(
    backend: BackendProtocol | None,
    *,
    namespace: str = "/.strata_handles",
) -> HandleStore:
    """Create a ``HandleStore`` backed safely by a ``deepagents`` ``BackendProtocol``.

    Works directly with ``FilesystemBackend`` and custom backends while failing
    gracefully on ``NotImplementedError``, ``RuntimeError`` (such as
    ``StateBackend`` outside a LangGraph ``ToolRuntime`` context), ``ValueError``,
    and ``OSError`` so the in-memory store stays operational.
    """
    if backend is None:
        return HandleStore(namespace=namespace)

    def _safe_persist(path: str, payload: bytes) -> None:
        if hasattr(backend, "upload_files") and callable(backend.upload_files):
            try:
                responses = backend.upload_files([(path, payload)])
                if responses and getattr(responses[0], "error", None) is None:
                    return
            except (NotImplementedError, RuntimeError, ValueError, OSError):
                pass
        if hasattr(backend, "write") and callable(backend.write):
            try:
                backend.write(path, payload.decode("utf-8"))
            except (NotImplementedError, RuntimeError, ValueError, OSError):
                pass

    def _safe_load(path: str) -> bytes | str | None:
        if hasattr(backend, "download_files") and callable(backend.download_files):
            try:
                responses = backend.download_files([path])
                if responses:
                    first = responses[0]
                    if (
                        getattr(first, "error", None) is None
                        and getattr(first, "content", None) is not None
                    ):
                        return first.content
            except (NotImplementedError, RuntimeError, ValueError, OSError):
                pass
        if hasattr(backend, "read") and callable(backend.read):
            try:
                result = backend.read(path)
                if result is None:
                    return None
                if hasattr(result, "file_data") or hasattr(result, "error"):
                    if getattr(result, "error", None) is not None:
                        return None
                    file_data = getattr(result, "file_data", None)
                    if isinstance(file_data, Mapping) and "content" in file_data:
                        return file_data["content"]
                    return None
                return result
            except (NotImplementedError, RuntimeError, ValueError, OSError):
                return None
        return None

    return HandleStore(
        backend=backend,
        persist_fn=_safe_persist,
        load_fn=_safe_load,
        namespace=namespace,
    )


def _format_ls_result(res: Any) -> Any:
    if getattr(res, "error", None):
        return f"ERROR: {res.error}"
    entries = getattr(res, "entries", None)
    return list(entries) if entries is not None else []


def _format_read_result(res: Any) -> Any:
    if getattr(res, "error", None):
        return f"ERROR: {res.error}"
    file_data = getattr(res, "file_data", None)
    if isinstance(file_data, Mapping) and "content" in file_data:
        return file_data["content"]
    return ""


def _format_write_result(res: Any) -> Any:
    if getattr(res, "error", None):
        return f"ERROR: {res.error}"
    return {"ok": True, "path": getattr(res, "path", None)}


def _format_edit_result(res: Any) -> Any:
    if getattr(res, "error", None):
        return f"ERROR: {res.error}"
    return {
        "ok": True,
        "path": getattr(res, "path", None),
        "occurrences": getattr(res, "occurrences", None),
    }


def _format_grep_result(res: Any) -> Any:
    if getattr(res, "error", None):
        return f"ERROR: {res.error}"
    matches = getattr(res, "matches", None)
    return list(matches) if matches is not None else []


def _format_glob_result(res: Any) -> Any:
    if getattr(res, "error", None):
        return f"ERROR: {res.error}"
    matches = getattr(res, "matches", None)
    return list(matches) if matches is not None else []


def _guard_backend_call(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except (NotImplementedError, RuntimeError, ValueError, OSError) as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"


async def _aguard_backend_call(coro_fn: Callable[[], Any]) -> Any:
    try:
        return await coro_fn()
    except (NotImplementedError, RuntimeError, ValueError, OSError) as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"


def _normalize_backend_path(path: str, *, virtual_mode: bool) -> str:
    if not virtual_mode:
        return path
    cleaned = path.strip().replace("\\", "/")
    if not cleaned or cleaned == ".":
        return "/"
    parts: list[str] = []
    for part in PurePosixPath(cleaned).parts:
        if part in ("", "/", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return "/" + "/".join(parts) if parts else "/"


def _is_missing_file_error(text: str) -> bool:
    low = text.lower()
    return any(
        needle in low
        for needle in ("not found", "no such file", "does not exist", "missing file")
    )


def _append_fuzzy_suggestion(err_text: str, file_path: str, matches: Sequence[Any]) -> str:
    paths: list[str] = []
    for item in matches:
        p = item.get("path") if isinstance(item, Mapping) else getattr(item, "path", item)
        if isinstance(p, str) and p and p not in paths:
            paths.append(p)
    if 1 <= len(paths) <= 5:
        return f"{err_text} (Did you mean: {', '.join(paths)}?)"
    return err_text


def _maybe_suggest_similar_sync(backend: BackendProtocol, file_path: str, formatted: Any) -> Any:
    if not isinstance(formatted, str) or not _is_missing_file_error(formatted):
        return formatted
    basename = PurePosixPath(file_path.replace("\\", "/")).name
    if not basename:
        return formatted
    try:
        glob_res = backend.glob(f"**/{basename}", path="/")
        matches = getattr(glob_res, "matches", None) or []
        return _append_fuzzy_suggestion(formatted, file_path, matches)
    except Exception:
        return formatted


async def _maybe_suggest_similar_async(
    backend: BackendProtocol, file_path: str, formatted: Any
) -> Any:
    if not isinstance(formatted, str) or not _is_missing_file_error(formatted):
        return formatted
    basename = PurePosixPath(file_path.replace("\\", "/")).name
    if not basename:
        return formatted
    try:
        aglob = getattr(backend, "aglob", None)
        if callable(aglob):
            glob_res = await aglob(f"**/{basename}", path="/")
        else:
            glob_res = await asyncio.to_thread(backend.glob, f"**/{basename}", path="/")
        matches = getattr(glob_res, "matches", None) or []
        return _append_fuzzy_suggestion(formatted, file_path, matches)
    except Exception:
        return formatted


def _resolve_backend_local_file(root_dir: Any, target_key: str) -> Path | None:
    if root_dir is None or not target_key:
        return None
    base = Path(root_dir).resolve()
    rel = normalize_target_key(target_key)
    if not rel:
        return None
    candidate = (base / rel).resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        return None
    return candidate


def _result_is_error(res: Any) -> bool:
    return isinstance(res, str) and res.startswith("ERROR:")


def _ctx_args_canonical(kwargs: Mapping[str, Any]) -> str:
    try:
        return json.dumps(dict(kwargs), sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return "{}"


def _record_backend_read_event(
    backend: BackendProtocol,
    tool_name: str,
    target_path: str,
    args: Mapping[str, Any],
    result: Any,
    start_ns: int,
    end_ns: int,
) -> None:
    ctx_info = _ACTIVE_BACKEND_CTX.get()
    if not ctx_info or ctx_info.get("in_eag"):
        return
    ledger: EvidenceLedger | None = ctx_info.get("ledger")
    if ledger is None:
        return
    root_dir = ctx_info.get("root_dir") or getattr(backend, "root_dir", None)
    target_key = normalize_target_key(target_path)
    ok_flag = not _result_is_error(result)
    content_sha = ""
    if ok_flag:
        if tool_name == "read":
            fpath = _resolve_backend_local_file(root_dir, target_key)
            file_sha = sha256_file(fpath) if fpath is not None else None
            if file_sha is not None:
                content_sha = file_sha
            elif isinstance(result, str):
                content_sha = sha256_text(result)
        elif isinstance(result, str):
            content_sha = sha256_text(result)
        else:
            content_sha = sha256_text(json.dumps(result, sort_keys=True, default=str))
    ledger.record(
        tool_name=tool_name,
        safety_class="read_only",
        target_key=target_key,
        args_canonical=_ctx_args_canonical(args),
        content_sha256=content_sha,
        handle_id=None,
        ok=ok_flag,
        passed_verification=None,
        start_ns=start_ns,
        end_ns=end_ns,
        agent_id=str(ctx_info.get("agent_id") or "root"),
        scope="speculative" if ctx_info.get("scope") == "speculative" else "main",
    )


def _check_backend_write_guard(
    target_path: str,
    content: str,
) -> tuple[str, str, str]:
    ctx_info = _ACTIVE_BACKEND_CTX.get()
    if not ctx_info or ctx_info.get("in_eag"):
        return "proceed", "", ""
    guard: IdempotentWriteGuard | None = ctx_info.get("write_guard")
    if guard is None:
        return "proceed", "", sha256_text(content)
    scope: Literal["main", "speculative"] = (
        "speculative" if ctx_info.get("scope") == "speculative" else "main"
    )
    target_key = normalize_target_key(target_path)
    proposed_sha = sha256_text(content)
    decision, reason = guard.check_before_write(target_key, proposed_sha, scope=scope)
    return decision, reason, proposed_sha


def _record_backend_write_event(
    backend: BackendProtocol,
    tool_name: str,
    target_path: str,
    args: Mapping[str, Any],
    fallback_text: str,
    result: Any,
    start_ns: int,
    end_ns: int,
) -> None:
    ctx_info = _ACTIVE_BACKEND_CTX.get()
    if not ctx_info or ctx_info.get("in_eag"):
        return
    ledger: EvidenceLedger | None = ctx_info.get("ledger")
    if ledger is None:
        return
    guard: IdempotentWriteGuard | None = ctx_info.get("write_guard")
    root_dir = ctx_info.get("root_dir") or getattr(backend, "root_dir", None)
    target_key = normalize_target_key(target_path)
    ok_flag = not _result_is_error(result)
    fpath = _resolve_backend_local_file(root_dir, target_key)
    file_sha = sha256_file(fpath) if (ok_flag and fpath is not None) else None
    content_sha = file_sha if file_sha is not None else (sha256_text(fallback_text) if ok_flag else "")
    scope: Literal["main", "speculative"] = (
        "speculative" if ctx_info.get("scope") == "speculative" else "main"
    )
    agent_id = str(ctx_info.get("agent_id") or "root")
    if guard is not None:
        guard.record_after_write(
            tool_name=tool_name,
            target_key=target_key,
            args_canonical=_ctx_args_canonical(args),
            content_sha256=content_sha,
            handle_id=None,
            ok=ok_flag,
            start_ns=start_ns,
            end_ns=end_ns,
            agent_id=agent_id,
            scope=scope,
        )
    else:
        ledger.record(
            tool_name=tool_name,
            safety_class="mutating",
            target_key=target_key,
            args_canonical=_ctx_args_canonical(args),
            content_sha256=content_sha,
            handle_id=None,
            ok=ok_flag,
            passed_verification=None,
            start_ns=start_ns,
            end_ns=end_ns,
            agent_id=agent_id,
            scope=scope,
        )


def make_backend_tools(backend: BackendProtocol) -> list[StructuredTool]:
    """Wrap ``deepagents`` ``BackendProtocol`` methods as ``StructuredTool``s."""
    virtual_mode = bool(getattr(backend, "virtual_mode", False))

    def _norm(path: str) -> str:
        return _normalize_backend_path(path, virtual_mode=virtual_mode)

    def _norm_opt(path: str | None) -> str | None:
        return _norm(path) if path is not None else None

    def _ls(path: str = "/") -> Any:
        norm = _norm(path)
        t0 = time.perf_counter_ns()
        res = _guard_backend_call(lambda: _format_ls_result(backend.ls(norm)))
        _record_backend_read_event(
            backend, "ls", norm, {"path": norm}, res, t0, time.perf_counter_ns()
        )
        return res

    async def _als(path: str = "/") -> Any:
        norm = _norm(path)
        t0 = time.perf_counter_ns()
        res = await _aguard_backend_call(
            lambda: _call_backend_async(backend, "als", "ls", _format_ls_result, norm)
        )
        _record_backend_read_event(
            backend, "ls", norm, {"path": norm}, res, t0, time.perf_counter_ns()
        )
        return res

    def _read(file_path: str, offset: int = 0, limit: int = 2000) -> Any:
        norm = _norm(file_path)
        t0 = time.perf_counter_ns()
        res = _guard_backend_call(
            lambda: _format_read_result(backend.read(norm, offset=offset, limit=limit))
        )
        res = _maybe_suggest_similar_sync(backend, norm, res)
        _record_backend_read_event(
            backend,
            "read",
            norm,
            {"file_path": norm, "offset": offset, "limit": limit},
            res,
            t0,
            time.perf_counter_ns(),
        )
        return res

    async def _aread(file_path: str, offset: int = 0, limit: int = 2000) -> Any:
        norm = _norm(file_path)
        t0 = time.perf_counter_ns()
        res = await _aguard_backend_call(
            lambda: _call_backend_async(
                backend,
                "aread",
                "read",
                _format_read_result,
                norm,
                offset=offset,
                limit=limit,
            )
        )
        res = await _maybe_suggest_similar_async(backend, norm, res)
        _record_backend_read_event(
            backend,
            "read",
            norm,
            {"file_path": norm, "offset": offset, "limit": limit},
            res,
            t0,
            time.perf_counter_ns(),
        )
        return res

    def _write(file_path: str, content: str) -> Any:
        norm = _norm(file_path)
        decision, reason, _sha = _check_backend_write_guard(norm, content)
        if decision == "skip_duplicate":
            return {"ok": True, "path": norm, "skipped_duplicate": True, "reason": reason}
        if decision == "reject_conflict":
            return f"ERROR: {reason}"
        t0 = time.perf_counter_ns()
        res = _guard_backend_call(
            lambda: _format_write_result(backend.write(norm, content))
        )
        _record_backend_write_event(
            backend,
            "write",
            norm,
            {"file_path": norm},
            content,
            res,
            t0,
            time.perf_counter_ns(),
        )
        return res

    async def _awrite(file_path: str, content: str) -> Any:
        norm = _norm(file_path)
        decision, reason, _sha = _check_backend_write_guard(norm, content)
        if decision == "skip_duplicate":
            return {"ok": True, "path": norm, "skipped_duplicate": True, "reason": reason}
        if decision == "reject_conflict":
            return f"ERROR: {reason}"
        t0 = time.perf_counter_ns()
        res = await _aguard_backend_call(
            lambda: _call_backend_async(
                backend, "awrite", "write", _format_write_result, norm, content
            )
        )
        _record_backend_write_event(
            backend,
            "write",
            norm,
            {"file_path": norm},
            content,
            res,
            t0,
            time.perf_counter_ns(),
        )
        return res

    def _edit(
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> Any:
        norm = _norm(file_path)
        t0 = time.perf_counter_ns()
        res = _guard_backend_call(
            lambda: _format_edit_result(
                backend.edit(norm, old_string, new_string, replace_all=replace_all)
            )
        )
        res = _maybe_suggest_similar_sync(backend, norm, res)
        _record_backend_write_event(
            backend,
            "edit",
            norm,
            {"file_path": norm, "replace_all": replace_all},
            new_string,
            res,
            t0,
            time.perf_counter_ns(),
        )
        return res

    async def _aedit(
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> Any:
        norm = _norm(file_path)
        t0 = time.perf_counter_ns()
        res = await _aguard_backend_call(
            lambda: _call_backend_async(
                backend,
                "aedit",
                "edit",
                _format_edit_result,
                norm,
                old_string,
                new_string,
                replace_all=replace_all,
            )
        )
        res = await _maybe_suggest_similar_async(backend, norm, res)
        _record_backend_write_event(
            backend,
            "edit",
            norm,
            {"file_path": norm, "replace_all": replace_all},
            new_string,
            res,
            t0,
            time.perf_counter_ns(),
        )
        return res

    def _grep(
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> Any:
        norm_path = _norm_opt(path)
        t0 = time.perf_counter_ns()
        res = _guard_backend_call(
            lambda: _format_grep_result(
                backend.grep(
                    pattern,
                    path=norm_path,
                    glob=glob,
                    max_count=max_count,
                    ignore_case=ignore_case,
                )
            )
        )
        _record_backend_read_event(
            backend,
            "grep",
            norm_path or "/",
            {"pattern": pattern, "path": norm_path, "glob": glob},
            res,
            t0,
            time.perf_counter_ns(),
        )
        return res

    async def _agrep(
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> Any:
        norm_path = _norm_opt(path)
        t0 = time.perf_counter_ns()
        res = await _aguard_backend_call(
            lambda: _call_backend_async(
                backend,
                "agrep",
                "grep",
                _format_grep_result,
                pattern,
                path=norm_path,
                glob=glob,
                max_count=max_count,
                ignore_case=ignore_case,
            )
        )
        _record_backend_read_event(
            backend,
            "grep",
            norm_path or "/",
            {"pattern": pattern, "path": norm_path, "glob": glob},
            res,
            t0,
            time.perf_counter_ns(),
        )
        return res

    def _glob(pattern: str, path: str | None = None) -> Any:
        norm_path = _norm_opt(path)
        t0 = time.perf_counter_ns()
        res = _guard_backend_call(
            lambda: _format_glob_result(backend.glob(pattern, path=norm_path))
        )
        _record_backend_read_event(
            backend,
            "glob",
            norm_path or "/",
            {"pattern": pattern, "path": norm_path},
            res,
            t0,
            time.perf_counter_ns(),
        )
        return res

    async def _aglob(pattern: str, path: str | None = None) -> Any:
        norm_path = _norm_opt(path)
        t0 = time.perf_counter_ns()
        res = await _aguard_backend_call(
            lambda: _call_backend_async(
                backend, "aglob", "glob", _format_glob_result, pattern, path=norm_path
            )
        )
        _record_backend_read_event(
            backend,
            "glob",
            norm_path or "/",
            {"pattern": pattern, "path": norm_path},
            res,
            t0,
            time.perf_counter_ns(),
        )
        return res

    return [
        StructuredTool(
            name="ls",
            description="List files and directories under a path.",
            args_schema=_LsInput,
            func=_ls,
            coroutine=_als,
        ),
        StructuredTool(
            name="read",
            description="Read file contents with optional line offset and limit.",
            args_schema=_ReadInput,
            func=_read,
            coroutine=_aread,
        ),
        StructuredTool(
            name="write",
            description="Write a file to the backend.",
            args_schema=_WriteInput,
            func=_write,
            coroutine=_awrite,
        ),
        StructuredTool(
            name="edit",
            description="Replace text in an existing file on the backend.",
            args_schema=_EditInput,
            func=_edit,
            coroutine=_aedit,
        ),
        StructuredTool(
            name="grep",
            description="Search file contents by pattern.",
            args_schema=_GrepInput,
            func=_grep,
            coroutine=_agrep,
        ),
        StructuredTool(
            name="glob",
            description="Match file paths using a glob pattern.",
            args_schema=_GlobInput,
            func=_glob,
            coroutine=_aglob,
        ),
    ]


async def _call_backend_async(
    backend: BackendProtocol,
    async_name: str,
    sync_name: str,
    formatter: Callable[[Any], Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    amethod = getattr(backend, async_name, None)
    if callable(amethod):
        return formatter(await amethod(*args, **kwargs))
    smethod = getattr(backend, sync_name)
    return formatter(await asyncio.to_thread(smethod, *args, **kwargs))


def _coerce_domain_tools(
    tools: Sequence[BaseTool | Callable[..., Any]] | None,
    backend: BackendProtocol | None,
) -> tuple[dict[str, Any], list[BaseTool]]:
    """Build both name->callable/tool dispatch map and direct ``BaseTool`` list."""
    dispatch: dict[str, Any] = {}
    direct_tools: dict[str, BaseTool] = {}

    if backend is not None:
        for bt in make_backend_tools(backend):
            dispatch[bt.name] = bt
            direct_tools[bt.name] = bt

    for tool in tools or ():
        if isinstance(tool, BaseTool):
            dispatch[tool.name] = tool
            direct_tools[tool.name] = tool
        elif callable(tool):
            name = getattr(tool, "__name__", tool.__class__.__name__)
            dispatch[name] = tool
            desc = inspect.getdoc(tool) or f"Invoke {name}."
            if inspect.iscoroutinefunction(tool):
                st = StructuredTool.from_function(coroutine=tool, name=name, description=desc)
            else:
                st = StructuredTool.from_function(func=tool, name=name, description=desc)
            direct_tools[name] = st
        else:
            raise TypeError(f"Unsupported tool object: {type(tool)!r}")

    return dispatch, [direct_tools[name] for name in sorted(direct_tools.keys())]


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
            else:
                parts.append(str(block))
        return "\n".join(parts)
    if content is None:
        return ""
    if isinstance(content, Mapping):
        return json.dumps(dict(content), sort_keys=True, ensure_ascii=False)
    return str(content)


def _render_raw_output(value: Any, max_chars: int = _MAX_INLINE_CHARS) -> str:
    if isinstance(value, (bytes, bytearray)):
        text = bytes(value).decode("utf-8", errors="replace")
    elif isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... [truncated]"


def _normalize_single_line(text: str, max_chars: int) -> str:
    collapsed = " ".join(text.split())
    if max_chars <= 0 or not collapsed:
        return ""
    if len(collapsed) <= max_chars:
        return collapsed
    if max_chars <= 3:
        return collapsed[:max_chars]
    return collapsed[: max_chars - 3].rstrip() + "..."


def _build_fold_verified_facts(
    original_goal: str,
    store: HandleStore,
    handle_ids: Sequence[str] | None = None,
    edited_files: Sequence[str] | None = None,
    *,
    max_handles: int = 3,
) -> list[str]:
    """Build factual breadcrumbs so a live LLM keeps context after an Epoch Fold."""
    facts: list[str] = []
    goal_line = _normalize_single_line(original_goal, 134)
    if goal_line:
        facts.append(f"goal: {goal_line}")

    for edit_clue in list(edited_files or ())[-2:]:
        if edit_clue:
            facts.append(edit_clue)

    chosen_digests: list[HandleDigest] = []
    seen_ids: set[str] = set()
    for raw_hid in handle_ids or ():
        hid = normalize_handle_id(raw_hid)
        if hid in seen_ids or not store.has(hid):
            continue
        seen_ids.add(hid)
        chosen_digests.append(store.get_digest(hid))
    if not chosen_digests:
        chosen_digests = store.list_digests()[-max_handles:]
    else:
        chosen_digests = chosen_digests[-max_handles:]

    for digest in chosen_digests:
        hid = digest.handle_id if digest.handle_id.startswith("$") else f"${digest.handle_id}"
        preview = _normalize_single_line(digest.preview, 80)
        facts.append(f"{hid}: {digest.kind}({digest.item_count}) {preview}")
    return facts


def _record_file_edit_clue(
    op: str,
    args: Mapping[str, Any],
    edited_files: list[str],
) -> None:
    op_low = op.lower()
    if op_low not in ("write", "write_file", "edit", "edit_file"):
        return
    fpath = str(args.get("file_path") or args.get("path") or "").strip()
    if not fpath:
        return
    if op_low in ("edit", "edit_file"):
        old_s = _normalize_single_line(str(args.get("old_string") or ""), 24)
        new_s = _normalize_single_line(str(args.get("new_string") or ""), 24)
        clue = (
            f"edited {fpath}: '{old_s}'->'{new_s}'"
            if (old_s or new_s)
            else f"edited {fpath}"
        )
    else:
        clue = f"wrote {fpath}"
    if clue not in edited_files:
        edited_files.append(clue)


def _merge_runnable_config(
    base_config: RunnableConfig | None,
    strata_configurable: dict[str, Any],
) -> RunnableConfig:
    merged: dict[str, Any] = dict(base_config or {})
    if isinstance(merged.get("metadata"), Mapping):
        merged["metadata"] = dict(merged["metadata"])
    if isinstance(merged.get("tags"), (list, tuple)):
        merged["tags"] = list(merged["tags"])
    existing_cfg = dict(merged.get("configurable") or {})
    existing_cfg.update(strata_configurable)
    merged["configurable"] = existing_cfg
    return merged  # type: ignore[return-value]


def create_strata_agent(
    model: BaseChatModel,
    tools: Sequence[BaseTool | Callable[..., Any]] | None = None,
    system_prompt: str = "",
    project_digest: str = "",
    backend: BackendProtocol | None = None,
    handle_store: HandleStore | None = None,
    role_capsules: dict[str, str] | None = None,
    max_turns: int = 40,
    fold_expected_remaining_turns: int = 6,
    include_cache_control: bool = True,
    enable_handles: bool = True,
    enable_eag: bool = True,
    enable_constant_abi: bool = True,
    enable_epoch_folding: bool | str = "auto",
    enable_prefix_subagents: bool = True,
    enable_fast_path: bool = True,
    *,
    max_digest_tokens: int = 120,
    encoding_name: str = "cl100k_base",
    checkpointer: Any = None,
    name: str | None = None,
    inline_threshold_bytes: int = 2048,
    wave_inline_budget_bytes: int = 12288,
    pin_tier2_tail: bool = True,
    pin_initial_human_message: bool = True,
    min_tier2_tokens_for_auto_fold: int = 4500,
    min_turns_between_folds: int = 4,
    keep_tail_on_auto_fold: bool = True,
    fold_cache_hit_weight: float = 0.1,
    fold_write_weight: float = 1.25,
    fold_account_for_tail_shift: bool = False,
    subagent_max_output_tokens: int | None = 640,
    allow_nested_delegation: bool = False,
    max_context_tokens: int | None = 110_000,
    subagent_scheduler_mode: Literal["event_driven", "barrier_wave"] = "event_driven",
    on_dependency_failure: Literal["abort", "continue"] = "abort",
    speculation_mode: Literal["off", "always_on", "adaptive"] = "off",
    speculative_sandbox_tool_factory: Callable[..., dict[str, Any]] | None = None,
    enable_deterministic_synthesis: bool = True,
    output_contract: OutputContract | None = None,
    workspace_root: str | Path | None = None,
) -> CompiledStateGraph:
    """Create a STRATA-ReAct LangGraph agent compatible with ``deepagents``.

    Exposes single-pillar boolean ablation flags so benchmarks can toggle each
    architectural pillar independently with genuine wire-level effect:
    - ``enable_handles``: Symbolic handle offloading vs. inline raw tool output.
    - ``enable_eag``: Concurrent guarded DAG execution vs. serialized unguarded calls.
    - ``enable_constant_abi``: Constant 3-tool ABI vs. eager bound domain schemas.
    - ``enable_epoch_folding``: ``"auto"`` (OFF for GPT-6 prefix-cached models,
      ON otherwise), ``True``, or ``False`` (with emergency ``max_context_tokens``
      ceiling safety).
    - ``enable_prefix_subagents``: Shared Tier-0/1 subagent forks vs. cold-cache prose.
    - ``enable_fast_path``: Direct Turn-1 answer return with zero framing/fold overhead.
    """
    effective_epoch_folding: bool = resolve_epoch_folding_policy(model, enable_epoch_folding)
    effective_ws_root: Path | None = (
        Path(workspace_root)
        if workspace_root is not None
        else (
            Path(backend.root_dir)
            if getattr(backend, "root_dir", None) is not None
            else None
        )
    )
    store = handle_store if handle_store is not None else make_handle_store_for_backend(backend)
    dispatch_tools, direct_tool_list = _coerce_domain_tools(tools, backend)

    kernel_abi = KernelABI(tools=dispatch_tools)

    def _make_eag_executor(
        target_store: HandleStore,
        *,
        evidence_ledger: EvidenceLedger | None = None,
        write_guard: IdempotentWriteGuard | None = None,
    ) -> EAGExecutor:
        return EAGExecutor(
            tools=dispatch_tools,
            handle_store=target_store,
            register_dp_ops=True,
            enable_guards=enable_eag,
            enable_parallel=enable_eag,
            enable_handles=enable_handles,
            max_inline_chars=_MAX_INLINE_CHARS,
            inline_threshold_bytes=inline_threshold_bytes,
            wave_inline_budget_bytes=wave_inline_budget_bytes,
            evidence_ledger=evidence_ledger,
            write_guard=write_guard,
            agent_id="root",
            execution_scope="main",
            root_dir=effective_ws_root,
        )

    eag_executor = _make_eag_executor(store)

    # Store full tool catalog outside user handle numbering so tool outputs start at $h1.
    catalog_store = HandleStore()
    catalog_digest = catalog_store.put(
        kernel_abi.build_full_catalog_payload(),
        kind="json",
        uri="handle://h_tool_catalog",
        label="tool_catalog",
    )

    if enable_constant_abi:
        constitution = (
            f"{DEFAULT_KERNEL_CONSTITUTION}\n\n{system_prompt.strip()}"
            if system_prompt.strip()
            else DEFAULT_KERNEL_CONSTITUTION
        )
        tool_sig_dir = kernel_abi.compile_static_signature_directory(include_constraints=True)
    else:
        constitution = system_prompt.strip() or "You are a helpful tool-using assistant."
        tool_sig_dir = ""

    def _new_context() -> StratifiedContextManager:
        return StratifiedContextManager(
            tool_signature_directory=tool_sig_dir,
            kernel_constitution=constitution,
            shared_project_digest=project_digest,
            encoding_name=encoding_name,
            pin_tier2_tail=pin_tier2_tail,
            pin_initial_human_message=pin_initial_human_message,
            min_tier2_tokens_for_auto_fold=min_tier2_tokens_for_auto_fold,
            min_turns_between_folds=min_turns_between_folds,
            keep_tail_on_auto_fold=keep_tail_on_auto_fold,
            fold_cache_hit_weight=fold_cache_hit_weight,
            fold_write_weight=fold_write_weight,
            fold_account_for_tail_shift=fold_account_for_tail_shift,
            max_context_tokens=max_context_tokens,
        )

    runtime_box: dict[str, Any] = {
        "context": _new_context(),
        "subagent_pool": None,
        "meta": {},
        "original_goal": "",
        "edited_files": [],
    }

    subagent_pool = PrefixCoherentSubagentPool(
        model=model,
        kernel_abi=kernel_abi,
        handle_store=store,
        parent_context=runtime_box["context"],
        eag_executor=eag_executor,
        role_capsules=role_capsules,
        enable_prefix_subagents=enable_prefix_subagents,
        max_digest_tokens=max_digest_tokens,
        enable_handles=enable_handles,
        include_cache_control=include_cache_control,
        raw_tools=None if enable_constant_abi else direct_tool_list,
        pin_tier2_tail=pin_tier2_tail,
        min_tier2_tokens_for_auto_fold=min_tier2_tokens_for_auto_fold,
        min_turns_between_folds=min_turns_between_folds,
        keep_tail_on_auto_fold=keep_tail_on_auto_fold,
        inline_threshold_bytes=inline_threshold_bytes,
        wave_inline_budget_bytes=wave_inline_budget_bytes,
        subagent_max_output_tokens=subagent_max_output_tokens,
        allow_nested_delegation=allow_nested_delegation,
        scheduler_mode=subagent_scheduler_mode,
        on_dependency_failure=on_dependency_failure,
        speculation_mode=speculation_mode,
        workspace_root=effective_ws_root,
        speculative_sandbox_tool_factory=speculative_sandbox_tool_factory,
    )
    runtime_box["subagent_pool"] = subagent_pool

    async def _handle_eag_call(
        nodes: list[dict[str, Any]],
        goal_note: str = "",
        fold_epoch_on_success: bool = False,
        completed_subgoal: str = "",
        *,
        executor: EAGExecutor | None = None,
    ) -> dict[str, Any]:
        plan = parse_eag_plan(
            {
                "nodes": nodes,
                "goal_note": goal_note,
                "fold_epoch_on_success": fold_epoch_on_success,
                "completed_subgoal": completed_subgoal,
            }
        )
        active_exec = executor if executor is not None else eag_executor
        report = await active_exec.execute(plan)
        return {
            "report": report,
            "text": render_eag_observation(report, enable_handles=enable_handles),
            "fold_requested": bool(plan.fold_epoch_on_success and report.tripped_guard is None),
            "completed_subgoal": plan.completed_subgoal,
            "goal_note": plan.goal_note,
        }

    async def _handle_inspect_call(
        handle_id: str,
        query: str = "",
        start: int = 0,
        limit: int = 30,
        *,
        target_store: HandleStore | None = None,
    ) -> str:
        hid = normalize_handle_id(handle_id)
        if hid == _CATALOG_HANDLE_ID:
            return catalog_store.inspect(
                catalog_digest.handle_id,
                query=query or None,
                start=start,
                limit=limit,
            )
        active_store = target_store if target_store is not None else store
        return active_store.inspect(handle_id, query=query or None, start=start, limit=limit)

    async def _handle_delegate_call(
        tasks: list[dict[str, Any]],
        synthesis_mode: str = "handles",
        parent_config: RunnableConfig | None = None,
        *,
        parent_context: StratifiedContextManager | None = None,
        target_store: HandleStore | None = None,
        executor: EAGExecutor | None = None,
    ) -> dict[str, Any]:
        specs = parse_subagent_tasks(tasks)
        envelopes = await subagent_pool.run_wave(
            specs,
            synthesis_mode=synthesis_mode,
            parent_config=parent_config,
            parent_context=parent_context,
            handle_store=target_store,
            eag_executor=executor,
        )
        return {
            "envelopes": envelopes,
            "text": format_wave_envelopes(envelopes, synthesis_mode=synthesis_mode),
        }

    kernel_abi.attach_handlers(
        eag_handler=_handle_eag_call,
        inspect_handler=_handle_inspect_call,
        delegate_handler=_handle_delegate_call,
    )

    if enable_constant_abi:
        bound_model: Any = model.bind_tools(list(kernel_abi.tools))
    elif direct_tool_list:
        bound_model = model.bind_tools(direct_tool_list)
    else:
        bound_model = model

    def _restore_ctx_from_session(
        session: Mapping[str, Any],
        checkpoints: Sequence[EpochCheckpoint],
    ) -> StratifiedContextManager:
        ctx = _new_context()
        for cp in checkpoints:
            ctx.append_checkpoint(cp)
        raw_pinned = session.get("pinned_task_message")
        if raw_pinned is not None:
            restored_pinned = messages_from_dict([raw_pinned])[0]
            if isinstance(restored_pinned, HumanMessage):
                ctx._pinned_task_message = restored_pinned
        raw_t2 = session.get("tier2_messages") or []
        if raw_t2:
            ctx._tier2_messages = list(messages_from_dict(list(raw_t2)))
        ctx._ai_turns_in_epoch = int(session.get("ai_turns_in_epoch") or 0)
        return ctx

    def _fresh_meta(prev_cumulative: int = 0) -> dict[str, Any]:
        return {
            "folds_performed": 0,
            "emergency_folds_performed": 0,
            "fold_events": [],
            "delegation_waves": 0,
            "eag_calls": 0,
            "inspect_calls": 0,
            "direct_tool_calls": 0,
            "consecutive_singleton_eags": 0,
            "fast_path_used": False,
            "deterministic_synthesis_used": False,
            "final_llm_call_elided": False,
            "unresolved_abort_all_guard": False,
            "last_wave_envelopes": [],
            "cumulative_turns_executed": int(prev_cumulative),
            "ablation_flags": {
                "enable_handles": enable_handles,
                "enable_eag": enable_eag,
                "enable_constant_abi": enable_constant_abi,
                "enable_epoch_folding": effective_epoch_folding,
                "enable_epoch_folding_setting": enable_epoch_folding,
                "enable_prefix_subagents": enable_prefix_subagents,
                "enable_fast_path": enable_fast_path,
                "enable_deterministic_synthesis": enable_deterministic_synthesis,
            },
        }

    def _sync_graph_attrs(
        ctx: StratifiedContextManager,
        session_store: HandleStore,
        todo: TodoTracker,
        meta: dict[str, Any],
    ) -> None:
        graph.strata_handle_store = session_store
        graph.strata_context = ctx
        graph.strata_todo_tracker = todo
        graph.strata_trace_meta = meta

    async def _model_node(
        state: StrataAgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        all_msgs = list(state.get("messages") or [])
        session = state.get("_strata_session") or None
        checkpoints = list(state.get("checkpoints") or ())
        state_handles = list(state.get("handles") or ())
        meta: dict[str, Any] = dict(state.get("trace_meta") or {})
        meta["fold_events"] = list(meta.get("fold_events") or ())

        if not session:
            # Fresh invocation: build completely isolated per-run session state.
            ctx = _new_context()
            session_store = _SessionHandleStore(store, rehydrate=state_handles)
            session_ledger = EvidenceLedger()
            last_wave_env_dicts: list[dict[str, Any]] = []
            todo = TodoTracker()
            edited_files: list[str] = []
            original_goal = next(
                (
                    _extract_plain_text(msg.content)
                    for msg in all_msgs
                    if isinstance(msg, HumanMessage)
                ),
                "",
            )
            meta = _fresh_meta(prev_cumulative=0)
            if not enable_fast_path:
                ctx.append_tier2(
                    HumanMessage(
                        content=(
                            "[TASK FRAME] Execute methodically: plan steps before acting, "
                            "verify observations carefully, and track progress explicitly."
                        )
                    )
                )
            for msg in all_msgs:
                ctx.append_tier2(msg)
            synced_count = len(all_msgs)
            turn = 1
        else:
            ctx = _restore_ctx_from_session(session, checkpoints)
            session_store = _SessionHandleStore(store, rehydrate=state_handles)
            raw_ledger = session.get("evidence_ledger")
            session_ledger = (
                EvidenceLedger.from_dict(raw_ledger)
                if isinstance(raw_ledger, Mapping)
                else EvidenceLedger()
            )
            last_wave_env_dicts = [
                dict(e) for e in (session.get("last_wave_envelopes") or ()) if isinstance(e, Mapping)
            ]
            todo = _restore_todo_tracker(session)
            edited_files = [str(x) for x in (session.get("edited_files") or ())]
            original_goal = str(session.get("original_goal") or "")
            synced_prev = int(session.get("synced_message_count") or 0)
            if len(all_msgs) > synced_prev:
                # Checkpointed follow-up user turn on an existing thread_id.
                new_msgs = all_msgs[synced_prev:]
                for msg in new_msgs:
                    ctx.append_tier2(msg)
                if not original_goal:
                    original_goal = next(
                        (
                            _extract_plain_text(msg.content)
                            for msg in new_msgs
                            if isinstance(msg, HumanMessage)
                        ),
                        "",
                    )
                synced_count = len(all_msgs)
                turn = 1
                if not meta:
                    meta = _fresh_meta(prev_cumulative=0)
            else:
                synced_count = len(all_msgs)
                turn = int(state.get("turn_count") or 0) + 1

        breakpoints = ctx.export_physics_breakpoints(
            include_cache_control=include_cache_control
        )
        pinned_prefix_tokens = ctx.tier0_tokens() + ctx.tier1_tokens()
        epoch_id = len(ctx.tier1_checkpoints)
        wire_messages = ctx.build_messages(include_cache_control=include_cache_control)

        call_config = _merge_runnable_config(
            config,
            {
                "strata_agent_id": "root",
                "strata_wave_id": f"root_t{turn}",
                "strata_cache_breakpoints": breakpoints,
                "strata_tier_tag": f"root_epoch_{epoch_id}",
                "strata_turn": turn,
                "strata_pinned_prefix_tokens": pinned_prefix_tokens,
                "strata_epoch_id": epoch_id,
                "strata_enable_handles": enable_handles,
                "strata_enable_eag": enable_eag,
                "strata_enable_constant_abi": enable_constant_abi,
                "strata_enable_epoch_folding": effective_epoch_folding,
                "strata_enable_prefix_subagents": enable_prefix_subagents,
                "strata_enable_fast_path": enable_fast_path,
            },
        )

        response = await bound_model.ainvoke(wire_messages, config=call_config)
        if not isinstance(response, AIMessage):
            response = AIMessage(content=_extract_plain_text(response))

        tool_calls = list(getattr(response, "tool_calls", None) or [])
        if turn == 1 and not tool_calls and enable_fast_path:
            meta["fast_path_used"] = True

        ctx.append_tier2(response)
        meta["turns_executed"] = turn
        meta["cumulative_turns_executed"] = int(meta.get("cumulative_turns_executed", 0)) + 1
        meta["tier0_sha256"] = ctx.tier0_sha256()
        meta["tier1_epochs"] = len(ctx.tier1_checkpoints)
        _sync_graph_attrs(ctx, session_store, todo, meta)

        return {
            "messages": [response],
            "checkpoints": list(ctx.tier1_checkpoints),
            "handles": session_store.list_digests(),
            "progress": todo.summary(),
            "trace_meta": meta,
            "turn_count": turn,
            "_strata_session": _serialize_session(
                ctx,
                todo,
                edited_files,
                original_goal,
                synced_count + 1,
                evidence_ledger=session_ledger,
                last_wave_envelopes=last_wave_env_dicts,
            ),
        }

    async def _tools_node(
        state: StrataAgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        all_msgs = list(state.get("messages") or [])
        session = state.get("_strata_session") or {}
        checkpoints = list(state.get("checkpoints") or ())
        state_handles = list(state.get("handles") or ())
        meta: dict[str, Any] = dict(state.get("trace_meta") or {})
        meta["fold_events"] = list(meta.get("fold_events") or ())

        ctx = _restore_ctx_from_session(session, checkpoints)
        session_store = _SessionHandleStore(store, rehydrate=state_handles)
        raw_ledger = session.get("evidence_ledger")
        session_ledger = (
            EvidenceLedger.from_dict(raw_ledger)
            if isinstance(raw_ledger, Mapping)
            else EvidenceLedger()
        )
        session_write_guard = IdempotentWriteGuard(session_ledger)
        last_wave_env_dicts: list[dict[str, Any]] = [
            dict(e) for e in (session.get("last_wave_envelopes") or ()) if isinstance(e, Mapping)
        ]
        last_wave_env_objs: list[Any] = [
            SubagentContractEnvelope(
                task_id=str(e.get("task_id") or "unknown"),
                status=str(e.get("status") or "failed"),  # type: ignore[arg-type]
                digest=str(e.get("digest") or ""),
                output_handles=[],
                confidence=float(e.get("confidence", 0.0)),
                wall_time_ms=float(e.get("wall_time_ms", 0.0)),
            )
            for e in last_wave_env_dicts
        ]
        local_eag = _make_eag_executor(
            session_store,
            evidence_ledger=session_ledger,
            write_guard=session_write_guard,
        )
        todo = _restore_todo_tracker(session)
        edited_files = [str(x) for x in (session.get("edited_files") or ())]
        original_goal = str(session.get("original_goal") or "")

        last_msg = all_msgs[-1] if all_msgs else None
        tool_calls = list(getattr(last_msg, "tool_calls", None) or [])

        tool_messages: list[BaseMessage] = []
        fold_requested = False
        fold_subgoal = ""
        fold_next = ""

        # Auto-fold stale Tier-2 history before appending fresh tool observations
        # so the model always reads its newest ToolMessage before it is folded,
        # while keeping the in-flight AIMessage paired with its ToolMessage(s).
        will_force_fold = enable_constant_abi and any(
            str(tc.get("name") or "") == "execute_eag"
            and isinstance(tc.get("args"), Mapping)
            and bool(tc["args"].get("fold_epoch_on_success", False))
            for tc in tool_calls
        )
        if not will_force_fold and len(ctx.tier2_messages) >= 1:
            inflight_ai: BaseMessage | None = None
            inflight_toks = 0
            if (
                ctx._tier2_messages
                and isinstance(ctx._tier2_messages[-1], AIMessage)
                and ctx._tier2_messages[-1].tool_calls
            ):
                inflight_ai = ctx._tier2_messages.pop()
                inflight_toks = count_tokens(_serialize_message(inflight_ai), encoding_name)
            is_emergency = ctx.needs_emergency_context_fold(
                inflight_extra_tokens=inflight_toks
            )
            should_attempt_auto = (
                effective_epoch_folding and len(ctx.tier2_messages) >= 2
            ) or (is_emergency and len(ctx.tier2_messages) >= 1)
            if should_attempt_auto:
                prior_subgoal = (
                    todo.completed_subgoals[-1] if todo.completed_subgoals else ""
                )
                prior_next = todo.current_goal
                inspect_fn = getattr(ctx, "inspect_fold_accounting", None)
                if callable(inspect_fn):
                    acct = dict(inspect_fn(inflight_extra_tokens=inflight_toks))
                else:
                    t2_before = ctx.tier2_tokens()
                    acct = {
                        "tier2_tokens_before": t2_before,
                        "droppable_tokens": t2_before,
                        "retained_tail_tokens": 0,
                        "shifted_tokens": inflight_toks,
                        "prior_tier1_tokens": ctx.tier1_tokens(),
                    }
                extracted_auto_handles = ctx.extract_handle_ids_from_tier2()
                auto_facts = _build_fold_verified_facts(
                    original_goal,
                    session_store,
                    extracted_auto_handles,
                    edited_files,
                )
                cp_auto = ctx.maybe_fold_epoch(
                    completed_subgoal=prior_subgoal,
                    verified_facts=auto_facts or None,
                    active_handles=extracted_auto_handles or None,
                    next_objective=prior_next,
                    force=is_emergency,
                    expected_remaining_turns=fold_expected_remaining_turns,
                    inflight_extra_tokens=inflight_toks,
                )
                if inflight_ai is not None:
                    if cp_auto is not None:
                        # Strip signed thinking blocks across fold prefix mutations so
                        # Anthropic API never rejects mismatched tool/prefix signatures.
                        ctx.append_tier2(strip_bound_reasoning_blocks(inflight_ai))
                    else:
                        # Restore without calling append_tier2 to avoid double-counting AI turns.
                        ctx._tier2_messages.append(inflight_ai)
                if cp_auto is not None:
                    meta["folds_performed"] = int(meta.get("folds_performed", 0)) + 1
                    if is_emergency:
                        meta["emergency_folds_performed"] = (
                            int(meta.get("emergency_folds_performed", 0)) + 1
                        )
                    meta["last_fold_epoch_id"] = cp_auto.epoch_id
                    ev_entry: dict[str, Any] = {
                        "epoch_id": cp_auto.epoch_id,
                        "turn": int(state.get("turn_count") or 0),
                        "forced": bool(is_emergency),
                        "tier2_tokens_before": int(acct["tier2_tokens_before"]),
                        "dropped_tokens": int(acct["droppable_tokens"]),
                        "retained_tail_tokens": int(acct["retained_tail_tokens"]),
                        "shifted_tokens": int(acct["shifted_tokens"]),
                        "prior_tier1_tokens": int(acct["prior_tier1_tokens"]),
                        "checkpoint_tokens": count_tokens(
                            cp_auto.render_immutable_block(), encoding_name
                        ),
                    }
                    if is_emergency:
                        ev_entry["emergency_ceiling"] = True
                    meta["fold_events"].append(ev_entry)
            elif inflight_ai is not None:
                ctx._tier2_messages.append(inflight_ai)

        for tc_idx, tc in enumerate(tool_calls):
            tc_name = str(tc.get("name") or "")
            tc_id = str(tc.get("id") or f"call_{state.get('turn_count', 1)}_{tc_idx}")
            raw_args = tc.get("args") or {}
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}
                    obs = f"ERROR: invalid JSON arguments for {tc_name!r}: {raw_args[:120]}"
                    tm = ToolMessage(content=obs, name=tc_name, tool_call_id=tc_id)
                    tool_messages.append(tm)
                    ctx.append_tier2(tm)
                    continue
            else:
                args = dict(raw_args)

            if enable_constant_abi and tc_name == "execute_eag":
                meta["eag_calls"] = int(meta.get("eag_calls", 0)) + 1
                node_dicts = list(args.get("nodes") or [])
                b_tok = _ACTIVE_BACKEND_CTX.set(
                    {
                        "ledger": session_ledger,
                        "write_guard": session_write_guard,
                        "agent_id": "root",
                        "scope": "main",
                        "root_dir": effective_ws_root,
                        "in_eag": True,
                    }
                )
                try:
                    todo.record(
                        goal_note=str(args.get("goal_note") or ""),
                        completed_subgoal=str(args.get("completed_subgoal") or ""),
                    )
                    res = await _handle_eag_call(
                        nodes=node_dicts,
                        goal_note=str(args.get("goal_note") or ""),
                        fold_epoch_on_success=bool(args.get("fold_epoch_on_success", False)),
                        completed_subgoal=str(args.get("completed_subgoal") or ""),
                        executor=local_eag,
                    )
                    obs = res["text"]
                    report = res.get("report")
                    tripped = getattr(report, "tripped_guard", None)
                    if isinstance(tripped, Mapping) and tripped.get("on_fail") == "abort_all":
                        meta["unresolved_abort_all_guard"] = True
                    elif tripped is None:
                        meta["unresolved_abort_all_guard"] = False
                    completed_ids = set(getattr(report, "completed_nodes", {}).keys())
                    for nd in node_dicts:
                        if isinstance(nd, Mapping):
                            nid = str(nd.get("node_id") or nd.get("id") or "")
                            if not completed_ids or nid in completed_ids:
                                op_name = str(nd.get("op") or nd.get("tool") or nd.get("action") or "")
                                nd_args = nd.get("args") if isinstance(nd.get("args"), Mapping) else {}
                                _record_file_edit_clue(op_name, nd_args, edited_files)
                    if len(node_dicts) == 1:
                        meta["consecutive_singleton_eags"] = (
                            int(meta.get("consecutive_singleton_eags", 0)) + 1
                        )
                        if meta["consecutive_singleton_eags"] >= 2:
                            obs = (
                                f"{obs}\n[BATCH HINT: Batch remaining independent reads/"
                                "searches/checks into ONE multi-node execute_eag call "
                                "instead of 1 node per turn.]"
                            )
                    elif len(node_dicts) >= 2:
                        meta["consecutive_singleton_eags"] = 0
                    if res["fold_requested"]:
                        fold_requested = True
                        if res["completed_subgoal"]:
                            fold_subgoal = res["completed_subgoal"]
                        if res["goal_note"]:
                            fold_next = res["goal_note"]
                except Exception as exc:
                    obs = f"ERROR: execute_eag failed: {type(exc).__name__}: {exc}"
                finally:
                    _ACTIVE_BACKEND_CTX.reset(b_tok)
            elif enable_constant_abi and tc_name == "inspect_handle":
                meta["inspect_calls"] = int(meta.get("inspect_calls", 0)) + 1
                try:
                    obs = await _handle_inspect_call(
                        handle_id=str(args["handle_id"]),
                        query=str(args.get("query") or ""),
                        start=int(args.get("start", 0)),
                        limit=int(args.get("limit", 30)),
                        target_store=session_store,
                    )
                except Exception as exc:
                    obs = f"ERROR: inspect_handle failed: {type(exc).__name__}: {exc}"
            elif enable_constant_abi and tc_name == "delegate_wave":
                meta["delegation_waves"] = int(meta.get("delegation_waves", 0)) + 1
                b_tok = _ACTIVE_BACKEND_CTX.set(
                    {
                        "ledger": session_ledger,
                        "write_guard": session_write_guard,
                        "agent_id": "root",
                        "scope": "main",
                        "root_dir": effective_ws_root,
                        "in_eag": True,
                    }
                )
                try:
                    res = await _handle_delegate_call(
                        tasks=list(args.get("tasks") or []),
                        synthesis_mode=str(args.get("synthesis_mode") or "handles"),
                        parent_config=config,
                        parent_context=ctx,
                        target_store=session_store,
                        executor=local_eag,
                    )
                    obs = res["text"]
                    envelopes = list(res.get("envelopes") or ())
                    last_wave_env_objs = envelopes
                    last_wave_env_dicts = [
                        {
                            "task_id": env.task_id,
                            "status": env.status,
                            "digest": env.digest,
                            "confidence": float(env.confidence),
                            "wall_time_ms": float(env.wall_time_ms),
                            "output_handles": [hd.handle_id for hd in env.output_handles],
                        }
                        for env in envelopes
                    ]
                    meta["last_wave_envelopes"] = list(last_wave_env_dicts)
                    meta["wave_telemetry"] = list(
                        getattr(subagent_pool, "last_wave_telemetry", ()) or ()
                    )
                    meta["speculation_stats"] = dict(
                        getattr(subagent_pool, "last_speculation_stats", {}) or {}
                    )
                except Exception as exc:
                    obs = f"ERROR: delegate_wave failed: {type(exc).__name__}: {exc}"
                finally:
                    _ACTIVE_BACKEND_CTX.reset(b_tok)
            elif tc_name in dispatch_tools:
                meta["direct_tool_calls"] = int(meta.get("direct_tool_calls", 0)) + 1
                b_tok = _ACTIVE_BACKEND_CTX.set(
                    {
                        "ledger": session_ledger,
                        "write_guard": session_write_guard,
                        "agent_id": "root",
                        "scope": "main",
                        "root_dir": effective_ws_root,
                        "in_eag": False,
                    }
                )
                try:
                    raw_out = await local_eag._invoke_tool(tc_name, args)
                    _record_file_edit_clue(tc_name, args, edited_files)
                    if enable_handles:
                        digest = session_store.put(raw_out, label=tc_name)
                        obs = digest.to_compact_prompt()
                    else:
                        obs = _render_raw_output(raw_out)
                except Exception as exc:
                    obs = f"ERROR: tool {tc_name!r} failed: {type(exc).__name__}: {exc}"
                finally:
                    _ACTIVE_BACKEND_CTX.reset(b_tok)
            else:
                obs = f"ERROR: unknown tool {tc_name!r}"

            tm = ToolMessage(content=obs, name=tc_name, tool_call_id=tc_id)
            tool_messages.append(tm)
            ctx.append_tier2(tm)

        if effective_epoch_folding and fold_requested:
            subgoal = fold_subgoal or (
                todo.completed_subgoals[-1] if todo.completed_subgoals else ""
            )
            nxt = fold_next or todo.current_goal
            tier2_before_force = ctx.tier2_tokens()
            prior_tier1_force = ctx.tier1_tokens()
            extracted_handles = ctx.extract_handle_ids_from_tier2()
            fold_facts = _build_fold_verified_facts(
                original_goal,
                session_store,
                extracted_handles,
                edited_files,
            )
            cp = ctx.maybe_fold_epoch(
                completed_subgoal=subgoal,
                verified_facts=fold_facts or None,
                active_handles=extracted_handles or None,
                next_objective=nxt,
                force=True,
                expected_remaining_turns=fold_expected_remaining_turns,
                inflight_extra_tokens=0,
            )
            if cp is not None:
                meta["folds_performed"] = int(meta.get("folds_performed", 0)) + 1
                meta["last_fold_epoch_id"] = cp.epoch_id
                meta["fold_events"].append(
                    {
                        "epoch_id": cp.epoch_id,
                        "turn": int(state.get("turn_count") or 0),
                        "forced": True,
                        "tier2_tokens_before": int(tier2_before_force),
                        "dropped_tokens": int(tier2_before_force),
                        "retained_tail_tokens": 0,
                        "shifted_tokens": 0,
                        "prior_tier1_tokens": int(prior_tier1_force),
                        "checkpoint_tokens": count_tokens(
                            cp.render_immutable_block(), encoding_name
                        ),
                    }
                )

        # Feature #6: Deterministic Final Root LLM Call Elision when OutputContract binds cleanly.
        if enable_deterministic_synthesis and not fold_requested:
            if output_contract is not None:
                commit_res = output_contract.try_bind_and_render(
                    session_store,
                    session_ledger,
                    last_wave_env_objs,
                    user_prompt=original_goal,
                )
                if commit_res.committed:
                    synth_msg = AIMessage(
                        content=commit_res.rendered_text,
                        additional_kwargs={
                            "strata_deterministic_synthesis": True,
                            "provenance": commit_res.provenance,
                        },
                    )
                    tool_messages.append(synth_msg)
                    ctx.append_tier2(synth_msg)
                    meta["deterministic_synthesis_used"] = True
                    meta["final_llm_call_elided"] = True
                    meta["deterministic_synthesis_provenance"] = commit_res.provenance
                else:
                    meta["deterministic_synthesis_fallback_reason"] = commit_res.fallback_reason
            elif is_narrative_prompt(original_goal):
                meta["deterministic_synthesis_fallback_reason"] = (
                    "narrative_prompt_requires_root_llm"
                )
            else:
                _ = infer_prompt_output_contract(original_goal)
                meta["deterministic_synthesis_fallback_reason"] = "no_explicit_output_contract"

        meta["tier1_epochs"] = len(ctx.tier1_checkpoints)
        _sync_graph_attrs(ctx, session_store, todo, meta)

        return {
            "messages": tool_messages,
            "checkpoints": list(ctx.tier1_checkpoints),
            "handles": session_store.list_digests(),
            "progress": todo.summary(),
            "trace_meta": meta,
            "_strata_session": _serialize_session(
                ctx,
                todo,
                edited_files,
                original_goal,
                len(all_msgs) + len(tool_messages),
                evidence_ledger=session_ledger,
                last_wave_envelopes=last_wave_env_dicts,
            ),
        }

    def _route_after_model(state: StrataAgentState) -> str:
        messages = state.get("messages") or []
        last_msg = messages[-1] if messages else None
        tool_calls = list(getattr(last_msg, "tool_calls", None) or [])
        turn = int(state.get("turn_count") or 0)
        if not tool_calls or turn >= max_turns:
            return END
        return "tools"

    def _route_after_tools(state: StrataAgentState) -> str:
        messages = state.get("messages") or []
        last_msg = messages[-1] if messages else None
        if isinstance(last_msg, AIMessage):
            return END
        return "model"

    def _model_node_sync(
        state: StrataAgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        return asyncio.run(_model_node(state, config))

    def _tools_node_sync(
        state: StrataAgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        return asyncio.run(_tools_node(state, config))

    workflow = StateGraph(StrataAgentState)
    workflow.add_node("model", RunnableLambda(_model_node_sync, afunc=_model_node))
    workflow.add_node("tools", RunnableLambda(_tools_node_sync, afunc=_tools_node))
    workflow.set_entry_point("model")
    workflow.add_conditional_edges("model", _route_after_model, {"tools": "tools", END: END})
    workflow.add_conditional_edges("tools", _route_after_tools, {"model": "model", END: END})

    graph = workflow.compile(checkpointer=checkpointer, name=name)

    # Attach live runtime inspection hooks directly onto the compiled graph.
    graph.strata_handle_store = store
    graph.strata_catalog_store = catalog_store
    graph.strata_context = runtime_box["context"]
    graph.strata_abi = kernel_abi
    graph.strata_eag_executor = eag_executor
    graph.strata_subagent_pool = subagent_pool
    graph.strata_todo_tracker = kernel_abi.todo_tracker
    graph.strata_trace_meta = runtime_box["meta"]
    graph.strata_ablation_flags = {
        "enable_handles": enable_handles,
        "enable_eag": enable_eag,
        "enable_constant_abi": enable_constant_abi,
        "enable_epoch_folding": effective_epoch_folding,
        "enable_epoch_folding_setting": enable_epoch_folding,
        "enable_prefix_subagents": enable_prefix_subagents,
        "enable_fast_path": enable_fast_path,
        "enable_deterministic_synthesis": enable_deterministic_synthesis,
    }
    return graph


__all__ = [
    "StrataAgentState",
    "create_strata_agent",
    "make_backend_tools",
    "make_handle_store_for_backend",
]
