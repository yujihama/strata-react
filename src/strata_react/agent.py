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
import contextvars
import inspect
import json
from pathlib import PurePosixPath
import re
from typing import Annotated, Any, Literal, TypedDict

from deepagents.backends.protocol import BackendProtocol
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from strata_react.abi import KernelABI
from strata_react.eag import EAGExecutor
from strata_react.epochs import (
    DEFAULT_KERNEL_CONSTITUTION,
    StratifiedContextManager,
    _serialize_message,
    count_tokens,
    resolve_epoch_folding_policy,
    strip_bound_reasoning_blocks,
)
from strata_react.handles import HandleStore, looks_like_error, normalize_handle_id
from strata_react.swarm_runtime import (
    PrefixCoherentSubagentPool,
    format_wave_envelopes,
    parse_eag_plan,
    parse_subagent_tasks,
    render_eag_observation,
)
from strata_react.transactional import CommitLedger, CommitResult, TransactionalOverlayBackend
from strata_react.types import EpochCheckpoint, HandleDigest, OutputContract

_MAX_INLINE_CHARS = 100_000
_CATALOG_HANDLE_ID = "h_tool_catalog"


class StrataAgentState(TypedDict, total=False):
    """LangGraph state emitted by ``create_strata_agent``."""

    messages: Annotated[list[AnyMessage], add_messages]
    checkpoints: list[EpochCheckpoint]
    handles: list[HandleDigest]
    progress: str
    trace_meta: dict[str, Any]
    turn_count: int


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


def make_backend_tools(backend: BackendProtocol) -> list[StructuredTool]:
    """Wrap ``deepagents`` ``BackendProtocol`` methods as ``StructuredTool``s."""
    virtual_mode = bool(getattr(backend, "virtual_mode", False))

    def _norm(path: str) -> str:
        return _normalize_backend_path(path, virtual_mode=virtual_mode)

    def _norm_opt(path: str | None) -> str | None:
        return _norm(path) if path is not None else None

    def _ls(path: str = "/") -> Any:
        norm = _norm(path)
        return _guard_backend_call(lambda: _format_ls_result(backend.ls(norm)))

    async def _als(path: str = "/") -> Any:
        norm = _norm(path)
        return await _aguard_backend_call(
            lambda: _call_backend_async(backend, "als", "ls", _format_ls_result, norm)
        )

    def _read(file_path: str, offset: int = 0, limit: int = 2000) -> Any:
        norm = _norm(file_path)
        res = _guard_backend_call(
            lambda: _format_read_result(backend.read(norm, offset=offset, limit=limit))
        )
        return _maybe_suggest_similar_sync(backend, norm, res)

    async def _aread(file_path: str, offset: int = 0, limit: int = 2000) -> Any:
        norm = _norm(file_path)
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
        return await _maybe_suggest_similar_async(backend, norm, res)

    def _write(file_path: str, content: str) -> Any:
        norm = _norm(file_path)
        return _guard_backend_call(
            lambda: _format_write_result(backend.write(norm, content))
        )

    async def _awrite(file_path: str, content: str) -> Any:
        norm = _norm(file_path)
        return await _aguard_backend_call(
            lambda: _call_backend_async(
                backend, "awrite", "write", _format_write_result, norm, content
            )
        )

    def _edit(
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> Any:
        norm = _norm(file_path)
        res = _guard_backend_call(
            lambda: _format_edit_result(
                backend.edit(norm, old_string, new_string, replace_all=replace_all)
            )
        )
        return _maybe_suggest_similar_sync(backend, norm, res)

    async def _aedit(
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> Any:
        norm = _norm(file_path)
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
        return await _maybe_suggest_similar_async(backend, norm, res)

    def _grep(
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> Any:
        norm_path = _norm_opt(path)
        return _guard_backend_call(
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

    async def _agrep(
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> Any:
        norm_path = _norm_opt(path)
        return await _aguard_backend_call(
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

    def _glob(pattern: str, path: str | None = None) -> Any:
        norm_path = _norm_opt(path)
        return _guard_backend_call(
            lambda: _format_glob_result(backend.glob(pattern, path=norm_path))
        )

    async def _aglob(pattern: str, path: str | None = None) -> Any:
        norm_path = _norm_opt(path)
        return await _aguard_backend_call(
            lambda: _call_backend_async(
                backend, "aglob", "glob", _format_glob_result, pattern, path=norm_path
            )
        )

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


class _ContextVarBackendProxy(BackendProtocol):
    """Routes BackendProtocol calls to the task-local active CoW overlay when set."""

    def __init__(
        self,
        base: BackendProtocol,
        active_var: contextvars.ContextVar[TransactionalOverlayBackend | None],
    ) -> None:
        self._base = base
        self._active_var = active_var
        self.virtual_mode = bool(getattr(base, "virtual_mode", True))

    def _cur(self) -> BackendProtocol:
        ov = self._active_var.get()
        return ov if ov is not None else self._base

    def ls(self, path: str = "/") -> Any:
        return self._cur().ls(path)

    async def als(self, path: str = "/") -> Any:
        t = self._cur()
        return await t.als(path) if callable(getattr(t, "als", None)) else await asyncio.to_thread(t.ls, path)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> Any:
        return self._cur().read(file_path, offset=offset, limit=limit)

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> Any:
        t = self._cur()
        return (
            await t.aread(file_path, offset=offset, limit=limit)
            if callable(getattr(t, "aread", None))
            else await asyncio.to_thread(t.read, file_path, offset=offset, limit=limit)
        )

    def write(self, file_path: str, content: str) -> Any:
        return self._cur().write(file_path, content)

    async def awrite(self, file_path: str, content: str) -> Any:
        t = self._cur()
        return (
            await t.awrite(file_path, content)
            if callable(getattr(t, "awrite", None))
            else await asyncio.to_thread(t.write, file_path, content)
        )

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> Any:
        return self._cur().edit(file_path, old_string, new_string, replace_all=replace_all)

    async def aedit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> Any:
        t = self._cur()
        return (
            await t.aedit(file_path, old_string, new_string, replace_all=replace_all)
            if callable(getattr(t, "aedit", None))
            else await asyncio.to_thread(t.edit, file_path, old_string, new_string, replace_all=replace_all)
        )

    def delete(self, file_path: str) -> Any:
        return self._cur().delete(file_path)

    async def adelete(self, file_path: str) -> Any:
        t = self._cur()
        return (
            await t.adelete(file_path)
            if callable(getattr(t, "adelete", None))
            else await asyncio.to_thread(t.delete, file_path)
        )

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> Any:
        return self._cur().grep(pattern, path=path, glob=glob, max_count=max_count, ignore_case=ignore_case)

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> Any:
        t = self._cur()
        return (
            await t.agrep(pattern, path=path, glob=glob, max_count=max_count, ignore_case=ignore_case)
            if callable(getattr(t, "agrep", None))
            else await asyncio.to_thread(
                t.grep, pattern, path=path, glob=glob, max_count=max_count, ignore_case=ignore_case
            )
        )

    def glob(self, pattern: str, path: str | None = None) -> Any:
        return self._cur().glob(pattern, path=path)

    async def aglob(self, pattern: str, path: str | None = None) -> Any:
        t = self._cur()
        return (
            await t.aglob(pattern, path=path)
            if callable(getattr(t, "aglob", None))
            else await asyncio.to_thread(t.glob, pattern, path=path)
        )

    def upload_files(self, files: list[tuple[str, bytes]]) -> Any:
        return self._cur().upload_files(files)

    def download_files(self, paths: list[str]) -> Any:
        return self._cur().download_files(paths)


class _ScopedSubagentOverlay:
    """Binds a forked CoW overlay into the subagent task ContextVar and resets on settle."""

    def __init__(
        self,
        overlay: TransactionalOverlayBackend,
        active_var: contextvars.ContextVar[TransactionalOverlayBackend | None],
        token: contextvars.Token[TransactionalOverlayBackend | None],
    ) -> None:
        self._overlay = overlay
        self._active_var = active_var
        self._token = token
        self._settled = False

    def _reset(self) -> None:
        if not self._settled:
            self._settled = True
            try:
                self._active_var.reset(self._token)
            except ValueError:
                # Commit/rollback may be invoked from the coordinator task after child exits.
                pass

    def commit(self) -> CommitResult:
        res = self._overlay.commit()
        self._reset()
        return res

    def rollback(self) -> list[str]:
        res = self._overlay.rollback()
        self._reset()
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self._overlay, name)


_VERIFY_FAIL_MARKER_RE = re.compile(r"(?:TEST_STATUS=FAIL|VERIFY=FAIL|ERROR:|\bFAIL\b|\bFAILED\b)")


def _normalize_contract_path(path: str) -> str:
    cleaned = str(path).strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _evaluate_output_contract(
    contract: OutputContract,
    store: HandleStore,
) -> tuple[bool, str | None, str]:
    """Verify provenance, post-mutation verification pass, extractors, and render template."""
    read_paths = {_normalize_contract_path(p) for p in store.verified_paths_read()}
    for req_path in contract.required_paths_read:
        norm = _normalize_contract_path(req_path)
        if norm not in read_paths:
            return False, None, f"missing_required_read:{norm}"

    if contract.require_verification_pass:
        entries = list(store.provenance_entries)
        last_mut_seq = max(
            (
                int(e["seq"])
                for e in entries
                if e.get("is_mutation") and e.get("status") == "ok"
            ),
            default=-1,
        )
        prefixes = tuple(p.lower() for p in contract.verification_op_prefixes)
        post_verifies = [
            e
            for e in entries
            if int(e["seq"]) > last_mut_seq
            and (
                bool(e.get("is_verification"))
                or any(str(e.get("op", "")).lower().startswith(pref) for pref in prefixes)
            )
        ]
        if not post_verifies:
            return False, None, "missing_post_mutation_verification"
        for ve in post_verifies:
            if ve.get("status") != "ok":
                return False, None, f"verification_status_not_ok:{ve.get('op')}"
            hid = str(ve.get("handle_id") or "")
            if hid and store.has(hid):
                raw_txt = _render_raw_output(store.get_raw(hid), max_chars=20_000)
                if _VERIFY_FAIL_MARKER_RE.search(raw_txt):
                    return False, None, f"verification_output_failed:{ve.get('op')}"
                digest = store.get_digest(hid)
                if _VERIFY_FAIL_MARKER_RE.search(digest.preview):
                    return False, None, f"verification_digest_failed:{ve.get('op')}"

    resolved_vars: dict[str, Any] = {}
    for var_name, extractor in contract.extractors.items():
        try:
            if callable(extractor):
                val = extractor(store)
            elif isinstance(extractor, str):
                s = extractor.strip()
                if s.startswith("$"):
                    val, resolved_ref = store.resolve_ref_value(s)
                    if resolved_ref is None:
                        return False, None, f"unresolved_extractor:{var_name}"
                elif store.has(s):
                    val = store.get_raw(s)
                else:
                    return False, None, f"missing_handle_extractor:{var_name}"
            else:
                val = extractor
        except Exception as exc:
            return False, None, f"extractor_error:{var_name}:{type(exc).__name__}"
        if val is None or looks_like_error(val):
            return False, None, f"invalid_extractor_value:{var_name}"
        resolved_vars[var_name] = val

    try:
        rendered = store.dp_render_template(
            contract.template,
            vars=resolved_vars,
            strict=True,
        )
    except Exception as exc:
        return False, None, f"template_error:{type(exc).__name__}"
    if not rendered.get("grounded") or rendered.get("missing"):
        return False, None, f"template_ungrounded:{rendered.get('missing')}"
    return True, str(rendered.get("text", "")), "ok"


def _infer_model_name(model: Any) -> str | None:
    for attr in ("model_name", "model"):
        val = getattr(model, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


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
    enable_epoch_folding: bool | Literal["auto"] = "auto",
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
    fold_account_for_tail_shift: bool = True,
    subagent_max_output_tokens: int | None = 640,
    allow_nested_delegation: bool = False,
    enable_continuous_dag: bool = True,
    short_circuit_on_failure: bool = True,
    max_concurrency: int | None = None,
    priority_policy: Literal["critical_path", "out_degree", "depth", "fifo"] = "critical_path",
    role_models: Mapping[str, BaseChatModel] | None = None,
    role_model_names: Mapping[str, str] | None = None,
    prompt_cache_key_prefix: str | None = None,
    enable_one_turn_leaf_commit: bool = True,
    use_structured_checkpoints: bool = True,
    enable_adaptive_horizon: bool = False,
    max_checkpoint_tokens: int = 90,
    fold_safety_margin_ratio: float = 0.15,
    fold_min_safety_margin_tokens: float = 120.0,
    provider_or_model: str | None = None,
    breakpoint_pinned_tier1: bool = True,
    enable_transactions: bool = True,
    commit_ledger: CommitLedger | None = None,
    cascade_strong_model: BaseChatModel | None = None,
    cascade_strong_model_name: str | None = None,
    cascade_cost_ratio_min: float = 5.0,
    slack_spec_policy: Any | None = None,
    deduplicate_identical_mutations: bool = True,
    suppress_fold_on_verify_pass: bool = True,
    output_contract: OutputContract | None = None,
    max_context_tokens: int | None = 110_000,
) -> CompiledStateGraph:
    """Create a STRATA-ReAct LangGraph agent compatible with ``deepagents``.

    Exposes single-pillar boolean ablation flags so benchmarks can toggle each
    architectural pillar independently with genuine wire-level effect:
    - ``enable_handles``: Symbolic handle offloading vs. inline raw tool output.
    - ``enable_eag``: Concurrent guarded DAG execution vs. serialized unguarded calls.
    - ``enable_constant_abi``: Constant 3-tool ABI vs. eager bound domain schemas.
    - ``enable_epoch_folding``: Append-only Tier-1 epoch folding vs. monotonic Tier 2.
      ``"auto"`` turns it off for GPT-6.1 Terra and GPT-6 Luna, except that history is
      still folded once the context reaches ``max_context_tokens`` (``None`` disables this
      limit). ``True`` and ``False`` are unconditional.
    - ``enable_prefix_subagents``: Shared Tier-0/1 subagent forks vs. cold-cache prose.
    - ``enable_fast_path``: Direct Turn-1 answer return with zero framing/fold overhead.
    """
    store = handle_store if handle_store is not None else make_handle_store_for_backend(backend)
    tx_active_enabled = bool(enable_transactions and backend is not None)
    shared_ledger = commit_ledger if commit_ledger is not None else CommitLedger()
    active_overlay_var: contextvars.ContextVar[TransactionalOverlayBackend | None] = (
        contextvars.ContextVar("strata_active_cow_overlay", default=None)
    )
    tx_stack_var: contextvars.ContextVar[
        tuple[tuple[TransactionalOverlayBackend, contextvars.Token[TransactionalOverlayBackend | None]], ...]
    ] = contextvars.ContextVar("strata_cow_tx_stack", default=())

    effective_backend: BackendProtocol | None = (
        _ContextVarBackendProxy(backend, active_overlay_var)
        if tx_active_enabled and backend is not None
        else backend
    )
    dispatch_tools, direct_tool_list = _coerce_domain_tools(tools, effective_backend)

    def _on_tx_begin(plan: Any) -> None:
        if not tx_active_enabled or backend is None:
            return
        parent_target = active_overlay_var.get() or backend
        note = str(getattr(plan, "goal_note", "") or "wave")[:24]
        wave_ov = TransactionalOverlayBackend(
            parent_target,
            ledger=shared_ledger,
            label=f"eag:{note}",
        )
        tok = active_overlay_var.set(wave_ov)
        tx_stack_var.set((*tx_stack_var.get(), (wave_ov, tok)))

    def _pop_tx() -> TransactionalOverlayBackend | None:
        stack = tx_stack_var.get()
        if not stack:
            return None
        wave_ov, tok = stack[-1]
        tx_stack_var.set(stack[:-1])
        try:
            active_overlay_var.reset(tok)
        except ValueError:
            pass
        return wave_ov

    def _on_tx_commit(plan: Any, report: Any) -> None:
        wave_ov = _pop_tx()
        if wave_ov is None:
            return
        cres = wave_ov.commit()
        object.__setattr__(report, "_tx_commit_result", cres)
        if not cres.ok:
            wave_ov.rollback()
            if report.tripped_guard is None:
                first = cres.conflicts[0] if cres.conflicts else None
                report.tripped_guard = {
                    "node_id": first.path if first is not None else "commit",
                    "guard": first.reason if first is not None else "commit_error",
                    "on_fail": "abort_all",
                    "reason": cres.error or "Overlay commit conflict",
                    "preview": "",
                }

    def _on_tx_rollback(plan: Any, _info: Any) -> None:
        wave_ov = _pop_tx()
        if wave_ov is not None:
            wave_ov.rollback()

    def _subagent_overlay_factory(task_id: str) -> Any:
        assert backend is not None
        parent_target = active_overlay_var.get() or backend
        ov = TransactionalOverlayBackend(
            parent_target,
            ledger=shared_ledger,
            label=f"sub:{task_id}",
        )
        tok = active_overlay_var.set(ov)
        return _ScopedSubagentOverlay(ov, active_overlay_var, tok)

    kernel_abi = KernelABI(tools=dispatch_tools)
    eag_executor = EAGExecutor(
        tools=dispatch_tools,
        handle_store=store,
        register_dp_ops=True,
        enable_guards=enable_eag,
        enable_parallel=enable_eag,
        enable_handles=enable_handles,
        max_inline_chars=_MAX_INLINE_CHARS,
        inline_threshold_bytes=inline_threshold_bytes,
        wave_inline_budget_bytes=wave_inline_budget_bytes,
        enable_transactions=tx_active_enabled,
        on_tx_begin=_on_tx_begin if tx_active_enabled else None,
        on_tx_commit=_on_tx_commit if tx_active_enabled else None,
        on_tx_rollback=_on_tx_rollback if tx_active_enabled else None,
        deduplicate_identical_mutations=deduplicate_identical_mutations,
    )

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

    eff_provider_or_model = provider_or_model or _infer_model_name(model)
    if max_context_tokens is not None and max_context_tokens <= 0:
        raise ValueError("max_context_tokens must be > 0 or None")
    epoch_folding_setting = enable_epoch_folding
    enable_epoch_folding = resolve_epoch_folding_policy(eff_provider_or_model, epoch_folding_setting)
    # Only "auto" folds at the context limit; an explicit False never folds.
    context_fold_limit = (
        max_context_tokens if epoch_folding_setting == "auto" and not enable_epoch_folding else None
    )
    min_context_fold_tokens = max(min_tier2_tokens_for_auto_fold, max_checkpoint_tokens)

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
            enable_adaptive_horizon=enable_adaptive_horizon,
            use_structured_checkpoints=use_structured_checkpoints,
            max_checkpoint_tokens=max_checkpoint_tokens,
            fold_safety_margin_ratio=fold_safety_margin_ratio,
            fold_min_safety_margin_tokens=fold_min_safety_margin_tokens,
            max_turns=max_turns,
            provider_or_model=eff_provider_or_model,
            breakpoint_pinned_tier1=breakpoint_pinned_tier1,
            handle_store=store,
            suppress_fold_on_verify_pass=suppress_fold_on_verify_pass,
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
        enable_continuous_dag=enable_continuous_dag,
        short_circuit_on_failure=short_circuit_on_failure,
        max_concurrency=max_concurrency,
        priority_policy=priority_policy,
        role_models=role_models,
        role_model_names=role_model_names,
        prompt_cache_key_prefix=prompt_cache_key_prefix,
        enable_one_turn_leaf_commit=enable_one_turn_leaf_commit,
        catalog_store=catalog_store,
        catalog_handle_id=_CATALOG_HANDLE_ID,
        overlay_factory=_subagent_overlay_factory if tx_active_enabled else None,
        cascade_strong_model=cascade_strong_model,
        cascade_strong_model_name=cascade_strong_model_name,
        cascade_cost_ratio_min=cascade_cost_ratio_min,
        slack_spec_policy=slack_spec_policy,
    )
    runtime_box["subagent_pool"] = subagent_pool

    async def _handle_eag_call(
        nodes: list[dict[str, Any]],
        goal_note: str = "",
        fold_epoch_on_success: bool = False,
        completed_subgoal: str = "",
    ) -> dict[str, Any]:
        plan = parse_eag_plan(
            {
                "nodes": nodes,
                "goal_note": goal_note,
                "fold_epoch_on_success": fold_epoch_on_success,
                "completed_subgoal": completed_subgoal,
            }
        )
        report = await eag_executor.execute(plan)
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
    ) -> str:
        hid = normalize_handle_id(handle_id)
        if hid == _CATALOG_HANDLE_ID:
            return catalog_store.inspect(
                catalog_digest.handle_id,
                query=query or None,
                start=start,
                limit=limit,
            )
        return store.inspect(handle_id, query=query or None, start=start, limit=limit)

    async def _handle_delegate_call(
        tasks: list[dict[str, Any]],
        synthesis_mode: str = "handles",
        parent_config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        specs = parse_subagent_tasks(tasks)
        envelopes = await subagent_pool.run_wave(
            specs,
            synthesis_mode=synthesis_mode,
            parent_config=parent_config,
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

    def _sync_graph_attrs() -> None:
        graph.strata_context = runtime_box["context"]
        graph.strata_trace_meta = runtime_box["meta"]

    async def _model_node(
        state: StrataAgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        turn = int(state.get("turn_count") or 0) + 1
        meta: dict[str, Any] = dict(state.get("trace_meta") or {})

        if turn == 1:
            # Initialize a fresh run context cloned from immutable Tier 0.
            ctx = _new_context()
            kernel_abi.todo_tracker.reset()
            eag_executor.reset_mutation_history()
            runtime_box["context"] = ctx
            runtime_box["edited_files"] = []
            subagent_pool.update_parent_context(ctx)

            meta = {
                "folds_performed": 0,
                "fold_events": [],
                "delegation_waves": 0,
                "eag_calls": 0,
                "inspect_calls": 0,
                "direct_tool_calls": 0,
                "consecutive_singleton_eags": 0,
                "fast_path_used": False,
                "evidence_finalizer_used": False,
                "ablation_flags": {
                    "enable_handles": enable_handles,
                    "enable_eag": enable_eag,
                    "enable_constant_abi": enable_constant_abi,
                    "enable_epoch_folding": enable_epoch_folding,
                    "epoch_folding_setting": epoch_folding_setting,
                    "enable_prefix_subagents": enable_prefix_subagents,
                    "enable_fast_path": enable_fast_path,
                    "enable_continuous_dag": enable_continuous_dag,
                    "short_circuit_on_failure": short_circuit_on_failure,
                    "enable_one_turn_leaf_commit": enable_one_turn_leaf_commit,
                    "fold_account_for_tail_shift": fold_account_for_tail_shift,
                    "use_structured_checkpoints": use_structured_checkpoints,
                    "enable_adaptive_horizon": enable_adaptive_horizon,
                    "enable_transactions": tx_active_enabled,
                    "deduplicate_identical_mutations": deduplicate_identical_mutations,
                    "suppress_fold_on_verify_pass": suppress_fold_on_verify_pass,
                    "has_output_contract": output_contract is not None,
                    "has_cascade_strong_model": cascade_strong_model is not None,
                    "has_slack_spec_policy": slack_spec_policy is not None,
                },
            }
            init_messages = list(state.get("messages") or [])
            runtime_box["original_goal"] = next(
                (
                    _extract_plain_text(msg.content)
                    for msg in init_messages
                    if isinstance(msg, HumanMessage)
                ),
                "",
            )
            if not enable_fast_path:
                ctx.append_tier2(
                    HumanMessage(
                        content=(
                            "[TASK FRAME] Execute methodically: plan steps before acting, "
                            "verify observations carefully, and track progress explicitly."
                        )
                    )
                )
            for msg in init_messages:
                ctx.append_tier2(msg)
        else:
            ctx = runtime_box["context"]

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
                "strata_enable_epoch_folding": enable_epoch_folding,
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
        meta["tier0_sha256"] = ctx.tier0_sha256()
        meta["tier1_epochs"] = len(ctx.tier1_checkpoints)
        runtime_box["meta"] = meta
        _sync_graph_attrs()

        return {
            "messages": [response],
            "checkpoints": list(ctx.tier1_checkpoints),
            "handles": store.list_digests(),
            "progress": kernel_abi.todo_tracker.summary(),
            "trace_meta": meta,
            "turn_count": turn,
        }

    async def _tools_node(
        state: StrataAgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        ctx: StratifiedContextManager = runtime_box["context"]
        meta: dict[str, Any] = dict(state.get("trace_meta") or {})
        messages = state.get("messages") or []
        last_msg = messages[-1] if messages else None
        tool_calls = list(getattr(last_msg, "tool_calls", None) or [])

        tool_messages: list[ToolMessage] = []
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
        over_context_limit = (
            context_fold_limit is not None and ctx.total_tokens() >= context_fold_limit
        )
        if len(ctx.tier2_messages) >= 2 and (
            over_context_limit or (enable_epoch_folding and not will_force_fold)
        ):
            prior_subgoal = (
                kernel_abi.todo_tracker.completed_subgoals[-1]
                if kernel_abi.todo_tracker.completed_subgoals
                else ""
            )
            prior_next = kernel_abi.todo_tracker.current_goal
            inflight_ai: BaseMessage | None = None
            inflight_toks = 0
            if (
                ctx._tier2_messages
                and isinstance(ctx._tier2_messages[-1], AIMessage)
                and ctx._tier2_messages[-1].tool_calls
            ):
                inflight_ai = ctx._tier2_messages.pop()
                inflight_toks = count_tokens(_serialize_message(inflight_ai), encoding_name)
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
            # Skip limit folds that would free too little, e.g. when the prompt itself is
            # over the limit. Drop the latest tool group only if it holds the bulk.
            limit_keep_tail = (
                over_context_limit and int(acct["droppable_tokens"]) >= min_context_fold_tokens
            )
            limit_drop_all = (
                over_context_limit
                and not limit_keep_tail
                and int(acct["tier2_tokens_before"]) >= min_context_fold_tokens
            )
            extracted_auto_handles = ctx.extract_handle_ids_from_tier2()
            auto_facts = _build_fold_verified_facts(
                runtime_box.get("original_goal", ""),
                store,
                extracted_auto_handles,
                runtime_box.get("edited_files"),
            )
            cp_auto = ctx.maybe_fold_epoch(
                completed_subgoal=prior_subgoal,
                verified_facts=auto_facts or None,
                active_handles=extracted_auto_handles or None,
                next_objective=prior_next,
                force=limit_drop_all,
                expected_remaining_turns=fold_expected_remaining_turns,
                inflight_extra_tokens=inflight_toks,
                bypass_gate=limit_keep_tail,
            ) if enable_epoch_folding or limit_keep_tail or limit_drop_all else None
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
                meta["last_fold_epoch_id"] = cp_auto.epoch_id
                meta.setdefault("fold_events", []).append(
                    {
                        "epoch_id": cp_auto.epoch_id,
                        "turn": int(state.get("turn_count") or 0),
                        "forced": limit_drop_all,
                        **({"context_limit": True} if over_context_limit else {}),
                        "tier2_tokens_before": int(acct["tier2_tokens_before"]),
                        "dropped_tokens": int(
                            acct["tier2_tokens_before" if limit_drop_all else "droppable_tokens"]
                        ),
                        "retained_tail_tokens": 0 if limit_drop_all else int(acct["retained_tail_tokens"]),
                        "shifted_tokens": inflight_toks if limit_drop_all else int(acct["shifted_tokens"]),
                        "prior_tier1_tokens": int(acct["prior_tier1_tokens"]),
                        "checkpoint_tokens": count_tokens(
                            cp_auto.render_immutable_block(), encoding_name
                        ),
                    }
                )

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
                try:
                    kernel_abi.record_turn_metadata(
                        goal_note=str(args.get("goal_note") or ""),
                        completed_subgoal=str(args.get("completed_subgoal") or ""),
                    )
                    res = await _handle_eag_call(
                        nodes=node_dicts,
                        goal_note=str(args.get("goal_note") or ""),
                        fold_epoch_on_success=bool(args.get("fold_epoch_on_success", False)),
                        completed_subgoal=str(args.get("completed_subgoal") or ""),
                    )
                    obs = res["text"]
                    report = res.get("report")
                    completed_ids = set(getattr(report, "completed_nodes", {}).keys())
                    for nd in node_dicts:
                        if isinstance(nd, Mapping):
                            nid = str(nd.get("node_id") or nd.get("id") or "")
                            if not completed_ids or nid in completed_ids:
                                op_name = str(nd.get("op") or nd.get("tool") or nd.get("action") or "")
                                nd_args = nd.get("args") if isinstance(nd.get("args"), Mapping) else {}
                                _record_file_edit_clue(op_name, nd_args, runtime_box["edited_files"])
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
            elif enable_constant_abi and tc_name == "inspect_handle":
                meta["inspect_calls"] = int(meta.get("inspect_calls", 0)) + 1
                try:
                    obs = await _handle_inspect_call(
                        handle_id=str(args["handle_id"]),
                        query=str(args.get("query") or ""),
                        start=int(args.get("start", 0)),
                        limit=int(args.get("limit", 30)),
                    )
                except Exception as exc:
                    obs = f"ERROR: inspect_handle failed: {type(exc).__name__}: {exc}"
            elif enable_constant_abi and tc_name == "delegate_wave":
                meta["delegation_waves"] = int(meta.get("delegation_waves", 0)) + 1
                try:
                    res = await _handle_delegate_call(
                        tasks=list(args.get("tasks") or []),
                        synthesis_mode=str(args.get("synthesis_mode") or "handles"),
                        parent_config=config,
                    )
                    obs = res["text"]
                except Exception as exc:
                    obs = f"ERROR: delegate_wave failed: {type(exc).__name__}: {exc}"
            elif tc_name in dispatch_tools:
                meta["direct_tool_calls"] = int(meta.get("direct_tool_calls", 0)) + 1
                try:
                    raw_out = await eag_executor._invoke_tool(tc_name, args)
                    _record_file_edit_clue(tc_name, args, runtime_box["edited_files"])
                    if enable_handles:
                        digest = store.put(raw_out, label=tc_name)
                        store.record_provenance(
                            tc_name,
                            args,
                            digest.handle_id,
                            digest.sha256,
                            digest.byte_size,
                            status="error" if (digest.kind == "error" or looks_like_error(raw_out)) else "ok",
                        )
                        obs = digest.to_compact_prompt()
                    else:
                        obs = _render_raw_output(raw_out)
                except Exception as exc:
                    obs = f"ERROR: tool {tc_name!r} failed: {type(exc).__name__}: {exc}"
            else:
                obs = f"ERROR: unknown tool {tc_name!r}"

            tm = ToolMessage(content=obs, name=tc_name, tool_call_id=tc_id)
            tool_messages.append(tm)
            ctx.append_tier2(tm)

        if enable_epoch_folding and fold_requested:
            subgoal = fold_subgoal or (
                kernel_abi.todo_tracker.completed_subgoals[-1]
                if kernel_abi.todo_tracker.completed_subgoals
                else ""
            )
            nxt = fold_next or kernel_abi.todo_tracker.current_goal
            tier2_before_force = ctx.tier2_tokens()
            prior_tier1_force = ctx.tier1_tokens()
            extracted_handles = ctx.extract_handle_ids_from_tier2()
            fold_facts = _build_fold_verified_facts(
                runtime_box.get("original_goal", ""),
                store,
                extracted_handles,
                runtime_box.get("edited_files"),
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
                meta.setdefault("fold_events", []).append(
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

        out_messages: list[BaseMessage] = list(tool_messages)
        if output_contract is not None:
            ok_contract, rendered_text, reason_contract = _evaluate_output_contract(
                output_contract, store
            )
            meta["output_contract_status"] = reason_contract
            if ok_contract and rendered_text is not None:
                final_msg = AIMessage(content=rendered_text)
                out_messages.append(final_msg)
                ctx.append_tier2(final_msg)
                meta["evidence_finalizer_used"] = True

        meta["tier1_epochs"] = len(ctx.tier1_checkpoints)
        runtime_box["meta"] = meta
        _sync_graph_attrs()

        return {
            "messages": out_messages,
            "checkpoints": list(ctx.tier1_checkpoints),
            "handles": store.list_digests(),
            "progress": kernel_abi.todo_tracker.summary(),
            "trace_meta": meta,
        }

    def _route_after_tools(state: StrataAgentState) -> str:
        meta = state.get("trace_meta") or {}
        if meta.get("evidence_finalizer_used"):
            return END
        return "model"

    def _route_after_model(state: StrataAgentState) -> str:
        messages = state.get("messages") or []
        last_msg = messages[-1] if messages else None
        tool_calls = list(getattr(last_msg, "tool_calls", None) or [])
        turn = int(state.get("turn_count") or 0)
        if not tool_calls or turn >= max_turns:
            return END
        return "tools"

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
    graph.strata_commit_ledger = shared_ledger
    graph.strata_version = "0.5.1"
    graph.strata_ablation_flags = {
        "enable_handles": enable_handles,
        "enable_eag": enable_eag,
        "enable_constant_abi": enable_constant_abi,
        "enable_epoch_folding": enable_epoch_folding,
        "epoch_folding_setting": epoch_folding_setting,
        "enable_prefix_subagents": enable_prefix_subagents,
        "enable_fast_path": enable_fast_path,
        "enable_continuous_dag": enable_continuous_dag,
        "short_circuit_on_failure": short_circuit_on_failure,
        "enable_one_turn_leaf_commit": enable_one_turn_leaf_commit,
        "fold_account_for_tail_shift": fold_account_for_tail_shift,
        "use_structured_checkpoints": use_structured_checkpoints,
        "enable_adaptive_horizon": enable_adaptive_horizon,
        "enable_transactions": tx_active_enabled,
        "deduplicate_identical_mutations": deduplicate_identical_mutations,
        "suppress_fold_on_verify_pass": suppress_fold_on_verify_pass,
        "has_output_contract": output_contract is not None,
        "has_cascade_strong_model": cascade_strong_model is not None,
        "has_slack_spec_policy": slack_spec_policy is not None,
    }
    return graph


__all__ = [
    "StrataAgentState",
    "create_strata_agent",
    "make_backend_tools",
    "make_handle_store_for_backend",
]
