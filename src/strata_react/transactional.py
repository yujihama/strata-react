"""Transactional Copy-on-Write filesystem overlay & opt-in gated speculation helpers.

Provides:
- ``CommitLedger``: thread-safe monotonic version ledger detecting true
  ``A -> C -> A`` ABA mutations across sibling/sequential overlays, plus
  patch-fingerprint deduplication preventing duplicate double-patching.
- ``TransactionalOverlayBackend(BackendProtocol)``: zero-extra-dependency
  in-memory CoW filesystem overlay wrapping any ``deepagents``
  ``BackendProtocol`` (``ls``, ``read``, ``write``, ``edit``, ``delete``,
  ``grep``, ``glob``, ``upload_files``, ``download_files`` + async defaults),
  with ``fork()``, base-SHA optimistic concurrency control, atomic ``commit()``
  with backup-journal rollback on mid-commit I/O faults, ``rollback()``, and
  ``materialize_to_tempdir()`` for real subprocess ``pytest``/``unittest`` tools.
- Opt-in, strictly gated speculative policy helpers (NOT default-on):
  - ``SlackGatedSpecVerifyPolicy``: gates speculative verification behind
    negative critical-path slack (``S < -1``), uncongested slots
    (``free_slots >= 3``), hit-rate floor, and positive expected value.
  - ``CascadeDriftMonitor`` & ``CoWStaggeredCascadeRunner``: CoW-isolated
    cheap-to-strong cascade with stagger racing gated on high cost asymmetry
    (``cost_ratio_min=5.0``), strong guard verification, and drift monitoring.

NOTE (v0.5 empirical policy boundaries):
  Ungated speculative verification, unconditional dual-patcher hedging, and
  simultaneous cross-model hedging are intentionally NOT enabled as defaults.
  On Anthropic (``claude-haiku-5-5`` vs ``claude-sonnet-5-6``), where the cost
  ratio is only ~2.3x–3.0x and haiku is not consistently faster than sonnet on
  multi-turn edits, tight staggered racing produced a +70.6% double-bill trap
  ($0.0932 vs $0.0546). ``CoWStaggeredCascadeRunner`` therefore disables
  staggered racing automatically when ``strong_cost / cheap_cost < cost_ratio_min``.

Dependencies: Python stdlib + ``deepagents.backends.protocol`` only.
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import inspect
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Literal

from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    FILE_NOT_FOUND,
    FileData,
    FileDownloadResponse,
    FileInfo,
    FileUploadResponse,
    GlobResult,
    GrepMatch,
    GrepResult,
    IS_DIRECTORY,
    LsResult,
    ReadResult,
    WriteResult,
)

ABSENT_SHA256 = "<ABSENT>"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_path(path: str | None) -> str:
    """Normalize a virtual POSIX path to always start with '/' (no trailing '/' except root)."""
    if path is None:
        return "/"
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


def _is_under_path(file_path: str, base_path: str) -> bool:
    if base_path == "/":
        return True
    return file_path == base_path or file_path.startswith(base_path + "/")


def _relative_to_root(file_path: str, root: str) -> str:
    if root == "/":
        return file_path.lstrip("/")
    if file_path == root:
        return PurePosixPath(file_path).name
    prefix = root + "/"
    if file_path.startswith(prefix):
        return file_path[len(prefix) :]
    return file_path.lstrip("/")


def _glob_segment_to_regex(seg: str) -> str:
    out: list[str] = []
    i = 0
    n = len(seg)
    if n > 0 and seg[0] in ("*", "?"):
        out.append(r"(?!\.)")
    while i < n:
        c = seg[i]
        if c == "*":
            out.append(r"[^/]*")
            i += 1
        elif c == "?":
            out.append(r"[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and seg[j] in ("!", "^"):
                j += 1
            if j < n and seg[j] == "]":
                j += 1
            while j < n and seg[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(c))
                i += 1
            else:
                body = seg[i + 1 : j]
                if body and body[0] in ("!", "^"):
                    body = "^" + body[1:]
                out.append(f"[{body}]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def _expand_braces(pattern: str, limit: int = 128) -> list[str]:
    results = [pattern]
    while True:
        expanded_any = False
        next_results: list[str] = []
        for item in results:
            depth = 0
            start = -1
            end = -1
            for idx, ch in enumerate(item):
                if ch == "{":
                    if depth == 0:
                        start = idx
                    depth += 1
                elif ch == "}" and depth > 0:
                    depth -= 1
                    if depth == 0:
                        end = idx
                        break
            if start == -1 or end == -1:
                next_results.append(item)
                continue
            inner = item[start + 1 : end]
            parts: list[str] = []
            buf: list[str] = []
            sub_depth = 0
            for ch in inner:
                if ch == "{":
                    sub_depth += 1
                    buf.append(ch)
                elif ch == "}":
                    sub_depth -= 1
                    buf.append(ch)
                elif ch == "," and sub_depth == 0:
                    parts.append("".join(buf))
                    buf = []
                else:
                    buf.append(ch)
            parts.append("".join(buf))
            prefix, suffix = item[:start], item[end + 1 :]
            expanded_any = True
            for p in parts:
                next_results.append(prefix + p + suffix)
                if len(next_results) > limit:
                    raise ValueError(f"Glob brace expansion exceeded limit ({limit}): {pattern!r}")
        results = next_results
        if not expanded_any:
            return results


def _compile_glob_matcher(pattern: str) -> Callable[[str], bool]:
    if not pattern:
        return lambda _rel: False
    raw = pattern.replace("\\", "/")
    if ".." in [s for s in raw.split("/") if s]:
        raise ValueError(f"Glob pattern must not contain '..': {pattern!r}")
    has_slash = "/" in raw
    expanded = _expand_braces(raw.lstrip("/") if raw.startswith("/") else raw)
    regexes: list[re.Pattern[str]] = []
    for pat in expanded:
        segs = [s for s in pat.split("/") if s]
        if not segs:
            continue
        if not has_slash:
            regexes.append(re.compile(rf"(?:^|/){_glob_segment_to_regex(segs[0])}$"))
            continue
        rx_parts: list[str] = ["^"]
        for idx, seg in enumerate(segs):
            if seg == "**":
                if idx == len(segs) - 1:
                    rx_parts.append(r"(?:(?!\.)[^/]+(?:/(?!\.)[^/]+)*)?")
                else:
                    rx_parts.append(r"(?:(?!\.)[^/]+/)*")
                continue
            rx_parts.append(_glob_segment_to_regex(seg))
            if idx < len(segs) - 1:
                rx_parts.append("/")
        rx_parts.append("$")
        regexes.append(re.compile("".join(rx_parts)))

    def _match(rel_path: str) -> bool:
        norm_rel = rel_path.replace("\\", "/").lstrip("/")
        return bool(norm_rel) and any(rx.search(norm_rel) is not None for rx in regexes)

    return _match


def _is_crlf_only(content: str) -> bool:
    if "\r\n" not in content:
        return False
    stripped = content.replace("\r\n", "")
    return "\n" not in stripped and "\r" not in stripped


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _replace_exact(
    content: str,
    old_string: str,
    new_string: str,
    replace_all: bool,
) -> tuple[str, int] | str:
    count = content.count(old_string)
    if count == 0:
        return f"String not found in file: {old_string!r}"
    if count > 1 and not replace_all:
        return (
            f"String {old_string!r} appears {count} times in file. "
            "Must be unique or set replace_all=True."
        )
    if replace_all:
        return content.replace(old_string, new_string), count
    return content.replace(old_string, new_string, 1), 1


def _perform_string_replacement(
    content: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
) -> tuple[str, int] | str:
    if not old_string:
        return "old_string must not be empty"
    if old_string == new_string:
        return "new_string must be different from old_string"
    crlf = _is_crlf_only(content)
    if old_string in content or ("\r" not in content and "\r" not in old_string):
        rep_new = _normalize_newlines(new_string).replace("\n", "\r\n") if crlf else new_string
        return _replace_exact(content, old_string, rep_new, replace_all=replace_all)
    result = _replace_exact(
        _normalize_newlines(content),
        _normalize_newlines(old_string),
        _normalize_newlines(new_string),
        replace_all=replace_all,
    )
    if isinstance(result, str) or not crlf:
        return result
    updated, count = result
    return updated.replace("\n", "\r\n"), count


def _make_file_data(
    content: str,
    encoding: str = "utf-8",
    *,
    created_at: str | None = None,
) -> FileData:
    now = _utc_now_iso()
    return {
        "content": content,
        "encoding": encoding,
        "created_at": created_at or now,
        "modified_at": now,
    }


def _file_data_to_bytes(fd: FileData) -> bytes:
    raw = fd.get("content", "")
    if fd.get("encoding", "utf-8") == "base64":
        return base64.b64decode(raw.encode("ascii"))
    return raw.encode("utf-8")


def _bytes_to_file_data(data: bytes, *, created_at: str | None = None) -> FileData:
    try:
        return _make_file_data(data.decode("utf-8"), encoding="utf-8", created_at=created_at)
    except UnicodeDecodeError:
        return _make_file_data(
            base64.b64encode(data).decode("ascii"), encoding="base64", created_at=created_at
        )


def _slice_read_response(fd: FileData, offset: int, limit: int) -> ReadResult:
    if fd.get("encoding") == "base64":
        return ReadResult(file_data=dict(fd))  # type: ignore[arg-type]
    content = fd.get("content", "")
    eff_offset = max(0, int(offset))
    eff_limit = max(0, int(limit))
    if not content or content.strip() == "":
        return ReadResult(file_data=dict(fd))  # type: ignore[arg-type]
    if eff_limit == 0:
        empty_fd = dict(fd)
        empty_fd["content"] = ""
        return ReadResult(file_data=empty_fd, no_lines_requested=True)  # type: ignore[arg-type]
    lines = content.splitlines(keepends=True)
    total_lines = len(lines)
    if eff_offset >= total_lines:
        return ReadResult(error=f"Line offset {eff_offset} exceeds file length ({total_lines} lines)")
    end_idx = min(eff_offset + eff_limit, total_lines)
    out_fd = dict(fd)
    out_fd["content"] = _normalize_newlines("".join(lines[eff_offset:end_idx]))
    return ReadResult(
        file_data=out_fd,  # type: ignore[arg-type]
        total_lines=total_lines,
        start_line=eff_offset + 1,
        end_line=end_idx,
        next_offset=end_idx if end_idx < total_lines else None,
    )


def _is_missing_error(err: str | None) -> bool:
    if not err:
        return False
    low = err.lower()
    return any(
        needle in low
        for needle in (
            "not found",
            "no such file",
            "does not exist",
            "file_not_found",
            "missing file",
        )
    )


def _patch_key(path: str, old_sha: str, new_sha: str) -> str:
    return f"{path}:{old_sha[:16]}->{new_sha[:16]}"


@dataclass(frozen=True)
class BaseSnapshot:
    """Captured base-layer SHA-256 and ledger version at first overlay touch."""

    path: str
    sha256: str
    ledger_version: int | None = None
    existed: bool = True


@dataclass(frozen=True)
class ConflictRecord:
    """Structured optimistic-concurrency, ABA, or double-patch conflict detail."""

    path: str
    reason: str
    expected_sha256: str
    actual_sha256: str
    expected_version: int | None = None
    actual_version: int | None = None


@dataclass
class CommitResult:
    """Atomic commit outcome emitted by ``TransactionalOverlayBackend.commit()``."""

    ok: bool
    applied_paths: list[str] = field(default_factory=list)
    deleted_paths: list[str] = field(default_factory=list)
    conflicts: list[ConflictRecord] = field(default_factory=list)
    deduped_paths: list[str] = field(default_factory=list)
    rolled_back_on_error: bool = False
    error: str | None = None
    base_version_before: int = 0
    base_version_after: int = 0


class OverlayConflictError(RuntimeError):
    """Raised when ``commit(raise_on_conflict=True)`` fails OCC, ABA, or double-patch checks."""

    def __init__(self, result: CommitResult) -> None:
        self.result = result
        summary = ", ".join(f"{c.path} ({c.reason})" for c in result.conflicts[:5])
        super().__init__(result.error or f"Overlay commit conflict: {summary}")


class CommitLedger:
    """Shared lock, monotonic version ledger, and patch-fingerprint set per root backend.

    Catches:
    1. True ``A -> C -> A`` ABA mutations invisible to content-hash-only OCC.
    2. Torn multi-file commits across concurrent sibling overlays.
    3. Duplicate double-patching (applying the same ``path:old_sha->new_sha`` twice).
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._global_version: int = 0
        self._path_versions: dict[str, int] = {}
        self._applied_patch_keys: set[str] = set()
        self._commit_history: list[dict[str, Any]] = []

    @property
    def global_version(self) -> int:
        with self.lock:
            return self._global_version

    def path_version(self, path: str) -> int:
        norm = _normalize_path(path)
        with self.lock:
            return self._path_versions.get(norm, 0)

    def has_patch_key(self, key: str) -> bool:
        with self.lock:
            return key in self._applied_patch_keys

    def record_commit(
        self,
        *,
        applied_paths: Sequence[str],
        deleted_paths: Sequence[str],
        patch_keys: Sequence[str] = (),
        label: str = "",
    ) -> int:
        with self.lock:
            self._global_version += 1
            ver = self._global_version
            for p in applied_paths:
                self._path_versions[_normalize_path(p)] = ver
            for p in deleted_paths:
                self._path_versions[_normalize_path(p)] = ver
            for k in patch_keys:
                self._applied_patch_keys.add(k)
            self._commit_history.append(
                {
                    "version": ver,
                    "label": label,
                    "applied": list(applied_paths),
                    "deleted": list(deleted_paths),
                    "patch_keys": list(patch_keys),
                    "ts_ns": time.monotonic_ns(),
                }
            )
            return ver

    @property
    def history(self) -> list[dict[str, Any]]:
        with self.lock:
            return list(self._commit_history)


class _BaseAccess:
    """Uniform raw byte/listing/write/delete bridge across any BackendProtocol."""

    @staticmethod
    def read_bytes(backend: BackendProtocol, path: str) -> tuple[bool, bytes, FileData | None]:
        norm = _normalize_path(path)
        if isinstance(backend, TransactionalOverlayBackend):
            with backend._lock:
                if norm in backend._writes:
                    fd = backend._writes[norm]
                    return True, _file_data_to_bytes(fd), dict(fd)  # type: ignore[arg-type]
                if norm in backend._tombstones:
                    return False, b"", None
            return _BaseAccess.read_bytes(backend._base, norm)

        if type(backend).download_files is not BackendProtocol.download_files:
            try:
                resp = backend.download_files([norm])
                if resp:
                    item = resp[0]
                    if item.error is None and item.content is not None:
                        data = bytes(item.content)
                        return True, data, _bytes_to_file_data(data)
                    if item.error in (FILE_NOT_FOUND, IS_DIRECTORY) or _is_missing_error(
                        str(item.error or "")
                    ):
                        return False, b"", None
            except (NotImplementedError, ValueError, OSError):
                pass

        if type(backend).read is not BackendProtocol.read:
            try:
                res = backend.read(norm, offset=0, limit=10_000_000)
                if res.error is None and res.file_data is not None:
                    fd = dict(res.file_data)
                    return True, _file_data_to_bytes(fd), fd  # type: ignore[arg-type]
                if _is_missing_error(res.error):
                    return False, b"", None
            except (NotImplementedError, ValueError, OSError):
                pass
        return False, b"", None

    @staticmethod
    def list_all_files(backend: BackendProtocol, root_path: str = "/") -> list[FileInfo]:
        norm_root = _normalize_path(root_path)
        if isinstance(backend, TransactionalOverlayBackend):
            return backend._list_all_merged_files(norm_root)

        out: dict[str, FileInfo] = {}
        if type(backend).glob is not BackendProtocol.glob:
            try:
                gres = backend.glob("**/*", path=norm_root)
                if gres.error is None and gres.matches is not None:
                    for m in gres.matches:
                        mp = _normalize_path(m["path"])
                        info: FileInfo = dict(m)  # type: ignore[assignment]
                        info["path"] = mp
                        out[mp] = info
                    if type(backend).ls is not BackendProtocol.ls:
                        _BaseAccess._walk_ls_collect(backend, norm_root, out, max_depth=8)
                    return list(out.values())
            except (NotImplementedError, ValueError, OSError):
                pass

        if type(backend).ls is not BackendProtocol.ls:
            _BaseAccess._walk_ls_collect(backend, norm_root, out, max_depth=16)
        return list(out.values())

    @staticmethod
    def _walk_ls_collect(
        backend: BackendProtocol,
        directory: str,
        out: dict[str, FileInfo],
        *,
        max_depth: int,
    ) -> None:
        stack: list[tuple[str, int]] = [(directory, 0)]
        seen_dirs: set[str] = set()
        while stack:
            cur_dir, depth = stack.pop()
            if cur_dir in seen_dirs or depth > max_depth:
                continue
            seen_dirs.add(cur_dir)
            try:
                lres = backend.ls(cur_dir)
            except (NotImplementedError, ValueError, OSError):
                continue
            if lres.error or not lres.entries:
                continue
            for entry in lres.entries:
                ep = _normalize_path(entry["path"])
                if entry.get("is_dir"):
                    if ep not in seen_dirs:
                        stack.append((ep, depth + 1))
                elif ep not in out:
                    info: FileInfo = dict(entry)  # type: ignore[assignment]
                    info["path"] = ep
                    out[ep] = info

    @staticmethod
    def write_bytes(backend: BackendProtocol, path: str, data: bytes) -> None:
        norm = _normalize_path(path)
        if isinstance(backend, TransactionalOverlayBackend):
            with backend._lock:
                backend._snapshot_base_if_needed(norm)
                backend._tombstones.discard(norm)
                backend._writes[norm] = _bytes_to_file_data(data)
            return

        if type(backend).upload_files is not BackendProtocol.upload_files:
            responses = backend.upload_files([(norm, data)])
            if responses and responses[0].error is None:
                return
            if responses and responses[0].error is not None:
                raise OSError(f"Base upload_files failed for {norm}: {responses[0].error}")

        text = data.decode("utf-8")
        wres = backend.write(norm, text)
        if wres.error is not None:
            if "exists" in wres.error.lower() and type(backend).delete is not BackendProtocol.delete:
                backend.delete(norm)
                wres = backend.write(norm, text)
            if wres.error is not None:
                raise OSError(f"Base write failed for {norm}: {wres.error}")

    @staticmethod
    def delete_path(backend: BackendProtocol, path: str) -> None:
        norm = _normalize_path(path)
        if isinstance(backend, TransactionalOverlayBackend):
            with backend._lock:
                backend._snapshot_base_if_needed(norm)
                backend._writes.pop(norm, None)
                backend._tombstones.add(norm)
            return

        if type(backend).delete is not BackendProtocol.delete:
            dres = backend.delete(norm)
            if dres.error is not None and not _is_missing_error(dres.error):
                raise OSError(f"Base delete failed for {norm}: {dres.error}")
            return

        root_dir = getattr(backend, "root_dir", None)
        if root_dir is not None:
            target = Path(root_dir) / norm.lstrip("/")
            if target.is_file() or target.is_symlink():
                target.unlink()
                return
            if target.is_dir():
                shutil.rmtree(target)
                return
            return
        raise NotImplementedError(
            f"Base backend {type(backend).__name__} does not support delete({norm!r})"
        )


class TransactionalOverlayBackend(BackendProtocol):
    """Thread-safe in-memory Copy-on-Write overlay wrapping any ``BackendProtocol``.

    Usable standalone (e.g., passed to ``make_backend_tools(overlay)``) or via
    ``begin()`` / ``fork()`` / ``commit()`` / ``rollback()`` hooks on
    ``EAGExecutor`` and ``PrefixCoherentSubagentPool``.
    """

    def __init__(
        self,
        base: BackendProtocol,
        *,
        ledger: CommitLedger | None = None,
        label: str = "overlay",
        check_read_set_on_commit: bool = False,
        prevent_double_patch: bool = True,
        fault_injector: Callable[[str, str], None] | None = None,
    ) -> None:
        self._base = base
        if ledger is not None:
            self._ledger = ledger
        elif isinstance(base, TransactionalOverlayBackend):
            self._ledger = base._ledger
        else:
            self._ledger = CommitLedger()
        self.label = label
        self.virtual_mode = bool(getattr(base, "virtual_mode", True))
        self._check_read_set_on_commit = bool(check_read_set_on_commit)
        self._prevent_double_patch = bool(prevent_double_patch)
        self._fault_injector = fault_injector

        self._lock = threading.RLock()
        self._writes: dict[str, FileData] = {}
        self._tombstones: set[str] = set()
        self._base_snapshots: dict[str, BaseSnapshot] = {}
        self._read_paths: set[str] = set()
        self._edit_patch_keys: list[str] = []
        self._committed_count = 0
        self._rollback_count = 0

    @property
    def base(self) -> BackendProtocol:
        return self._base

    @property
    def ledger(self) -> CommitLedger:
        return self._ledger

    @property
    def is_dirty(self) -> bool:
        with self._lock:
            return bool(self._writes or self._tombstones)

    @property
    def staged_paths(self) -> list[str]:
        with self._lock:
            return sorted(set(self._writes.keys()) | self._tombstones)

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "label": self.label,
                "staged_writes": len(self._writes),
                "staged_deletes": len(self._tombstones),
                "tracked_snapshots": len(self._base_snapshots),
                "read_paths": len(self._read_paths),
                "committed_count": self._committed_count,
                "rollback_count": self._rollback_count,
                "ledger_version": self._ledger.global_version,
            }

    def begin(self, label: str = "tx") -> TransactionalOverlayBackend:
        """Return a fresh isolated child overlay (ergonomic hook for wave/subagent scoping)."""
        return self.fork(label=label)

    def fork(
        self,
        *,
        label: str = "fork",
        check_read_set_on_commit: bool | None = None,
    ) -> TransactionalOverlayBackend:
        """Create an isolated child CoW overlay stacked on top of this backend."""
        return TransactionalOverlayBackend(
            self,
            ledger=self._ledger,
            label=label,
            check_read_set_on_commit=(
                self._check_read_set_on_commit
                if check_read_set_on_commit is None
                else check_read_set_on_commit
            ),
            prevent_double_patch=self._prevent_double_patch,
        )

    def _snapshot_base_if_needed(self, norm_path: str) -> BaseSnapshot:
        if norm_path in self._base_snapshots:
            return self._base_snapshots[norm_path]
        exists, raw, _fd = _BaseAccess.read_bytes(self._base, norm_path)
        sha = _sha256_bytes(raw) if exists else ABSENT_SHA256
        ver = (
            None
            if isinstance(self._base, TransactionalOverlayBackend)
            else self._ledger.path_version(norm_path)
        )
        snap = BaseSnapshot(path=norm_path, sha256=sha, ledger_version=ver, existed=exists)
        self._base_snapshots[norm_path] = snap
        return snap

    def _read_merged_entry(self, norm_path: str) -> tuple[bool, FileData | None]:
        if norm_path in self._writes:
            return True, dict(self._writes[norm_path])  # type: ignore[return-value]
        if norm_path in self._tombstones:
            return False, None
        exists, _raw, fd = _BaseAccess.read_bytes(self._base, norm_path)
        if not exists or fd is None:
            return False, None
        return True, fd

    def _list_all_merged_files(self, root_path: str = "/") -> list[FileInfo]:
        norm_root = _normalize_path(root_path)
        base_files = _BaseAccess.list_all_files(self._base, norm_root)
        merged: dict[str, FileInfo] = {}
        with self._lock:
            for info in base_files:
                mp = _normalize_path(info["path"])
                if not _is_under_path(mp, norm_root) or mp in self._tombstones:
                    continue
                item: FileInfo = dict(info)  # type: ignore[assignment]
                item["path"] = mp
                merged[mp] = item
            for wp, fd in self._writes.items():
                if not _is_under_path(wp, norm_root):
                    continue
                merged[wp] = {
                    "path": wp,
                    "is_dir": False,
                    "size": len(_file_data_to_bytes(fd)),
                    "modified_at": fd.get("modified_at", _utc_now_iso()),
                }
        return [merged[k] for k in sorted(merged.keys())]

    def _ensure_not_directory_conflict(self, norm_path: str) -> str | None:
        if norm_path == "/":
            return IS_DIRECTORY
        prefix = norm_path + "/"
        if any(wp.startswith(prefix) for wp in self._writes):
            return IS_DIRECTORY
        for info in _BaseAccess.list_all_files(self._base, norm_path):
            ip = _normalize_path(info["path"])
            if ip.startswith(prefix) and ip not in self._tombstones:
                return IS_DIRECTORY
        return None

    # ------------------------------------------------------------------
    # BackendProtocol surface
    # ------------------------------------------------------------------

    def ls(self, path: str = "/") -> LsResult:
        norm = _normalize_path(path)
        try:
            all_files = self._list_all_merged_files(norm)
        except Exception as exc:
            return LsResult(error=f"{type(exc).__name__}: {exc}")

        entries_map: dict[str, FileInfo] = {}
        prefix = "/" if norm == "/" else norm + "/"
        for info in all_files:
            fp = info["path"]
            if fp == norm:
                entries_map[fp] = info
                continue
            if not fp.startswith(prefix):
                continue
            rel = fp[len(prefix) :]
            if "/" in rel:
                child_dir = prefix + rel.split("/", 1)[0]
                entries_map.setdefault(child_dir, {"path": child_dir, "is_dir": True})
            else:
                entries_map[fp] = info
        return LsResult(entries=[entries_map[k] for k in sorted(entries_map.keys())])

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        norm = _normalize_path(file_path)
        with self._lock:
            self._snapshot_base_if_needed(norm)
            self._read_paths.add(norm)
            exists, fd = self._read_merged_entry(norm)
            if not exists or fd is None:
                return ReadResult(error=f"File not found: {norm}")
            return _slice_read_response(fd, offset=offset, limit=limit)

    def write(self, file_path: str, content: str) -> WriteResult:
        norm = _normalize_path(file_path)
        with self._lock:
            if norm == "/":
                return WriteResult(error=f"Cannot write to root directory: {norm}")
            snap = self._snapshot_base_if_needed(norm)
            existing_fd = self._writes.get(norm)
            created_at = existing_fd.get("created_at") if existing_fd else None
            new_sha = _sha256_bytes(content.encode("utf-8"))
            self._tombstones.discard(norm)
            self._writes[norm] = _make_file_data(content, encoding="utf-8", created_at=created_at)
            if new_sha != snap.sha256:
                pk = _patch_key(norm, snap.sha256, new_sha)
                if pk not in self._edit_patch_keys:
                    self._edit_patch_keys.append(pk)
            return WriteResult(path=norm)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        norm = _normalize_path(file_path)
        with self._lock:
            snap = self._snapshot_base_if_needed(norm)
            self._read_paths.add(norm)
            exists, fd = self._read_merged_entry(norm)
            if not exists or fd is None:
                return EditResult(error=f"File not found: {norm}")
            if fd.get("encoding") == "base64":
                return EditResult(error=f"Cannot edit binary file: {norm}")
            rep = _perform_string_replacement(
                fd.get("content", ""), old_string, new_string, replace_all=replace_all
            )
            if isinstance(rep, str):
                return EditResult(error=rep)
            updated, occurrences = rep
            new_sha = _sha256_bytes(updated.encode("utf-8"))
            self._tombstones.discard(norm)
            self._writes[norm] = _make_file_data(
                updated, encoding="utf-8", created_at=fd.get("created_at")
            )
            pk = _patch_key(norm, snap.sha256, new_sha)
            if pk not in self._edit_patch_keys:
                self._edit_patch_keys.append(pk)
            return EditResult(path=norm, occurrences=occurrences)

    def delete(self, file_path: str) -> DeleteResult:
        norm = _normalize_path(file_path)
        with self._lock:
            if norm == "/":
                return DeleteResult(error="Refusing to delete root '/'")
            all_files = self._list_all_merged_files(norm)
            targets = [f["path"] for f in all_files if _is_under_path(f["path"], norm)]
            exists_self, _fd_self = self._read_merged_entry(norm)
            if exists_self and norm not in targets:
                targets.append(norm)
            if not targets and norm not in self._writes:
                return DeleteResult(error=f"File not found: {norm}")
            if norm in self._writes and norm not in targets:
                targets.append(norm)
            for tp in targets:
                self._snapshot_base_if_needed(tp)
                self._writes.pop(tp, None)
                self._tombstones.add(tp)
            return DeleteResult(path=norm)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        norm_root = _normalize_path(path) if path is not None else "/"
        try:
            glob_matcher = _compile_glob_matcher(glob) if glob else None
        except ValueError as exc:
            return GrepResult(error=str(exc))

        needle = pattern.casefold() if ignore_case else pattern
        matches: list[GrepMatch] = []
        with self._lock:
            for info in self._list_all_merged_files(norm_root):
                fp = info["path"]
                if glob_matcher is not None and not glob_matcher(_relative_to_root(fp, norm_root)):
                    continue
                exists, fd = self._read_merged_entry(fp)
                if not exists or fd is None or fd.get("encoding") == "base64":
                    continue
                content = _normalize_newlines(fd.get("content", ""))
                for line_num, line in enumerate(content.split("\n"), 1):
                    if needle in (line.casefold() if ignore_case else line):
                        if max_count is not None and len(matches) >= max_count:
                            return GrepResult(matches=matches, truncated=True)
                        matches.append({"path": fp, "line": line_num, "text": line})
        return GrepResult(matches=matches, truncated=False)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        norm_root = _normalize_path(path) if path is not None else "/"
        try:
            matcher = _compile_glob_matcher(pattern)
        except ValueError as exc:
            return GlobResult(error=str(exc), matches=None)
        matches = [
            info
            for info in self._list_all_merged_files(norm_root)
            if matcher(_relative_to_root(info["path"], norm_root))
        ]
        return GlobResult(matches=matches, truncated=False)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        responses: list[FileUploadResponse] = []
        with self._lock:
            for raw_path, payload in files:
                try:
                    norm = _normalize_path(raw_path)
                    if norm == "/":
                        responses.append(FileUploadResponse(path=raw_path, error="invalid_path"))
                        continue
                    snap = self._snapshot_base_if_needed(norm)
                    existing_fd = self._writes.get(norm)
                    data = bytes(payload)
                    self._tombstones.discard(norm)
                    self._writes[norm] = _bytes_to_file_data(
                        data, created_at=existing_fd.get("created_at") if existing_fd else None
                    )
                    new_sha = _sha256_bytes(data)
                    if new_sha != snap.sha256:
                        pk = _patch_key(norm, snap.sha256, new_sha)
                        if pk not in self._edit_patch_keys:
                            self._edit_patch_keys.append(pk)
                    responses.append(FileUploadResponse(path=raw_path, error=None))
                except Exception as exc:
                    responses.append(FileUploadResponse(path=raw_path, error=str(exc)))
        return responses

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse] = []
        with self._lock:
            for raw_path in paths:
                norm = _normalize_path(raw_path)
                self._snapshot_base_if_needed(norm)
                self._read_paths.add(norm)
                exists, fd = self._read_merged_entry(norm)
                if exists and fd is not None:
                    responses.append(
                        FileDownloadResponse(
                            path=raw_path, content=_file_data_to_bytes(fd), error=None
                        )
                    )
                elif self._ensure_not_directory_conflict(norm) == IS_DIRECTORY:
                    responses.append(
                        FileDownloadResponse(path=raw_path, content=None, error=IS_DIRECTORY)
                    )
                else:
                    responses.append(
                        FileDownloadResponse(path=raw_path, content=None, error=FILE_NOT_FOUND)
                    )
        return responses

    # ------------------------------------------------------------------
    # Transactional controls
    # ------------------------------------------------------------------

    def diff(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            for p in sorted(self._writes):
                snap = self._base_snapshots.get(p)
                new_bytes = _file_data_to_bytes(self._writes[p])
                out[p] = {
                    "op": "modify" if (snap and snap.existed) else "create",
                    "base_sha256": snap.sha256 if snap else None,
                    "new_sha256": _sha256_bytes(new_bytes),
                    "byte_size": len(new_bytes),
                }
            for p in sorted(self._tombstones):
                snap = self._base_snapshots.get(p)
                out[p] = {
                    "op": "delete",
                    "base_sha256": snap.sha256 if snap else None,
                    "new_sha256": ABSENT_SHA256,
                    "byte_size": 0,
                }
        return out

    def rollback(self) -> list[str]:
        """Discard all staged mutations, snapshots, and read-set without touching base."""
        with self._lock:
            discarded = sorted(set(self._writes.keys()) | self._tombstones)
            self._writes.clear()
            self._tombstones.clear()
            self._base_snapshots.clear()
            self._read_paths.clear()
            self._edit_patch_keys.clear()
            self._rollback_count += 1
            return discarded

    def commit(
        self,
        *,
        expected_base_version: int | None = None,
        raise_on_conflict: bool = False,
        check_double_patch: bool | None = None,
        dedup_identical_writes: bool = False,
    ) -> CommitResult:
        """Atomically validate OCC/ABA/double-patch checks and apply staged ops to base."""
        eff_double_check = (
            self._prevent_double_patch if check_double_patch is None else bool(check_double_patch)
        )
        is_nested = isinstance(self._base, TransactionalOverlayBackend)
        with self._ledger.lock:
            with self._lock:
                ver_before = self._ledger.global_version
                dirty_writes = dict(self._writes)
                dirty_deletes = set(self._tombstones)
                all_dirty = sorted(set(dirty_writes.keys()) | dirty_deletes)
                if not all_dirty:
                    return CommitResult(
                        ok=True,
                        base_version_before=ver_before,
                        base_version_after=ver_before,
                    )

                conflicts: list[ConflictRecord] = []
                deduped: list[str] = []
                if expected_base_version is not None and ver_before != expected_base_version:
                    conflicts.append(
                        ConflictRecord(
                            path="*",
                            reason="base_version_mismatch",
                            expected_sha256="",
                            actual_sha256="",
                            expected_version=expected_base_version,
                            actual_version=ver_before,
                        )
                    )

                paths_to_check = set(all_dirty)
                if self._check_read_set_on_commit:
                    paths_to_check |= self._read_paths

                backup_state: dict[str, tuple[bool, bytes]] = {}
                write_bytes_map: dict[str, bytes] = {}
                effective_writes: list[str] = []
                effective_deletes: list[str] = []
                new_patch_keys: list[str] = []

                for p in sorted(paths_to_check):
                    snap = self._base_snapshots.get(p)
                    if snap is None:
                        continue
                    live_exists, live_raw, _ = _BaseAccess.read_bytes(self._base, p)
                    live_sha = _sha256_bytes(live_raw) if live_exists else ABSENT_SHA256
                    live_ver = None if is_nested else self._ledger.path_version(p)

                    if p in dirty_writes:
                        new_b = _file_data_to_bytes(dirty_writes[p])
                        new_sha = _sha256_bytes(new_b)
                        write_bytes_map[p] = new_b
                        if dedup_identical_writes and live_exists and live_sha == new_sha:
                            deduped.append(p)
                            continue
                        if eff_double_check and not is_nested and new_sha != snap.sha256:
                            pk = _patch_key(p, snap.sha256, new_sha)
                            if self._ledger.has_patch_key(pk):
                                conflicts.append(
                                    ConflictRecord(
                                        path=p,
                                        reason="double_patch_detected",
                                        expected_sha256=snap.sha256,
                                        actual_sha256=live_sha,
                                        expected_version=snap.ledger_version,
                                        actual_version=live_ver,
                                    )
                                )
                                continue

                    if live_sha != snap.sha256:
                        if p in dirty_writes or p in dirty_deletes or self._check_read_set_on_commit:
                            conflicts.append(
                                ConflictRecord(
                                    path=p,
                                    reason=(
                                        "stale_read_set"
                                        if (p not in dirty_writes and p not in dirty_deletes)
                                        else "base_sha_mismatch"
                                    ),
                                    expected_sha256=snap.sha256,
                                    actual_sha256=live_sha,
                                    expected_version=snap.ledger_version,
                                    actual_version=live_ver,
                                )
                            )
                            continue

                    if (
                        not is_nested
                        and snap.ledger_version is not None
                        and live_ver is not None
                        and live_ver != snap.ledger_version
                    ):
                        conflicts.append(
                            ConflictRecord(
                                path=p,
                                reason="aba_version_mismatch",
                                expected_sha256=snap.sha256,
                                actual_sha256=live_sha,
                                expected_version=snap.ledger_version,
                                actual_version=live_ver,
                            )
                        )
                        continue

                    if p in dirty_writes:
                        backup_state[p] = (live_exists, live_raw)
                        effective_writes.append(p)
                        new_sha = _sha256_bytes(write_bytes_map[p])
                        if new_sha != snap.sha256:
                            new_patch_keys.append(_patch_key(p, snap.sha256, new_sha))
                    elif p in dirty_deletes and live_exists:
                        backup_state[p] = (live_exists, live_raw)
                        effective_deletes.append(p)

                for p in all_dirty:
                    if p in deduped or p in effective_writes or p in effective_deletes:
                        continue
                    if any(c.path == p for c in conflicts):
                        continue
                    live_exists, live_raw, _ = _BaseAccess.read_bytes(self._base, p)
                    backup_state[p] = (live_exists, live_raw)
                    if p in dirty_writes:
                        write_bytes_map[p] = _file_data_to_bytes(dirty_writes[p])
                        effective_writes.append(p)
                    elif p in dirty_deletes and live_exists:
                        effective_deletes.append(p)

                if conflicts:
                    result = CommitResult(
                        ok=False,
                        conflicts=conflicts,
                        deduped_paths=deduped,
                        error="Optimistic concurrency conflict on commit",
                        base_version_before=ver_before,
                        base_version_after=ver_before,
                    )
                    if raise_on_conflict:
                        raise OverlayConflictError(result)
                    return result

                applied_so_far: list[str] = []
                deleted_so_far: list[str] = []
                try:
                    for p in effective_writes:
                        if self._fault_injector is not None:
                            self._fault_injector("write", p)
                        _BaseAccess.write_bytes(self._base, p, write_bytes_map[p])
                        applied_so_far.append(p)
                    for p in effective_deletes:
                        if self._fault_injector is not None:
                            self._fault_injector("delete", p)
                        _BaseAccess.delete_path(self._base, p)
                        deleted_so_far.append(p)
                except Exception as exc:
                    for p in reversed(applied_so_far + deleted_so_far):
                        existed, orig_bytes = backup_state[p]
                        try:
                            if existed:
                                _BaseAccess.write_bytes(self._base, p, orig_bytes)
                            else:
                                _BaseAccess.delete_path(self._base, p)
                        except Exception:
                            pass
                    return CommitResult(
                        ok=False,
                        rolled_back_on_error=True,
                        error=f"Mid-commit fault ({type(exc).__name__}: {exc}); base restored",
                        base_version_before=ver_before,
                        base_version_after=ver_before,
                    )

                if is_nested:
                    with self._base._lock:  # type: ignore[union-attr]
                        for pk in new_patch_keys:
                            if pk not in self._base._edit_patch_keys:  # type: ignore[union-attr]
                                self._base._edit_patch_keys.append(pk)  # type: ignore[union-attr]
                    ver_after = ver_before
                else:
                    ver_after = self._ledger.record_commit(
                        applied_paths=applied_so_far,
                        deleted_paths=deleted_so_far,
                        patch_keys=new_patch_keys,
                        label=self.label,
                    )

                self._writes.clear()
                self._tombstones.clear()
                self._base_snapshots.clear()
                self._read_paths.clear()
                self._edit_patch_keys.clear()
                self._committed_count += 1
                return CommitResult(
                    ok=True,
                    applied_paths=applied_so_far,
                    deleted_paths=deleted_so_far,
                    deduped_paths=deduped,
                    base_version_before=ver_before,
                    base_version_after=ver_after,
                )

    @contextmanager
    def materialize_to_tempdir(self, prefix: str = "strata_cow_") -> Iterator[Path]:
        """Materialize the merged CoW view into an isolated temp dir for subprocess tests."""
        with tempfile.TemporaryDirectory(prefix=prefix) as tmp_str:
            tmp_root = Path(tmp_str)
            with self._lock:
                for info in self._list_all_merged_files("/"):
                    fp = _normalize_path(info["path"])
                    rel = fp.lstrip("/")
                    if not rel or ".." in PurePosixPath(rel).parts:
                        continue
                    exists, fd = self._read_merged_entry(fp)
                    if not exists or fd is None:
                        continue
                    dest = tmp_root / Path(*PurePosixPath(rel).parts)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(_file_data_to_bytes(fd))
            yield tmp_root


# ---------------------------------------------------------------------------
# Opt-In, Strictly Gated Speculation & Cascade Policy Helpers (NOT default-on)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpecVerifyDecision:
    """Decision record emitted by ``SlackGatedSpecVerifyPolicy.evaluate()``."""

    should_speculate: bool
    reason: str
    slack_ms: float
    gain_hit_ms: float
    penalty_miss_ms: float
    ev_wall_ms: float
    ev_util_ms: float


class SlackGatedSpecVerifyPolicy:
    """Opt-in gate for speculative verification derived from the Slack Barrier Theorem.

    For parallel sibling duration ``T_O``, patch duration ``T_P``, verify duration
    ``T_V``, lead time ``alpha``, and slack ``S = T_O - (T_P + T_V)``:
    - Hit gain is ``min(alpha, max(0, -S))``; whenever ``S >= 0``, hit gain is ``0``.
    - Speculation is enabled ONLY when ``free_slots >= min_free_slots`` (default 3),
      ``slack_ms < max_slack_ms`` (default -1.0 ms), ``p_hit >= min_hit_rate``
      (default 0.55), and ``ev_util_ms > ev_margin_ms`` (default 0.5 ms).
    """

    def __init__(
        self,
        *,
        max_slack_ms: float = -1.0,
        min_free_slots: int = 3,
        min_hit_rate: float = 0.55,
        ev_margin_ms: float = 0.5,
        iso_overhead_ms: float = 0.35,
        default_miss_extra_ms: float = 2.0,
        cost_lambda_ms_per_usd: float = 0.0,
    ) -> None:
        self.max_slack_ms = float(max_slack_ms)
        self.min_free_slots = int(min_free_slots)
        self.min_hit_rate = float(min_hit_rate)
        self.ev_margin_ms = float(ev_margin_ms)
        self.iso_overhead_ms = float(iso_overhead_ms)
        self.default_miss_extra_ms = float(default_miss_extra_ms)
        self.cost_lambda_ms_per_usd = float(cost_lambda_ms_per_usd)

    def evaluate(
        self,
        *,
        est_other_ms: float,
        est_patch_ms: float,
        est_verify_ms: float,
        est_lead_ms: float,
        p_hit: float,
        free_slots: int,
        miss_extra_ms: float | None = None,
        verify_cost_usd: float = 0.0,
    ) -> SpecVerifyDecision:
        miss_extra = self.default_miss_extra_ms if miss_extra_ms is None else float(miss_extra_ms)
        p = max(0.0, min(1.0, float(p_hit)))
        lead = max(0.0, min(float(est_patch_ms), float(est_lead_ms)))
        slack = float(est_other_ms) - (float(est_patch_ms) + float(est_verify_ms))
        t_ready = max(float(est_other_ms), float(est_patch_ms) + float(est_verify_ms))
        t_hit = max(float(est_other_ms), float(est_patch_ms) + float(est_verify_ms) - lead)
        gain_hit = max(0.0, t_ready - t_hit)
        t_miss = max(float(est_other_ms), float(est_patch_ms) + float(est_verify_ms) + miss_extra)
        pen_miss = max(0.0, t_miss - t_ready)
        ev_wall = p * gain_hit - (1.0 - p) * pen_miss - self.iso_overhead_ms
        waste_cost = max(0.0, float(verify_cost_usd)) * (1.0 - p)
        ev_util = ev_wall - self.cost_lambda_ms_per_usd * waste_cost

        if int(free_slots) < self.min_free_slots:
            return SpecVerifyDecision(
                False, "slot_congestion", slack, gain_hit, pen_miss, ev_wall, ev_util
            )
        if p < self.min_hit_rate:
            return SpecVerifyDecision(
                False, "low_hit_rate", slack, gain_hit, pen_miss, ev_wall, ev_util
            )
        if slack >= self.max_slack_ms:
            return SpecVerifyDecision(
                False, "non_negative_slack", slack, gain_hit, pen_miss, ev_wall, ev_util
            )
        if ev_util <= self.ev_margin_ms:
            return SpecVerifyDecision(
                False, "insufficient_ev", slack, gain_hit, pen_miss, ev_wall, ev_util
            )
        return SpecVerifyDecision(True, "ok", slack, gain_hit, pen_miss, ev_wall, ev_util)


class CascadeDriftMonitor:
    """Rolling cheap-tier accuracy and guard-escape drift monitor for cascade gating."""

    def __init__(
        self,
        *,
        window_size: int = 20,
        min_samples: int = 6,
        min_cheap_pass_rate: float = 0.35,
        max_guard_escape_rate: float = 0.10,
    ) -> None:
        self._window_size = max(1, int(window_size))
        self._min_samples = max(1, int(min_samples))
        self.min_cheap_pass_rate = float(min_cheap_pass_rate)
        self.max_guard_escape_rate = float(max_guard_escape_rate)
        self._cheap_passes: deque[bool] = deque(maxlen=self._window_size)
        self._escapes: deque[bool] = deque(maxlen=self._window_size)
        self._lock = threading.Lock()

    def record(self, *, cheap_guard_passed: bool, guard_escaped: bool = False) -> None:
        with self._lock:
            self._cheap_passes.append(bool(cheap_guard_passed))
            self._escapes.append(bool(guard_escaped))

    @property
    def cheap_pass_rate(self) -> float | None:
        with self._lock:
            if not self._cheap_passes:
                return None
            return sum(self._cheap_passes) / len(self._cheap_passes)

    @property
    def guard_escape_rate(self) -> float | None:
        with self._lock:
            if not self._escapes:
                return None
            return sum(self._escapes) / len(self._escapes)

    def should_bypass_cheap(self) -> tuple[bool, str]:
        with self._lock:
            n = len(self._cheap_passes)
            if n < self._min_samples:
                return False, "warming_up"
            pass_rate = sum(self._cheap_passes) / n
            esc_rate = sum(self._escapes) / len(self._escapes)
            if esc_rate > self.max_guard_escape_rate:
                return True, f"guard_escape_drift({esc_rate:.2f}>{self.max_guard_escape_rate:.2f})"
            if pass_rate < self.min_cheap_pass_rate:
                return True, f"cheap_pass_drift({pass_rate:.2f}<{self.min_cheap_pass_rate:.2f})"
            return False, "healthy"


@dataclass
class CascadeAttemptResult:
    role: Literal["cheap", "strong"]
    payload: Any
    cost_usd: float
    guard_ok: bool
    guard_detail: str
    wall_ms: float
    committed: bool = False
    rolled_back: bool = False


@dataclass
class CascadeRunResult:
    """Structured outcome of ``CoWStaggeredCascadeRunner.run()``."""

    committed: bool
    winner_role: Literal["cheap", "strong"] | None
    winner_payload: Any
    mode_used: Literal["staggered_cascade", "sequential_cascade", "strong_bypass"]
    gate_reason: str
    escalated: bool
    stagger_triggered: bool
    total_cost_usd: float
    wall_to_commit_ms: float
    drain_extra_ms: float
    rollback_count: int
    attempts: list[CascadeAttemptResult] = field(default_factory=list)


async def _maybe_await(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    res = fn(*args, **kwargs)
    if inspect.isawaitable(res):
        return await res
    return res


def _normalize_guard_output(raw: Any) -> tuple[bool, str]:
    if isinstance(raw, tuple) and len(raw) == 2:
        return bool(raw[0]), str(raw[1])
    return bool(raw), ""


class CoWStaggeredCascadeRunner:
    """Opt-in CoW-isolated cross-model cascade with cost-ratio & drift gating.

    - Requires ``strong_cost_per_unit / cheap_cost_per_unit >= cost_ratio_min``
      (default ``5.0``) before enabling staggered parallel racing. Below that
      threshold (e.g., Anthropic haiku/sonnet ~2.3x–3.0x), falls back cleanly to
      ``sequential_cascade`` (or ``strong_bypass``) to avoid the double-bill trap.
    - When ``drain_loser=True`` (default), any already-started losing coroutine
      is drained and its incurred cost included in ``total_cost_usd`` for honest
      cost accounting while its CoW overlay is rolled back cleanly.
    """

    def __init__(
        self,
        *,
        cheap_cost_per_unit: float,
        strong_cost_per_unit: float,
        stagger_timeout_s: float = 14.5,
        cost_ratio_min: float = 5.0,
        fallback_on_low_ratio: Literal["sequential", "strong"] = "sequential",
        drift_monitor: CascadeDriftMonitor | None = None,
        drain_loser: bool = True,
    ) -> None:
        self.cheap_cost_per_unit = max(1e-12, float(cheap_cost_per_unit))
        self.strong_cost_per_unit = max(0.0, float(strong_cost_per_unit))
        self.stagger_timeout_s = max(0.001, float(stagger_timeout_s))
        self.cost_ratio_min = float(cost_ratio_min)
        self.fallback_on_low_ratio = fallback_on_low_ratio
        self.drift_monitor = drift_monitor or CascadeDriftMonitor()
        self.drain_loser = bool(drain_loser)

    @property
    def cost_ratio(self) -> float:
        return self.strong_cost_per_unit / self.cheap_cost_per_unit

    def select_mode(self) -> tuple[Literal["staggered_cascade", "sequential_cascade", "strong_bypass"], str]:
        drifted, d_reason = self.drift_monitor.should_bypass_cheap()
        if drifted:
            return "strong_bypass", d_reason
        if self.cost_ratio < self.cost_ratio_min:
            if self.fallback_on_low_ratio == "strong":
                return "strong_bypass", f"low_cost_ratio({self.cost_ratio:.2f}<{self.cost_ratio_min:.2f})"
            return "sequential_cascade", f"low_cost_ratio({self.cost_ratio:.2f}<{self.cost_ratio_min:.2f})"
        return "staggered_cascade", "ok"

    async def _exec_attempt(
        self,
        role: Literal["cheap", "strong"],
        overlay: TransactionalOverlayBackend,
        worker_fn: Callable[..., Any],
        guard_fn: Callable[[TransactionalOverlayBackend, Any], Any],
        feedback: str = "",
    ) -> tuple[CascadeAttemptResult, TransactionalOverlayBackend]:
        t0 = time.perf_counter()
        try:
            sig = inspect.signature(worker_fn)
            if "feedback" in sig.parameters:
                raw_out = await _maybe_await(worker_fn, overlay, feedback=feedback)
            else:
                raw_out = await _maybe_await(worker_fn, overlay)
        except asyncio.CancelledError:
            overlay.rollback()
            raise
        except Exception as exc:
            wall_ms = (time.perf_counter() - t0) * 1000.0
            return (
                CascadeAttemptResult(
                    role=role,
                    payload=None,
                    cost_usd=0.0,
                    guard_ok=False,
                    guard_detail=f"{type(exc).__name__}: {exc}",
                    wall_ms=wall_ms,
                ),
                overlay,
            )

        cost = 0.0
        payload = raw_out
        if isinstance(raw_out, tuple) and len(raw_out) == 2 and isinstance(raw_out[1], (int, float)):
            payload, cost = raw_out[0], max(0.0, float(raw_out[1]))
        elif isinstance(raw_out, dict) and "cost_usd" in raw_out:
            cost = max(0.0, float(raw_out["cost_usd"]))

        guard_ok, guard_detail = _normalize_guard_output(await _maybe_await(guard_fn, overlay, payload))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return (
            CascadeAttemptResult(
                role=role,
                payload=payload,
                cost_usd=cost,
                guard_ok=guard_ok,
                guard_detail=guard_detail,
                wall_ms=wall_ms,
            ),
            overlay,
        )

    async def run(
        self,
        parent_overlay: TransactionalOverlayBackend,
        *,
        cheap_fn: Callable[..., Any],
        strong_fn: Callable[..., Any],
        guard_fn: Callable[[TransactionalOverlayBackend, Any], Any],
    ) -> CascadeRunResult:
        mode, gate_reason = self.select_mode()
        t0 = time.perf_counter()
        attempts: list[CascadeAttemptResult] = []
        rollback_count = 0
        escalated = False
        stagger_triggered = False
        drain_extra_ms = 0.0

        def _try_commit(att: CascadeAttemptResult, ov: TransactionalOverlayBackend) -> bool:
            nonlocal rollback_count
            if att.guard_ok and ov.commit().ok:
                att.committed = True
                return True
            ov.rollback()
            att.rolled_back = True
            rollback_count += 1
            return False

        if mode == "strong_bypass":
            ov_s = parent_overlay.fork(label="cascade_strong_bypass")
            att_s, ov_s = await self._exec_attempt("strong", ov_s, strong_fn, guard_fn)
            attempts.append(att_s)
            committed = _try_commit(att_s, ov_s)
            return CascadeRunResult(
                committed=committed,
                winner_role="strong" if committed else None,
                winner_payload=att_s.payload if committed else None,
                mode_used=mode,
                gate_reason=gate_reason,
                escalated=True,
                stagger_triggered=False,
                total_cost_usd=round(sum(a.cost_usd for a in attempts), 8),
                wall_to_commit_ms=(time.perf_counter() - t0) * 1000.0,
                drain_extra_ms=0.0,
                rollback_count=rollback_count,
                attempts=attempts,
            )

        ov_c = parent_overlay.fork(label="cascade_cheap")
        if mode == "sequential_cascade":
            att_c, ov_c = await self._exec_attempt("cheap", ov_c, cheap_fn, guard_fn)
            attempts.append(att_c)
            self.drift_monitor.record(cheap_guard_passed=att_c.guard_ok)
            if _try_commit(att_c, ov_c):
                return CascadeRunResult(
                    committed=True,
                    winner_role="cheap",
                    winner_payload=att_c.payload,
                    mode_used=mode,
                    gate_reason=gate_reason,
                    escalated=False,
                    stagger_triggered=False,
                    total_cost_usd=round(att_c.cost_usd, 8),
                    wall_to_commit_ms=(time.perf_counter() - t0) * 1000.0,
                    drain_extra_ms=0.0,
                    rollback_count=rollback_count,
                    attempts=attempts,
                )
            escalated = True
            ov_s = parent_overlay.fork(label="cascade_strong_seq")
            att_s, ov_s = await self._exec_attempt(
                "strong", ov_s, strong_fn, guard_fn, feedback=att_c.guard_detail
            )
            attempts.append(att_s)
            committed = _try_commit(att_s, ov_s)
            return CascadeRunResult(
                committed=committed,
                winner_role="strong" if committed else None,
                winner_payload=att_s.payload if committed else None,
                mode_used=mode,
                gate_reason=gate_reason,
                escalated=True,
                stagger_triggered=False,
                total_cost_usd=round(sum(a.cost_usd for a in attempts), 8),
                wall_to_commit_ms=(time.perf_counter() - t0) * 1000.0,
                drain_extra_ms=0.0,
                rollback_count=rollback_count,
                attempts=attempts,
            )

        # staggered_cascade mode
        task_c = asyncio.create_task(self._exec_attempt("cheap", ov_c, cheap_fn, guard_fn))
        done, _ = await asyncio.wait({task_c}, timeout=self.stagger_timeout_s)
        if done:
            att_c, ov_c = task_c.result()
            attempts.append(att_c)
            self.drift_monitor.record(cheap_guard_passed=att_c.guard_ok)
            if _try_commit(att_c, ov_c):
                return CascadeRunResult(
                    committed=True,
                    winner_role="cheap",
                    winner_payload=att_c.payload,
                    mode_used=mode,
                    gate_reason=gate_reason,
                    escalated=False,
                    stagger_triggered=False,
                    total_cost_usd=round(att_c.cost_usd, 8),
                    wall_to_commit_ms=(time.perf_counter() - t0) * 1000.0,
                    drain_extra_ms=0.0,
                    rollback_count=rollback_count,
                    attempts=attempts,
                )
            escalated = True
            ov_s = parent_overlay.fork(label="cascade_strong_esc")
            att_s, ov_s = await self._exec_attempt(
                "strong", ov_s, strong_fn, guard_fn, feedback=att_c.guard_detail
            )
            attempts.append(att_s)
            committed = _try_commit(att_s, ov_s)
            return CascadeRunResult(
                committed=committed,
                winner_role="strong" if committed else None,
                winner_payload=att_s.payload if committed else None,
                mode_used=mode,
                gate_reason=gate_reason,
                escalated=True,
                stagger_triggered=False,
                total_cost_usd=round(sum(a.cost_usd for a in attempts), 8),
                wall_to_commit_ms=(time.perf_counter() - t0) * 1000.0,
                drain_extra_ms=0.0,
                rollback_count=rollback_count,
                attempts=attempts,
            )

        # Stagger timeout elapsed -> launch strong concurrently inside its own forked overlay.
        stagger_triggered = True
        escalated = True
        ov_s = parent_overlay.fork(label="cascade_strong_stag")
        task_s = asyncio.create_task(self._exec_attempt("strong", ov_s, strong_fn, guard_fn))
        pending: set[asyncio.Task[tuple[CascadeAttemptResult, TransactionalOverlayBackend]]] = {
            task_c,
            task_s,
        }
        committed = False
        winner_role: Literal["cheap", "strong"] | None = None
        winner_payload: Any = None
        wall_to_commit_ms = 0.0

        while pending and not committed:
            done_set, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for dt in done_set:
                att, ov = dt.result()
                attempts.append(att)
                if att.role == "cheap":
                    self.drift_monitor.record(cheap_guard_passed=att.guard_ok)
                if not committed and _try_commit(att, ov):
                    committed = True
                    winner_role = att.role
                    winner_payload = att.payload
                    wall_to_commit_ms = (time.perf_counter() - t0) * 1000.0
                elif not att.rolled_back:
                    ov.rollback()
                    att.rolled_back = True
                    rollback_count += 1

        if not wall_to_commit_ms:
            wall_to_commit_ms = (time.perf_counter() - t0) * 1000.0

        if pending:
            d0 = time.perf_counter()
            if self.drain_loser:
                rem_results = await asyncio.gather(*pending, return_exceptions=True)
                for rem in rem_results:
                    if isinstance(rem, tuple):
                        rem_att, rem_ov = rem
                        if rem_att.role == "cheap":
                            self.drift_monitor.record(cheap_guard_passed=rem_att.guard_ok)
                        rem_ov.rollback()
                        rem_att.rolled_back = True
                        rollback_count += 1
                        attempts.append(rem_att)
            else:
                for ptask in pending:
                    ptask.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                rollback_count += len(pending)
            drain_extra_ms = (time.perf_counter() - d0) * 1000.0

        return CascadeRunResult(
            committed=committed,
            winner_role=winner_role,
            winner_payload=winner_payload,
            mode_used=mode,
            gate_reason=gate_reason,
            escalated=escalated,
            stagger_triggered=stagger_triggered,
            total_cost_usd=round(sum(a.cost_usd for a in attempts), 8),
            wall_to_commit_ms=wall_to_commit_ms,
            drain_extra_ms=drain_extra_ms,
            rollback_count=rollback_count,
            attempts=attempts,
        )


__all__ = [
    "ABSENT_SHA256",
    "BaseSnapshot",
    "CascadeAttemptResult",
    "CascadeDriftMonitor",
    "CascadeRunResult",
    "CommitLedger",
    "CommitResult",
    "ConflictRecord",
    "CoWStaggeredCascadeRunner",
    "OverlayConflictError",
    "SlackGatedSpecVerifyPolicy",
    "SpecVerifyDecision",
    "TransactionalOverlayBackend",
]
