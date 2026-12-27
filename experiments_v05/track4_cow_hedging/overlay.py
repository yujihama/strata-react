"""Zero-dependency in-memory Copy-on-Write filesystem overlay for deepagents.

Provides:
- ``CommitLedger``: optional shared monotonic version ledger catching true
  A->C->A ABA updates across sibling/sequential overlays, plus duplicate-patch
  fingerprinting to prevent accidental double-patching.
- ``TransactionalOverlayBackend(BackendProtocol)``: thread-safe in-memory CoW
  overlay wrapping ANY ``deepagents`` ``BackendProtocol`` (including
  ``FilesystemBackend`` or another ``TransactionalOverlayBackend`` via
  ``fork()``), with base-SHA optimistic concurrency control, atomic
  ``commit()`` with backup-journal rollback on mid-commit I/O faults,
  ``rollback()``, and ``materialize_to_tempdir()`` for real subprocess
  ``pytest`` / ``unittest`` execution.
- ``TransactionalEAGExecutor``: wraps ``strata_react.eag.EAGExecutor`` so
  multi-file wave mutations run in an isolated overlay, auto-rollback on
  ``abort_all`` guard trips or exceptions, isolate mutating ``hedge_group``
  siblings inside forked child overlays, and commit atomically on success.

Dependencies: Python stdlib + ``deepagents.backends.protocol`` only.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import inspect
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import threading
import time
from typing import Any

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
_TOMBSTONE = object()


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
    """Convert a single glob segment (no '/') into a regex fragment.

    Respects leading-dot exclusion: a wildcard at segment start does not match '.'.
    """
    out: list[str] = []
    i = 0
    n = len(seg)
    leading_wildcard = n > 0 and seg[0] in ("*", "?")
    if leading_wildcard:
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
    """Expand shallow/nested {a,b} brace expressions with a safety cap."""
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
            # Split top-level commas inside { ... }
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
            prefix = item[:start]
            suffix = item[end + 1 :]
            expanded_any = True
            for p in parts:
                next_results.append(prefix + p + suffix)
                if len(next_results) > limit:
                    raise ValueError(f"Glob brace expansion exceeded limit ({limit}): {pattern!r}")
        results = next_results
        if not expanded_any:
            return results


def _compile_glob_matcher(pattern: str) -> Callable[[str], bool]:
    """Compile a BackendProtocol-compatible glob matcher for relative POSIX paths.

    Contract matches ``deepagents.backends.protocol.BackendProtocol.glob``:
    - Patterns without '/' match the basename at any depth.
    - Patterns with '/' match relative to search root with '**' support.
    - Leading '/' anchors to search root.
    - '**' does not descend into dot-directories.
    - Wildcard at segment start does not match a leading dot.
    - '..' segments are rejected with ValueError.
    """
    if not pattern:
        return lambda _rel: False
    raw = pattern.replace("\\", "/")
    raw_segs = [s for s in raw.split("/") if s]
    if ".." in raw_segs:
        raise ValueError(f"Glob pattern must not contain '..': {pattern!r}")

    anchored = raw.startswith("/")
    has_slash = "/" in raw
    expanded = _expand_braces(raw.lstrip("/") if anchored else raw)

    regexes: list[re.Pattern[str]] = []
    for pat in expanded:
        segs = [s for s in pat.split("/") if s]
        if not segs:
            continue
        if not has_slash:
            # Match basename at any depth (including inside dot-dirs if literal dot).
            seg_rx = _glob_segment_to_regex(segs[0])
            regexes.append(re.compile(rf"(?:^|/){seg_rx}$"))
            continue

        rx_parts: list[str] = ["^"]
        idx = 0
        while idx < len(segs):
            seg = segs[idx]
            if seg == "**":
                if idx == len(segs) - 1:
                    rx_parts.append(r"(?:(?!\.)[^/]+(?:/(?!\.)[^/]+)*)?")
                else:
                    rx_parts.append(r"(?:(?!\.)[^/]+/)*")
                idx += 1
                continue
            rx_parts.append(_glob_segment_to_regex(seg))
            if idx < len(segs) - 1:
                rx_parts.append("/")
            idx += 1
        rx_parts.append("$")
        regexes.append(re.compile("".join(rx_parts)))

    def _match(rel_path: str) -> bool:
        norm_rel = rel_path.replace("\\", "/").lstrip("/")
        if not norm_rel:
            return False
        return any(rx.search(norm_rel) is not None for rx in regexes)

    return _match


def _is_crlf_only(content: str) -> bool:
    if "\r\n" not in content:
        return False
    return "\n" not in content.replace("\r\n", "") and "\r" not in content.replace("\r\n", "")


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
    enc = fd.get("encoding", "utf-8")
    raw = fd.get("content", "")
    if enc == "base64":
        return base64.b64decode(raw.encode("ascii"))
    return raw.encode("utf-8")


def _bytes_to_file_data(data: bytes, *, created_at: str | None = None) -> FileData:
    try:
        text = data.decode("utf-8")
        return _make_file_data(text, encoding="utf-8", created_at=created_at)
    except UnicodeDecodeError:
        b64 = base64.b64encode(data).decode("ascii")
        return _make_file_data(b64, encoding="base64", created_at=created_at)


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
    sliced = _normalize_newlines("".join(lines[eff_offset:end_idx]))
    out_fd = dict(fd)
    out_fd["content"] = sliced
    next_offset = end_idx if end_idx < total_lines else None
    return ReadResult(
        file_data=out_fd,  # type: ignore[arg-type]
        total_lines=total_lines,
        start_line=eff_offset + 1,
        end_line=end_idx,
        next_offset=next_offset,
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


@dataclass(frozen=True)
class BaseSnapshot:
    """Captured base-layer identity at first overlay touch (detects stale-SHA + ABA)."""

    path: str
    sha256: str
    ledger_version: int | None = None
    existed: bool = True


@dataclass(frozen=True)
class ConflictRecord:
    """Structured optimistic-concurrency or double-patch conflict detail."""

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
    """Raised when ``commit(raise_on_conflict=True)`` fails OCC or ABA checks."""

    def __init__(self, result: CommitResult) -> None:
        self.result = result
        summary = ", ".join(f"{c.path} ({c.reason})" for c in result.conflicts[:5])
        super().__init__(result.error or f"Overlay commit conflict: {summary}")


class CommitLedger:
    """Shared lock + monotonic version + patch-fingerprint ledger per root backend.

    Prevents:
    1. True ABA updates (A -> C -> A) that a content-hash check alone cannot see.
    2. Torn multi-file commits across concurrent sibling overlays.
    3. Double-patching (applying the exact same patch fingerprint twice).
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


def _patch_key(path: str, old_sha: str, new_sha: str) -> str:
    return f"{path}:{old_sha[:16]}->{new_sha[:16]}"


class _BaseAccess:
    """Internal helper to read/list/write raw bytes on any BackendProtocol uniformly."""

    @staticmethod
    def _root_backend(backend: BackendProtocol) -> BackendProtocol:
        cur: Any = backend
        while isinstance(cur, TransactionalOverlayBackend):
            cur = cur._base
        return cur

    @staticmethod
    def read_bytes(backend: BackendProtocol, path: str) -> tuple[bool, bytes, FileData | None]:
        """Return (exists, raw_bytes, file_data) without raising on missing files."""
        norm = _normalize_path(path)
        if isinstance(backend, TransactionalOverlayBackend):
            with backend._lock:
                if norm in backend._writes:
                    fd = backend._writes[norm]
                    return True, _file_data_to_bytes(fd), dict(fd)  # type: ignore[arg-type]
                if norm in backend._tombstones:
                    return False, b"", None
            return _BaseAccess.read_bytes(backend._base, norm)

        # Prefer download_files for lossless byte access (handles binary + exact trailing newlines).
        if type(backend).download_files is not BackendProtocol.download_files:
            try:
                resp = backend.download_files([norm])
                if resp:
                    item = resp[0]
                    if item.error is None and item.content is not None:
                        return True, bytes(item.content), _bytes_to_file_data(bytes(item.content))
                    if item.error == FILE_NOT_FOUND or _is_missing_error(str(item.error or "")):
                        return False, b"", None
                    if item.error == IS_DIRECTORY:
                        return False, b"", None
            except (NotImplementedError, ValueError, OSError):
                pass

        # Fallback to read() with very large limit.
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
        """Enumerate all regular files under root_path on any BackendProtocol."""
        norm_root = _normalize_path(root_path)
        if isinstance(backend, TransactionalOverlayBackend):
            return backend._list_all_merged_files(norm_root)

        # First try glob("**/*", path=norm_root) which returns regular files only.
        if type(backend).glob is not BackendProtocol.glob:
            try:
                gres = backend.glob("**/*", path=norm_root)
                if gres.error is None and gres.matches is not None:
                    # Also include top-level dotfiles via recursive ls fallback if needed.
                    out: dict[str, FileInfo] = {}
                    for m in gres.matches:
                        mp = _normalize_path(m["path"])
                        info: FileInfo = dict(m)  # type: ignore[assignment]
                        info["path"] = mp
                        out[mp] = info
                    # Check hidden dotfiles via ls at norm_root (non-heavy).
                    if type(backend).ls is not BackendProtocol.ls:
                        _BaseAccess._walk_ls_collect(backend, norm_root, out, max_depth=8)
                    return list(out.values())
            except (NotImplementedError, ValueError, OSError):
                pass

        out = {}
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
                else:
                    if ep not in out:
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

        # Fallback: decode utf-8 and use write() (or overwrite via delete+write if backend rejects).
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

        # Special handling for FilesystemBackend-like backends exposing root_dir without delete().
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
        raise NotImplementedError(f"Base backend {type(backend).__name__} does not support delete({norm!r})")


class TransactionalOverlayBackend(BackendProtocol):
    """In-memory Copy-on-Write transactional overlay wrapping any BackendProtocol.

    Features:
    - Full ``BackendProtocol`` surface: ``ls``, ``read``, ``write``, ``edit``,
      ``delete``, ``grep``, ``glob``, ``upload_files``, ``download_files`` (+ async).
    - Nested isolation via ``fork()`` for concurrent hedged subagents / waves.
    - Optimistic concurrency control (base SHA-256 + optional shared ``CommitLedger``
      for true A->C->A ABA detection + read-set serializability + patch-key dedup).
    - Atomic ``commit()`` with backup-journal recovery on mid-commit I/O error.
    - ``materialize_to_tempdir()`` for running real subprocess ``pytest``/``unittest``.
    """

    def __init__(
        self,
        base: BackendProtocol,
        *,
        ledger: CommitLedger | None = None,
        label: str = "overlay",
        check_read_set_on_commit: bool = False,
        prevent_double_patch: bool = True,
        require_base_unchanged_for_edit: bool = True,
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
        self._require_base_unchanged_for_edit = bool(require_base_unchanged_for_edit)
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
        # Check staged paths cleanly under lock.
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

    def fork(self, *, label: str = "fork", check_read_set_on_commit: bool | None = None) -> TransactionalOverlayBackend:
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
            require_base_unchanged_for_edit=self._require_base_unchanged_for_edit,
        )

    def _snapshot_base_if_needed(self, norm_path: str) -> BaseSnapshot:
        """Capture base SHA-256 + ledger path version on first touch (idempotent)."""
        if norm_path in self._base_snapshots:
            return self._base_snapshots[norm_path]
        exists, raw, _fd = _BaseAccess.read_bytes(self._base, norm_path)
        sha = _sha256_bytes(raw) if exists else ABSENT_SHA256
        # When wrapping another overlay, only record ledger version if base is root.
        ver = None if isinstance(self._base, TransactionalOverlayBackend) else self._ledger.path_version(norm_path)
        snap = BaseSnapshot(path=norm_path, sha256=sha, ledger_version=ver, existed=exists)
        self._base_snapshots[norm_path] = snap
        return snap

    def _read_merged_entry(self, norm_path: str) -> tuple[bool, FileData | None]:
        """Read current merged entry (overlay write -> tombstone -> base)."""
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
                if not _is_under_path(mp, norm_root):
                    continue
                if mp in self._tombstones:
                    continue
                item: FileInfo = dict(info)  # type: ignore[assignment]
                item["path"] = mp
                merged[mp] = item
            for wp, fd in self._writes.items():
                if not _is_under_path(wp, norm_root):
                    continue
                raw_len = len(_file_data_to_bytes(fd))
                merged[wp] = {
                    "path": wp,
                    "is_dir": False,
                    "size": raw_len,
                    "modified_at": fd.get("modified_at", _utc_now_iso()),
                }
        return [merged[k] for k in sorted(merged.keys())]

    def _ensure_not_directory_conflict(self, norm_path: str) -> str | None:
        if norm_path == "/":
            return IS_DIRECTORY
        prefix = norm_path + "/"
        for wp in self._writes:
            if wp.startswith(prefix):
                return IS_DIRECTORY
        for info in _BaseAccess.list_all_files(self._base, norm_path):
            ip = _normalize_path(info["path"])
            if ip.startswith(prefix) and ip not in self._tombstones:
                return IS_DIRECTORY
        return None

    # ------------------------------------------------------------------
    # BackendProtocol implementation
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
                # Listing a file directly returns that file.
                entries_map[fp] = info
                continue
            if not fp.startswith(prefix):
                continue
            rel = fp[len(prefix) :]
            if "/" in rel:
                child_dir = prefix + rel.split("/", 1)[0]
                if child_dir not in entries_map:
                    entries_map[child_dir] = {"path": child_dir, "is_dir": True}
            else:
                entries_map[fp] = info

        if not entries_map and norm != "/":
            return LsResult(entries=[])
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
            new_bytes = content.encode("utf-8")
            new_sha = _sha256_bytes(new_bytes)
            self._tombstones.discard(norm)
            self._writes[norm] = _make_file_data(content, encoding="utf-8", created_at=created_at)
            # Only track patch key when mutating content relative to base snapshot.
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
            current = fd.get("content", "")
            rep = _perform_string_replacement(current, old_string, new_string, replace_all=replace_all)
            if isinstance(rep, str):
                return EditResult(error=rep)
            updated, occurrences = rep
            new_sha = _sha256_bytes(updated.encode("utf-8"))
            self._tombstones.discard(norm)
            self._writes[norm] = _make_file_data(
                updated,
                encoding="utf-8",
                created_at=fd.get("created_at"),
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
            all_files = self._list_all_merged_files(norm_root)
            for info in all_files:
                fp = info["path"]
                if glob_matcher is not None and not glob_matcher(_relative_to_root(fp, norm_root)):
                    continue
                exists, fd = self._read_merged_entry(fp)
                if not exists or fd is None or fd.get("encoding") == "base64":
                    continue
                content = _normalize_newlines(fd.get("content", ""))
                for line_num, line in enumerate(content.split("\n"), 1):
                    hay = line.casefold() if ignore_case else line
                    if needle in hay:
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
        all_files = self._list_all_merged_files(norm_root)
        matches: list[FileInfo] = [
            info
            for info in all_files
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
                        data,
                        created_at=existing_fd.get("created_at") if existing_fd else None,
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
                            path=raw_path,
                            content=_file_data_to_bytes(fd),
                            error=None,
                        )
                    )
                    continue
                dir_err = self._ensure_not_directory_conflict(norm)
                if dir_err == IS_DIRECTORY:
                    responses.append(
                        FileDownloadResponse(path=raw_path, content=None, error=IS_DIRECTORY)
                    )
                else:
                    responses.append(
                        FileDownloadResponse(path=raw_path, content=None, error=FILE_NOT_FOUND)
                    )
        return responses

    # ------------------------------------------------------------------
    # Transactional API: diff / commit / rollback / materialize
    # ------------------------------------------------------------------

    def diff(self) -> dict[str, dict[str, Any]]:
        """Summarize staged writes and deletes with base vs overlay SHA-256."""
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
        """Discard all staged writes, tombstones, snapshots, and read-set cleanly."""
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
        """Atomically validate OCC/ABA/double-patch checks and flush staged ops to base.

        If validation fails, NO bytes are written to ``base``.
        If an I/O exception occurs mid-flush, every already-mutated base path is
        restored from an in-memory backup journal before returning/re-raising.
        """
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

                    # Check base SHA mismatch (external or sibling modification)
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

                    # Check ledger path version mismatch (catches true A->C->A ABA!)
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
                    elif p in dirty_deletes:
                        if live_exists:
                            backup_state[p] = (live_exists, live_raw)
                            effective_deletes.append(p)

                # Handle any dirty path not in _base_snapshots (safety fallback).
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

                # Phase 2: apply staged ops with backup-journal recovery on mid-commit fault.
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
                    # Compensate in reverse order to restore atomicity.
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

                # Phase 3: update shared ledger ONLY when committing to root base
                # (nested forks bump ledger when root overlay commits to real base).
                if is_nested:
                    # Also propagate patch keys into parent overlay so double-patches are tracked.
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
        """Materialize the exact merged CoW view into an isolated temporary directory.

        Never modifies the underlying base backend or workspace directory.
        Safe for launching real subprocess ``pytest`` / ``unittest`` verifiers.
        """
        with tempfile.TemporaryDirectory(prefix=prefix) as tmp_str:
            tmp_root = Path(tmp_str)
            with self._lock:
                all_files = self._list_all_merged_files("/")
                for info in all_files:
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
# Transactional EAG Execution Wrapper (zero edits to src/strata_react/)
# ---------------------------------------------------------------------------

_MUTATING_OPS = {"write", "edit", "delete", "upload_files"}
_BACKEND_OPS = {"ls", "read", "write", "edit", "delete", "grep", "glob"}


@dataclass
class TransactionalWaveMeta:
    """Audit record attached to each ``TransactionalEAGExecutor.execute()`` report."""

    committed: bool
    rolled_back: bool
    staged_paths: list[str]
    applied_paths: list[str]
    deleted_paths: list[str]
    conflicts: list[ConflictRecord]
    winning_hedge_nodes: dict[str, str]
    discarded_hedge_rollbacks: int
    base_version_before: int
    base_version_after: int


class TransactionalEAGExecutor:
    """Wraps ``strata_react.eag.EAGExecutor`` with CoW wave atomicity & hedge isolation.

    - All backend file operations in an EAG plan execute inside a fresh wave-level
      ``TransactionalOverlayBackend`` so multi-file edits compose cleanly within a
      wave and custom guard/verifier tools can inspect the staged overlay via
      ``active_overlay`` (e.g., ``materialize_to_tempdir()`` for subprocess ``unittest``).
    - If an ``abort_all`` EpistemicGuard trips (or any fatal exception occurs), the
      entire wave overlay is rolled back — ZERO partial multi-file edits hit base.
    - Mutating nodes sharing a ``hedge_group`` run in separate forked child overlays;
      only the guard-passing winner commits to the wave overlay, losers rollback cleanly.
    - Wave-end commit runs OCC/ABA/double-patch validation against the base backend.
    """

    def __init__(
        self,
        base_backend: BackendProtocol,
        handle_store: Any,
        *,
        extra_tools: Mapping[str, Callable[..., Any]] | None = None,
        enable_guards: bool = True,
        enable_parallel: bool = True,
        enable_handles: bool = True,
        prevent_double_patch: bool = True,
        dedup_identical_writes: bool = False,
        ledger: CommitLedger | None = None,
    ) -> None:
        self._base_backend = base_backend
        self._handle_store = handle_store
        self._extra_tools = dict(extra_tools or {})
        self._enable_guards = enable_guards
        self._enable_parallel = enable_parallel
        self._enable_handles = enable_handles
        self._prevent_double_patch = prevent_double_patch
        self._dedup_identical_writes = dedup_identical_writes
        self._ledger = ledger or (
            base_backend.ledger
            if isinstance(base_backend, TransactionalOverlayBackend)
            else CommitLedger()
        )

    @property
    def ledger(self) -> CommitLedger:
        return self._ledger

    def _build_overlay_tools(
        self,
        overlay: TransactionalOverlayBackend,
    ) -> dict[str, Any]:
        from strata_react.agent import make_backend_tools

        tools: dict[str, Any] = {t.name: t for t in make_backend_tools(overlay)}
        # Add delete tool backed by overlay
        def _delete(file_path: str) -> Any:
            res = overlay.delete(file_path)
            if res.error:
                return f"ERROR: {res.error}"
            return {"ok": True, "path": res.path}

        tools["delete"] = _delete
        for name, fn in self._extra_tools.items():
            # Extra tools that accept `_overlay` receive the active transactional overlay.
            try:
                sig = inspect.signature(fn)
                accepts_overlay = "_overlay" in sig.parameters
            except (TypeError, ValueError):
                accepts_overlay = False
            if accepts_overlay:
                if inspect.iscoroutinefunction(fn):
                    async def _awrap(_fn=fn, _ov=overlay, **kw: Any) -> Any:
                        return await _fn(_overlay=_ov, **kw)
                    tools[name] = _awrap
                else:
                    def _wrap(_fn=fn, _ov=overlay, **kw: Any) -> Any:
                        return _fn(_overlay=_ov, **kw)
                    tools[name] = _wrap
            else:
                tools[name] = fn
        return tools

    async def execute(self, plan: Any) -> Any:
        from strata_react.eag import EAGExecutor

        wave_overlay = TransactionalOverlayBackend(
            self._base_backend,
            ledger=self._ledger,
            label=f"eag_wave:{plan.goal_note[:24] or 'unnamed'}",
            prevent_double_patch=self._prevent_double_patch,
        )
        ver_before = self._ledger.global_version
        winning_hedge_nodes: dict[str, str] = {}
        discarded_rollbacks = 0

        # Detect mutating hedge groups: isolate each sibling in its own forked child overlay.
        hedge_groups: dict[str, list[Any]] = {}
        for node in plan.nodes:
            hg = node.args.get("_hedge_group")
            if hg:
                hedge_groups.setdefault(str(hg), []).append(node)
        mutating_hedge_nodes: dict[str, str] = {}
        for hg, members in hedge_groups.items():
            if len(members) >= 2 and any(
                (m.op.split(".")[-1] in _MUTATING_OPS) for m in members
            ):
                for m in members:
                    mutating_hedge_nodes[m.node_id] = hg

        child_overlays: dict[str, TransactionalOverlayBackend] = {}
        for nid in mutating_hedge_nodes:
            child_overlays[nid] = wave_overlay.fork(label=f"hedge:{nid}")

        tools = self._build_overlay_tools(wave_overlay)
        executor = EAGExecutor(
            tools=tools,
            handle_store=self._handle_store,
            register_dp_ops=True,
            enable_guards=self._enable_guards,
            enable_parallel=self._enable_parallel,
            enable_handles=self._enable_handles,
        )

        # If there are mutating hedge siblings, run them via per-node isolated call wrappers
        # so sibling writes/edits never clobber each other inside the wave overlay.
        patched_tools = dict(executor._tools)
        # Check per-node mutating hedge isolation using synthetic per-node op names.
        if mutating_hedge_nodes:
            # Assign dedicated synthetic op names per hedged mutating node so EAGExecutor
            # dispatches each sibling cleanly into its own isolated child overlay.
            from strata_react.types import EAGNode, EAGPlan

            new_nodes: list[EAGNode] = []
            for n in plan.nodes:
                if n.node_id in mutating_hedge_nodes:
                    child_ov = child_overlays[n.node_id]
                    synth_op = f"__cow_{n.node_id}__{n.op}"
                    child_tools = self._build_overlay_tools(child_ov)
                    base_op = n.op if n.op in child_tools else n.op.split(".")[-1]
                    patched_tools[synth_op] = child_tools[base_op]
                    new_nodes.append(
                        EAGNode(
                            node_id=n.node_id,
                            op=synth_op,
                            args=dict(n.args),
                            depends_on=list(n.depends_on),
                            guards=list(n.guards),
                            speculative=n.speculative,
                        )
                    )
                else:
                    new_nodes.append(n)
            exec_plan = EAGPlan(
                nodes=new_nodes,
                goal_note=plan.goal_note,
                fold_epoch_on_success=plan.fold_epoch_on_success,
                completed_subgoal=plan.completed_subgoal,
            )
            executor._tools = patched_tools
        else:
            exec_plan = plan

        try:
            report = await executor.execute(exec_plan)
        except Exception:
            for cov in child_overlays.values():
                cov.rollback()
            wave_overlay.rollback()
            raise

        # Commit ONLY the winning sibling for each mutating hedge group; rollback losers.
        commit_conflicts: list[ConflictRecord] = []
        if mutating_hedge_nodes:
            for hg, members in hedge_groups.items():
                if not any(m.node_id in mutating_hedge_nodes for m in members):
                    continue
                winners = [m.node_id for m in members if m.node_id in report.completed_nodes]
                if report.tripped_guard is not None and report.tripped_guard.get("on_fail") == "abort_all":
                    for m in members:
                        child_overlays[m.node_id].rollback()
                        discarded_rollbacks += 1
                    continue
                if winners:
                    # Prefer first completed winner (EAGExecutor already cancelled losers).
                    win_id = winners[0]
                    winning_hedge_nodes[hg] = win_id
                    cres = child_overlays[win_id].commit(
                        dedup_identical_writes=self._dedup_identical_writes
                    )
                    if not cres.ok:
                        commit_conflicts.extend(cres.conflicts)
                    for m in members:
                        if m.node_id != win_id:
                            child_overlays[m.node_id].rollback()
                            discarded_rollbacks += 1
                else:
                    for m in members:
                        child_overlays[m.node_id].rollback()
                        discarded_rollbacks += 1

        staged = wave_overlay.staged_paths
        tripped_on_fail = (
            str(report.tripped_guard.get("on_fail", ""))
            if report.tripped_guard is not None
            else ""
        )
        should_rollback = (tripped_on_fail == "abort_all") or bool(commit_conflicts)

        if should_rollback:
            wave_overlay.rollback()
            if commit_conflicts and report.tripped_guard is None:
                report.tripped_guard = {
                    "node_id": commit_conflicts[0].path,
                    "guard": "occ_conflict",
                    "on_fail": "abort_all",
                    "reason": f"{commit_conflicts[0].reason} on {commit_conflicts[0].path}",
                    "preview": "",
                }
            meta = TransactionalWaveMeta(
                committed=False,
                rolled_back=True,
                staged_paths=staged,
                applied_paths=[],
                deleted_paths=[],
                conflicts=commit_conflicts,
                winning_hedge_nodes=winning_hedge_nodes,
                discarded_hedge_rollbacks=discarded_rollbacks,
                base_version_before=ver_before,
                base_version_after=self._ledger.global_version,
            )
            object.__setattr__(report, "_tx_meta", meta)
            return report

        commit_res = wave_overlay.commit(
            dedup_identical_writes=self._dedup_identical_writes
        )
        if not commit_res.ok:
            wave_overlay.rollback()
            report.tripped_guard = {
                "node_id": commit_res.conflicts[0].path if commit_res.conflicts else "commit",
                "guard": (
                    commit_res.conflicts[0].reason if commit_res.conflicts else "commit_error"
                ),
                "on_fail": "abort_all",
                "reason": commit_res.error or "Commit failed",
                "preview": "",
            }
            meta = TransactionalWaveMeta(
                committed=False,
                rolled_back=True,
                staged_paths=staged,
                applied_paths=[],
                deleted_paths=[],
                conflicts=commit_res.conflicts,
                winning_hedge_nodes=winning_hedge_nodes,
                discarded_hedge_rollbacks=discarded_rollbacks,
                base_version_before=ver_before,
                base_version_after=self._ledger.global_version,
            )
        else:
            meta = TransactionalWaveMeta(
                committed=True,
                rolled_back=False,
                staged_paths=staged,
                applied_paths=commit_res.applied_paths,
                deleted_paths=commit_res.deleted_paths,
                conflicts=[],
                winning_hedge_nodes=winning_hedge_nodes,
                discarded_hedge_rollbacks=discarded_rollbacks,
                base_version_before=commit_res.base_version_before,
                base_version_after=commit_res.base_version_after,
            )
        object.__setattr__(report, "_tx_meta", meta)
        return report


__all__ = [
    "ABSENT_SHA256",
    "BaseSnapshot",
    "CommitLedger",
    "CommitResult",
    "ConflictRecord",
    "OverlayConflictError",
    "TransactionalEAGExecutor",
    "TransactionalOverlayBackend",
    "TransactionalWaveMeta",
]
