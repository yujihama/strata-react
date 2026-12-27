"""Comprehensive safety, protocol, concurrency, and EAG rollback tests for overlay.py."""

from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
import sys

from deepagents.backends.filesystem import FilesystemBackend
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
    LsResult,
    ReadResult,
    WriteResult,
)
import pytest

from experiments_v05.track4_cow_hedging.overlay import (
    CommitLedger,
    OverlayConflictError,
    TransactionalEAGExecutor,
    TransactionalOverlayBackend,
    _compile_glob_matcher,
)
from strata_react.agent import make_backend_tools
from strata_react.handles import HandleStore
from strata_react.types import EAGNode, EAGPlan, EpistemicGuard


class InMemoryBackend(BackendProtocol):
    """Minimal in-memory BackendProtocol for testing non-filesystem wrappers."""

    virtual_mode = True

    def __init__(self, initial: dict[str, bytes | str] | None = None) -> None:
        self.files: dict[str, bytes] = {}
        for k, v in (initial or {}).items():
            norm = "/" + k.strip("/").replace("\\", "/")
            self.files[norm] = v.encode("utf-8") if isinstance(v, str) else bytes(v)

    def ls(self, path: str = "/") -> LsResult:
        norm = "/" + path.strip("/").replace("\\", "/") if path.strip("/") else "/"
        prefix = "/" if norm == "/" else norm + "/"
        entries: dict[str, FileInfo] = {}
        for fp, data in self.files.items():
            if not fp.startswith(prefix):
                continue
            rel = fp[len(prefix) :]
            if "/" in rel:
                d = prefix + rel.split("/", 1)[0]
                entries[d] = {"path": d, "is_dir": True}
            else:
                entries[fp] = {"path": fp, "is_dir": False, "size": len(data)}
        return LsResult(entries=[entries[k] for k in sorted(entries)])

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        norm = "/" + file_path.strip("/").replace("\\", "/")
        if norm not in self.files:
            return ReadResult(error=f"File not found: {norm}")
        text = self.files[norm].decode("utf-8")
        lines = text.splitlines(keepends=True)
        if offset >= len(lines):
            return ReadResult(error=f"Offset {offset} exceeds length {len(lines)}")
        end = min(offset + limit, len(lines))
        fd: FileData = {"content": "".join(lines[offset:end]), "encoding": "utf-8"}
        return ReadResult(
            file_data=fd,
            total_lines=len(lines),
            start_line=offset + 1,
            end_line=end,
            next_offset=end if end < len(lines) else None,
        )

    def write(self, file_path: str, content: str) -> WriteResult:
        norm = "/" + file_path.strip("/").replace("\\", "/")
        self.files[norm] = content.encode("utf-8")
        return WriteResult(path=norm)

    def edit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> EditResult:
        norm = "/" + file_path.strip("/").replace("\\", "/")
        if norm not in self.files:
            return EditResult(error=f"File not found: {norm}")
        text = self.files[norm].decode("utf-8")
        cnt = text.count(old_string)
        if cnt == 0:
            return EditResult(error="not found")
        if cnt > 1 and not replace_all:
            return EditResult(error="not unique")
        updated = text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1)
        self.files[norm] = updated.encode("utf-8")
        return EditResult(path=norm, occurrences=cnt if replace_all else 1)

    def delete(self, file_path: str) -> DeleteResult:
        norm = "/" + file_path.strip("/").replace("\\", "/")
        prefix = norm + "/"
        removed = [k for k in list(self.files) if k == norm or k.startswith(prefix)]
        if not removed:
            return DeleteResult(error=f"File not found: {norm}")
        for k in removed:
            del self.files[k]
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
        matches: list[GrepMatch] = []
        needle = pattern.casefold() if ignore_case else pattern
        for fp, raw in sorted(self.files.items()):
            for ln, line in enumerate(raw.decode("utf-8", errors="ignore").splitlines(), 1):
                if needle in (line.casefold() if ignore_case else line):
                    if max_count is not None and len(matches) >= max_count:
                        return GrepResult(matches=matches, truncated=True)
                    matches.append({"path": fp, "line": ln, "text": line})
        return GrepResult(matches=matches)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        matcher = _compile_glob_matcher(pattern)
        root = "/" if not path else "/" + path.strip("/").replace("\\", "/")
        prefix = "/" if root == "/" else root + "/"
        matched: list[FileInfo] = []
        for fp, raw in sorted(self.files.items()):
            if not fp.startswith(prefix):
                continue
            if matcher(fp[len(prefix) :]):
                matched.append({"path": fp, "is_dir": False, "size": len(raw)})
        return GlobResult(matches=matched)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        out = []
        for p, data in files:
            norm = "/" + p.strip("/").replace("\\", "/")
            self.files[norm] = bytes(data)
            out.append(FileUploadResponse(path=p, error=None))
        return out

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        out = []
        for p in paths:
            norm = "/" + p.strip("/").replace("\\", "/")
            if norm in self.files:
                out.append(FileDownloadResponse(path=p, content=self.files[norm], error=None))
            else:
                out.append(FileDownloadResponse(path=p, content=None, error=FILE_NOT_FOUND))
        return out


def test_full_protocol_operations_and_isolation() -> None:
    base = InMemoryBackend(
        {
            "/src/a.py": "alpha = 1\nbeta = 2\nalpha = 3\n",
            "/src/sub/b.py": "def hello():\n    return 'world'\n",
            "/.hidden/secret.txt": "HIDDEN_VAL\n",
            "/data/raw.bin": b"\x00\x01\xff\xfe",
        }
    )
    ov = TransactionalOverlayBackend(base, label="proto")

    # ls + read pagination
    ls_root = ov.ls("/")
    assert ls_root.error is None
    assert [e["path"] for e in ls_root.entries or []] == ["/.hidden", "/data", "/src"]

    r = ov.read("/src/a.py", offset=1, limit=1)
    assert r.error is None
    assert r.file_data and r.file_data["content"] == "beta = 2\n"
    assert r.start_line == 2 and r.end_line == 2 and r.total_lines == 3 and r.next_offset == 2

    # write & edit do not leak into base
    assert ov.write("/src/new.py", "def hi():\n    return 'HELLO'\n").error is None
    assert ov.edit("/src/a.py", "alpha = 1", "alpha = 10").occurrences == 1
    assert ov.edit("/src/a.py", "alpha", "gamma").error is not None  # ambiguous
    assert ov.edit("/src/a.py", "alpha", "gamma", replace_all=True).occurrences == 2
    assert b"gamma" not in base.files["/src/a.py"]
    assert "/src/new.py" not in base.files

    # grep literal + ignore_case + max_count + binary skip
    g1 = ov.grep("hello", path="/src", ignore_case=True)
    assert g1.error is None and not g1.truncated
    assert len(g1.matches or []) == 2
    g2 = ov.grep("hello", path="/src", ignore_case=True, max_count=1)
    assert g2.truncated is True and len(g2.matches or []) == 1
    assert ov.grep("\xff", path="/data").matches == []

    # glob dotdir exclusion + bare basename + '..' error
    assert ov.glob("../*.py").error is not None
    py_glob = {m["path"] for m in (ov.glob("**/*.py").matches or [])}
    assert py_glob == {"/src/a.py", "/src/new.py", "/src/sub/b.py"}
    assert {m["path"] for m in (ov.glob("*.txt").matches or [])} == {"/.hidden/secret.txt"}
    assert ov.glob("**/*.txt").matches == []

    # delete tombstone hides base file until rollback
    assert ov.delete("/src/sub/b.py").error is None
    assert ov.read("/src/sub/b.py").error is not None
    assert "/src/sub/b.py" in base.files
    assert ov.download_files(["/src/sub/b.py", "/data/raw.bin"])[0].error == FILE_NOT_FOUND
    assert ov.download_files(["/data/raw.bin"])[0].content == b"\x00\x01\xff\xfe"

    # binary upload_files round-trip
    up = ov.upload_files([("/data/bin2.bin", b"\xde\xad\xbe\xef")])
    assert up[0].error is None
    assert ov.download_files(["/data/bin2.bin"])[0].content == b"\xde\xad\xbe\xef"
    assert "/data/bin2.bin" not in base.files

    # rollback clears everything without touching base
    ov.rollback()
    assert not ov.is_dirty
    assert ov.read("/src/sub/b.py").error is None
    assert ov.read("/src/new.py").error is not None
    assert base.files["/src/a.py"] == b"alpha = 1\nbeta = 2\nalpha = 3\n"


def test_filesystem_backend_materialize_and_atomic_commit(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(
        "import unittest, calc\n"
        "class T(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(calc.add(2, 3), 5)\n",
        encoding="utf-8",
    )
    fs = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    ov = TransactionalOverlayBackend(fs, label="fs_test")

    # Apply fix inside overlay only
    assert ov.edit("/calc.py", "a - b", "a + b").occurrences == 1
    assert "a - b" in (tmp_path / "calc.py").read_text(encoding="utf-8")

    # Materialize and run real subprocess unittest against overlay
    with ov.materialize_to_tempdir() as mat_dir:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(mat_dir), "-p", "test_*.py"],
            cwd=str(mat_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    # Disk still untouched before commit!
    assert "a - b" in (tmp_path / "calc.py").read_text(encoding="utf-8")
    res = ov.commit()
    assert res.ok and res.applied_paths == ["/calc.py"]
    assert "a + b" in (tmp_path / "calc.py").read_text(encoding="utf-8")


def test_occ_aba_and_double_patch_prevention() -> None:
    base = InMemoryBackend({"/app.py": "v = 1\n", "/cfg.py": "k = 'a'\n"})
    ledger = CommitLedger()

    # Case 1: Classic stale-SHA conflict (two concurrent overlays modify same file)
    ov1 = TransactionalOverlayBackend(base, ledger=ledger, label="ov1")
    ov2 = TransactionalOverlayBackend(base, ledger=ledger, label="ov2")
    ov1.edit("/app.py", "v = 1", "v = 2")
    ov2.edit("/app.py", "v = 1", "v = 3")
    assert ov1.commit().ok is True
    c2 = ov2.commit()
    assert c2.ok is False
    assert any(c.reason == "base_sha_mismatch" for c in c2.conflicts)
    assert base.files["/app.py"] == b"v = 2\n"

    # Case 2: True A -> C -> A ABA conflict caught by CommitLedger path version!
    ov_stale = TransactionalOverlayBackend(base, ledger=ledger, label="stale")
    ov_stale.read("/app.py")  # observes v=2 at path_version=1
    ov_mid1 = TransactionalOverlayBackend(base, ledger=ledger, label="mid1")
    ov_mid1.edit("/app.py", "v = 2", "v = 99")
    assert ov_mid1.commit().ok is True
    ov_mid2 = TransactionalOverlayBackend(base, ledger=ledger, label="mid2")
    ov_mid2.edit("/app.py", "v = 99", "v = 2")
    assert ov_mid2.commit().ok is True
    # Bytes are back to "v = 2\n" (identical SHA!), yet version changed 1 -> 3!
    ov_stale.edit("/app.py", "v = 2", "v = 777")
    with pytest.raises(OverlayConflictError) as exc_info:
        ov_stale.commit(raise_on_conflict=True)
    assert any(c.reason == "aba_version_mismatch" for c in exc_info.value.result.conflicts)
    assert base.files["/app.py"] == b"v = 2\n"

    # Case 3: Double-patch prevention (same A -> B patch key applied twice)
    base2 = InMemoryBackend({"/m.py": "x = 0\n"})
    ledger2 = CommitLedger()
    p1 = TransactionalOverlayBackend(base2, ledger=ledger2, prevent_double_patch=True)
    p2 = TransactionalOverlayBackend(base2, ledger=ledger2, prevent_double_patch=True)
    p1.edit("/m.py", "x = 0", "x = 1")
    p2.edit("/m.py", "x = 0", "x = 1")
    assert p1.commit().ok is True
    res2 = p2.commit()
    assert res2.ok is False
    assert any(c.reason == "double_patch_detected" for c in res2.conflicts)


def test_mid_commit_fault_restores_all_files_atomically() -> None:
    base = InMemoryBackend({"/a.py": "orig_a\n", "/b.py": "orig_b\n", "/c.py": "orig_c\n"})

    def boom(op: str, path: str) -> None:
        if op == "write" and path == "/b.py":
            raise OSError("Simulated disk full")

    ov = TransactionalOverlayBackend(base, fault_injector=boom)
    ov.write("/a.py", "new_a\n")
    ov.write("/b.py", "new_b\n")
    ov.write("/c.py", "new_c\n")

    res = ov.commit()
    assert res.ok is False and res.rolled_back_on_error is True
    # /a.py must have been restored cleanly!
    assert base.files["/a.py"] == b"orig_a\n"
    assert base.files["/b.py"] == b"orig_b\n"
    assert base.files["/c.py"] == b"orig_c\n"


def test_fork_isolation_and_make_backend_tools_compat() -> None:
    base = InMemoryBackend({"/f.py": "val = 1\n"})
    parent = TransactionalOverlayBackend(base, label="parent")
    c1 = parent.fork(label="c1")
    c2 = parent.fork(label="c2")

    tools1 = {t.name: t for t in make_backend_tools(c1)}
    tools2 = {t.name: t for t in make_backend_tools(c2)}
    tools1["edit"].invoke({"file_path": "/f.py", "old_string": "1", "new_string": "10"})
    tools2["edit"].invoke({"file_path": "/f.py", "old_string": "1", "new_string": "20"})

    # Isolated siblings cannot see each other's writes
    assert "10" in tools1["read"].invoke({"file_path": "/f.py"})
    assert "20" in tools2["read"].invoke({"file_path": "/f.py"})
    assert base.files["/f.py"] == b"val = 1\n"

    # Winner c1 commits to parent, loser c2 rolls back
    assert c1.commit().ok is True
    c2.rollback()
    assert parent.commit().ok is True
    assert base.files["/f.py"] == b"val = 10\n"


def test_transactional_eag_rollback_on_abort_all_and_hedge_isolation() -> None:
    base = InMemoryBackend(
        {
            "/a.py": "a = 0\n",
            "/b.py": "b = 0\n",
        }
    )
    store = HandleStore()

    def run_check(_overlay: TransactionalOverlayBackend) -> str:
        text_a = _overlay.read("/a.py").file_data["content"]  # type: ignore[index]
        text_b = _overlay.read("/b.py").file_data["content"]  # type: ignore[index]
        if "a = 1" in text_a and "b = 2" in text_b:
            return "VERIFY=PASS"
        return "VERIFY=FAIL"

    tx = TransactionalEAGExecutor(base, store, extra_tools={"verify": run_check})

    # 1. Partial multi-file edit fails abort_all guard -> FULL rollback on base!
    plan_fail = EAGPlan(
        goal_note="bad_partial",
        nodes=[
            EAGNode("e1", "edit", {"file_path": "/a.py", "old_string": "a = 0", "new_string": "a = 1"}),
            EAGNode("e2", "edit", {"file_path": "/b.py", "old_string": "b = 0", "new_string": "b = 999"}, depends_on=["e1"]),
            EAGNode(
                "v",
                "verify",
                {},
                depends_on=["e2"],
                guards=[EpistemicGuard(kind="contains", params={"text": "VERIFY=PASS"}, on_fail="abort_all")],
            ),
        ],
    )
    rep_fail = asyncio.run(tx.execute(plan_fail))
    assert rep_fail.tripped_guard is not None
    assert rep_fail._tx_meta.rolled_back is True  # type: ignore[attr-defined]
    assert rep_fail._tx_meta.committed is False  # type: ignore[attr-defined]
    assert base.files["/a.py"] == b"a = 0\n"
    assert base.files["/b.py"] == b"b = 0\n"

    # 2. Valid multi-file edit passes -> atomic commit!
    plan_ok = EAGPlan(
        goal_note="good_patch",
        nodes=[
            EAGNode("e1", "edit", {"file_path": "/a.py", "old_string": "a = 0", "new_string": "a = 1"}),
            EAGNode("e2", "edit", {"file_path": "/b.py", "old_string": "b = 0", "new_string": "b = 2"}, depends_on=["e1"]),
            EAGNode(
                "v",
                "verify",
                {},
                depends_on=["e2"],
                guards=[EpistemicGuard(kind="contains", params={"text": "VERIFY=PASS"}, on_fail="abort_all")],
            ),
        ],
    )
    rep_ok = asyncio.run(tx.execute(plan_ok))
    assert rep_ok.tripped_guard is None
    assert rep_ok._tx_meta.committed is True  # type: ignore[attr-defined]
    assert base.files["/a.py"] == b"a = 1\n"
    assert base.files["/b.py"] == b"b = 2\n"

    # 3. Mutating hedge_group: two siblings race to write /target.py; winner commits cleanly.
    plan_hedge = EAGPlan(
        goal_note="hedged_write",
        nodes=[
            EAGNode(
                "h_fast",
                "write",
                {"file_path": "/target.py", "content": "winner\n", "_hedge_group": "g1"},
            ),
            EAGNode(
                "h_bad",
                "write",
                {"file_path": "/target.py", "content": "bad_corrupt\n", "_hedge_group": "g1"},
                guards=[EpistemicGuard(kind="contains", params={"text": "never_matches"})],
            ),
        ],
    )
    rep_hedge = asyncio.run(tx.execute(plan_hedge))
    assert rep_hedge._tx_meta.committed is True  # type: ignore[attr-defined]
    assert base.files["/target.py"] == b"winner\n"
    assert rep_hedge._tx_meta.discarded_hedge_rollbacks >= 1  # type: ignore[attr-defined]
