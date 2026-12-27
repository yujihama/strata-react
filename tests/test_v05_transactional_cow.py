"""Phase-2 production tests for `strata_react.transactional`."""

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

from strata_react.agent import make_backend_tools
from strata_react.transactional import (
    ABSENT_SHA256,
    CascadeDriftMonitor,
    CommitLedger,
    CoWStaggeredCascadeRunner,
    OverlayConflictError,
    SlackGatedSpecVerifyPolicy,
    TransactionalOverlayBackend,
)


class _MemBackend(BackendProtocol):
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
        for fp, raw in self.files.items():
            if not fp.startswith(prefix):
                continue
            rel = fp[len(prefix) :]
            if "/" in rel:
                d = prefix + rel.split("/", 1)[0]
                entries[d] = {"path": d, "is_dir": True}
            else:
                entries[fp] = {"path": fp, "is_dir": False, "size": len(raw)}
        return LsResult(entries=[entries[k] for k in sorted(entries)])

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        norm = "/" + file_path.strip("/").replace("\\", "/")
        if norm not in self.files:
            return ReadResult(error=f"File not found: {norm}")
        text = self.files[norm].decode("utf-8")
        lines = text.splitlines(keepends=True)
        if offset >= len(lines):
            return ReadResult(error="offset past EOF")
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
        txt = self.files[norm].decode("utf-8")
        cnt = txt.count(old_string)
        if cnt == 0:
            return EditResult(error="not found")
        if cnt > 1 and not replace_all:
            return EditResult(error="ambiguous")
        self.files[norm] = (
            txt.replace(old_string, new_string) if replace_all else txt.replace(old_string, new_string, 1)
        ).encode("utf-8")
        return EditResult(path=norm, occurrences=cnt if replace_all else 1)

    def delete(self, file_path: str) -> DeleteResult:
        norm = "/" + file_path.strip("/").replace("\\", "/")
        rem = [k for k in list(self.files) if k == norm or k.startswith(norm + "/")]
        if not rem:
            return DeleteResult(error=f"File not found: {norm}")
        for k in rem:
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
        return GlobResult(matches=[{"path": fp, "is_dir": False, "size": len(raw)} for fp, raw in sorted(self.files.items())])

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


def test_protocol_full_surface_and_rollback() -> None:
    base = _MemBackend(
        {
            "/src/app.py": "alpha = 1\nbeta = 2\nalpha = 3\n",
            "/src/sub/mod.py": "def fn():\n    return 'Hello'\n",
            "/.hidden/cfg.txt": "SECRET_CFG\n",
            "/bin/blob.dat": b"\x00\x02\xff\xfe",
        }
    )
    ov = TransactionalOverlayBackend(base, label="full")
    assert [e["path"] for e in ov.ls("/").entries or []] == ["/.hidden", "/bin", "/src"]
    r = ov.read("/src/app.py", offset=1, limit=1)
    assert r.file_data and r.file_data["content"] == "beta = 2\n"
    assert r.start_line == 2 and r.end_line == 2 and r.total_lines == 3 and r.next_offset == 2

    assert ov.write("/src/new.py", "print('hello')\n").error is None
    assert ov.edit("/src/app.py", "alpha = 1", "alpha = 10").occurrences == 1
    assert ov.edit("/src/app.py", "alpha", "x").error is not None
    assert ov.edit("/src/app.py", "alpha", "gamma", replace_all=True).occurrences == 2

    g = ov.grep("hello", path="/src", ignore_case=True, max_count=1)
    assert g.truncated is True and len(g.matches or []) == 1
    assert ov.grep("\xff", path="/bin").matches == []

    assert ov.glob("../x.py").error is not None
    assert {m["path"] for m in ov.glob("**/*.py").matches or []} == {
        "/src/app.py",
        "/src/new.py",
        "/src/sub/mod.py",
    }
    assert {m["path"] for m in ov.glob("*.txt").matches or []} == {"/.hidden/cfg.txt"}
    assert ov.glob("**/*.txt").matches == []

    assert ov.delete("/src/sub/mod.py").error is None
    assert ov.read("/src/sub/mod.py").error is not None
    assert ov.download_files(["/src/sub/mod.py"])[0].error == FILE_NOT_FOUND
    assert ov.upload_files([("/bin/extra.dat", b"\xaa\xbb")])[0].error is None
    assert ov.download_files(["/bin/extra.dat"])[0].content == b"\xaa\xbb"
    assert ov.diff()["/src/sub/mod.py"]["new_sha256"] == ABSENT_SHA256

    ov.rollback()
    assert not ov.is_dirty
    assert ov.read("/src/sub/mod.py").error is None
    assert ov.read("/src/new.py").error is not None
    assert base.files["/src/app.py"] == b"alpha = 1\nbeta = 2\nalpha = 3\n"


def test_filesystem_materialize_and_commit(tmp_path: Path) -> None:
    (tmp_path / "math_mod.py").write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "test_math.py").write_text(
        "import unittest, math_mod\n"
        "class T(unittest.TestCase):\n"
        "    def test_mul(self):\n"
        "        self.assertEqual(math_mod.mul(3, 4), 12)\n",
        encoding="utf-8",
    )
    fs = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    ov = TransactionalOverlayBackend(fs)
    tools = {t.name: t for t in make_backend_tools(ov)}
    tools["edit"].invoke({"file_path": "/math_mod.py", "old_string": "a + b", "new_string": "a * b"})

    with ov.materialize_to_tempdir() as td:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(td), "-p", "test_*.py"],
            cwd=str(td),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    # Disk remains unchanged prior to atomic commit.
    assert "a + b" in (tmp_path / "math_mod.py").read_text(encoding="utf-8")
    assert ov.commit().ok is True
    assert "a * b" in (tmp_path / "math_mod.py").read_text(encoding="utf-8")


def test_occ_aba_double_patch_and_fault_recovery() -> None:
    # 1. Stale SHA conflict + true A->C->A ABA via CommitLedger
    base = _MemBackend({"/svc.py": "v = 1\n"})
    ledger = CommitLedger()
    ov_stale = TransactionalOverlayBackend(base, ledger=ledger, label="stale")
    ov_stale.read("/svc.py")

    m1 = TransactionalOverlayBackend(base, ledger=ledger)
    m1.edit("/svc.py", "v = 1", "v = 9")
    assert m1.commit().ok is True

    m2 = TransactionalOverlayBackend(base, ledger=ledger)
    m2.edit("/svc.py", "v = 9", "v = 1")
    assert m2.commit().ok is True

    ov_stale.edit("/svc.py", "v = 1", "v = 7")
    with pytest.raises(OverlayConflictError) as exc_info:
        ov_stale.commit(raise_on_conflict=True)
    assert any(c.reason == "aba_version_mismatch" for c in exc_info.value.result.conflicts)
    assert base.files["/svc.py"] == b"v = 1\n"

    # 2. Double-patch prevention
    base2 = _MemBackend({"/p.py": "x = 0\n"})
    l2 = CommitLedger()
    a = TransactionalOverlayBackend(base2, ledger=l2)
    b = TransactionalOverlayBackend(base2, ledger=l2)
    a.edit("/p.py", "x = 0", "x = 1")
    b.edit("/p.py", "x = 0", "x = 1")
    assert a.commit().ok is True
    res_b = b.commit()
    assert not res_b.ok and any(c.reason == "double_patch_detected" for c in res_b.conflicts)

    # 3. Backup-journal rollback on mid-commit fault
    base3 = _MemBackend({"/a.py": "A0\n", "/b.py": "B0\n"})
    ov3 = TransactionalOverlayBackend(
        base3,
        fault_injector=lambda op, path: (_ for _ in ()).throw(OSError("disk full")) if path == "/b.py" else None,
    )
    ov3.write("/a.py", "A1\n")
    ov3.write("/b.py", "B1\n")
    res3 = ov3.commit()
    assert not res3.ok and res3.rolled_back_on_error is True
    assert base3.files["/a.py"] == b"A0\n"
    assert base3.files["/b.py"] == b"B0\n"

    # 4. Concurrent sibling isolation via begin()/fork()
    base4 = _MemBackend({"/cfg.py": "k = 'orig'\n"})
    parent = TransactionalOverlayBackend(base4)
    c1 = parent.begin("sib1")
    c2 = parent.begin("sib2")
    c1.edit("/cfg.py", "orig", "win")
    c2.edit("/cfg.py", "orig", "lose")
    assert c1.commit().ok is True
    c2.rollback()
    assert parent.commit().ok is True
    assert base4.files["/cfg.py"] == b"k = 'win'\n"


def test_slack_gated_spec_verify_policy() -> None:
    policy = SlackGatedSpecVerifyPolicy()

    # Negative slack, uncongested slots, high hit rate -> speculate ON
    d_pos = policy.evaluate(
        est_other_ms=3.0, est_patch_ms=10.0, est_verify_ms=12.0, est_lead_ms=5.5, p_hit=0.85, free_slots=4
    )
    assert d_pos.should_speculate is True and d_pos.reason == "ok" and d_pos.ev_wall_ms > 0.5

    # Non-negative slack (W5-like): hit gain identically 0 -> gated OFF
    d_slack = policy.evaluate(
        est_other_ms=30.0, est_patch_ms=9.0, est_verify_ms=8.0, est_lead_ms=4.5, p_hit=0.90, free_slots=4
    )
    assert d_slack.should_speculate is False and d_slack.gain_hit_ms == 0.0 and d_slack.reason == "non_negative_slack"

    # Congested slots (<3) -> gated OFF even when slack < 0
    d_cong = policy.evaluate(
        est_other_ms=3.0, est_patch_ms=10.0, est_verify_ms=12.0, est_lead_ms=5.5, p_hit=0.85, free_slots=2
    )
    assert d_cong.should_speculate is False and d_cong.reason == "slot_congestion"

    # Low hit rate drift -> gated OFF
    d_low = policy.evaluate(
        est_other_ms=3.0, est_patch_ms=10.0, est_verify_ms=12.0, est_lead_ms=5.5, p_hit=0.30, free_slots=4
    )
    assert d_low.should_speculate is False and d_low.reason == "low_hit_rate"


def test_cow_staggered_cascade_runner_gates_and_rollback() -> None:
    # 1. High cost ratio (10x): cheap passes fast -> never invokes strong!
    base1 = _MemBackend({"/app.py": "bug = True\n"})
    ov1 = TransactionalOverlayBackend(base1)
    strong_calls = {"n": 0}

    async def cheap_ok(ov: TransactionalOverlayBackend) -> tuple[str, float]:
        ov.edit("/app.py", "True", "False")
        return "fixed_cheap", 0.001

    async def strong_unused(ov: TransactionalOverlayBackend) -> tuple[str, float]:
        strong_calls["n"] += 1
        ov.edit("/app.py", "True", "False")
        return "fixed_strong", 0.010

    def guard(ov: TransactionalOverlayBackend, _payload: object) -> tuple[bool, str]:
        txt = ov.read("/app.py").file_data["content"]  # type: ignore[index]
        return ("bug = False" in txt, "still buggy")

    runner_hi = CoWStaggeredCascadeRunner(
        cheap_cost_per_unit=0.001, strong_cost_per_unit=0.010, stagger_timeout_s=1.0
    )
    r1 = asyncio.run(runner_hi.run(ov1, cheap_fn=cheap_ok, strong_fn=strong_unused, guard_fn=guard))
    assert r1.committed and r1.winner_role == "cheap" and not r1.escalated
    assert strong_calls["n"] == 0 and r1.total_cost_usd == pytest.approx(0.001)
    assert ov1.commit().ok and base1.files["/app.py"] == b"bug = False\n"

    # 2. Cheap fails guard -> rolls back cleanly and escalates to strong with feedback!
    base2 = _MemBackend({"/app.py": "bug = True\n"})
    ov2 = TransactionalOverlayBackend(base2)
    seen_fb: list[str] = []

    async def cheap_bad(ov: TransactionalOverlayBackend) -> tuple[str, float]:
        ov.edit("/app.py", "True", "Maybe")
        return "bad", 0.001

    async def strong_fix(ov: TransactionalOverlayBackend, feedback: str = "") -> tuple[str, float]:
        seen_fb.append(feedback)
        assert "True" in ov.read("/app.py").file_data["content"]  # type: ignore[index]  # zero leak!
        ov.edit("/app.py", "True", "False")
        return "good", 0.009

    r2 = asyncio.run(runner_hi.run(ov2, cheap_fn=cheap_bad, strong_fn=strong_fix, guard_fn=guard))
    assert r2.committed and r2.winner_role == "strong" and r2.escalated and r2.rollback_count == 1
    assert seen_fb == ["still buggy"] and r2.total_cost_usd == pytest.approx(0.010)
    assert ov2.commit().ok and base2.files["/app.py"] == b"bug = False\n"

    # 3. Tight cost ratio (Anthropic ~2.3x < 5.0x) -> automatically disables staggered racing!
    runner_ant = CoWStaggeredCascadeRunner(
        cheap_cost_per_unit=0.024, strong_cost_per_unit=0.055, stagger_timeout_s=0.02, cost_ratio_min=5.0
    )
    mode, reason = runner_ant.select_mode()
    assert mode == "sequential_cascade" and "low_cost_ratio" in reason

    # 4. Stagger timeout race with honest loser drain & cost accounting
    base3 = _MemBackend({"/app.py": "bug = True\n"})
    ov3 = TransactionalOverlayBackend(base3)

    async def cheap_slow(ov: TransactionalOverlayBackend) -> tuple[str, float]:
        await asyncio.sleep(0.15)
        ov.edit("/app.py", "True", "False")
        return "late_cheap", 0.001

    async def strong_fast(ov: TransactionalOverlayBackend) -> tuple[str, float]:
        await asyncio.sleep(0.01)
        ov.edit("/app.py", "True", "False")
        return "fast_strong", 0.008

    runner_race = CoWStaggeredCascadeRunner(
        cheap_cost_per_unit=0.001, strong_cost_per_unit=0.010, stagger_timeout_s=0.03, drain_loser=True
    )
    r3 = asyncio.run(runner_race.run(ov3, cheap_fn=cheap_slow, strong_fn=strong_fast, guard_fn=guard))
    assert r3.committed and r3.stagger_triggered and r3.winner_role == "strong"
    assert r3.total_cost_usd == pytest.approx(0.009)  # both cheap & strong billed honestly!
    assert r3.rollback_count == 1  # loser overlay rolled back cleanly

    # 5. Drift monitor bypasses cheap automatically on accuracy collapse / guard escapes
    dm = CascadeDriftMonitor(min_samples=4, min_cheap_pass_rate=0.50, max_guard_escape_rate=0.10)
    for _ in range(4):
        dm.record(cheap_guard_passed=False, guard_escaped=False)
    runner_drift = CoWStaggeredCascadeRunner(
        cheap_cost_per_unit=0.001, strong_cost_per_unit=0.010, drift_monitor=dm
    )
    base4 = _MemBackend({"/app.py": "bug = True\n"})
    ov4 = TransactionalOverlayBackend(base4)
    r4 = asyncio.run(runner_drift.run(ov4, cheap_fn=cheap_ok, strong_fn=strong_fix, guard_fn=guard))
    assert r4.mode_used == "strong_bypass" and r4.winner_role == "strong" and len(r4.attempts) == 1
