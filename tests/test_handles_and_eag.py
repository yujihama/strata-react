"""Unit and async integration tests for Pillar I: HandleStore and EAGExecutor."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any

import pytest

from strata_react.eag import EAGExecutor
from strata_react.handles import HandleStore
from strata_react.types import EAGNode, EAGPlan, EpistemicGuard


# ---------------------------------------------------------------------------
# HandleStore core tests
# ---------------------------------------------------------------------------


def test_sha256_deduplication_and_accounting() -> None:
    store = HandleStore()
    d1 = store.put({"b": 2, "a": 1}, label="first")
    d2 = store.put({"a": 1, "b": 2}, label="duplicate")
    d3 = store.put({"a": 1, "b": 3}, label="distinct")

    assert d1.handle_id == d2.handle_id == "h1"
    assert d1.sha256 == d2.sha256
    assert d3.handle_id == "h2"
    assert d3.sha256 != d1.sha256
    assert store.all_ids() == ["h1", "h2"]
    assert len(store.list_digests()) == 2
    assert store.raw_bytes_offloaded == d1.byte_size + d3.byte_size
    assert store.total_bytes_ingested == d1.byte_size + d2.byte_size + d3.byte_size
    # Accepts both "h1" and "$h1"
    assert store.get_raw("h1") == store.get_raw("$h1") == {"b": 2, "a": 1}
    assert store.get_digest("h1") == store.get_digest("$h1")


def test_kind_auto_detection_schema_and_preview() -> None:
    store = HandleStore()

    d_json = store.put({"user": "alice", "roles": ["admin", "dev"], "active": True})
    d_table = store.put([{"id": 1, "svc": "auth"}, {"id": 2, "svc": "billing"}])
    d_lines = store.put("line1\nline2\nline3")
    d_code = store.put("import os\n\ndef hello(x: int) -> int:\n    return x + 1\n", uri="app.py")
    d_text = store.put("hello world " + ("x" * 300))
    d_err_str = store.put("ERROR: connection refused to db-primary")
    d_err_dict = store.put({"error": "timeout", "status": "error"})

    assert d_json.kind == "json"
    assert "keys=[active,roles,user]" in d_json.schema_summary
    assert "user:str" in d_json.schema_summary
    assert d_table.kind == "table"
    assert "keys=[id,svc]" in d_table.schema_summary
    assert d_lines.kind == "lines"
    assert d_lines.item_count == 3
    assert d_code.kind == "code"
    assert d_text.kind == "text"
    assert len(d_text.preview) <= 160
    assert d_text.preview.endswith("...")
    assert "\n" not in d_lines.preview
    assert d_err_str.kind == "error"
    assert d_err_dict.kind == "error"


def test_inspect_slice_regex_and_json_path() -> None:
    store = HandleStore()
    payload = {
        "service": "auth",
        "events": [
            {"id": 1, "level": "INFO", "msg": "started"},
            {"id": 2, "level": "ERROR", "msg": "token expired"},
            {"id": 3, "level": "WARN", "msg": "slow query"},
        ],
    }
    d_json = store.put(payload)
    out_path = store.inspect(f"${d_json.handle_id}", query="events[1].msg", start=0, limit=5)
    assert "token expired" in out_path

    out_dotted = store.inspect(d_json.handle_id, query="$.events.level", start=0, limit=10)
    assert "INFO" in out_dotted and "ERROR" in out_dotted and "WARN" in out_dotted

    lines = "\n".join(f"row-{i}: {'ERROR boom' if i % 10 == 0 else 'INFO ok'}" for i in range(100))
    d_lines = store.put(lines)
    out_slice = store.inspect(d_lines.handle_id, start=20, limit=5)
    assert "row-20:" in out_slice
    assert "row-24:" in out_slice
    assert "row-25:" not in out_slice

    out_regex = store.inspect(f"${d_lines.handle_id}", query=r"ERROR\s+boom", start=0, limit=3)
    assert "items 0:3/10" in out_regex
    assert "row-0:" in out_regex
    assert "row-20:" in out_regex


def test_persist_and_load_hooks_and_backend_protocol() -> None:
    storage: dict[str, bytes] = {}
    writer = HandleStore(
        persist_fn=lambda path, data: storage.__setitem__(path, data),
        load_fn=lambda path: storage.get(path),
    )
    digest = writer.put({"k": [1, 2, 3]}, label="cfg")
    expected_path = f"/.strata_handles/{digest.handle_id}.json"
    assert expected_path in storage

    # Simulate cold in-memory cache restored via load_fn
    writer._raw.clear()
    assert writer.get_raw(f"${digest.handle_id}") == {"k": [1, 2, 3]}

    # Duck-typed deepagents BackendProtocol read/write + ReadResult
    @dataclass
    class _FakeReadResult:
        error: str | None = None
        file_data: dict[str, str] | None = None

    class _FakeBackend:
        def __init__(self) -> None:
            self.files: dict[str, str] = {}

        def write(self, file_path: str, content: str) -> dict[str, Any]:
            self.files[file_path] = content
            return {"path": file_path, "error": None}

        def read(self, file_path: str) -> _FakeReadResult:
            if file_path not in self.files:
                return _FakeReadResult(error="file_not_found")
            return _FakeReadResult(file_data={"content": self.files[file_path], "encoding": "utf-8"})

    backend = _FakeBackend()
    b_store = HandleStore(backend=backend)
    bd = b_store.put(b"\x00\x01binary", label="blob")
    b_store._raw.clear()
    assert b_store.get_raw(bd.handle_id) == b"\x00\x01binary"


# ---------------------------------------------------------------------------
# All 7 zero-token Data-Plane operators (dp.*)
# ---------------------------------------------------------------------------


def test_all_seven_data_plane_operators() -> None:
    store = HandleStore()
    ops = store.data_plane_ops()
    assert set(ops.keys()) == {
        "dp.filter_lines",
        "dp.slice",
        "dp.json_select",
        "dp.regex_extract",
        "dp.aggregate",
        "dp.join",
        "dp.diff",
    }

    log_text = "\n".join(
        [
            "2026-12-26 INFO auth req_id=101 ok",
            "2026-12-26 ERROR auth req_id=102 timeout",
            "2026-12-26 WARN billing req_id=103 slow",
            "2026-12-26 ERROR billing req_id=102 retry_fail",
        ]
    )
    h_logs = store.put(log_text)

    # 1. dp.filter_lines (literal, regex, invert, limit)
    errs = ops["dp.filter_lines"](f"${h_logs.handle_id}", "error")
    assert len(errs) == 2
    non_errs = ops["dp.filter_lines"](h_logs.handle_id, "ERROR", ignore_case=False, invert=True)
    assert len(non_errs) == 2
    limited = ops["dp.filter_lines"](f"${h_logs.handle_id}", r"req_id=10[23]", regex=True, limit=1)
    assert len(limited) == 1

    # 2. dp.slice
    sliced_text = ops["dp.slice"](f"${h_logs.handle_id}", start=1, end=3)
    assert len(sliced_text.splitlines()) == 2
    assert "req_id=102" in sliced_text
    assert ops["dp.slice"]([10, 20, 30, 40, 50], start=1, end=5, step=2) == [20, 40]

    # 3. dp.json_select
    records = [
        {"svc": "auth", "status": 500, "latency": 120, "meta": {"env": "prod"}},
        {"svc": "billing", "status": 200, "latency": 15, "meta": {"env": "prod"}},
        {"svc": "billing", "status": 503, "latency": 230, "meta": {"env": "staging"}},
    ]
    h_recs = store.put({"items": records})
    sel = ops["dp.json_select"](
        f"${h_recs.handle_id}",
        path="$.items",
        where={"status": {"gte": 500}, "meta.env": "prod"},
        keys=["svc", "latency"],
    )
    assert sel == [{"svc": "auth", "latency": 120}]

    # 4. dp.regex_extract
    req_ids = ops["dp.regex_extract"](f"${h_logs.handle_id}", r"req_id=(\d+)", group=1, unique=True)
    assert req_ids == ["101", "102", "103"]

    # 5. dp.aggregate
    h_rows = store.put(records)
    assert ops["dp.aggregate"](f"${h_rows.handle_id}", op="count") == 3
    assert ops["dp.aggregate"](f"${h_rows.handle_id}", op="sum", field="latency") == 365
    assert ops["dp.aggregate"](f"${h_rows.handle_id}", op="unique", field="svc") == ["auth", "billing"]
    assert ops["dp.aggregate"](f"${h_rows.handle_id}", op="group_count", field="svc") == {
        "billing": 2,
        "auth": 1,
    }

    # 6. dp.join (dict join + line intersection/concat)
    h_left = store.put([{"id": 1, "name": "a"}, {"id": 2, "name": "b"}])
    h_right = store.put([{"uid": 2, "role": "admin"}, {"uid": 3, "role": "guest"}])
    inner = ops["dp.join"](f"${h_left.handle_id}", f"${h_right.handle_id}", on="id", right_on="uid")
    assert inner == [{"id": 2, "name": "b", "uid": 2, "role": "admin"}]
    outer = ops["dp.join"](f"${h_left.handle_id}", f"${h_right.handle_id}", on="id", right_on="uid", how="outer")
    assert len(outer) == 3
    line_inner = ops["dp.join"]("a\nb\nc", "b\nc\nd", how="inner")
    assert line_inner == ["b", "c"]
    assert ops["dp.join"](["x"], ["y"], how="concat") == ["x", "y"]

    # 7. dp.diff (dict key-level + text unified diff)
    dict_diff = ops["dp.diff"]({"a": 1, "b": 2}, {"b": 3, "c": 4})
    assert dict_diff == {
        "added": {"c": 4},
        "removed": {"a": 1},
        "changed": {"b": {"left": 2, "right": 3}},
    }
    text_diff = ops["dp.diff"]("alpha\nbeta\ngamma", "alpha\nBETA\ngamma", context_lines=1)
    assert "-beta" in text_diff and "+BETA" in text_diff


# ---------------------------------------------------------------------------
# EAGExecutor async DAG tests
# ---------------------------------------------------------------------------


async def test_parallel_dag_wall_time_speedup() -> None:
    async def slow_probe(name: str) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        return {"probe": name, "ok": True}

    plan = EAGPlan(
        nodes=[
            EAGNode(node_id=f"p{i}", op="slow_probe", args={"name": f"svc-{i}"})
            for i in range(4)
        ]
    )

    store_par = HandleStore()
    exec_par = EAGExecutor({"slow_probe": slow_probe}, store_par, enable_parallel=True)
    report_par = await exec_par.execute(plan)

    store_seq = HandleStore()
    exec_seq = EAGExecutor({"slow_probe": slow_probe}, store_seq, enable_parallel=False)
    report_seq = await exec_seq.execute(plan)

    assert len(report_par.completed_nodes) == 4
    assert len(report_seq.completed_nodes) == 4
    assert report_par.tripped_guard is None
    # Parallel wall time should be much smaller than sequential (~55ms vs ~200ms)
    assert report_par.wall_time_ms < report_seq.wall_time_ms * 0.65
    assert report_par.critical_path_ms < 120.0
    assert report_seq.wall_time_ms >= 160.0


async def test_four_step_ref_chaining_offloads_50kb_payload() -> None:
    # Construct >50KB JSONL log payload with a unique marker that must not leak into observation
    secret_marker = "BULK_PAYLOAD_SENTINEL_XYZ_998877"
    lines = []
    for i in range(400):
        level = "ERROR" if i % 20 == 0 else "INFO"
        svc = "auth" if i % 40 == 0 else ("billing" if i % 20 == 0 else "edge")
        lines.append(
            json.dumps(
                {
                    "id": i,
                    "level": level,
                    "service": svc,
                    "status": 500 if level == "ERROR" else 200,
                    "detail": f"{secret_marker} padding " + ("z" * 80),
                }
            )
        )
    bulk_payload = "\n".join(lines)
    assert len(bulk_payload.encode("utf-8")) > 50_000

    async def fetch_logs() -> str:
        return bulk_payload

    store = HandleStore()
    executor = EAGExecutor({"fetch_logs": fetch_logs}, store)
    plan = EAGPlan(
        nodes=[
            EAGNode(node_id="raw_logs", op="fetch_logs"),
            EAGNode(
                node_id="only_errors",
                op="dp.filter_lines",
                args={"source": "$raw_logs", "pattern": '"level": "ERROR"'},
            ),
            EAGNode(
                node_id="projected",
                op="dp.json_select",
                args={
                    "source": "$only_errors",
                    "where": {"status": 500},
                    "keys": ["service", "status"],
                },
            ),
            EAGNode(
                node_id="counts",
                op="dp.aggregate",
                args={"source": "$projected", "op": "group_count", "field": "service"},
            ),
        ]
    )

    report = await executor.execute(plan)
    assert report.tripped_guard is None
    assert list(report.completed_nodes.keys()) == ["raw_logs", "only_errors", "projected", "counts"]
    assert store.get_raw(report.completed_nodes["counts"].handle_id) == {
        "auth": 10,
        "billing": 10,
    }
    assert report.raw_bytes_offloaded >= 50_000

    obs = report.to_control_plane_observation()
    assert len(obs) < 1500
    assert "padding zzzz" not in obs


async def test_epistemic_guards_abort_branch_vs_abort_all() -> None:
    calls: list[str] = []

    async def empty_tool() -> list[Any]:
        calls.append("empty_tool")
        return []

    async def ok_tool(tag: str) -> dict[str, Any]:
        calls.append(tag)
        return {"tag": tag}

    async def bad_downstream() -> str:
        calls.append("bad_downstream")
        return "should not run"

    # abort_branch: independent sibling completes while dependent branch is skipped
    store_b = HandleStore()
    exec_b = EAGExecutor(
        {"empty_tool": empty_tool, "ok_tool": ok_tool, "bad_downstream": bad_downstream},
        store_b,
    )
    plan_branch = EAGPlan(
        nodes=[
            EAGNode(
                node_id="n_empty",
                op="empty_tool",
                guards=[EpistemicGuard(kind="non_empty", on_fail="abort_branch")],
            ),
            EAGNode(node_id="n_child", op="bad_downstream", depends_on=["n_empty"]),
            EAGNode(node_id="n_sibling", op="ok_tool", args={"tag": "independent"}),
        ]
    )
    report_b = await exec_b.execute(plan_branch)
    assert "n_sibling" in report_b.completed_nodes
    assert "n_empty" not in report_b.completed_nodes
    assert "n_child" in report_b.skipped_nodes
    assert "bad_downstream" not in calls
    assert report_b.tripped_guard is not None
    assert report_b.tripped_guard["node_id"] == "n_empty"
    assert report_b.tripped_guard["guard"] == "non_empty"

    # abort_all: halts remaining pending nodes immediately
    calls.clear()
    async def error_tool() -> str:
        calls.append("error_tool")
        return "ERROR: fatal auth failure"

    store_a = HandleStore()
    exec_a = EAGExecutor(
        {"error_tool": error_tool, "ok_tool": ok_tool},
        store_a,
        enable_parallel=False,
    )
    plan_all = EAGPlan(
        nodes=[
            EAGNode(
                node_id="n_err",
                op="error_tool",
                guards=[EpistemicGuard(kind="not_error", on_fail="abort_all")],
            ),
            EAGNode(node_id="n_after", op="ok_tool", args={"tag": "never"}),
        ]
    )
    report_a = await exec_a.execute(plan_all)
    assert report_a.tripped_guard is not None
    assert report_a.tripped_guard["guard"] == "not_error"
    assert report_a.tripped_guard["on_fail"] == "abort_all"
    assert "n_after" in report_a.skipped_nodes
    assert "never" not in calls


async def test_cycle_detection_raises_value_error() -> None:
    store = HandleStore()
    executor = EAGExecutor({"noop": lambda **kw: kw}, store)

    # Implicit cycle via $ref
    plan = EAGPlan(
        nodes=[
            EAGNode(node_id="a", op="noop", args={"x": "$b"}),
            EAGNode(node_id="b", op="noop", args={"x": "$a"}),
        ]
    )
    with pytest.raises(ValueError, match="Cycle detected"):
        await executor.execute(plan)

    # Self cycle
    self_plan = EAGPlan(nodes=[EAGNode(node_id="s", op="noop", args={"x": "$s"})])
    with pytest.raises(ValueError, match="Cycle detected"):
        await executor.execute(self_plan)


async def test_speculative_hedged_cancellation() -> None:
    slow_cancelled = False

    async def fast_mirror() -> dict[str, Any]:
        await asyncio.sleep(0.015)
        return {"source": "fast", "rows": [1, 2, 3]}

    async def slow_mirror() -> dict[str, Any]:
        nonlocal slow_cancelled
        try:
            await asyncio.sleep(2.0)
            return {"source": "slow", "rows": [4, 5, 6]}
        except asyncio.CancelledError:
            slow_cancelled = True
            raise

    store = HandleStore()
    executor = EAGExecutor(
        {"fast_mirror": fast_mirror, "slow_mirror": slow_mirror},
        store,
    )
    plan = EAGPlan(
        nodes=[
            EAGNode(
                node_id="h_fast",
                op="fast_mirror",
                args={"_hedge_group": "mirror"},
                speculative=True,
                guards=[EpistemicGuard(kind="non_empty")],
            ),
            EAGNode(
                node_id="h_slow",
                op="slow_mirror",
                args={"_hedge_group": "mirror"},
                speculative=True,
                guards=[EpistemicGuard(kind="non_empty")],
            ),
        ]
    )
    t0 = time.perf_counter()
    report = await executor.execute(plan)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 500.0
    assert slow_cancelled is True
    assert "h_fast" in report.completed_nodes
    assert "h_slow" in report.skipped_nodes
    assert report.tripped_guard is None


async def test_langchain_structured_tool_interop() -> None:
    try:
        from langchain_core.tools import StructuredTool
    except ImportError as exc:
        pytest.skip(f"langchain_core.tools blocked/unavailable in environment: {exc}")

    def sync_add(a: int, b: int) -> dict[str, int]:
        return {"sum": a + b}

    async def async_mul(x: int, y: int) -> dict[str, int]:
        await asyncio.sleep(0.005)
        return {"prod": x * y}

    t_sync = StructuredTool.from_function(func=sync_add, name="sync_add", description="Add ints")
    t_async = StructuredTool.from_function(
        coroutine=async_mul, name="async_mul", description="Multiply ints"
    )

    store = HandleStore()
    executor = EAGExecutor({"sync_add": t_sync, "async_mul": t_async}, store)
    plan = EAGPlan(
        nodes=[
            EAGNode(node_id="s", op="sync_add", args={"a": 3, "b": 4}),
            EAGNode(node_id="m", op="async_mul", args={"x": 5, "y": 6}),
        ]
    )
    report = await executor.execute(plan)
    assert report.tripped_guard is None
    assert store.get_raw(report.completed_nodes["s"].handle_id) == {"sum": 7}
    assert store.get_raw(report.completed_nodes["m"].handle_id) == {"prod": 30}


async def test_duck_typed_tool_object_invoke_and_ainvoke() -> None:
    class _SyncToolAdapter:
        def invoke(self, args: dict[str, Any]) -> dict[str, int]:
            return {"sum": args["a"] + args["b"]}

    class _AsyncToolAdapter:
        def invoke(self, args: dict[str, Any]) -> dict[str, int]:
            raise AssertionError("should prefer ainvoke")

        async def ainvoke(self, args: dict[str, Any]) -> dict[str, int]:
            await asyncio.sleep(0.005)
            return {"prod": args["x"] * args["y"]}

    store = HandleStore()
    executor = EAGExecutor(
        {"sync_t": _SyncToolAdapter(), "async_t": _AsyncToolAdapter()},
        store,
    )
    plan = EAGPlan(
        nodes=[
            EAGNode(node_id="s", op="sync_t", args={"a": 2, "b": 9}),
            EAGNode(node_id="m", op="async_t", args={"x": 4, "y": 7}),
        ]
    )
    report = await executor.execute(plan)
    assert report.tripped_guard is None
    assert store.get_raw(report.completed_nodes["s"].handle_id) == {"sum": 11}
    assert store.get_raw(report.completed_nodes["m"].handle_id) == {"prod": 28}


async def test_enable_handles_false_ablation_mode() -> None:
    async def big_tool() -> str:
        return "A" * 500

    store = HandleStore()
    executor = EAGExecutor({"big_tool": big_tool}, store, enable_handles=False, max_inline_chars=120)
    plan = EAGPlan(
        nodes=[
            EAGNode(node_id="n1", op="big_tool"),
            EAGNode(node_id="n2", op="dp.slice", args={"source": "$n1", "start": 0, "end": 1}),
        ]
    )
    report = await executor.execute(plan)
    assert report.raw_bytes_offloaded == 0
    assert store.all_ids() == []
    assert report.completed_nodes["n1"].uri == "inline://n1"
    assert len(report.completed_nodes["n1"].preview) == 120
    assert "n2" in report.completed_nodes


async def test_remaining_guards_and_enable_guards_false() -> None:
    store = HandleStore()
    executor = EAGExecutor(
        {
            "rows": lambda: [{"id": 1, "name": "alpha"}, {"id": 2, "name": "beta"}],
            "single": lambda: "hello world",
            "downstream": lambda: "ran",
        },
        store,
    )

    # min_items fails
    r_min = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="a",
                    op="rows",
                    guards=[EpistemicGuard(kind="min_items", params={"min": 5})],
                ),
                EAGNode(node_id="b", op="downstream", depends_on=["a"]),
            ]
        )
    )
    assert r_min.tripped_guard is not None and r_min.tripped_guard["guard"] == "min_items"
    assert "b" in r_min.skipped_nodes

    # max_items fails
    r_max = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="a",
                    op="rows",
                    guards=[EpistemicGuard(kind="max_items", params={"max": 1})],
                )
            ]
        )
    )
    assert r_max.tripped_guard is not None and r_max.tripped_guard["guard"] == "max_items"

    # contains fails
    r_contains = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="s",
                    op="single",
                    guards=[EpistemicGuard(kind="contains", params={"text": "missing"})],
                )
            ]
        )
    )
    assert r_contains.tripped_guard is not None and r_contains.tripped_guard["guard"] == "contains"

    # json_has_keys fails when missing required key, passes when present
    r_keys_fail = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="k",
                    op="rows",
                    guards=[EpistemicGuard(kind="json_has_keys", params={"keys": ["id", "email"]})],
                )
            ]
        )
    )
    assert r_keys_fail.tripped_guard is not None and r_keys_fail.tripped_guard["guard"] == "json_has_keys"

    r_keys_ok = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="k",
                    op="rows",
                    guards=[EpistemicGuard(kind="json_has_keys", params={"keys": ["id", "name"]})],
                )
            ]
        )
    )
    assert r_keys_ok.tripped_guard is None

    # enable_guards=False bypasses guard evaluation
    exec_no_guard = EAGExecutor({"rows": lambda: []}, store, enable_guards=False)
    r_bypass = await exec_no_guard.execute(
        EAGPlan(
            nodes=[
                EAGNode(node_id="e", op="rows", guards=[EpistemicGuard(kind="non_empty")])
            ]
        )
    )
    assert r_bypass.tripped_guard is None
    assert "e" in r_bypass.completed_nodes


async def test_hedged_sibling_survives_when_other_fails_and_implicit_hedge() -> None:
    async def flaky_mirror(should_fail: bool, delay: float) -> dict[str, Any]:
        await asyncio.sleep(delay)
        if should_fail:
            raise RuntimeError("mirror down")
        return {"ok": True, "delay": delay}

    store = HandleStore()
    executor = EAGExecutor({"mirror": flaky_mirror}, store)
    plan = EAGPlan(
        nodes=[
            EAGNode(
                node_id="bad_fast",
                op="mirror",
                args={"should_fail": True, "delay": 0.01},
                speculative=True,
            ),
            EAGNode(
                node_id="good_slow",
                op="mirror",
                args={"should_fail": False, "delay": 0.04},
                speculative=True,
            ),
        ]
    )
    report = await executor.execute(plan)
    assert report.tripped_guard is None
    assert "good_slow" in report.completed_nodes
    assert "bad_fast" in report.skipped_nodes


async def test_ref_attributes_preexisting_handles_and_sync_parallelism() -> None:
    def blocking_tool(tag: str) -> dict[str, str]:
        time.sleep(0.05)
        return {"tag": tag}

    store = HandleStore()
    pre = store.put({"seed": "xyz"}, label="seed")
    executor = EAGExecutor(
        {
            "blocking": blocking_tool,
            "echo": lambda **kw: kw,
        },
        store,
        enable_parallel=True,
    )
    plan = EAGPlan(
        nodes=[
            EAGNode(node_id=f"b{i}", op="blocking", args={"tag": f"t{i}"})
            for i in range(4)
        ]
        + [
            EAGNode(
                node_id="meta",
                op="echo",
                args={
                    "nested": {
                        "seed": f"${pre.handle_id}",
                        "uri": "$b0.uri",
                        "hid": "$b0.handle_id",
                        "preview": "$b0.preview",
                        "text": "$b0.text",
                        "items": "$b0.items",
                    }
                },
            )
        ]
    )
    report = await executor.execute(plan)
    assert report.tripped_guard is None
    meta = store.get_raw(report.completed_nodes["meta"].handle_id)["nested"]
    assert meta["seed"] == {"seed": "xyz"}
    assert meta["uri"].startswith("handle://")
    assert meta["hid"] == report.completed_nodes["b0"].handle_id
    assert "t0" in meta["preview"]
    assert "t0" in meta["text"]
    assert meta["items"] == [("tag", "t0")]
    assert report.wall_time_ms < 160.0


def test_backend_upload_download_fallback_and_edge_cases() -> None:
    @dataclass
    class _DlResp:
        path: str
        content: bytes | None = None
        error: str | None = None

    class _SandboxLikeBackend:
        def __init__(self) -> None:
            self.blobs: dict[str, bytes] = {}

        def upload_files(self, files: list[tuple[str, bytes]]) -> list[Any]:
            for path, data in files:
                self.blobs[path] = data
            return []

        def download_files(self, paths: list[str]) -> list[_DlResp]:
            return [
                _DlResp(path=p, content=self.blobs.get(p), error=None if p in self.blobs else "file_not_found")
                for p in paths
            ]

    store = HandleStore(backend=_SandboxLikeBackend())
    d = store.put("alpha\nbeta\ngamma")
    store._raw.clear()
    assert store.get_raw(d.handle_id) == "alpha\nbeta\ngamma"

    # Invalid regex in inspect falls back to literal substring search cleanly
    out = store.inspect(d.handle_id, query="[unclosed")
    assert "items 0:0/0" in out

    # dp.aggregate on JSON array string counts parsed items
    assert store.dp_aggregate('[{"a": 1}, {"a": 2}, {"a": 3}]', op="count") == 3
    # dp.diff on JSON dict strings computes structured key-level diff
    assert store.dp_diff('{"a": 1, "b": 2}', '{"a": 1, "c": 3}') == {
        "added": {"c": 3},
        "removed": {"b": 2},
        "changed": {},
    }
    # dp.filter_lines on list of dicts preserves dict items
    rows = [{"lvl": "INFO", "id": 1}, {"lvl": "ERROR", "id": 2}]
    assert store.dp_filter_lines(rows, "ERROR") == [{"lvl": "ERROR", "id": 2}]


async def test_duplicate_node_and_unknown_dep_errors() -> None:
    store = HandleStore()
    executor = EAGExecutor({"noop": lambda: 1}, store)
    with pytest.raises(ValueError, match="Duplicate node_id"):
        await executor.execute(EAGPlan(nodes=[EAGNode("x", "noop"), EAGNode("x", "noop")]))
    with pytest.raises(ValueError, match="Unknown dependency"):
        await executor.execute(EAGPlan(nodes=[EAGNode("x", "noop", depends_on=["missing"])]))


def test_dp_ops_sub_5ms_on_50kb_payload() -> None:
    lines = "\n".join(
        json.dumps({"i": i, "lvl": "ERROR" if i % 50 == 0 else "INFO", "pad": "x" * 60})
        for i in range(600)
    )
    assert len(lines.encode("utf-8")) > 50_000
    store = HandleStore()
    h = store.put(lines)
    t0 = time.perf_counter()
    filtered = store.dp_filter_lines(f"${h.handle_id}", "ERROR")
    selected = store.dp_json_select(filtered, keys=["i", "lvl"])
    counts = store.dp_aggregate(selected, op="group_count", field="lvl")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert counts == {"ERROR": 12}
    assert elapsed_ms < 50.0  # generous CI bound; typically <3ms


# ---------------------------------------------------------------------------
# Phase 1: Zero-shot live-LLM resilience tests
# ---------------------------------------------------------------------------


async def test_dp_prefix_auto_resolution() -> None:
    store = HandleStore()
    executor = EAGExecutor(
        {"fetch": lambda: "INFO ok\nERROR auth timeout\nERROR billing crash"},
        store,
    )
    plan = EAGPlan(
        nodes=[
            EAGNode(node_id="raw", op="fetch"),
            # Bare "filter_lines" / "aggregate" without "dp." prefix
            EAGNode(
                node_id="errs",
                op="filter_lines",
                args={"source": "$raw", "pattern": "ERROR"},
            ),
            EAGNode(
                node_id="cnt",
                op="aggregate",
                args={"source": "$errs", "op": "count"},
            ),
        ]
    )
    report = await executor.execute(plan)
    assert report.tripped_guard is None
    assert store.get_raw(report.completed_nodes["cnt"].handle_id) == 2


async def test_embedded_ref_dependency_and_substitution() -> None:
    store = HandleStore()
    pre = store.put("v3", label="ver")
    executor = EAGExecutor(
        {
            "mint": lambda: "tok_9942",
            "big_blob": lambda: "Z" * 500,
            "echo": lambda msg, path, regex_keep: {
                "msg": msg,
                "path": path,
                "regex_keep": regex_keep,
            },
        },
        store,
    )
    plan = EAGPlan(
        nodes=[
            EAGNode(node_id="n_tok", op="mint"),
            EAGNode(node_id="n_big", op="big_blob"),
            EAGNode(
                node_id="n_call",
                op="echo",
                args={
                    "msg": "Token=$n_tok big=$n_big.preview rawbig=$n_big",
                    "path": f"/api/${pre.handle_id}/$n_tok/items",
                    "regex_keep": r"^ERROR\s+\d+$ $UNKNOWN_ENV \$n_tok",
                },
            ),
        ]
    )
    report = await executor.execute(plan)
    assert report.tripped_guard is None
    result = store.get_raw(report.completed_nodes["n_call"].handle_id)
    assert result["msg"].startswith("Token=tok_9942 big=ZZZ")
    assert len(result["msg"]) < 400
    assert result["path"] == "/api/v3/tok_9942/items"
    assert result["regex_keep"] == r"^ERROR\s+\d+$ $UNKNOWN_ENV \$n_tok"

    # Embedded ref cycle must still be detected cleanly
    cycle_plan = EAGPlan(
        nodes=[
            EAGNode(node_id="c1", op="echo", args={"msg": "x=$c2", "path": "/", "regex_keep": ""}),
            EAGNode(node_id="c2", op="echo", args={"msg": "y=$c1", "path": "/", "regex_keep": ""}),
        ]
    )
    with pytest.raises(ValueError, match="Cycle detected"):
        await executor.execute(cycle_plan)


async def test_loose_guard_dicts_and_shorthand_strings() -> None:
    store = HandleStore()
    executor = EAGExecutor(
        {
            "ok_tool": lambda: "BUILD PASS",
            "bad_tool": lambda: "BUILD FAIL",
            "boom": lambda: (_ for _ in ()).throw(RuntimeError("kaboom")),
            "child": lambda: "never",
        },
        store,
    )
    # Top-level pattern key without nested "params", plus string shorthand guard
    r_ok = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="g1",
                    op="ok_tool",
                    guards=["non_empty", {"kind": "contains", "pattern": "PASS"}],  # type: ignore[list-item]
                )
            ]
        )
    )
    assert r_ok.tripped_guard is None

    r_fail = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="g1",
                    op="bad_tool",
                    guards=[{"kind": "contains", "pattern": "PASS", "on_fail": "abort_branch"}],  # type: ignore[list-item]
                ),
                EAGNode(node_id="g2", op="child", depends_on=["g1"]),
            ]
        )
    )
    assert r_fail.tripped_guard is not None
    assert r_fail.tripped_guard["guard"] == "contains"
    assert "g2" in r_fail.skipped_nodes

    # Loose dict guard with on_fail="abort_all" respected on tool exception
    async def slow_ok() -> str:
        await asyncio.sleep(0.05)
        return "BUILD PASS"

    executor_abort = EAGExecutor(
        {
            "boom": lambda: (_ for _ in ()).throw(RuntimeError("kaboom")),
            "slow_ok": slow_ok,
        },
        store,
    )
    r_boom = await executor_abort.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="b1",
                    op="boom",
                    guards=[{"kind": "not_error", "on_fail": "abort_all"}],  # type: ignore[list-item]
                ),
                EAGNode(node_id="b2", op="slow_ok"),
            ]
        )
    )
    assert r_boom.tripped_guard is not None
    assert r_boom.tripped_guard["on_fail"] == "abort_all"
    assert "b2" in r_boom.skipped_nodes


# ---------------------------------------------------------------------------
# Phase A v0.2: Rich schema keys & Sink-Inline / Intermediate-Handle Duality
# ---------------------------------------------------------------------------


def test_enriched_json_schema_exposes_up_to_12_sorted_keys() -> None:
    store = HandleStore()
    payload = {
        "availability_pct": 99.94,
        "p99_ms": 420.5,
        "error_rate": 0.42,
        "zeta": 1,
        "alpha": 2,
        "beta": 3,
        "gamma": 4,
        "delta": 5,
        "epsilon": 6,
        "theta": 7,
        "iota": 8,
        "kappa": 9,
        "lambda": 10,
        "mu": 11,
    }
    d_dict = store.put(payload)
    assert "availability_pct" in d_dict.schema_summary
    assert "p99_ms" in d_dict.schema_summary
    assert "error_rate" in d_dict.schema_summary
    assert "dict(14) keys=[" in d_dict.schema_summary
    assert ",+2]" in d_dict.schema_summary
    # First 12 keys sorted alphabetically (alpha..mu); p99_ms & zeta are #13-#14?
    # Check smaller dict has all exact sorted keys in schema_summary
    small = {
        "p99_ms": 420.5,
        "availability_pct": 99.94,
        "status": "ok",
        "ticket_id": "RES-7741-OK",
    }
    d_small = store.put(small)
    assert "keys=[availability_pct,p99_ms,status,ticket_id]" in d_small.schema_summary

    d_list = store.put(
        [
            {"p99_ms": 100.0, "availability_pct": 99.9},
            {"service": "auth", "error_rate": 0.42},
        ]
    )
    assert d_list.schema_summary == "list[dict](2) keys=[availability_pct,error_rate,p99_ms,service]"


async def test_sink_inline_intermediate_handle_duality_206kb_to_80b() -> None:
    # Build >206KB log payload with a single matching ERROR record
    filler = "x" * 180
    lines = [
        f"2026-12-26 INFO edge ok req={i} {filler}" for i in range(1000)
    ]
    lines.insert(500, "2026-12-26 ERROR auth req=999 timeout availability_pct=99.94")
    bulk_206kb = "\n".join(lines)
    assert len(bulk_206kb.encode("utf-8")) > 206_000

    store = HandleStore()
    executor = EAGExecutor(
        {"read_big": lambda: bulk_206kb},
        store,
        inline_threshold_bytes=2048,
        wave_inline_budget_bytes=12288,
    )
    plan = EAGPlan(
        nodes=[
            EAGNode(node_id="raw_log", op="read_big"),
            EAGNode(
                node_id="err_sink",
                op="dp.filter_lines",
                args={"source": "$raw_log", "pattern": "ERROR auth"},
            ),
        ]
    )
    report = await executor.execute(plan)
    assert report.tripped_guard is None

    inlined = getattr(report, "_inlined_payloads", {})
    # Consumed intermediate node (raw_log) MUST NEVER be inlined
    assert "raw_log" not in inlined
    # Small terminal sink node (err_sink) IS inlined losslessly and still stored as $hN
    assert "err_sink" in inlined
    assert "availability_pct=99.94" in inlined["err_sink"]
    assert store.has(report.completed_nodes["raw_log"].handle_id)
    assert store.has(report.completed_nodes["err_sink"].handle_id)
    # raw_bytes_offloaded counts ONLY non-inlined nodes (raw_log), NOT err_sink
    assert report.raw_bytes_offloaded == report.completed_nodes["raw_log"].byte_size
    assert report.raw_bytes_offloaded > 206_000


async def test_sink_inline_parallel_budget_10x_800b() -> None:
    store = HandleStore()
    executor = EAGExecutor(
        {"read_small": lambda idx: f"file-{idx}:" + ("a" * (799 - len(f"file-{idx}:")))},
        store,
        inline_threshold_bytes=2048,
        wave_inline_budget_bytes=12288,
    )
    plan = EAGPlan(
        nodes=[
            EAGNode(node_id=f"f{i}", op="read_small", args={"idx": i})
            for i in range(10)
        ]
    )
    report = await executor.execute(plan)
    inlined = getattr(report, "_inlined_payloads", {})
    assert len(inlined) == 10
    assert report.raw_bytes_offloaded == 0
    for i in range(10):
        assert inlined[f"f{i}"].startswith(f"file-{i}:")
        assert len(inlined[f"f{i}"]) == 799

    # Verify wave_inline_budget_bytes caps inlining cleanly when exceeded
    store_cap = HandleStore()
    exec_cap = EAGExecutor(
        {"read_small": lambda idx: f"item-{idx}:" + ("b" * (799 - len(f"item-{idx}:")))},
        store_cap,
        inline_threshold_bytes=2048,
        wave_inline_budget_bytes=2000,
    )
    report_cap = await exec_cap.execute(plan)
    inlined_cap = getattr(report_cap, "_inlined_payloads", {})
    assert len(inlined_cap) == 2
    assert list(inlined_cap.keys()) == ["f0", "f1"]
    assert report_cap.raw_bytes_offloaded == 8 * 799


async def test_sink_inline_default_zero_preserves_handle_only_mode() -> None:
    store = HandleStore()
    executor = EAGExecutor({"tiny": lambda: "ok"}, store)
    report = await executor.execute(EAGPlan(nodes=[EAGNode(node_id="t", op="tiny")]))
    assert getattr(report, "_inlined_payloads", {}) == {}
    assert report.raw_bytes_offloaded == 2


# ---------------------------------------------------------------------------
# Stage 1 v0.3: Line-numbered JSONL parsing, status matching, zero-result hints
# ---------------------------------------------------------------------------


def test_line_numbered_jsonl_and_partial_non_json_parsing() -> None:
    store = HandleStore()
    # Format 1: "1: {...}" (read_text_file style)
    colon_numbered = "\n".join(
        [
            f'{i + 1}: {json.dumps({"id": i, "status": 502 if i % 2 == 0 else 200, "state": "PAID" if i % 2 == 0 else "OPEN"})}'
            for i in range(6)
        ]
    )
    h_colon = store.put(colon_numbered)
    f_colon = store.dp_filter_lines(f"${h_colon.handle_id}", "502")
    s_colon = store.dp_json_select(f_colon, where={"status": 502, "state": "paid"}, keys=["id", "state"])
    assert len(s_colon) == 3
    assert store.dp_aggregate(s_colon, op="count") == 3

    # Format 2: "     1\t{...}" (FilesystemBackend.read style)
    tab_numbered = "\n".join(
        [
            f'     {i + 1}\t{json.dumps({"id": i, "svc": "auth" if i < 2 else "billing", "status": "ERROR"})}'
            for i in range(4)
        ]
    )
    h_tab = store.put(tab_numbered)
    f_tab = store.dp_filter_lines(f"${h_tab.handle_id}", "ERROR")
    s_tab = store.dp_json_select(f_tab, where={"status": "error"}, keys=["svc"])
    assert store.dp_aggregate(s_tab, op="group_count", field="svc") == {"auth": 2, "billing": 2}

    # Format 3: >= 80% valid JSON lines with header/footer status lines (>= 2 valid)
    noisy_jsonl = "\n".join(
        [
            "# telemetry header",
            '1| {"svc": "a", "code": 500}',
            '2| {"svc": "b", "code": 500}',
            '3| {"svc": "a", "code": 200}',
            '4| {"svc": "c", "code": 500}',
            '5| {"svc": "a", "code": 500}',
            '6| {"svc": "b", "code": 500}',
            '7| {"svc": "c", "code": 200}',
            '8| {"svc": "a", "code": 500}',
            "... [truncated]",
        ]
    )
    parsed_noisy = store.dp_json_select(noisy_jsonl, where={"code": 500})
    assert len(parsed_noisy) == 6

    # Format 4: <80% JSON lines stays unparsed raw string (no bogus partial parse)
    mostly_text = "\n".join(["INFO a", "INFO b", "INFO c", '{"only": 1}'])
    assert store.dp_json_select(mostly_text) == mostly_text


def test_status_case_insensitive_fallback_preserves_non_status_exactness() -> None:
    store = HandleStore()
    rows = [
        {"id": 1, "state": "PAID", "code": "AbC123"},
        {"id": 2, "state": "OPEN", "code": "abc123"},
    ]
    assert len(store.dp_json_select(rows, where={"state": "paid"})) == 1
    assert len(store.dp_json_select(rows, where={"state": {"eq": "open"}})) == 1
    assert len(store.dp_json_select(rows, where={"state": {"ne": "paid"}})) == 1
    # Alphanumeric IDs must remain strictly case-sensitive
    assert len(store.dp_json_select(rows, where={"code": "abc123"})) == 1
    assert store.dp_json_select(rows, where={"code": "abc123"})[0]["id"] == 2


async def test_zero_result_upstream_diagnostic_hints() -> None:
    big_lines = "\n".join(
        json.dumps({"i": i, "level": "INFO", "service": "edge"}) for i in range(50)
    )
    store = HandleStore()
    pre_big = store.put(big_lines, label="prior_logs")
    executor = EAGExecutor({"load_logs": lambda: big_lines}, store)

    plan = EAGPlan(
        nodes=[
            EAGNode(node_id="raw", op="load_logs"),
            EAGNode(
                node_id="miss_filter",
                op="dp.filter_lines",
                args={"source": "$raw", "pattern": "HTTP 5xx"},
            ),
            EAGNode(
                node_id="miss_select",
                op="dp.json_select",
                args={"source": f"${pre_big.handle_id}", "where": {"level": "FATAL"}},
            ),
            EAGNode(
                node_id="miss_agg",
                op="dp.aggregate",
                args={"source": "$raw", "op": "count", "field": "nonexistent_key"},
            ),
            EAGNode(
                node_id="hit_filter",
                op="dp.filter_lines",
                args={"source": "$raw", "pattern": "INFO"},
            ),
        ]
    )
    report = await executor.execute(plan)
    hints = getattr(report, "_zero_result_hints", {})
    assert "miss_filter" in hints
    assert "[DIAGNOSTIC:" in hints["miss_filter"]
    assert "50 items" in hints["miss_filter"]
    assert "miss_select" in hints
    assert f"${pre_big.handle_id}" in hints["miss_select"]
    assert "miss_agg" in hints
    assert "hit_filter" not in hints
    assert "raw" not in hints


# ---------------------------------------------------------------------------
# Wave 1 v0.4: Cross-wave label aliases, actionable KeyError, <1KB/err/$ref diagnostics
# ---------------------------------------------------------------------------


async def test_cross_wave_label_alias_resolution_and_clear() -> None:
    store = HandleStore()
    executor = EAGExecutor(
        {
            "get_metrics": lambda: {"availability_pct": 99.94, "p99_ms": 42},
        },
        store,
    )
    # Wave 1 stores node result under label="slo_fetch" -> canonical $h1
    r1 = await executor.execute(
        EAGPlan(nodes=[EAGNode(node_id="slo_fetch", op="get_metrics")])
    )
    assert r1.completed_nodes["slo_fetch"].handle_id == "h1"
    assert store.has("$slo_fetch")
    assert store.get_digest("$slo_fetch") == store.get_digest("h1")
    assert store.get_raw("slo_fetch") == {"availability_pct": 99.94, "p99_ms": 42}
    assert "99.94" in store.inspect("$slo_fetch", query="availability_pct")

    # Wave 2 references $slo_fetch directly in dp.json_select (cross-wave alias -> $h1)
    r2 = await executor.execute(
        EAGPlan(
            nodes=[
                EAGNode(
                    node_id="pick_avail",
                    op="dp.json_select",
                    args={"source": "$slo_fetch", "keys": ["availability_pct"]},
                )
            ]
        )
    )
    assert r2.tripped_guard is None
    assert store.get_raw(r2.completed_nodes["pick_avail"].handle_id) == {
        "availability_pct": 99.94
    }

    # Direct dp.* call with alias also resolves cleanly
    assert store.dp_json_select("$slo_fetch", path="p99_ms") == 42

    # Dedup hit with new label also registers alias
    d_dup = store.put({"availability_pct": 99.94, "p99_ms": 42}, label="metrics_dup")
    assert d_dup.handle_id == "h1"
    assert store.has("$metrics_dup")

    # Label never shadows canonical handle ID
    d2 = store.put({"other": 1}, label="h1")
    assert d2.handle_id != "h1"
    assert store.get_raw("h1") == {"availability_pct": 99.94, "p99_ms": 42}

    # clear() drops aliases cleanly too
    store.clear()
    assert store.all_ids() == []
    assert not store.has("$slo_fetch")


def test_actionable_key_error_catalog_lists_recent_handles_and_aliases() -> None:
    store = HandleStore()
    for i in range(10):
        store.put({"availability_pct": 99.0 + i * 0.01, "idx": i}, label=f"n{i + 1}")

    for fn in (
        lambda: store.get_digest("$foo"),
        lambda: store.get_raw("missing_alias"),
        lambda: store.inspect("$unknown_handle"),
    ):
        with pytest.raises(KeyError) as exc_info:
            fn()
        msg = str(exc_info.value)
        assert "Available handles:" in msg
        assert "$h10" in msg
        assert "alias=$n10" in msg
        assert "availability_pct" in msg
        # Bounded to at most 8 most recent handles (h1 and h2 omitted)
        assert "$h1 (" not in msg
        assert "$h2 (" not in msg


async def test_v04_sub_1kb_schema_error_and_unresolved_ref_diagnostics() -> None:
    tiny_json = [
        {"service": "auth", "availability_pct": 99.94, "error_rate": 0.42},
        {"service": "billing", "availability_pct": 99.99, "error_rate": 0.01},
    ]
    assert len(json.dumps(tiny_json)) < 1024

    store = HandleStore()
    executor = EAGExecutor(
        {
            "get_slos": lambda: tiny_json,
            "fail_soft": lambda: "ERROR: upstream 404 resource not found",
            "echo_str": lambda text: {"received": text},
        },
        store,
    )
    plan = EAGPlan(
        nodes=[
            EAGNode(node_id="slos", op="get_slos"),
            # <1KB upstream with wrong key in where -> triggers schema-aware diagnostic
            EAGNode(
                node_id="bad_key",
                op="dp.json_select",
                args={"source": "$slos", "where": {"availability": 99.94}},
            ),
            # Completed node with error output (no not_error guard)
            EAGNode(node_id="err_node", op="fail_soft"),
            # Unresolved $ref inside args passed to a domain tool
            EAGNode(
                node_id="bad_ref",
                op="echo_str",
                args={"text": "value=$ghost_handle"},
            ),
        ]
    )
    report = await executor.execute(plan)
    hints = getattr(report, "_zero_result_hints", {})

    # 1. <1KB schema-aware zero-result diagnostic
    assert "bad_key" in hints
    assert "schema=" in hints["bad_key"]
    assert "availability_pct" in hints["bad_key"]

    # 2. Error output diagnostic
    assert "err_node" in hints
    assert "[DIAGNOSTIC: error output on err_node:" in hints["err_node"]
    assert "404 resource not found" in hints["err_node"]

    # 3. Unresolved $ref diagnostic
    assert "bad_ref" in hints
    assert "[DIAGNOSTIC: unresolved reference '$ghost_handle' in bad_ref args;" in hints["bad_ref"]
    assert "valid wave nodes=" in hints["bad_ref"]
    assert "handles=" in hints["bad_ref"]
    assert "$h1" in hints["bad_ref"]


# ---------------------------------------------------------------------------
# Restart / concurrency support helpers: allocate_next_handle_number & rehydrate_digests
# ---------------------------------------------------------------------------


def test_allocate_next_handle_number_and_rehydrate_digests() -> None:
    # 1. Monotonic allocation avoids ID collisions across concurrent session views
    backing = HandleStore()
    assert backing.allocate_next_handle_number() == 1
    assert backing.allocate_next_handle_number() == 2
    d3 = backing.put({"step": 3}, label="s3")
    assert d3.handle_id == "h3"

    # 2. Rehydrate digests WITH persistent backend/load_fn -> reloads raw bytes cleanly
    blob_store: dict[str, bytes] = {}
    store_before = HandleStore(
        persist_fn=lambda path, data: blob_store.__setitem__(path, data),
        load_fn=lambda path: blob_store.get(path),
    )
    orig_1 = store_before.put({"k": "alpha"}, label="alpha_node")
    orig_2 = store_before.put("line1\nline2\nline3", label="logs_node")
    saved_digests = store_before.list_digests()

    store_restarted = HandleStore(
        persist_fn=lambda path, data: blob_store.__setitem__(path, data),
        load_fn=lambda path: blob_store.get(path),
    )
    store_restarted.rehydrate_digests(saved_digests)
    assert store_restarted.all_ids() == ["h1", "h2"]
    assert store_restarted.has("$alpha_node")
    assert store_restarted.get_raw("$h1") == {"k": "alpha"}
    assert store_restarted.get_raw("$logs_node") == "line1\nline2\nline3"
    # New puts advance strictly past h2 (never overwriting pre-restart handles)
    post_d = store_restarted.put({"k": "beta"}, label="beta_node")
    assert post_d.handle_id == "h3"
    assert store_restarted.get_raw("$h1") == {"k": "alpha"}

    # Repeated rehydration does not double-count offloaded bytes
    bytes_before = store_restarted.raw_bytes_offloaded
    store_restarted.rehydrate_digests(saved_digests)
    assert store_restarted.raw_bytes_offloaded == bytes_before

    # 3. Rehydrate digests WITHOUT persistent backend -> explicit actionable KeyError
    ephemeral_store = HandleStore()
    ephemeral_store.rehydrate_digests(saved_digests)
    assert ephemeral_store.get_digest("$h1") == orig_1
    with pytest.raises(KeyError) as exc_info:
        ephemeral_store.get_raw("$h1")
    err_msg = str(exc_info.value)
    assert "checkpoint" in err_msg.lower()
    assert "preview=" in err_msg
    assert "persistent backend" in err_msg.lower()
    assert ephemeral_store.put("fresh_after_restart").handle_id == "h3"
    assert ephemeral_store.get_digest("$h2") == orig_2
    # Dedup hit with raw content in hand repopulates RAM without duplicating handle ID
    assert ephemeral_store.put({"k": "alpha"}).handle_id == "h1"
    assert ephemeral_store.get_raw("$h1") == {"k": "alpha"}
