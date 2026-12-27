"""Production tests for STRATA-ReAct v0.5 Data-Plane v2 & Generalized EAG Executor."""

from __future__ import annotations

import json
import pytest

from strata_react.abi import KernelABI
from strata_react.eag import EAGExecutor
from strata_react.handles import (
    MAX_DIAG_BYTES,
    HandleStore,
    format_fuzzy_key_hint,
    safe_ast_eval,
)
from strata_react.types import EAGNode, EAGPlan, EpistemicGuard


def test_kernel_abi_invariant_2162_bytes() -> None:
    abi = KernelABI(tools={f"t{i}": (lambda x="ok": x) for i in range(50)})
    s = abi.serialized_tools_json()
    assert len(s.encode("utf-8")) == 2162
    assert (
        abi.serialized_tools_sha256()
        == "7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf"
    )


def test_data_plane_ops_registers_all_v2_operators() -> None:
    store = HandleStore()
    ops = store.data_plane_ops()
    expected = {
        "dp.filter_lines",
        "dp.slice",
        "dp.json_select",
        "dp.regex_extract",
        "dp.aggregate",
        "dp.top_k",
        "dp.sort_by",
        "dp.compute",
        "dp.render_template",
        "dp.join",
        "dp.diff",
    }
    assert expected.issubset(ops.keys())
    assert len(ops) == 11


def test_dp_aggregate_v2_group_by_where_and_percentiles() -> None:
    store = HandleStore()
    rows = [
        {"svc": "auth", "status": 502, "p99_ms": 100, "cur": "USD", "amt": 1000},
        {"svc": "auth", "status": 502, "p99_ms": 200, "cur": "EUR", "amt": 2000},
        {"svc": "bill", "status": 503, "p99_ms": 300, "cur": "USD", "amt": 3000},
        {"svc": "bill", "status": 200, "p99_ms": 400, "cur": "EUR", "amt": 4000},
        {"svc": "edge", "status": 500, "p99_ms": 500, "cur": "GBP", "amt": 5000},
    ]
    h = store.put(rows)
    assert store.dp_aggregate(f"${h.handle_id}", op="min", field="p99_ms") == 100
    assert store.dp_aggregate(f"${h.handle_id}", op="max", field="p99_ms") == 500
    assert store.dp_aggregate(f"${h.handle_id}", op="mean", field="p99_ms") == 300.0
    assert store.dp_aggregate(f"${h.handle_id}", op="avg", field="p99_ms") == 300.0
    assert store.dp_aggregate(f"${h.handle_id}", op="median", field="p99_ms") == 300
    assert store.dp_aggregate(f"${h.handle_id}", op="p50", field="p99_ms") == 300
    assert store.dp_aggregate(f"${h.handle_id}", op="p95", field="p99_ms") == 480.0
    assert store.dp_aggregate(f"${h.handle_id}", op="p99", field="p99_ms") == 496.0
    stats = store.dp_aggregate(f"${h.handle_id}", op="stats", field="p99_ms")
    assert stats == {
        "count": 5,
        "min": 100,
        "max": 500,
        "sum": 1500,
        "mean": 300.0,
        "p50": 300,
        "p95": 480.0,
        "p99": 496.0,
    }
    by_cur = store.dp_aggregate(
        f"${h.handle_id}",
        op="sum",
        field="amt",
        group_by="cur",
        where={"status": {"gte": 500}},
    )
    assert by_cur == {"GBP": 5000, "USD": 4000, "EUR": 2000}


def test_dp_top_k_and_sort_by() -> None:
    store = HandleStore()
    counts = {"/c": 5, "/a": 42, "/b": 16, "/d": 29}
    assert list(store.dp_top_k(counts, k=2).items()) == [("/a", 42), ("/d", 29)]
    rows = [
        {"ep": "/c", "ms": 50},
        {"ep": "/x", "ms": None},
        {"ep": "/a", "ms": 900},
        {"ep": "/b", "ms": 120},
    ]
    top = store.dp_top_k(rows, key="ms", k=2)
    assert [r["ep"] for r in top] == ["/a", "/b"]
    asc = store.dp_sort_by(rows, key="ms", reverse=False)
    assert [r["ep"] for r in asc] == ["/c", "/b", "/a", "/x"]


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo pwned')",
        "open('README.md').read()",
        "eval('1+1')",
        "exec('x=1')",
        "().__class__.__mro__",
        "''.__class__.__base__.__subclasses__()",
        "d.__class__",
        "d.__globals__",
        "d.pop('a')",
        "d.get('a')",
        "(lambda x: x)(1)",
        "[x for x in range(10)]",
        "{x for x in range(5)}",
        "10 ** 10000",
        "'a' * 1000000",
        "[1] * 100000",
        "d['__class__']",
        "d['_private']",
        "getattr(d, 'keys')",
        "1 / 0",
        "sum([1] * 100001)",
        "__builtins__",
        "globals()",
    ],
)
def test_dp_compute_blocks_all_23_exploit_payloads(expr: str) -> None:
    with pytest.raises((ValueError, KeyError, ZeroDivisionError)):
        safe_ast_eval(expr, {"d": {"a": 1, "_private": 99}})


@pytest.mark.parametrize(
    "tpl",
    [
        "{{__class__}}",
        "{{x.__globals__}}",
        "{{x._private}}",
        "{{missing_key}}",
        "{{null_key}}",
        "{{x[0]}}",
    ],
)
def test_dp_render_template_blocks_all_6_adversarial_templates(tpl: str) -> None:
    store = HandleStore()
    with pytest.raises(ValueError):
        store.dp_render_template(
            tpl,
            vars={"x": {"a": 1, "_private": 2}, "null_key": None},
            strict=True,
        )


def test_fuzzy_diagnostics_under_200_bytes() -> None:
    avail = ["ts", "seq", "service", "endpoint", "status", "p99_ms", "eviction_pct"] + [
        f"extra_col_{i}_padding" for i in range(15)
    ]
    for typo, expected in (
        ("p99ms", "p99_ms"),
        ("evict_pct", "eviction_pct"),
        ("endpont", "endpoint"),
        ("statuz", "status"),
    ):
        msg = format_fuzzy_key_hint(typo, avail, context="dp.aggregate")
        assert len(msg.encode("utf-8")) < 200
        assert len(msg.encode("utf-8")) <= MAX_DIAG_BYTES
        assert expected in msg


async def test_dotted_refs_json_strings_currency_literals_and_dunder_block() -> None:
    store = HandleStore()
    executor = EAGExecutor(
        {
            "get_fx": lambda: json.dumps({"rates_to_usd": {"USD": 1.0, "EUR": 1.1}}),
            "get_totals": lambda: {"totals": {"net_cents": 17000}, "rows": [{"amount": 42}]},
            "echo": lambda msg: msg,
        },
        store,
        inline_threshold_bytes=2048,
    )
    plan = EAGPlan(
        nodes=[
            EAGNode("fx", "get_fx"),
            EAGNode("tot", "get_totals"),
            EAGNode(
                "calc",
                "dp.compute",
                {"expr": "round(1000 * r_eur + net + row0)", "vars": {"r_eur": "$fx.rates_to_usd.EUR", "net": "$tot.totals.net_cents", "row0": "$tot.rows[0].amount"}},
            ),
            EAGNode(
                "tpl",
                "dp.render_template",
                {"template": "total={{t}} fee=$12.50 cap=$0.45 credit=$15000", "vars": {"t": "$calc"}},
            ),
            EAGNode(
                "cur",
                "echo",
                {"msg": "Credit=$15000 fee=$12.50 cap=$0.45 net=$tot.totals.net_cents."},
            ),
        ]
    )
    rep = await executor.execute(plan)
    assert rep.tripped_guard is None
    assert store.get_raw(rep.completed_nodes["calc"].handle_id) == 18142
    tpl_out = store.get_raw(rep.completed_nodes["tpl"].handle_id)
    assert tpl_out["grounded"] is True
    assert tpl_out["text"] == "total=18142 fee=$12.50 cap=$0.45 credit=$15000"
    assert store.get_raw(rep.completed_nodes["cur"].handle_id) == "Credit=$15000 fee=$12.50 cap=$0.45 net=17000."

    # Dunder segment must be rejected
    bad = await executor.execute(
        EAGPlan(nodes=[EAGNode("bad", "echo", {"msg": "$tot.__class__"})])
    )
    assert bad.tripped_guard is not None
    assert bad.tripped_guard["guard"] == "ref_error"

    # Empty projection typo must emit <200B fuzzy diagnostic
    h_rows = store.put([{"p99_ms": 120, "endpoint": "/a"}])
    proj = await executor.execute(
        EAGPlan(nodes=[EAGNode("p", "dp.json_select", {"source": f"${h_rows.handle_id}", "keys": ["p99ms"]})])
    )
    hints = getattr(proj, "_zero_result_hints", {})
    assert "p" in hints and "p99_ms" in hints["p"]
    assert all(len(ln.encode("utf-8")) < 200 for ln in hints["p"].splitlines() if "Key '" in ln)


async def test_transactional_hook_commit_and_abort_all_rollback() -> None:
    events: list[str] = []

    class _FakeOverlay:
        def begin(self) -> None:
            events.append("begin")

        def commit(self) -> dict[str, bool]:
            events.append("commit")
            return {"committed": True}

        def rollback(self) -> None:
            events.append("rollback")

    store = HandleStore()
    overlay = _FakeOverlay()
    executor = EAGExecutor(
        {
            "ok_op": lambda: "PASS",
            "bad_op": lambda: "ERROR: fatal",
        },
        store,
        transaction_overlay=overlay,
        on_tx_begin=lambda _p: events.append("cb_begin"),
        on_tx_commit=lambda _p, _r: events.append("cb_commit"),
        on_tx_rollback=lambda _p, _g: events.append("cb_rollback"),
    )

    r_ok = await executor.execute(
        EAGPlan(nodes=[EAGNode("n1", "ok_op", guards=[EpistemicGuard(kind="not_error", on_fail="abort_all")])])
    )
    assert getattr(r_ok, "_tx_status") == "committed"
    assert events == ["cb_begin", "begin", "cb_commit", "commit"]

    events.clear()
    r_rb = await executor.execute(
        EAGPlan(nodes=[EAGNode("n1", "bad_op", guards=[EpistemicGuard(kind="not_error", on_fail="abort_all")])])
    )
    assert r_rb.tripped_guard is not None
    assert getattr(r_rb, "_tx_status") == "rolled_back"
    assert events == ["cb_begin", "begin", "cb_rollback", "rollback"]

    # branch-only guard failure must NOT rollback whole wave
    events.clear()
    r_br = await executor.execute(
        EAGPlan(nodes=[EAGNode("n1", "bad_op", guards=[EpistemicGuard(kind="not_error", on_fail="abort_branch")])])
    )
    assert r_br.tripped_guard is not None
    assert getattr(r_br, "_tx_status") == "committed"
    assert events == ["cb_begin", "begin", "cb_commit", "commit"]
