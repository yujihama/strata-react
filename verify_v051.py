"""Offline integrity and accounting checks for the published v0.5.0 and v0.5.1 measurements."""
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

from strata_react import KernelABI, __version__

ROOT = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, label):
    if not condition:
        raise ValueError(f"Mismatch: {label}")


def verify_runs(name, replaced_key):
    results = ROOT / "benchmarks/results"
    report = json.loads((results / f"{name}_summary.json").read_text(encoding="utf-8"), parse_float=Decimal)
    with (results / f"{name}_comparison.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    runs = {run["run_id"]: run for run in report["runs"]}
    check(len(runs) == len(report["runs"]) == len(rows) == report["run_count"], "run count")
    check(set(runs) == {row["run_id"] for row in rows}, "run IDs")
    for row in rows:
        run = runs[row["run_id"]]
        for key in ("workload_id", "architecture", "model_name", "strict_task_success",
                    "normalized_task_success", "http_400", "call_count"):
            check(row[key] == str(run[key]), (run["run_id"], key))
        for key in ("cost_usd", "wall_ms"):
            check(Decimal(row[key]) == run[key], (run["run_id"], key))
        calls = run["calls"]
        check(len(calls) == run["call_count"], run["run_id"])
        for key, field in (("total_input_tokens", "total_in"), ("output_tokens", "out"),
                           ("cache_read_tokens", "cache_read"), ("cache_write_tokens", "cache_write")):
            check(sum(c[field] for c in calls) == run[key] == int(row[key]), (run["run_id"], key))
        # Individual calls and totals are independently rounded to six decimals.
        check(abs(sum(c["cost_usd"] for c in calls) - run["cost_usd"])
              <= Decimal("0.0000005") * (1 + len(calls)), run["run_id"])
    for field, key in (("strict_task_success", "strict_pass_count"),
                       ("normalized_task_success", "normalized_pass_count"), ("http_400", "http_400_total")):
        check(sum(r[field] for r in runs.values()) == report[key], key)
    cost = sum(r["cost_usd"] for r in runs.values())
    check(cost == report["total_cost_usd"], "active spend")
    check(cost + report[replaced_key] == report["all_in_billed_cost_usd"], "total spend")
    print(f"{name}: {report['strict_pass_count']}/{len(runs)} strict, "
          f"{sum(r['call_count'] for r in runs.values())} calls, active cost USD {cost}")


def verify():
    manifest = json.loads((ROOT / "snapshot_v051.json").read_text(encoding="utf-8"))
    check(manifest["version"] == __version__, "version")
    files = manifest["files"]
    check(len(files) == manifest["file_count"], "file count")
    total = 0
    for name, meta in files.items():
        data = (ROOT / name).read_bytes()
        check(meta == {"bytes": len(data), "sha256": digest(data)}, name)
        total += len(data)
    check(total == manifest["total_bytes"], "total bytes")
    check(digest((ROOT / "snapshot_v05.json").read_bytes()) == manifest["v05_snapshot_sha256"], "v0.5.0 manifest")
    experiments = json.loads((ROOT / "snapshot_v05.json").read_text(encoding="utf-8"))["experiments"]
    for name, expected in experiments.items():
        check(digest((ROOT / name).read_bytes()) == expected, name)
    check(digest((ROOT / "snapshot.json").read_bytes()) == manifest["v04_snapshot_sha256"], "v0.4 manifest")
    abi = KernelABI().serialized_tools_json().encode()
    check(manifest["kernel_abi"] == {"bytes": len(abi), "sha256": digest(abi)}, "kernel ABI")
    print(f"{len(files)} release files, {len(experiments)} experiment files, {len(abi)} ABI bytes")
    verify_runs("live_v05", "replaced_harness_bug_runs_cost_usd")
    verify_runs("live_v051_sol", "replaced_runs_cost_usd")


if __name__ == "__main__":
    verify()
