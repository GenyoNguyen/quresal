import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from quresal.baselines import BaselineResult

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts/run_baselines.py"
SAMPLE = ROOT / "data/selective_mckp_4x2.json"


def run_cli(*args, cwd=ROOT):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=30,
    )


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("baseline_runner", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_saved_sample_command(tmp_path):
    result = run_cli(SAMPLE, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    for label in ("highs", "partition_optimal", "hld", "Choices", "gap", "seconds"):
        assert label in result.stdout
    assert "GB" not in result.stdout


def test_json_report(tmp_path):
    output = tmp_path / "new" / "report.json"
    result = run_cli(SAMPLE, "--json", "--output", output)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["schema_version"] == 2
    assert (
        report["dataset"]["sha256"] == hashlib.sha256(SAMPLE.read_bytes()).hexdigest()
    )
    assert report["dataset"]["path"] == str(SAMPLE.resolve())
    assert [r["method"] for r in report["results"]] == [
        "highs",
        "partition_optimal",
        "hld",
        "qubo",
    ]
    exact = report["results"][0]
    assert exact["profit"] == 34 and exact["proven_optimal"]
    assert exact["metadata"]["source"]["release"] == "v1.1.2"
    assert exact["metadata"]["versions"]["highs"] == "1.15.1"
    assert output.read_text() == result.stdout
    assert not list(output.parent.glob(".quresal-baseline-*"))


@pytest.mark.parametrize(
    "arguments",
    [
        ["--method", "other"],
        ["--partitions", "0"],
        ["--time-limit", "nan"],
        ["--hld-alpha", "2"],
        ["--hld-iterations", "0"],
        ["--solver-seed", "-1"],
        ["--overwrite"],
        ["--batch-jobs", "0"],
    ],
)
def test_error_exit_codes(arguments):
    result = run_cli(SAMPLE, *arguments)
    assert result.returncode == 2 and not result.stdout
    assert "usage:" in result.stderr and "error:" in result.stderr


def test_input_validation_and_extra_metadata(tmp_path):
    path = tmp_path / "input.json"
    for raw in ({"workloads": [], "capacity_gb": 2}, [], {"N": True}):
        path.write_text(json.dumps(raw))
        result = run_cli(path)
        assert result.returncode == 2 and not result.stdout
    path.write_text("{")
    assert run_cli(path).returncode == 2
    raw = json.loads(SAMPLE.read_text())
    raw["workloads"] = []
    path.write_text(json.dumps(raw))
    assert run_cli(path, "--method", "highs", "--json").returncode == 0
    assert run_cli(tmp_path / "missing.json").returncode == 1


def test_output_protection_and_failure(runner, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        runner, "solve_baseline", lambda *a, **k: pytest.fail("preflight ran solver")
    )
    output = tmp_path / "report.json"
    output.write_bytes(b"old")
    assert runner.main([str(SAMPLE), "--method", "highs", "--output", str(output)]) == 2
    assert output.read_bytes() == b"old"
    output.unlink()
    output.symlink_to(tmp_path / "missing")
    assert runner.main([str(SAMPLE), "--method", "highs", "--output", str(output)]) == 2
    assert output.is_symlink()
    for target in (SAMPLE, SAMPLE.with_suffix(".provenance.json")):
        assert runner.main([str(SAMPLE), "--output", str(target), "--overwrite"]) == 2
    capsys.readouterr()


def test_publication_failure_preserves_old_file(runner, tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    output.write_bytes(b"old")

    def fail(*a, **kw):
        raise OSError("injected publish failure")

    monkeypatch.setattr(runner.os, "replace", fail)
    assert runner.main([str(SAMPLE), "--output", str(output), "--overwrite"]) == 1
    assert output.read_bytes() == b"old"
    assert not list(tmp_path.glob(".quresal-baseline-*"))


def test_exclusive_publication_failure(runner, tmp_path, monkeypatch):
    output = tmp_path / "report.json"

    def fail(*a, **kw):
        raise OSError("injected link failure")

    monkeypatch.setattr(runner.os, "link", fail)
    assert runner.main([str(SAMPLE), "--output", str(output)]) == 1
    assert not output.exists()
    assert not list(tmp_path.glob(".quresal-baseline-*"))


@pytest.mark.parametrize("status,code", [("timeout", 0), ("error", 1)])
def test_controlled_termination_reports(runner, monkeypatch, capsys, status, code):
    failed = status == "error"
    result = BaselineResult(
        "highs",
        status,
        None if failed else (0, 0, 0, 0),
        None if failed else 0,
        None if failed else 0,
        not failed,
        False,
        None if failed else "all_skip_fallback",
        0.01,
        {},
    )
    monkeypatch.setattr(runner, "solve_baseline", lambda *a, **kw: result)
    assert runner.main([str(SAMPLE), "--method", "highs", "--json"]) == code
    report = json.loads(capsys.readouterr().out)
    assert report["results"][0]["status"] == status
    assert report["results"][0]["proven_optimal"] is False


def test_numerical_envelope_is_an_input_error(tmp_path):
    raw = json.loads(SAMPLE.read_text())
    raw["B"] = 2**53
    path = tmp_path / "oversized.json"
    path.write_text(json.dumps(raw))
    result = run_cli(path)
    assert result.returncode == 2 and not result.stdout
    assert "B" in result.stderr


def test_qubo_selection_and_settings():
    result = run_cli(
        SAMPLE,
        "--method",
        "qubo",
        "--qubo-reads",
        3,
        "--qubo-sweeps",
        0,
        "--solver-seed",
        9,
        "--json",
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["schema_version"] == 2
    assert [r["method"] for r in report["results"]] == ["qubo"]
    raw = report["results"][0]["metadata"]["qubo"]
    assert (raw["reads"], raw["sweeps"], raw["seed"], raw["penalty"]) == (3, 0, 9, 20.0)
    assert raw["sweeps_completed"] == 0
    assert report["metrics"]["qubo"]["gap_reason"] == "no_certified_reference"
    assert report["config"]["requested"]["qubo_reads"] == 3


@pytest.mark.parametrize(
    "args", [("--qubo-reads", "0"), ("--qubo-sweeps", "-1"), ("--qubo-reads", "bad")]
)
def test_qubo_argument_validation(args):
    result = run_cli(SAMPLE, *args)
    assert result.returncode == 2 and not result.stdout
    assert "error:" in result.stderr


def test_help_describes_every_argument(runner, monkeypatch, capsys):
    def fail(*args, **kwargs):
        pytest.fail("help must not invoke a solver")

    monkeypatch.setattr(runner, "solve_baseline", fail)
    monkeypatch.setattr(runner, "compare_baselines", fail)
    with pytest.raises(SystemExit) as exc:
        runner.main(["--help"])
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for phrase in (
        "Selective-MCKP JSON",
        "simulated annealing",
        "per method",
        "cooperative",
        "default: 256",
        "default: 2000",
        "default: compare",
        "default: 60",
        "default: 7",
        "default: 2",
        "default: 20",
        "default: 0.9",
        "default: 1",
        "generation seed",
        "flip per read",
        "derived",
        "positive",
        "stdout",
        "provenance",
    ):
        assert phrase.lower() in help_text.lower()
    for option in (
        "--method",
        "--partitions",
        "--hld-iterations",
        "--hld-alpha",
        "--hld-lambda-max",
        "--time-limit",
        "--solver-seed",
        "--batch-jobs",
        "--qubo-reads",
        "--qubo-sweeps",
        "--json",
        "--output",
        "--overwrite",
    ):
        # Its description, not only the usage line, must appear.
        assert help_text.count(option) >= 2


@pytest.mark.parametrize(
    "status,has_candidate,code",
    [
        ("infeasible", True, 0),
        ("timeout", True, 0),
        ("timeout", False, 0),
        ("error", False, 1),
    ],
)
def test_qubo_report_variants(
    runner, monkeypatch, capsys, qubo_result, status, has_candidate, code
):
    import copy
    from dataclasses import replace

    from quresal.selective_mckp import load_selective_mckp_data

    data = load_selective_mckp_data(SAMPLE)
    result = qubo_result(data, [0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0])
    meta = copy.deepcopy(result.metadata)
    if status == "timeout":
        meta["deadline_exceeded"] = True
    if status == "error":
        meta["error"] = "controlled execution error"
    if not has_candidate:
        for key in (
            "raw_bits",
            "allocation_bits",
            "selected_options_by_group",
            "energy",
            "annealer_energy",
            "raw_profit",
            "raw_total_cost",
            "invalid_groups",
            "budget_excess",
        ):
            meta["qubo"][key] = None
    result = replace(
        result,
        status=status,
        solution_source="solver" if has_candidate else None,
        metadata=meta,
    )
    monkeypatch.setattr(runner, "solve_baseline", lambda *args, **kwargs: result)
    assert runner.main([str(SAMPLE), "--method", "qubo", "--json"]) == code
    report = json.loads(capsys.readouterr().out)
    item = report["results"][0]
    assert item["status"] == status and item["profit"] is None
    assert report["metrics"]["qubo"]["gap_percent"] is None
    assert (item["metadata"]["qubo"]["raw_bits"] is not None) is has_candidate
    assert runner.main([str(SAMPLE), "--method", "qubo"]) == code
    output = capsys.readouterr().out
    assert "simulated_annealing" in output
    assert "unavailable" in output
    if has_candidate:
        assert "Raw selected profit: 17" in output
        assert "Raw selected cost: 5/10" in output
