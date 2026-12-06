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
        [
            sys.executable,
            str(SCRIPT),
            "--qaoa-simulator-device",
            "CPU",
            *map(str, args),
        ],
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


@pytest.fixture
def controlled_quantum(monkeypatch):
    import quresal._baseline_qaoa as adapter
    from quresal.qaoa import QaoaResult

    def solve(h, *, config, **kwargs):
        label = "0" * h.operator.num_qubits
        return QaoaResult(
            {label: config.final_shots},
            tuple([0.1] * (2 * config.depth)),
            h.energy([0] * h.operator.num_qubits),
            False,
            "final",
        )

    monkeypatch.setattr(adapter, "solve_qaoa", solve)


def test_saved_sample_command(runner, controlled_quantum, capsys):
    assert runner.main([str(SAMPLE)]) == 0
    output = capsys.readouterr().out
    for label in (
        "highs",
        "partition_optimal",
        "hld",
        "qaoa",
        "Choices",
        "gap",
        "seconds",
    ):
        assert label in output
    assert "GB" not in output


def test_json_report(runner, controlled_quantum, tmp_path, capsys):
    output = tmp_path / "new" / "report.json"
    assert runner.main([str(SAMPLE), "--json", "--output", str(output)]) == 0
    content = capsys.readouterr().out
    report = json.loads(content)
    assert "schema_version" not in report
    assert (
        report["dataset"]["sha256"] == hashlib.sha256(SAMPLE.read_bytes()).hexdigest()
    )
    assert report["dataset"]["path"] == str(SAMPLE.resolve())
    assert [r["method"] for r in report["results"]] == [
        "highs",
        "partition_optimal",
        "hld",
        "qaoa",
    ]
    exact = report["results"][0]
    assert exact["profit"] == 34 and exact["proven_optimal"]
    assert exact["metadata"]["source"]["release"] == "v1.1.2"
    assert exact["metadata"]["versions"]["highs"] == "1.15.1"
    assert output.read_text() == content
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
        assert (
            runner.main(
                [
                    str(SAMPLE),
                    "--method",
                    "highs",
                    "--output",
                    str(target),
                    "--overwrite",
                ]
            )
            == 2
        )
    capsys.readouterr()


def test_publication_failure_preserves_old_file(runner, tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    output.write_bytes(b"old")

    def fail(*a, **kw):
        raise OSError("injected publish failure")

    monkeypatch.setattr(runner.os, "replace", fail)
    assert (
        runner.main(
            [str(SAMPLE), "--method", "highs", "--output", str(output), "--overwrite"]
        )
        == 1
    )
    assert output.read_bytes() == b"old"
    assert not list(tmp_path.glob(".quresal-baseline-*"))


def test_exclusive_publication_failure(runner, tmp_path, monkeypatch):
    output = tmp_path / "report.json"

    def fail(*a, **kw):
        raise OSError("injected link failure")

    monkeypatch.setattr(runner.os, "link", fail)
    assert runner.main([str(SAMPLE), "--method", "highs", "--output", str(output)]) == 1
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


def test_qaoa_selection_and_settings(runner, controlled_quantum, capsys):
    assert (
        runner.main(
            [
                str(SAMPLE),
                "--method",
                "qaoa",
                "--qaoa-shots",
                "3",
                "--qaoa-final-shots",
                "8",
                "--qaoa-iterations",
                "1",
                "--solver-seed",
                "9",
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert "schema_version" not in report
    assert [r["method"] for r in report["results"]] == ["qaoa"]
    raw = report["results"][0]["metadata"]["qaoa"]
    assert raw["seed"] == 9 and raw["penalty"] == 60 and raw["actual_shots"] == 8
    assert report["metrics"]["qaoa"]["gap_reason"] == "no_certified_reference"
    assert report["config"]["requested"]["qaoa"]["shots"] == 3


@pytest.mark.parametrize(
    "args",
    [("--qaoa-shots", "0"), ("--qaoa-iterations", "-1"), ("--qaoa-shots", "bad")],
)
def test_qaoa_argument_validation(args):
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
        "FakeKingston",
        "per method",
        "cooperative",
        "default: 128",
        "default: 25",
        "default: compare",
        "default 60",
        "default: 7",
        "default: 2",
        "default: 20",
        "default: 0.9",
        "default: 1",
        "generation seed",
        "shots per objective",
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
        "--qaoa-shots",
        "--qaoa-iterations",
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
def test_qaoa_report_variants(
    runner, monkeypatch, capsys, qaoa_result, status, has_candidate, code
):
    import copy
    from dataclasses import replace

    from quresal.selective_mckp import load_selective_mckp_data

    data = load_selective_mckp_data(SAMPLE)
    result = qaoa_result(data, [0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0])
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
            "raw_profit",
            "raw_total_cost",
            "invalid_groups",
            "budget_excess",
        ):
            meta["qaoa"][key] = None
        meta["qaoa"].update(
            counts={},
            samples=[],
            raw_minimum=None,
            actual_shots=0,
            feasible_shots=0,
            feasibility_rate=None,
            sample_source=None,
            mean_energy=None,
            sampled_parameters=None,
        )
    result = replace(
        result,
        status=status,
        solution_source="solver" if has_candidate else None,
        metadata=meta,
    )
    monkeypatch.setattr(runner, "solve_baseline", lambda *args, **kwargs: result)
    assert runner.main([str(SAMPLE), "--method", "qaoa", "--json"]) == code
    report = json.loads(capsys.readouterr().out)
    item = report["results"][0]
    assert item["status"] == status and item["profit"] is None
    assert report["metrics"]["qaoa"]["gap_percent"] is None
    assert (item["metadata"]["qaoa"]["raw_bits"] is not None) is has_candidate
    assert runner.main([str(SAMPLE), "--method", "qaoa"]) == code
    output = capsys.readouterr().out
    assert "aer_statevector" in output
    assert "unavailable" in output
    if has_candidate:
        assert "Raw selected profit: 17" in output
        assert "Raw selected cost: 5/10" in output


def test_no_schema_version():
    result = run_cli(SAMPLE, "--method", "highs", "--json")
    assert result.returncode == 0
    assert "schema_version" not in json.loads(result.stdout)


def test_qaoa_options_help():
    result = run_cli("--help")
    assert "--qaoa-depth" in result.stdout
    assert "--qaoa-final-shots" in result.stdout
    assert "--qubo-reads" not in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ("--method", "qubo"),
        ("--qubo-reads", "2"),
        ("--qaoa-depth", "0"),
        ("--qaoa-final-shots", "0"),
        ("--qaoa-iterations", "0"),
        ("--qaoa-memory-mb", "1024"),
        ("--qaoa-learning-rate", ".1"),
    ],
)
def test_removed_and_invalid_quantum_arguments(args):
    result = run_cli(SAMPLE, *args)
    assert result.returncode == 2 and not result.stdout


def test_time_limit_overrides(runner, monkeypatch, capsys, qaoa_result):
    from quresal.selective_mckp import load_selective_mckp_data

    sample = qaoa_result(load_selective_mckp_data(SAMPLE), [1, 0, 0] * 4)
    seen = []

    def solve(data, method, *, config):
        seen.append((config.time_limit_s, config.qaoa.time_limit_s))
        return sample

    monkeypatch.setattr(runner, "solve_baseline", solve)
    assert runner.main([str(SAMPLE), "--method", "qaoa", "--json"]) == 0
    assert seen[-1] == (60, 300)
    assert (
        runner.main([str(SAMPLE), "--method", "qaoa", "--time-limit", "2", "--json"])
        == 0
    )
    assert seen[-1] == (2, 2)
    capsys.readouterr()


def test_simulation_controls(runner, monkeypatch, capsys, qaoa_result):
    candidate = qaoa_result(runner.load_selective_mckp_data(SAMPLE), [1, 0, 0] * 4)
    seen = []

    def solve(data, method, *, config):
        seen.append(config.qaoa)
        return candidate

    monkeypatch.setattr(runner, "solve_baseline", solve)
    args = (
        [str(SAMPLE)]
        + ["--method", "qaoa"]
        + [
            "--qaoa-simulator-device",
            "CPU",
            "--qaoa-optimization-level",
            "2",
            "--qaoa-threads",
            "4",
            "--qaoa-parallel-shots",
            "2",
            "--no-qaoa-shot-branching",
            "--no-qaoa-shot-branching-sampling",
            "--qaoa-fusion-max-qubit",
            "4",
        ]
    )
    assert runner.main(args) == 0
    c = seen[0]
    assert (c.simulator_device, c.optimization_level, c.threads, c.parallel_shots) == (
        "CPU",
        2,
        4,
        2,
    )
    assert c.shot_branching_enable is False and c.fusion_max_qubit == 4
    capsys.readouterr()
    assert runner.main([str(SAMPLE)] + ["--method", "qaoa"]) == 0
    assert seen[-1].simulator_device == "GPU"
