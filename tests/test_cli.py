import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from quresal.qubo import QuboResult

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "solve_allocation.py"
SAMPLE = ROOT / "data" / "selective_mckp_4x2.json"


def run_command(path):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_selective_sample_command():
    result = run_command(SAMPLE)
    assert result.returncode == 0, result.stderr
    for field in (
        f"Dataset: {SAMPLE}",
        "Method: simulated annealing",
        "Groups: 4",
        "Original options per group: 2",
        "Budget: 10",
        "Allocation variables: 12",
        "QUBO variables:",
        "Penalty: 60",
        "QUBO energy:",
        "Feasible allocation:",
        "Raw selected cost:",
        "Raw selected profit:",
        "Group 0:",
        "Group 1:",
        "Group 2:",
        "Group 3:",
    ):
        assert field in result.stdout
    assert "GB" not in result.stdout
    assert "Classical optimum" not in result.stdout


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("allocation_runner", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tiny_path(tmp_path):
    path = tmp_path / "tiny.json"
    path.write_text(
        json.dumps(
            {
                "N": 2,
                "M": 2,
                "B": 4,
                "items": [[[8, 4], [3, 1]], [[7, 3], [2, 2]]],
                "correlation": "uncorrelated",
                "f": 0.5,
                "seed": 7,
                "generator_version": "0.1.0",
            }
        )
    )
    return path


@pytest.mark.parametrize(
    ("bits", "feasible", "cost", "profit", "group_lines"),
    [
        (
            [0, 0, 1, 0, 1, 0],
            True,
            4,
            10,
            [
                "Group 0: selected [2]; cost=1; profit=3",
                "Group 1: selected [1]; cost=3; profit=7",
            ],
        ),
        (
            [1, 0, 0, 1, 0, 0],
            True,
            0,
            0,
            [
                "Group 0: selected [0]; cost=0; profit=0; skipped",
                "Group 1: selected [0]; cost=0; profit=0; skipped",
            ],
        ),
        (
            [0, 0, 0, 1, 0, 0],
            False,
            0,
            0,
            [
                "Group 0: selected []; cost=0; profit=0; "
                "INVALID: expected exactly one choice",
            ],
        ),
        (
            [1, 1, 0, 1, 0, 0],
            False,
            4,
            8,
            [
                "Group 0: selected [0, 1]; cost=4; profit=8; "
                "INVALID: expected exactly one choice",
            ],
        ),
        (
            [0, 1, 1, 1, 0, 0],
            False,
            5,
            11,
            [
                "Group 0: selected [1, 2]; cost=5; profit=11; "
                "INVALID: expected exactly one choice",
            ],
        ),
        (
            [0, 1, 0, 0, 1, 0],
            False,
            7,
            15,
            [
                "Group 0: selected [1]; cost=4; profit=8",
                "Group 1: selected [1]; cost=3; profit=7",
            ],
        ),
    ],
)
def test_selective_reports_actual_selections(
    runner, tiny_path, monkeypatch, capsys, bits, feasible, cost, profit, group_lines
):
    calls = []
    real_build_qubo = runner.build_qubo

    def capture_build(model, penalty):
        calls.append(("build", penalty))
        return real_build_qubo(model, penalty=penalty)

    def controlled_solve(qubo, *, reads, sweeps, seed):
        calls.append(("solve", reads, sweeps, seed))
        # Only the decoded decision vector is controlled; model/QUBO stay real.
        return QuboResult(np.zeros(qubo.number_of_variables, dtype=np.int8), 123.0)

    monkeypatch.setattr(runner, "build_qubo", capture_build)
    monkeypatch.setattr(runner, "solve_qubo", controlled_solve)
    monkeypatch.setattr(
        runner, "interpret_allocation", lambda qubo, result: np.array(bits)
    )
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tiny_path)])
    runner.main()
    output = capsys.readouterr().out
    assert calls == [("build", 21), ("solve", 256, 2000, 7)]
    assert f"Feasible allocation: {feasible}" in output
    assert f"Raw selected cost: {cost}/4" in output
    assert f"Raw selected profit: {profit}" in output
    for line in group_lines:
        assert line in output
    for i, group in enumerate((((0, 0), (8, 4), (3, 1)), ((0, 0), (7, 3), (2, 2)))):
        for j, (option_profit, option_cost) in enumerate(group):
            if bits[i * 3 + j]:
                assert (
                    f"Group {i} option {j}: profit={option_profit}; cost={option_cost}"
                    in output
                )
    if not feasible:
        assert "INFEASIBLE: raw totals do not describe a valid allocation" in output
    else:
        assert "INFEASIBLE" not in output


@pytest.mark.parametrize(
    "raw", [{"N": 2}, {"items": []}, {"B": True}, {"M": 2, "workloads": []}, []]
)
def test_selective_rejects_invalid_input(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw))
    result = run_command(path)
    assert result.returncode != 0
    assert "error:" in result.stderr
    assert "Group 0:" not in result.stdout
    assert "Raw selected profit:" not in result.stdout


def test_ram_schema_is_rejected(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(
        json.dumps(
            {
                "name": "old",
                "capacity_gb": 2,
                "workloads": [
                    {
                        "name": "worker",
                        "minimum_ram_gb": 1,
                        "incremental_utilities": [5],
                    }
                ],
            }
        )
    )
    result = run_command(path)
    assert result.returncode == 2
    assert "missing required field: N" in result.stderr
    assert "Allocation" not in result.stdout


def test_selective_extra_metadata(tiny_path):
    raw = json.loads(tiny_path.read_text())
    raw.update(workloads=[], capacity_gb=3)
    tiny_path.write_text(json.dumps(raw))
    result = run_command(tiny_path)
    assert result.returncode == 0, result.stderr
    assert "Method: simulated annealing" in result.stdout
