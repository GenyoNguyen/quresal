"""Run existing knapsack 0–1 demos and write matching JSON and CSV results."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from .contract import DEFAULT_METHODS, Knapsack01, SCHEMA_VERSION, normalize_row, read_instance, read_runs
from .sampling import comparison_rows


ROOT = Path(__file__).resolve().parents[2]
IMPLEMENT = ROOT / "implement"
EXAMPLE = IMPLEMENT / "Heuvel" / "example.json"
ENVIRONMENTS = {
    "heuvel": (IMPLEMENT / "Heuvel" / ".venv", IMPLEMENT / "BucherQCE" / ".venv"),
    "bucher_pra": (IMPLEMENT / "BucherPRA" / ".deps" / "fast-qaoa-c" / ".venv",),
    "bucher_qce": (IMPLEMENT / "BucherQCE" / ".venv",),
    "mohseni": (IMPLEMENT / "Mohseni" / ".venv", IMPLEMENT / "BucherQCE" / ".venv"),
    "christiansen": (IMPLEMENT / "Christiansen" / ".venv", IMPLEMENT / "BucherQCE" / ".venv"),
    "pawlewicz": (),
    "krajniak": (IMPLEMENT / "Krajniak" / ".upstream" / ".venv",),
}
SETUP = {
    "heuvel": "Install implement/Heuvel/requirements.txt in the current Python environment.",
    "bucher_pra": "Run bash implement/BucherPRA/setup.sh.",
    "bucher_qce": "Set up implement/BucherQCE/.venv with implement/BucherQCE/requirements.txt.",
    "mohseni": "Install implement/Mohseni/requirements.txt.",
    "christiansen": "Install implement/Christiansen/demo/requirements.txt.",
    "pawlewicz": "Run the benchmark from the directory containing implement/Pawlewicz.",
    "krajniak": "Run bash implement/Krajniak/setup.sh.",
}


def method_python(method: str) -> str:
    executable = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    for env in ENVIRONMENTS[method]:
        candidate = env.joinpath(*executable)
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def run_method(instance_id: str, problem: Knapsack01, run: dict) -> list[dict]:
    method = run["method"]
    started = time.perf_counter()
    result = subprocess.run(
        [method_python(method), "-m", "implement.knapsack_benchmark.worker", method],
        cwd=ROOT, input=json.dumps({"problem": asdict(problem), "options": run["options"]}, allow_nan=False),
        text=True, capture_output=True,
    )
    worker_wall_seconds = time.perf_counter() - started
    label = f"{instance_id}/{run['id']}"
    if result.returncode:
        message = result.stderr.strip() or f"worker exit code {result.returncode}"
        if "No module named" in message or "cannot open shared object" in message:
            message = f"{message}\n{SETUP[method]}"
        raise ValueError(f"{label}: {message}")
    try:
        raw_rows = json.loads(result.stdout)
        if not isinstance(raw_rows, list) or not raw_rows:
            raise ValueError("worker did not return a nonempty result list")
        rows = [normalize_row(row, instance_id, problem, run) for row in raw_rows]
        for row in rows:
            row["worker_wall_seconds"] = worker_wall_seconds
        if len({row["variant"] for row in rows}) != len(rows):
            raise ValueError("worker returned duplicate variant names")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{label}: invalid adapter result ({error})") from error
    return rows


def export_inputs(stage: Path, instances: list[tuple[str, Knapsack01]]) -> list[dict]:
    from .encodings import mckp_input, smckp_input, to_qce_lp

    exports = []
    for number, (instance_id, problem) in enumerate(instances, 1):
        directory = Path("inputs") / f"{number:03d}"
        target = stage / directory
        target.mkdir(parents=True)
        payloads = {
            "knapsack_01.json": {
                "id": instance_id,
                "weights": problem.weights, "values": problem.values, "capacity": problem.capacity,
            },
            "mckp.json": mckp_input(problem),
        }
        if problem.capacity > 0:
            payloads["smckp.json"] = smckp_input(problem)
        for name, payload in payloads.items():
            (target / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        lp_names = []
        for encoding in ("mckp", "mkp_single_bin"):
            name = f"{encoding}.lp"
            (target / name).write_text(to_qce_lp(problem, encoding), encoding="utf-8")
            lp_names.append(name)
        entry = {
            "instance_id": instance_id,
            "files": {name: (directory / name).as_posix() for name in (*payloads, *lp_names)},
        }
        if problem.capacity == 0:
            entry["not_exported"] = {"smckp.json": "The Krajniak schema requires a positive budget."}
        exports.append(entry)
    return exports


def write_report(
    path: Path, report: dict, instances_to_export: list[tuple[str, Knapsack01]] | None = None,
    sampling_rows: list[dict] | None = None,
) -> None:
    """Publish all outputs in a single new directory after the runs succeed."""
    rows = report["results"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as tmp:
        stage = Path(tmp)
        if instances_to_export:
            report = {**report, "exports": export_inputs(stage, instances_to_export)}
        (stage / "results.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        columns = [key for key in rows[0] if key not in ("parameters", "details")]
        with (stage / "results.csv").open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=[*columns, "parameters_json", "details_json"])
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    **{key: row[key] for key in columns},
                    "parameters_json": json.dumps(row["parameters"], ensure_ascii=False, allow_nan=False),
                    "details_json": json.dumps(row["details"], ensure_ascii=False, allow_nan=False),
                })
        if sampling_rows:
            with (stage / "sampling.csv").open("w", encoding="utf-8", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=list(sampling_rows[0]))
                writer.writeheader()
                writer.writerows(sampling_rows)
        stage.rename(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--instance", nargs="+", type=Path, default=[EXAMPLE],
        help="JSON files containing one instance or an array of instances",
    )
    parser.add_argument("--config", type=Path, help="run manifest JSON (default: all three methods at depth 1)")
    parser.add_argument("--export-inputs", action="store_true", help="also write the inputs for each original solver")
    parser.add_argument(
        "--evaluation-attempts", nargs="+", type=int, default=[],
        help="project independent output attempts at these budgets, after angles are frozen",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory for results.json and results.csv")
    args = parser.parse_args()
    try:
        if args.output_dir.exists() or args.output_dir.is_symlink():
            raise ValueError(f"Choose a new output directory: {args.output_dir}")
        budgets = sorted(set(args.evaluation_attempts))
        if budgets and budgets[0] < 1:
            raise ValueError("Evaluation attempts must be positive")
        manifest = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {
            "runs": [{"method": method} for method in DEFAULT_METHODS]
        }
        runs = read_runs(manifest)
        instances = []
        for path in args.instance:
            data = json.loads(path.read_text(encoding="utf-8"))
            batch = data if isinstance(data, list) else [data]
            instances.extend(read_instance(instance, path) for instance in batch)
        if not instances or len({instance_id for instance_id, _ in instances}) != len(instances):
            raise ValueError("Supply at least one instance and use unique ids.")
        rows = []
        for instance_id, problem in instances:
            for run in runs:
                rows.extend(run_method(instance_id, problem, run))
        report = {
            "schema_version": SCHEMA_VERSION,
            "problem_type": "knapsack_01",
            "simulation": "classical_statevector" if any(
                row["solver_type"] == "quantum_simulation" for row in rows
            ) else None,
            "instances": [{"id": instance_id, **asdict(problem)} for instance_id, problem in instances],
            "runs": runs,
            "results": rows,
        }
        sampling_rows = comparison_rows(instances, rows, budgets) if budgets else []
        if sampling_rows:
            report["sampling_protocol"] = {
                "file": "sampling.csv",
                "evaluation_attempts": budgets,
                "type": "analytic_projection",
                "assumption": "Independent attempts after training, including any postselection losses",
            }
        write_report(args.output_dir, report, instances if args.export_inputs else [], sampling_rows)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{len(instances)} instance(s), {len(rows)} result rows in {args.output_dir}")


if __name__ == "__main__":
    main()
