"""Replay archived IF+XY parameters on the LP instances in the Aqarios repository."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

if __package__:
    from .bucher_qce_demo import MAX_STATES, Sector, archive_angles, archive_penalties, load_lp, run
else:
    from bucher_qce_demo import MAX_STATES, Sector, archive_angles, archive_penalties, load_lp, run


SOURCES = {"multi_knapsack": "multi_knapsack.csv", "prosumer_problem": "bra_red_0303.csv"}
METRICS = ("p_opt", "p_feasible", "p90", "expected_f")


def iter_instances(
    repository: Path, family: str, *, prosumer_csv: Path | None = None,
) -> Iterator[tuple[Path, float, list[dict]]]:
    """Yield archived rows grouped by LP name, keeping source row numbers."""
    instance_dir = repository / "instances" / family
    source = repository / "results" / SOURCES[family]
    if family == "prosumer_problem" and prosumer_csv is not None:
        source = prosumer_csv
    with (instance_dir / "overview.csv").open(newline="", encoding="utf-8") as file:
        optima = {row["file_name"]: float(row["exact_solution"]) for row in csv.DictReader(file)}

    grouped = defaultdict(list)
    with source.open(newline="", encoding="utf-8") as file:
        for line, raw in enumerate(csv.DictReader(file), start=2):
            if raw["pipeline_name"] != "i2i+oneh":
                continue
            metadata = json.loads(raw["metadata"])
            metrics = json.loads(raw["metrics"])
            depth = int(raw["sublayer"])
            angles = metrics["opt_params"]
            if len(angles) != 2 * depth:
                raise ValueError(f"Invalid angle count at {source.name}:{line}")
            grouped[raw["id"]].append({
                "depth": depth,
                "source_csv": source.name,
                "csv_row_number": line,
                "csv_index": raw.get("index"),
                "states": int(metadata["statevector_size"]),
                "phase_penalty": metadata["i2i_pen"],
                "cqm_to_bqm_penalty": metadata["c2b_pen"],
                "angles": angles,
                "p_opt": metrics["p_opt"],
                "p_feasible": metrics["feasibility_ratio"],
                "p90": metadata.get("p_90"),
                "relative_energy_error": metrics["rel_energy_error"],
            })
    for name, rows in grouped.items():
        optimum = optima.get(name, float(rows[0]["cqm_to_bqm_penalty"]))
        yield instance_dir / name, optimum, sorted(rows, key=lambda row: row["depth"])


def compare_instance(
    family: str, path: Path, optimum: float, rows: list[dict], state_limit: int,
    *, evaluate: Callable = run,
) -> Iterator[dict]:
    sector = None
    status = "missing_lp"
    states = rows[0]["states"]
    if path.is_file():
        instance = load_lp(path)
        states = 2 ** len(instance.free_bits) * math.prod(map(len, instance.groups))
        status = "state_limit" if states > state_limit else "compared"
        if status == "compared":
            sector = Sector.from_instance(instance, max_states=state_limit)

    archive = {"source_lp": f"instances/{family}/{path.name}"}
    for row in rows:
        rho, eta = archive_penalties(archive, row)
        actual = {}
        if sector is not None:
            gammas, betas = archive_angles(sector, row)
            actual = evaluate(sector, gammas, betas, rho, eta)
        expected = {key: row.get(key) for key in METRICS}
        expected["expected_f"] = optimum + abs(optimum) * row["relative_energy_error"]
        result = {
            "family": family,
            "instance": path.name,
            "depth": row["depth"],
            "source_csv": row["source_csv"],
            "csv_line": row["csv_row_number"],
            "csv_index": row["csv_index"],
            "states": states,
            "states_upstream": row["states"],
            "rho": rho,
            "eta": eta,
            "optimum_upstream": optimum,
            "optimum_replay": actual.get("exact_optimum"),
            "status": status,
        }
        for key, reference in expected.items():
            value = actual.get(key)
            error = abs(reference - value) if reference is not None and value is not None else None
            result[f"{key}_upstream"] = reference
            result[f"{key}_replay"] = value
            result[f"{key}_abs_error"] = error
        if sector is not None:
            agrees = math.isclose(actual["exact_optimum"], optimum, rel_tol=0, abs_tol=1e-8)
            for key, reference in expected.items():
                if reference is not None:
                    value = actual.get(key)
                    tolerance = 1e-8 if key == "expected_f" else 1e-10
                    agrees &= value is not None and math.isclose(value, reference, rel_tol=0, abs_tol=tolerance)
            result["status"] = "matched" if agrees and states == row["states"] else "different"
        yield result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="local checkout of aqarios/multi-constrained-qaoa-data")
    parser.add_argument("--family", required=True, choices=SOURCES)
    parser.add_argument("--prosumer-csv", type=Path, help="override the Prosumer archive, e.g. the fixed_data CSV")
    parser.add_argument("--state-limit", type=int, default=MAX_STATES)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 1 <= args.state_limit <= MAX_STATES:
        parser.error(f"state limit must be between 1 and {MAX_STATES}")
    if args.prosumer_csv and args.family != "prosumer_problem":
        parser.error("--prosumer-csv requires --family prosumer_problem")

    output = args.out or Path("results") / f"upstream_replay_{args.family}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    statuses = Counter()
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = None
        for path, optimum, rows in iter_instances(args.repository, args.family, prosumer_csv=args.prosumer_csv):
            for result in compare_instance(args.family, path, optimum, rows, args.state_limit):
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
                statuses[result["status"]] += 1
            file.flush()
    print(f"{output}: " + ", ".join(f"{status}={count}" for status, count in sorted(statuses.items())))


if __name__ == "__main__":
    main()
