"""Refit the bundled cases with the published BFGS settings and a direct p=1 start."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from benchmark import write_csv
from bucher_qce_demo import (
    DATA, Sector, archive_penalties, archive_phase_scale, interpolate_next, load_archive, load_lp, run,
)


def refit(path: Path) -> list[dict]:
    archive = load_archive(path)
    references = {row["depth"]: row for row in archive["rows"]}
    settings = references[1]["optimizer_params"]
    options = settings["opt_params"]
    rho, eta = archive_penalties(archive, references[1])
    sector = Sector.from_instance(load_lp(path))
    phase_scale = archive_phase_scale(sector, rho)
    diagonal = (sector.costs + rho * sector.violations) * phase_scale
    evaluation = sector.costs + eta * sector.violations
    # Treat init_deltas as the two initial coordinates at p=1. The archive's
    # separately stored fitted angles are used only in the existing replay mode.
    # This does not assume that the authors' CombinedOptimizer starts this way.
    initial = np.asarray(settings["init_deltas"], dtype=float)
    parameters = initial

    def objective(angles: np.ndarray) -> float:
        beta, gamma = np.split(angles, 2)
        state = sector.evolve(diagonal, gamma, -beta)
        return float(np.sum(np.abs(state)**2 * evaluation))

    results = []
    max_depth = max(references)
    for depth in range(1, max_depth + 1):
        solution = minimize(
            objective, parameters, method=options["optimizer_name"], tol=options["tol"],
            options=options["optimizer_options"],
        )
        if depth in references:
            reference = references[depth]
            beta, gamma = np.split(solution.x, 2)
            measured = run(sector, gamma * phase_scale, -beta, rho, eta)
            row = {
                "instance": path.name, "depth": depth, "csv_line": reference["csv_row_number"],
                "archived_optimizer": settings["optimizer"], "initial_beta": initial[0], "initial_gamma": initial[1],
                "tolerance": options["tol"], "maxiter": options["optimizer_options"]["maxiter"], "rho": rho, "eta": eta,
            }
            for metric in ("p_opt", "p_feasible", "p90", "expected_f"):
                optimum = archive["exact_optimum"]
                expected = (
                    optimum + abs(optimum) * reference["relative_energy_error"]
                    if metric == "expected_f" else reference[metric]
                )
                actual = measured[metric]
                row[f"{metric}_paper"] = expected
                row[f"{metric}_refit"] = actual
                row[f"{metric}_abs_error"] = abs(actual - expected) if expected is not None else None
            results.append(row)
        if depth < max_depth:
            parameters = interpolate_next(solution.x)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/paper_settings_refit.csv"))
    args = parser.parse_args()
    names = json.loads((DATA / "upstream_reference.json").read_text(encoding="utf-8"))["instances"]
    results = []
    for name in sorted(names):
        results.extend(refit(DATA / name))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, results)


if __name__ == "__main__":
    main()
