"""Replay the packaged Aqarios rows and fit IF+XY across independent seeds."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bucher_qce_demo import DATA, Sector, archive_angles, archive_penalties, fit_schedule, load_archive, load_lp, run


METRICS = ("p_opt", "p_feasible", "p90", "expected_f", "raar_binary", "raar_one_hot", "shots_99")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_one_seed(
    sector: Sector, name: str, method: str, rho: float, eta: float, depths: set[int], maxiter: int, seed: int,
) -> list[dict]:
    diagonal = sector.costs + rho * sector.violations
    evaluation = sector.costs + eta * sector.violations
    rows = []
    for depth, gammas, betas in fit_schedule(sector, diagonal, evaluation, max(depths), maxiter, seed):
        if depth not in depths:
            continue
        metrics = run(sector, gammas, betas, rho, eta)
        rows.append({
            "instance": name, "method": method, "depth": depth, "seed": seed, "rho": rho, "eta": eta,
            "maxiter": maxiter, "exact_optimum": metrics["exact_optimum"],
            **{key: metrics[key] for key in METRICS},
            "gammas": json.dumps(gammas.tolist()), "betas": json.dumps(betas.tolist()),
        })
    return rows


def summarize_fits(rows: list[dict], depths: set[int], uniform: dict) -> list[dict]:
    summaries = []
    for depth in sorted(depths):
        results = [row for row in rows if row["depth"] == depth]
        summary = {"instance": rows[0]["instance"], "method": rows[0]["method"], "depth": depth, "seeds": len(results)}
        for key in ("p_opt", "p_feasible", "p90", "raar_binary"):
            values = [row[key] for row in results if row[key] is not None]
            summary[f"{key}_uniform_sector"] = uniform[key]
            summary[f"{key}_median"] = float(np.median(values)) if values else None
            summary[f"{key}_q25"] = float(np.quantile(values, 0.25)) if values else None
            summary[f"{key}_q75"] = float(np.quantile(values, 0.75)) if values else None
        summaries.append(summary)
    return summaries


def evaluate_instance(path: Path, seeds: list[int], maxiter: int) -> tuple[list[dict], list[dict], list[dict]]:
    sector = Sector.from_instance(load_lp(path))
    archive = load_archive(path)
    source_rows = archive["rows"]
    depths = {row["depth"] for row in source_rows}
    optimum = archive["exact_optimum"]
    rho, eta = archive_penalties(archive, source_rows[0])
    if any(archive_penalties(archive, row) != (rho, eta) for row in source_rows):
        raise ValueError(f"Archived penalties differ by depth for {path.name}")

    replay = []
    for row in source_rows:
        gammas, betas = archive_angles(sector, row)
        metrics = run(sector, gammas, betas, rho, eta)
        expected = optimum + abs(optimum) * row["relative_energy_error"]
        result = {
            "instance": path.name, "depth": row["depth"], "csv_line": row["csv_row_number"],
            "rho": rho, "eta": eta, "circuit_depth_upstream": row["circuit_depth"], "tts_upstream": row["tts"],
        }
        truth = {key: row[key] for key in ("p_opt", "p_feasible", "p90")}
        truth["expected_f"] = expected
        for key, original in truth.items():
            result[key + "_upstream"] = original
            result[key + "_replay"] = metrics[key]
            result[key + "_abs_error"] = None if original is None else abs(metrics[key] - original)
        replay.append(result)

    uniform = run(sector, np.empty(0), np.empty(0), rho, eta)
    fits = []
    summaries = []
    for method, phase_penalty in (("IF+XY", rho), ("rho=0", 0.0)):
        method_rows = [
            row for seed in seeds
            for row in fit_one_seed(sector, path.name, method, phase_penalty, eta, depths, maxiter, seed)
        ]
        fits.extend(method_rows)
        summaries.extend(summarize_fits(method_rows, depths, uniform))
    return replay, fits, summaries


def fit_upstream_job(job: tuple[Path, float, set[int], int, int]) -> list[dict]:
    path, rho, depths, maxiter, seed = job
    sector = Sector.from_instance(load_lp(path))
    return fit_one_seed(sector, path.name, "IF+XY", rho, rho, depths, maxiter, seed)


def fit_upstream_mks(repository: Path, seeds: list[int], maxiter: int, jobs: int, out: Path) -> None:
    from replay_upstream import iter_instances

    cases = []
    for path, _, rows in iter_instances(repository, "multi_knapsack"):
        if not path.is_file():
            continue
        rho = rows[0]["phase_penalty"]
        if any(row["phase_penalty"] != rho for row in rows):
            raise ValueError(f"Archived phase penalties differ by depth for {path.name}")
        depths = {row["depth"] for row in rows}
        cases.append((path, rho, depths, max(row["states"] for row in rows)))
    if not cases:
        raise ValueError(f"No official Multi-Knapsack LPs found in {repository}")

    cases.sort(key=lambda case: (-case[3], case[0].name))
    tasks = [(path, rho, depths, maxiter, seed) for path, rho, depths, _ in cases for seed in seeds]
    per_instance = {path.name: [] for path, *_ in cases}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for rows in pool.map(fit_upstream_job, tasks):
            name = rows[0]["instance"]
            per_instance[name].extend(rows)
            if rows[0]["seed"] == seeds[-1]:
                print(f"{name}: fitted {len(seeds)} seeds", flush=True)

    fits = []
    summaries = []
    for path, rho, depths, _ in sorted(cases, key=lambda case: int(case[0].stem.rsplit("_", 1)[-1])):
        sector = Sector.from_instance(load_lp(path))
        uniform = run(sector, np.empty(0), np.empty(0), rho, rho)
        rows = per_instance[path.name]
        fits.extend(rows)
        summaries.extend(summarize_fits(rows, depths, uniform))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "mks_fits.csv", fits)
    write_csv(out / "mks_summary.csv", summaries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(2026, 2038)))
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--upstream-mks", type=Path, help="fit all published Multi-Knapsack LPs from a local Aqarios checkout")
    parser.add_argument("--jobs", type=int, default=1, help="parallel processes for --upstream-mks")
    args = parser.parse_args()
    if min(args.maxiter, args.jobs) < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds, a positive maxiter, and a positive job count")

    if args.upstream_mks:
        fit_upstream_mks(args.upstream_mks, args.seeds, args.maxiter, args.jobs, args.out)
        return

    reference = json.loads((DATA / "upstream_reference.json").read_text(encoding="utf-8"))["instances"]
    replays, fits, summaries = [], [], []
    for name in reference:
        print(f"{name}, {len(args.seeds)} seeds per method", flush=True)
        rows, fitted_rows, summary_rows = evaluate_instance(DATA / name, args.seeds, args.maxiter)
        replays.extend(rows)
        fits.extend(fitted_rows)
        summaries.extend(summary_rows)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "replay.csv", replays)
    write_csv(args.out / "fits.csv", fits)
    write_csv(args.out / "summary.csv", summaries)


if __name__ == "__main__":
    main()
