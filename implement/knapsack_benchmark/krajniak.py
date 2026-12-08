"""Run Krajniak's HLD and global HiGHS on singleton selective-MCKP groups."""

import math
from pathlib import Path
import sys
from time import perf_counter

from .encodings import smckp_input


UPSTREAM_CODE = Path(__file__).resolve().parents[1] / "Krajniak" / ".upstream" / "code"


def run(problem, options: dict) -> list[dict]:
    unknown = options.keys() - {"seed", "k", "alpha", "n_iter", "time_limit_s"}
    if unknown:
        raise ValueError(f"Unknown Krajniak options: {', '.join(sorted(unknown))}")

    seed = options.get("seed", 0)
    batches = options.get("k", 2)
    iterations = options.get("n_iter", 20)
    for name, value, minimum in (("seed", seed, 0), ("k", batches, 1), ("n_iter", iterations, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Krajniak {name} must be an integer >= {minimum}")
    alpha = options.get("alpha", 0.9)
    if type(alpha) not in (int, float) or not 0 <= alpha <= 1:
        raise ValueError("Krajniak alpha must be in [0, 1]")
    time_limit = options.get("time_limit_s", 10)
    try:
        if type(time_limit) not in (int, float) or time_limit <= 0 or not math.isfinite(time_limit):
            raise ValueError("Krajniak time_limit_s must be finite and positive")
    except OverflowError as error:
        raise ValueError("Krajniak time_limit_s must be finite and positive") from error

    if max(sum(problem.weights), sum(problem.values), problem.capacity) > 2**53:
        raise ValueError("Krajniak instance exceeds HiGHS's exact float64 integer range")
    encoded = smckp_input(problem, seed=seed)
    if not UPSTREAM_CODE.is_dir():
        raise ValueError("Run bash implement/Krajniak/setup.sh to install the upstream solver.")
    if str(UPSTREAM_CODE) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_CODE))
    from instances.schema import InstanceModel
    from solvers.base import SolverStatus
    from solvers.highs import HighsAdapter
    from solvers.hld import HldAdapter

    instance = InstanceModel.model_validate(encoded)
    batches = min(batches, instance.N)
    solvers = (
        (HighsAdapter(threads=1, mip_rel_gap=0), {"mip_rel_gap": 0}),
        (HldAdapter(k=batches, alpha=alpha, n_iter=iterations, sub_solver_threads=1), {
            "k": batches, "alpha": alpha, "n_iter": iterations,
        }),
    )
    rows = []
    for solver, settings in solvers:
        start = perf_counter()
        result = solver.solve(instance, time_limit_s=time_limit, random_seed=seed)
        elapsed = perf_counter() - start

        selection = None
        if result.status not in (SolverStatus.ERROR, SolverStatus.INFEASIBLE):
            selection = [0] * instance.N
            for index, choice in result.items_selected.items():
                if not 0 <= index < instance.N or choice not in (None, 0):
                    raise ValueError(f"Krajniak {solver.name} returned an invalid singleton-group selection")
                selection[index] = int(choice is not None)
        details = {
            "native_status": result.status.value,
            "native_weight": result.total_cost,
            "native_value": result.profit,
        }
        if solver.name == "hld":
            allocation = result.solver_metadata.get("phase2_allocation", [])
            details["batch_capacities"] = [batch["B_k"] for batch in allocation]
        rows.append({
            "variant": solver.name,
            "selection": selection,
            "solve_seconds": elapsed,
            "parameters": {
                "encoding": "smckp", "seed": seed, "time_limit_s": time_limit,
                "threads": 1, **settings,
            },
            "details": details,
        })
    return rows
