"""Run the exact MCKP solver on a take/skip encoding of a 0–1 instance."""

from time import perf_counter

from ..Pawlewicz.pawlewicz import solve
from .encodings import mckp_input


def run(problem, options: dict) -> list[dict]:
    if options:
        raise ValueError(f"Unknown Pawlewicz options: {', '.join(sorted(options))}")

    encoded = mckp_input(problem)
    start = perf_counter()
    result = solve(encoded["groups"], encoded["capacity"])
    elapsed = perf_counter() - start
    choices = result.choices
    if choices is None or len(choices) != len(problem.weights) or any(choice not in (0, 1) for choice in choices):
        raise ValueError("Pawlewicz did not return one take/skip choice per item")

    return [{
        "variant": "mckp_exact",
        "selection": list(choices),
        "solve_seconds": elapsed,
        "parameters": {"encoding": "mckp"},
        "details": {
            "native_status": "optimal",
            "native_weight": result.weight,
            "native_value": result.profit,
            "w_max": result.w_max,
            "retained_changes": result.retained_changes,
            "peak_states": result.peak_states,
        },
    }]
