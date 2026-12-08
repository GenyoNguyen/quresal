"""Input validation and scoring conventions independent of the simulators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


DEFAULT_METHODS = ("heuvel", "bucher_pra", "bucher_qce")
CLASSICAL_METHODS = ("pawlewicz", "krajniak")
METHODS = (*DEFAULT_METHODS, "mohseni", "christiansen", *CLASSICAL_METHODS)
SCHEMA_VERSION = 4
PROBABILITY_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Knapsack01:
    weights: tuple[int, ...]
    values: tuple[int, ...]
    capacity: int
    optimal_value: int


def exact_optimum(weights: tuple[int, ...], values: tuple[int, ...], capacity: int) -> int:
    """Compute the unencoded optimum using nondominated (weight, value) pairs."""
    if sum(weights) <= capacity:
        return sum(values)
    frontier = {0: 0}
    for weight, value in zip(weights, values, strict=True):
        candidates = frontier.copy()
        for used, profit in frontier.items():
            total = used + weight
            if total <= capacity:
                candidates[total] = max(candidates.get(total, 0), profit + value)
        frontier = {}
        best = -1
        for used, profit in sorted(candidates.items()):
            if profit > best:
                frontier[used] = best = profit
    return best


def read_instance(data: object, path: Path) -> tuple[str, Knapsack01]:
    required = {"weights", "values", "capacity"}
    if not isinstance(data, dict) or not required <= data.keys() <= required | {"id"}:
        raise ValueError(f"{path}: expected weights, values, capacity and optional id")
    weights, values, capacity = (data[key] for key in ("weights", "values", "capacity"))
    if (
        not isinstance(weights, list) or not isinstance(values, list)
        or not weights or len(weights) != len(values)
    ):
        raise ValueError(f"{path}: weights and values need the same nonzero length")
    if any(type(value) is not int or value < 0 for value in (*weights, *values, capacity)):
        raise ValueError(f"{path}: weights, values and capacity must be nonnegative integers")
    instance_id = data.get("id", path.stem)
    if not isinstance(instance_id, str) or not instance_id.strip():
        raise ValueError(f"{path}: id must be a nonempty string")
    weights, values = tuple(weights), tuple(values)
    return instance_id, Knapsack01(weights, values, capacity, exact_optimum(weights, values, capacity))


def read_runs(data: object) -> list[dict]:
    if not isinstance(data, dict) or set(data) != {"runs"}:
        raise ValueError('Expected a config object with a "runs" array')
    runs = data["runs"]
    if not isinstance(runs, list) or not runs:
        raise ValueError("runs must be a nonempty array")
    ids = set()
    result = []
    for entry in runs:
        if not isinstance(entry, dict) or not entry.keys() <= {"id", "method", "options"}:
            raise ValueError("Each run must contain method and may contain id and options")
        method = entry.get("method")
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}. Choose {', '.join(METHODS)}")
        run_id = entry.get("id", method)
        if not isinstance(run_id, str) or not run_id.strip() or run_id in ids:
            raise ValueError("Every run needs a unique, nonempty id")
        options = entry.get("options", {})
        if not isinstance(options, dict):
            raise ValueError(f"{run_id}: options must be an object")
        ids.add(run_id)
        result.append({"id": run_id, "method": method, "options": options})
    return result


def probability(value: object, label: str) -> float:
    if (
        type(value) not in (float, int) or not math.isfinite(value)
        or not -PROBABILITY_TOLERANCE <= value <= 1 + PROBABILITY_TOLERANCE
    ):
        raise ValueError(f"{label} must be a finite probability in [0, 1], got {value!r}")
    return min(1.0, max(0.0, value))


def quantum_outcomes(row: dict, optimum: int) -> dict:
    """Score original feasible profit and target probabilities per started attempt."""
    retained = probability(row["p_retained"], "p_retained")
    feasible = optimal = p90 = expected = None
    if retained > 0:
        feasible = probability(row["p_feasible_given_retained"], "p_feasible_given_retained")
        optimal = probability(row["p_opt_given_retained"], "p_opt_given_retained")
        p90 = probability(row["p90_given_retained"], "p90_given_retained")
        if optimal > p90 + PROBABILITY_TOLERANCE or p90 > feasible + PROBABILITY_TOLERANCE:
            raise ValueError("Expected P(optimum) <= P(90% of optimum) <= P(feasible)")
        p90 = min(p90, feasible)
        optimal = min(optimal, p90)
        expected = row["expected_feasible_value_given_retained"]
        upper = feasible * optimum
        tolerance = PROBABILITY_TOLERANCE * max(1, optimum)
        if (
            type(expected) not in (float, int) or not math.isfinite(expected)
            or not -tolerance <= expected <= upper + tolerance
        ):
            raise ValueError("Expected feasible value lies outside its probability-weighted bounds")
        expected = min(upper, max(0.0, expected))
    feasible_value = retained * expected if expected is not None else 0.0
    score = feasible_value / optimum if optimum else None
    return {
        "p_feasible": retained * feasible if feasible is not None else 0.0,
        "p_opt_per_attempt": retained * optimal if optimal is not None else 0.0,
        "p90_per_attempt": retained * p90 if p90 is not None else 0.0,
        "expected_feasible_value_per_attempt": feasible_value,
        "expected_value_ratio_per_attempt": score,
        "expected_value_ratio_given_feasible": (
            expected / feasible / optimum if feasible and optimum else None
        ),
        "p_retained": retained,
        "p_feasible_given_retained": feasible,
        "p_opt_given_retained": optimal,
        "p90_given_retained": p90,
        "expected_feasible_value_given_retained": expected,
    }


def training_cost(method: str, variant: str, details: dict) -> tuple[int | None, str]:
    """Return angle-search calls and the name of the fitted circuit's shared training."""
    if method == "heuvel":
        return 0, variant
    if method in ("bucher_pra", "bucher_qce"):
        stages = details.get("optimizations")
        calls = None if stages is None else sum(stage["objective_evaluations"] for stage in stages)
        return calls, "shared_exact_fit" if method == "bucher_pra" else variant
    if method == "mohseni":
        return details["grid_evaluations"], variant
    if method == "christiansen":
        return details["grid_evaluations"] + details["optimizer_evaluations"], variant
    raise ValueError(f"Unknown quantum training method {method!r}")


def classical_outcomes(row: dict, problem: Knapsack01) -> dict:
    """Score the decoded bits even if the native solver reports success."""
    elapsed = row["solve_seconds"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("solve_seconds must be finite and nonnegative")
    outcomes = {"solve_seconds": elapsed}
    selection = row["selection"]
    if selection is None:
        return outcomes
    if (
        not isinstance(selection, list) or len(selection) != len(problem.weights)
        or any(type(bit) is not int or bit not in (0, 1) for bit in selection)
    ):
        raise ValueError("Expected one original selection bit per item")
    weight = sum(weight * bit for weight, bit in zip(problem.weights, selection, strict=True))
    value = sum(profit * bit for profit, bit in zip(problem.values, selection, strict=True))
    feasible = weight <= problem.capacity
    if feasible and value > problem.optimal_value:
        raise ValueError("Decoded value exceeds the original exact optimum")
    gap = None
    if feasible:
        gap = ((problem.optimal_value - value) / problem.optimal_value * 100
               if problem.optimal_value else 0.0)
    return {
        **outcomes,
        "objective_value": value,
        "total_weight": weight,
        "is_feasible": feasible,
        "is_optimal": feasible and value == problem.optimal_value,
        "gap_pct": gap,
    }


def normalize_row(row: dict, instance_id: str, problem: Knapsack01, run: dict) -> dict:
    variant = row["variant"]
    parameters, details = row["parameters"], row["details"]
    classical = run["method"] in CLASSICAL_METHODS
    depth = None if classical else parameters["depth"]
    seed = parameters.get("seed")
    encoding = parameters.get("encoding", "knapsack_01")
    if (
        not isinstance(variant, str) or not variant
        or not isinstance(encoding, str) or not encoding
        or (not classical and (type(depth) is not int or depth < 0))
        or (seed is not None and (type(seed) is not int or seed < 0))
    ):
        raise ValueError("Invalid variant, encoding, depth or seed in adapter result")
    result = {
        "instance_id": instance_id,
        "run_id": run["id"],
        "method": run["method"],
        "variant": variant,
        "solver_type": "classical" if classical else "quantum_simulation",
        "encoding": encoding,
        "depth": depth,
        "seed": seed,
        "optimal_value": problem.optimal_value,
        "p_feasible": None,
        "p_opt_per_attempt": None,
        "p90_per_attempt": None,
        "expected_feasible_value_per_attempt": None,
        "expected_value_ratio_per_attempt": None,
        "expected_value_ratio_given_feasible": None,
        "p_retained": None,
        "p_feasible_given_retained": None,
        "p_opt_given_retained": None,
        "p90_given_retained": None,
        "expected_feasible_value_given_retained": None,
        "objective_value": None,
        "total_weight": None,
        "is_feasible": None,
        "is_optimal": None,
        "gap_pct": None,
        "solve_seconds": None,
        "training_evaluations": None,
        "training_group": None,
        "parameters": parameters,
        "details": details,
    }
    if classical:
        result.update(classical_outcomes(row, problem))
        result["details"] = {**details, "original_selection": row["selection"]}
    else:
        result.update(quantum_outcomes(row, problem.optimal_value))
        result["training_evaluations"], result["training_group"] = training_cost(
            run["method"], variant, details
        )
    return result
