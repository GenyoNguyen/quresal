"""Export equivalent models of a common 0–1 knapsack instance."""

from __future__ import annotations

import math

from .contract import Knapsack01


QCE_ENCODINGS = ("mckp", "mkp_single_bin")


def mckp_input(problem: Knapsack01) -> dict:
    """Use a mandatory take/skip group per item, in [weight, value] order."""
    return {
        "capacity": problem.capacity,
        "groups": [[(0, 0), (weight, value)] for weight, value in zip(
            problem.weights, problem.values, strict=True
        )],
    }


def smckp_input(problem: Knapsack01, seed: int = 0) -> dict:
    """Use Krajniak's schema and its implicit skip, in [value, weight] order."""
    if problem.capacity <= 0:
        raise ValueError("Krajniak's input schema requires a positive capacity")
    total_weight = sum(problem.weights)
    # f is generator metadata. The solver uses B directly.
    try:
        tightness = problem.capacity / total_weight if total_weight else 1.0
    except OverflowError as error:
        raise ValueError("Budget tightness is outside Krajniak's float range") from error
    if not math.isfinite(tightness) or tightness <= 0:
        raise ValueError("Budget tightness is outside Krajniak's float range")
    return {
        "N": len(problem.weights),
        "M": 1,
        "B": problem.capacity,
        "items": [[[value, weight]] for value, weight in zip(
            problem.values, problem.weights, strict=True
        )],
        "correlation": "uncorrelated",
        "f": tightness,
        "seed": seed,
    }


def qce_item_variables(item: int, encoding: str) -> tuple[str, str | None]:
    """Return the take variable and optional explicit skip variable for a zero-based item."""
    if encoding == "mckp":
        return f"take_{item + 1}", f"skip_{item + 1}"
    if encoding == "mkp_single_bin":
        return f"pack_{item + 1}_bin_1", None
    raise ValueError(f"Unknown QCE encoding {encoding!r}. Choose {', '.join(QCE_ENCODINGS)}")


def to_qce_lp(problem: Knapsack01, encoding: str = "mckp") -> str:
    """Export the take/skip MCKP or native single-bin assignment LP."""
    choices = [qce_item_variables(item, encoding) for item in range(len(problem.weights))]
    take = [name for name, _ in choices]
    objective = " ".join(f"{value:+d} {name}" for value, name in zip(problem.values, take, strict=True))
    budget = " ".join(f"{weight:+d} {name}" for weight, name in zip(problem.weights, take, strict=True))
    groups = [
        f" item_{i}: {name} + {skip} = 1"
        for i, (name, skip) in enumerate(choices, start=1) if skip is not None
    ]
    binary = [f" {name} {skip}" if skip is not None else f" {name}" for name, skip in choices]
    return "\n".join([
        "Maximize",
        f" profit: {objective}",
        "Subject To",
        *groups,
        f" budget: {budget} <= {problem.capacity}",
        "Binary",
        *binary,
        "End",
        "",
    ])
