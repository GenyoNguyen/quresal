"""Load upstream Selective-MCKP tables and build weighted allocation models."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from qiskit_addon_opt_mapper import OptimizationProblem


@dataclass(frozen=True)
class SelectiveMckpData:
    """An upstream instance; items exclude the allocator's synthetic skip choices."""

    N: int
    M: int
    B: int
    items: tuple[tuple[tuple[int, int], ...], ...]
    correlation: str
    f: float
    seed: int
    generator_version: str


@dataclass(frozen=True)
class SelectiveMckpModel:
    """Exactly-one model with skip at option zero and a stable variable mapping."""

    data: SelectiveMckpData
    problem: OptimizationProblem
    variables_by_group: tuple[tuple[str, ...], ...]


def _integer(value: object, field: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def load_selective_mckp_data(path: Path) -> SelectiveMckpData:
    """Read and validate an uncompressed upstream JSON instance without coercion."""
    return _parse_selective_mckp_data(json.loads(path.read_text()))


def _parse_selective_mckp_data(raw: object) -> SelectiveMckpData:
    """Shared schema checks; the on-disk JSON contract remains list-based."""
    if not isinstance(raw, dict):
        raise ValueError("instance must be a JSON object")
    for field in (
        "N",
        "M",
        "B",
        "items",
        "correlation",
        "f",
        "seed",
        "generator_version",
    ):
        if field not in raw:
            raise ValueError(f"missing required field: {field}")

    n = _integer(raw["N"], "N", 1)
    m = _integer(raw["M"], "M", 1)
    budget = _integer(raw["B"], "B", 1)
    seed = _integer(raw["seed"], "seed", 0)
    factor = raw["f"]
    if type(factor) not in (int, float) or not 0 < factor < math.inf:
        raise ValueError("f must be a positive finite number")
    correlation = raw["correlation"]
    if not isinstance(correlation, str) or correlation not in (
        "uncorrelated",
        "weakly",
        "strongly",
        "inversely_strongly",
    ):
        raise ValueError("correlation must be a supported generator correlation")
    version = raw["generator_version"]
    if not isinstance(version, str) or not version:
        raise ValueError("generator_version must be a nonempty string")

    items = raw["items"]
    if not isinstance(items, list) or len(items) != n:
        raise ValueError(f"items must contain N={n} groups")
    groups = []
    for i, group in enumerate(items):
        if not isinstance(group, list) or len(group) != m:
            raise ValueError(f"items[{i}] must contain M={m} options")
        options = []
        for j, pair in enumerate(group):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"items[{i}][{j}] must be a [profit, cost] pair")
            profit = _integer(pair[0], f"items[{i}][{j}][0]", 0)
            cost = _integer(pair[1], f"items[{i}][{j}][1]", 0)
            options.append((profit, cost))
        groups.append(tuple(options))

    return SelectiveMckpData(
        N=n,
        M=m,
        B=budget,
        items=tuple(groups),
        correlation=correlation,
        f=factor,
        seed=seed,
        generator_version=version,
    )


def build_selective_mckp_model(data: SelectiveMckpData) -> SelectiveMckpModel:
    """Maximize original profits under weighted capacity and one choice per group."""
    problem = OptimizationProblem("Selective-MCKP")
    profits: dict[str, int] = {}
    costs: dict[str, int] = {}
    variables_by_group = []
    for i, group in enumerate(data.items):
        names = []
        for j, (profit, cost) in enumerate(((0, 0),) + group):
            name = f"choice_{i}_{j}"
            problem.binary_var(name)
            names.append(name)
            profits[name] = profit
            costs[name] = cost
        variables_by_group.append(tuple(names))
    # The mapper fixes constraint coefficient dimensions at creation time.
    # Register every decision variable before constructing any constraints.
    for i, names in enumerate(variables_by_group):
        problem.linear_constraint(
            linear={name: 1 for name in names},
            sense="==",
            rhs=1,
            name=f"group_{i}_choice",
        )
    problem.maximize(linear=profits)
    problem.linear_constraint(
        linear=costs, sense="<=", rhs=data.B, name="resource_budget"
    )
    return SelectiveMckpModel(data, problem, tuple(variables_by_group))
