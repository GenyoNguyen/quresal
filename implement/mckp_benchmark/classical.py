"""Classical solvers for one budget and an exact choice in every MCKP group."""

from __future__ import annotations

import math
import sys
from time import perf_counter

from ..knapsack_benchmark.krajniak import UPSTREAM_CODE
from ..Pawlewicz.pawlewicz import solve as solve_pawlewicz


def _scored_row(
    problem, method: str, selection: list[int], elapsed: float, *,
    expected_value: int, expected_cost: int, details: dict,
) -> dict:
    """Check each solver's decoded choices against the original groups."""
    if len(selection) != len(problem.groups) or any(
        not 0 <= choice < len(group)
        for group, choice in zip(problem.groups, selection, strict=True)
    ):
        raise ValueError(f"{problem.id}: {method} returned an invalid choice")
    items = [group[choice] for group, choice in zip(problem.groups, selection, strict=True)]
    cost = sum(weight for weight, _ in items)
    value = sum(profit for _, profit in items)
    if cost > problem.capacity or (cost, value) != (expected_cost, expected_value):
        raise ValueError(f"{problem.id}: {method} disagrees with the decoded objective or budget")
    return {
        "method": method,
        "selection": selection,
        "solve_seconds": elapsed,
        "details": {**details, "original_objective_value": value, "original_total_cost": cost},
    }


def _solve_shifted(problem, *, seed: int) -> list[dict]:
    # The cheapest option with the highest tied value dominates every option
    # with nonpositive relative profit. A selective skip restores that anchor.
    anchors = [
        min(range(len(group)), key=lambda j: (group[j][0], -group[j][1]))
        for group in problem.groups
    ]
    anchor_cost = 0
    anchor_value = 0
    upgrades = []
    index_maps = []
    for group, anchor in zip(problem.groups, anchors, strict=True):
        base_cost, base_value = group[anchor]
        anchor_cost += base_cost
        anchor_value += base_value
        delta_items = []
        original_indices = []
        for j, (weight, value) in enumerate(group):
            if value > base_value:
                delta_items.append([value - base_value, weight - base_cost])
                original_indices.append(j)
        upgrades.append(delta_items)
        index_maps.append(original_indices)

    remaining = problem.capacity - anchor_cost
    width = max(map(len, upgrades))
    if remaining == 0 or width == 0:
        return [
            _scored_row(
                problem, method, anchors.copy(), 0.0, expected_value=anchor_value,
                expected_cost=anchor_cost,
                details={
                    "native_status": None,
                    "solver_called": False,
                    "reason": "zero_residual_capacity" if remaining == 0 else "no_improving_options",
                    "residual_capacity": remaining,
                },
            )
            for method in ("highs", "hld")
        ]

    for items, indices, anchor in zip(upgrades, index_maps, anchors, strict=True):
        pad = width - len(items)
        items.extend([[0, 0] for _ in range(pad)])
        indices.extend([anchor] * pad)

    if not UPSTREAM_CODE.is_dir():
        raise ValueError("Run bash implement/Krajniak/setup.sh to install the upstream solver")
    if str(UPSTREAM_CODE) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_CODE))
    from instances.schema import InstanceModel
    from solvers.base import SolverStatus, validate_solution
    from solvers.highs import HighsAdapter
    from solvers.hld import HldAdapter

    shifted = InstanceModel(
        N=len(problem.groups), M=width, items=upgrades, B=remaining, seed=seed,
        correlation="uncorrelated",
        f=remaining * width / sum(cost for group in upgrades for _, cost in group),
    )
    # HLD's allocator can reserve one unit per batch. Keep that reservation
    # within the residual budget when benchmarking very tight inputs.
    batches = min(2, len(problem.groups), remaining)
    solvers = [
        HighsAdapter(threads=1, mip_rel_gap=0),
        HldAdapter(k=batches, sub_solver_threads=1),
    ]
    rows = []
    for solver in solvers:
        start = perf_counter()
        result = solver.solve(shifted, random_seed=seed, time_limit_s=10)
        elapsed = perf_counter() - start
        statuses = (
            (SolverStatus.OPTIMAL,) if solver.name == "highs"
            else (SolverStatus.FEASIBLE, SolverStatus.TIMEOUT)
        )
        if result.status not in statuses:
            raise ValueError(f"{problem.id}: {solver.name} returned {result.status.value}")
        validate_solution(shifted, result)
        selection = anchors.copy()
        for i, choice in result.items_selected.items():
            if choice is not None:
                selection[i] = index_maps[i][choice]
        details = {
            "native_status": result.status.value,
            "solver_called": True,
            "residual_capacity": remaining,
        }
        if solver.name == "hld":
            details["batch_capacities"] = [
                row["B_k"] for row in result.solver_metadata["phase2_allocation"]
            ]
        rows.append(_scored_row(
            problem, solver.name, selection, elapsed,
            expected_value=anchor_value + result.profit,
            expected_cost=anchor_cost + result.total_cost, details=details,
        ))
    return rows


def run_classical(problem, *, seed: int = 0) -> list[dict]:
    """Run the existing exact MCKP, HiGHS and HLD implementations."""
    start = perf_counter()
    exact = solve_pawlewicz(problem.groups, problem.capacity)
    elapsed = perf_counter() - start
    if exact.choices is None:
        raise ValueError(f"{problem.id}: Pawlewicz returned no choices")
    pawlewicz = _scored_row(
        problem, "pawlewicz", list(exact.choices), elapsed,
        expected_value=exact.profit, expected_cost=exact.weight,
        details={"native_status": "optimal", "solver_called": True, "w_max": exact.w_max},
    )
    return [pawlewicz, *_solve_shifted(problem, seed=seed)]


def solve_cp_sat(problem) -> dict:
    """Solve the original mandatory-choice model and verify its upper bound."""
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    variables = [
        [model.new_bool_var(f"x_{i}_{j}") for j in range(len(group))]
        for i, group in enumerate(problem.groups)
    ]
    for group_bits in variables:
        model.add_exactly_one(group_bits)
    terms = [
        (weight, value, bit)
        for group, bits in zip(problem.groups, variables, strict=True)
        for (weight, value), bit in zip(group, bits, strict=True)
    ]
    cost = sum(weight * bit for weight, _, bit in terms)
    value = sum(profit * bit for _, profit, bit in terms)
    model.add(cost <= problem.capacity)
    model.maximize(value)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    start = perf_counter()
    status = solver.solve(model)
    elapsed = perf_counter() - start
    if status != cp_model.OPTIMAL:
        raise ValueError(f"{problem.id}: CP-SAT returned {solver.status_name(status)}")
    optimum = solver.value(value)
    bound = solver.best_objective_bound
    if not math.isclose(bound, optimum, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"{problem.id}: CP-SAT returned inconsistent optimum and objective bound")
    selection = [
        next(j for j, bit in enumerate(bits) if solver.value(bit))
        for bits in variables
    ]
    return _scored_row(
        problem, "cp_sat", selection, elapsed, expected_value=optimum,
        expected_cost=solver.value(cost),
        details={"native_status": "optimal", "solver_called": True, "best_objective_bound": bound},
    )
