"""Contracts/accounting adapted from knapsack-hld v1.1.2 base/MILP helpers.

Copyright (c) 2026 Jakub Krajniak. MIT; see bundled third-party notice.
Quresal adds strict validation, JSON contracts, and global certificate semantics.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from .selective_mckp import SelectiveMckpData, _parse_selective_mckp_data

METHODS = ("highs", "partition_optimal", "hld", "qubo")
MAX_INTEGER = 2**53 - 1


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class BaselineConfig:
    partitions: int = 2
    hld_iterations: int = 20
    hld_alpha: float = 0.9
    hld_lambda_max: float | None = None
    time_limit_s: float = 60.0
    solver_seed: int = 7
    batch_jobs: int = 1
    qubo_reads: int = 256
    qubo_sweeps: int = 2000

    def __post_init__(self):
        for name in (
            "partitions",
            "hld_iterations",
            "batch_jobs",
            "solver_seed",
            "qubo_reads",
            "qubo_sweeps",
        ):
            value = getattr(self, name)
            minimum = 0 if name in ("solver_seed", "qubo_sweeps") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.solver_seed > 2**31 - 2:
            raise ValueError("solver_seed must be <= 2**31-2")
        for name in ("hld_alpha", "hld_lambda_max", "time_limit_s"):
            value = getattr(self, name)
            if name == "hld_lambda_max" and value is None:
                continue
            if not _finite_number(value):
                raise ValueError(f"{name} must be finite numeric")
            if name == "hld_alpha":
                if not 0 <= value <= 1:
                    raise ValueError("hld_alpha must be in [0, 1]")
            elif value <= 0:
                raise ValueError(f"{name} must be positive")


def jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


@dataclass(frozen=True)
class BaselineResult:
    method: str
    status: str
    choices: tuple[int, ...] | None
    profit: int | None
    total_cost: int | None
    feasible: bool
    proven_optimal: bool
    solution_source: str | None
    wall_time_s: float
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return jsonable(asdict(self))


@dataclass(frozen=True)
class NativeOutcome:
    """A native solve certificate applies only to its own budgeted subproblem."""

    status: str
    choices: tuple[int, ...] | None
    profit: int | None
    total_cost: int | None
    certified: bool
    has_incumbent: bool
    source: str | None
    native: dict = field(default_factory=dict)
    build_s: float = 0.0
    run_s: float = 0.0
    error: str | None = None


def validate_data(data: SelectiveMckpData) -> None:
    if not isinstance(data, SelectiveMckpData):
        raise ValueError("data must be SelectiveMckpData")
    if not isinstance(data.items, tuple) or any(
        not isinstance(group, tuple)
        or any(not isinstance(pair, tuple) for pair in group)
        for group in data.items
    ):
        raise ValueError("items must be nested tuples")
    raw = asdict(data)
    raw["items"] = [[list(pair) for pair in group] for group in data.items]
    _parse_selective_mckp_data(raw)
    if data.B > MAX_INTEGER:
        raise ValueError("B exceeds the exact-double integer envelope")
    profits = sum(p for group in data.items for p, _ in group)
    costs = sum(c for group in data.items for _, c in group)
    if max(profits, costs) > MAX_INTEGER:
        raise ValueError("items totals exceed the exact-double integer envelope")


def selection_totals(items, choices, budget):
    if not isinstance(choices, tuple) or len(choices) != len(items):
        raise ValueError("choices must be a tuple with one index per group")
    profit = cost = 0
    for group, choice in zip(items, choices, strict=True):
        if type(choice) is not int or not 0 <= choice <= len(group):
            raise ValueError("choices contains an invalid option index")
        if choice:
            p, c = group[choice - 1]
            profit += p
            cost += c
    if cost > budget:
        raise ValueError("choices exceed the budget")
    return profit, cost


def validate_baseline_result(data, result):
    validate_data(data)
    if not isinstance(result, BaselineResult) or result.method not in METHODS:
        raise ValueError("invalid result method")
    if not isinstance(result.metadata, dict):
        raise ValueError("result metadata must be a dictionary")
    if result.status not in ("optimal", "feasible", "timeout", "error", "infeasible"):
        raise ValueError("invalid result status")
    if not _finite_number(result.wall_time_s) or result.wall_time_s < 0:
        raise ValueError("invalid wall_time_s")
    if type(result.feasible) is not bool or type(result.proven_optimal) is not bool:
        raise ValueError("invalid result flags")
    if result.method == "qubo":
        _validate_qubo_result(data, result)
    elif result.status == "infeasible":
        raise ValueError("infeasible status is only supported for qubo")
    elif result.status == "error":
        if (
            any(
                v is not None
                for v in (
                    result.choices,
                    result.profit,
                    result.total_cost,
                    result.solution_source,
                )
            )
            or result.feasible
            or result.proven_optimal
        ):
            raise ValueError("error result must have null allocation and totals")
    else:
        totals = selection_totals(data.items, result.choices, data.B)
        if (
            type(result.profit) is not int
            or type(result.total_cost) is not int
            or totals != (result.profit, result.total_cost)
            or not result.feasible
        ):
            raise ValueError("result totals/feasibility are inconsistent")
        if result.solution_source not in (
            "solver",
            "all_skip_fallback",
            "mixed_fallback",
        ):
            raise ValueError("invalid solution_source")
        if result.solution_source != "solver" and result.status != "timeout":
            raise ValueError("fallback requires timeout")
        if result.solution_source == "all_skip_fallback" and any(result.choices):
            raise ValueError("all_skip_fallback requires all skips")
        if result.proven_optimal != (result.status == "optimal"):
            raise ValueError("optimal status and certificate must agree")
        if result.proven_optimal:
            native = result.metadata.get("native") or {}
            bound = native.get("mip_dual_bound")
            if (
                result.method != "highs"
                or result.solution_source != "solver"
                or native.get("status") != "Optimal"
                or native.get("solution_valid") is not True
                or native.get("incumbent_available") is not True
                or native.get("primal_solution_status") != 2
                or type(bound) not in (int, float)
                or not math.isfinite(bound)
                or abs(bound - result.profit) > 1e-6
                or result.metadata.get("deadline_exceeded")
            ):
                raise ValueError("invalid global certificate")
    try:
        json.dumps(result.to_dict(), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("result metadata must be JSON serializable") from exc


def result_metadata(data, config):
    import importlib.metadata
    import platform
    from pathlib import Path

    import highspy

    source = json.loads(Path(__file__).with_name("_baseline_sources.json").read_text())
    k = min(config.partitions, data.N)
    return dict(
        source=source,
        versions=dict(
            python=platform.python_version(),
            numpy=importlib.metadata.version("numpy"),
            highspy=importlib.metadata.version("highspy"),
            highs=highspy.Highs().version(),
        ),
        config=dict(
            requested=asdict(config),
            effective_partitions=k,
            effective_batch_jobs=min(config.batch_jobs, k),
            native_threads=1,
            mip_rel_gap=0.0,
            mip_abs_gap=0.0,
        ),
        native=None,
        timings={},
        batches=[],
        hld=None,
        deadline_exceeded=False,
        error=None,
    )


@dataclass(frozen=True)
class BaselineComparison:
    config: dict
    results: tuple[BaselineResult, ...]
    metrics: dict
    hld_vs_partition: dict

    def to_dict(self) -> dict:
        return jsonable(asdict(self))


def _qubo_allocation_totals(data, bits):
    if (
        not isinstance(bits, list)
        or len(bits) != data.N * (data.M + 1)
        or any(type(v) is not int or v not in (0, 1) for v in bits)
    ):
        raise ValueError("invalid QUBO allocation_bits")
    selected = []
    profit = cost = 0
    for i, group in enumerate(data.items):
        indices = [j for j in range(data.M + 1) if bits[i * (data.M + 1) + j]]
        selected.append(indices)
        for j in indices:
            if j:
                p, c = group[j - 1]
                profit += p
                cost += c
    invalid = [i for i, row in enumerate(selected) if len(row) != 1]
    return selected, profit, cost, invalid, max(0, cost - data.B)


def _validate_qubo_result(data, result):
    raw = result.metadata.get("qubo")
    if (
        not isinstance(raw, dict)
        or raw.get("backend") != "simulated_annealing"
        or raw.get("penalty") != 20.0
    ):
        raise ValueError("invalid QUBO metadata")
    if result.proven_optimal or result.status == "optimal":
        raise ValueError("QUBO does not certify optimality")
    for name, minimum in (("reads", 1), ("sweeps", 0), ("seed", 0)):
        if type(raw.get(name)) is not int or raw[name] < minimum:
            raise ValueError(f"invalid QUBO {name}")
    if raw["seed"] > 2**31 - 2:
        raise ValueError("invalid QUBO seed")
    if type(result.metadata.get("deadline_exceeded")) is not bool:
        raise ValueError("invalid QUBO deadline_exceeded")
    completed = raw.get("sweeps_completed")
    if completed is not None and (
        type(completed) is not int or not 0 <= completed <= raw["sweeps"]
    ):
        raise ValueError("invalid QUBO sweeps_completed")
    valid_fields = (result.choices, result.profit, result.total_cost)
    if result.status == "error":
        if (
            any(v is not None for v in (*valid_fields, result.solution_source))
            or result.feasible
            or not result.metadata.get("error")
        ):
            raise ValueError("invalid QUBO error result")
        return
    if (
        result.status == "timeout"
        and result.metadata.get("deadline_exceeded") is not True
    ):
        raise ValueError("QUBO timeout requires deadline diagnostic")
    if result.status != "timeout" and result.metadata.get("deadline_exceeded"):
        raise ValueError("expired QUBO requires timeout status")
    if raw.get("raw_bits") is None:
        candidate_fields = (
            "allocation_bits",
            "selected_options_by_group",
            "energy",
            "annealer_energy",
            "raw_profit",
            "raw_total_cost",
            "invalid_groups",
            "budget_excess",
        )
        if (
            result.status != "timeout"
            or result.solution_source is not None
            or result.feasible
            or any(v is not None for v in valid_fields)
            or any(raw.get(k) is not None for k in candidate_fields)
        ):
            raise ValueError("invalid QUBO timeout without candidate")
        return
    if result.solution_source != "solver":
        raise ValueError("QUBO candidates require solver source")
    bits, names, n = (
        raw["raw_bits"],
        raw.get("variable_names"),
        raw.get("qubo_variables"),
    )
    if (
        type(n) is not int
        or n <= 0
        or not isinstance(bits, list)
        or len(bits) != n
        or any(type(v) is not int or v not in (0, 1) for v in bits)
    ):
        raise ValueError("invalid QUBO raw_bits")
    if (
        not isinstance(names, list)
        or len(names) != n
        or any(not isinstance(v, str) for v in names)
        or len(set(names)) != n
    ):
        raise ValueError("invalid QUBO variable_names")
    if raw.get("allocation_variables") != data.N * (data.M + 1):
        raise ValueError("invalid QUBO allocation_variables")
    selected, profit, cost, invalid, excess = _qubo_allocation_totals(
        data, raw.get("allocation_bits")
    )
    reported = raw.get("selected_options_by_group")
    if (
        not isinstance(reported, list)
        or any(
            not isinstance(row, list)
            or any(type(j) is not int or not 0 <= j <= data.M for j in row)
            for row in reported
        )
        or not isinstance(raw.get("invalid_groups"), list)
        or any(type(i) is not int for i in raw["invalid_groups"])
    ):
        raise ValueError("invalid QUBO selection indices")
    named_bits = dict(zip(names, bits, strict=True))
    expected = [
        named_bits.get(f"choice_{i}_{j}")
        for i in range(data.N)
        for j in range(data.M + 1)
    ]
    if raw["allocation_bits"] != expected:
        raise ValueError("QUBO decoded bits disagree with named bits")
    for key, value in (
        ("selected_options_by_group", selected),
        ("raw_profit", profit),
        ("raw_total_cost", cost),
        ("invalid_groups", invalid),
        ("budget_excess", excess),
    ):
        if raw.get(key) != value or (
            key in ("raw_profit", "raw_total_cost", "budget_excess")
            and type(raw.get(key)) is not int
        ):
            raise ValueError(f"inconsistent QUBO {key}")
    for key in ("energy", "annealer_energy"):
        if not _finite_number(raw.get(key)):
            raise ValueError(f"invalid QUBO {key}")
    feasible = not invalid and not excess
    if result.feasible != feasible:
        raise ValueError("inconsistent QUBO feasibility")
    if feasible:
        choices = tuple(row[0] for row in selected)
        if (
            result.status not in ("feasible", "timeout")
            or result.choices != choices
            or type(result.profit) is not int
            or type(result.total_cost) is not int
            or (result.profit, result.total_cost) != (profit, cost)
        ):
            raise ValueError("inconsistent feasible QUBO allocation")
        selection_totals(data.items, result.choices, data.B)
    elif result.status not in ("infeasible", "timeout") or any(
        v is not None for v in valid_fields
    ):
        raise ValueError("infeasible QUBO requires null valid allocation fields")
