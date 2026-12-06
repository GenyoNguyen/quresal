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

METHODS = ("highs", "partition_optimal", "hld")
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

    def __post_init__(self):
        for name in ("partitions", "hld_iterations", "batch_jobs", "solver_seed"):
            value = getattr(self, name)
            minimum = 0 if name == "solver_seed" else 1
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
    if result.status not in ("optimal", "feasible", "timeout", "error"):
        raise ValueError("invalid result status")
    if not _finite_number(result.wall_time_s) or result.wall_time_s < 0:
        raise ValueError("invalid wall_time_s")
    if type(result.feasible) is not bool or type(result.proven_optimal) is not bool:
        raise ValueError("invalid result flags")
    if result.status == "error":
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
