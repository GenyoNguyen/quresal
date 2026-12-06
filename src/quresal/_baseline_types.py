"""Contracts/accounting adapted from knapsack-hld v1.1.2 base/MILP helpers.

Copyright (c) 2026 Jakub Krajniak. MIT; see bundled third-party notice.
Quresal adds strict validation, JSON contracts, and global certificate semantics.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from .qaoa import QaoaConfig
from .selective_mckp import SelectiveMckpData, _parse_selective_mckp_data

METHODS = ("highs", "partition_optimal", "hld", "qaoa")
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
    qaoa: QaoaConfig = field(default_factory=QaoaConfig)

    def __post_init__(self):
        if not isinstance(self.qaoa, QaoaConfig):
            raise ValueError("qaoa must be QaoaConfig")
        self.qaoa.__post_init__()
        for name in (
            "partitions",
            "hld_iterations",
            "batch_jobs",
            "solver_seed",
        ):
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
    if result.status not in ("optimal", "feasible", "timeout", "error", "infeasible"):
        raise ValueError("invalid result status")
    if not _finite_number(result.wall_time_s) or result.wall_time_s < 0:
        raise ValueError("invalid wall_time_s")
    if type(result.feasible) is not bool or type(result.proven_optimal) is not bool:
        raise ValueError("invalid result flags")
    if result.method == "qaoa":
        _validate_qaoa_result(data, result)
    elif result.status == "infeasible":
        raise ValueError("infeasible status is only supported for qaoa")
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


def _allocation_totals(data, bits):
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


def _validate_qaoa_result(data, result):
    from ._baseline_qaoa import CANDIDATE_KEYS, account_population
    from .qubo import build_qubo
    from .selective_mckp import build_selective_mckp_model

    raw = result.metadata.get("qaoa")
    if not isinstance(raw, dict) or raw.get("backend") != "aer_statevector":
        raise ValueError("invalid QAOA metadata")
    if result.proven_optimal or result.status == "optimal":
        raise ValueError("QAOA does not certify optimality")
    if type(result.metadata.get("deadline_exceeded")) is not bool:
        raise ValueError("invalid QAOA deadline diagnostic")
    if raw.get("penalty") != 1 + sum(p for group in data.items for p, _ in group):
        raise ValueError("invalid QAOA penalty")
    if type(raw.get("seed")) is not int or not 0 <= raw["seed"] <= 2**31 - 2:
        raise ValueError("invalid QAOA seed")
    valid = (result.choices, result.profit, result.total_cost)
    if result.status == "error":
        if (
            any(v is not None for v in (*valid, result.solution_source))
            or result.feasible
            or not result.metadata.get("error")
        ):
            raise ValueError("invalid QAOA error")
        return
    if (result.status == "timeout") != result.metadata["deadline_exceeded"]:
        raise ValueError("inconsistent QAOA timeout")
    counts = raw.get("counts")
    if not counts:
        if (
            counts != {}
            or result.status != "timeout"
            or any(v is not None for v in (*valid, result.solution_source))
            or result.feasible
            or type(raw.get("actual_shots")) is not int
            or raw.get("actual_shots") != 0
            or type(raw.get("feasible_shots")) is not int
            or raw.get("feasible_shots") != 0
            or raw.get("feasibility_rate") is not None
            or raw.get("samples") != []
            or any(
                raw.get(key) is not None
                for key in ("mean_energy", "sampled_parameters", "raw_minimum")
            )
            or raw.get("sample_source") is not None
            or any(raw.get(k) is not None for k in CANDIDATE_KEYS)
        ):
            raise ValueError("invalid empty QAOA timeout")
        return
    from .ising import build_ising
    from .qaoa import _counts

    requested = result.metadata.get("config", {}).get("requested", {})
    try:
        quantum_config = QaoaConfig(**requested["qaoa"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid requested QAOA config") from exc
    if raw["seed"] != requested.get("solver_seed"):
        raise ValueError("inconsistent QAOA seed")
    qubo = build_qubo(build_selective_mckp_model(data))
    hamiltonian = build_ising(qubo)
    if raw.get("offset") != hamiltonian.offset or raw.get("scale") != hamiltonian.scale:
        raise ValueError("inconsistent QAOA offset/scale")
    if raw.get("allocation_variables") != data.N * (data.M + 1):
        raise ValueError("inconsistent QAOA allocation_variables")
    if not isinstance(raw.get("raw_bits"), list) or any(
        type(v) is not int or v not in (0, 1) for v in raw["raw_bits"]
    ):
        raise ValueError("invalid QAOA raw_bits")
    _allocation_totals(data, raw.get("allocation_bits"))
    selected_indices = raw.get("selected_options_by_group")
    if not isinstance(selected_indices, list) or any(
        not isinstance(row, list) or any(type(j) is not int for j in row)
        for row in selected_indices
    ):
        raise ValueError("invalid QAOA selected indices")

    _counts(counts, qubo.number_of_variables, raw.get("actual_shots"))
    if (
        raw.get("variable_names") != list(qubo.variable_names)
        or raw.get("qubo_variables") != qubo.number_of_variables
    ):
        raise ValueError("inconsistent QAOA variables")
    if raw.get("sample_source") not in ("final", "optimization_partial") or (
        raw["sample_source"] == "optimization_partial" and result.status != "timeout"
    ):
        raise ValueError("invalid QAOA population source")
    expected_shots = (
        quantum_config.final_shots
        if raw["sample_source"] == "final"
        else quantum_config.shots
    )
    if raw.get("actual_shots") != expected_shots:
        raise ValueError("inconsistent QAOA requested shots")
    params = raw.get("sampled_parameters")
    if (
        not isinstance(params, list)
        or len(params) != 2 * quantum_config.depth
        or not all(_finite_number(x) for x in params)
    ):
        raise ValueError("invalid QAOA sampled parameters")
    samples, selected, minimum = account_population(data, qubo, counts)
    mean = sum(s["energy"] * s["count"] for s in samples) / sum(counts.values())
    if not _finite_number(raw.get("mean_energy")) or not math.isclose(
        raw["mean_energy"], mean, rel_tol=1e-12, abs_tol=1e-10
    ):
        raise ValueError("inconsistent QAOA mean_energy")
    if raw.get("samples") != samples or raw.get("raw_minimum") != minimum:
        raise ValueError("inconsistent QAOA population")
    for key in CANDIDATE_KEYS:
        if raw.get(key) != selected[key] or (
            key in ("raw_profit", "raw_total_cost", "budget_excess")
            and type(raw.get(key)) is not int
        ):
            raise ValueError(f"inconsistent QAOA {key}")
    total = sum(counts.values())
    good = sum(s["count"] for s in samples if s["feasible"])
    if (
        type(raw.get("feasible_shots")) is not int
        or raw.get("feasible_shots") != good
        or raw.get("feasibility_rate") != good / total
        or result.feasible != selected["feasible"]
        or result.solution_source != "solver"
    ):
        raise ValueError("inconsistent QAOA feasibility")
    if result.feasible:
        expected = tuple(row[0] for row in selected["selected_options_by_group"])
        if (
            type(result.profit) is not int
            or type(result.total_cost) is not int
            or result.choices != expected
            or (result.profit, result.total_cost)
            != (selected["raw_profit"], selected["raw_total_cost"])
            or result.status not in ("feasible", "timeout")
        ):
            raise ValueError("inconsistent QAOA allocation")
        selection_totals(data.items, result.choices, data.B)
    elif result.status not in ("infeasible", "timeout") or any(
        v is not None for v in valid
    ):
        raise ValueError("infeasible QAOA requires null allocation")
