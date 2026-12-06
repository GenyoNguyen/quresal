"""Shared Quresal simulated-annealing adapter for Selective-MCKP comparisons."""

import importlib.metadata
import platform
import time
from dataclasses import asdict, replace

import numpy as np
from qiskit_addon_opt_mapper.exceptions import OptimizationError

from ._baseline_types import (
    BaselineResult,
    _qubo_allocation_totals,
    validate_baseline_result,
)
from .qubo import build_qubo, interpret_allocation, solve_qubo
from .selective_mckp import build_selective_mckp_model


def solve_qubo_baseline(data, config, *, started, validated):
    deadline = started + config.time_limit_s
    raw = dict(
        backend="simulated_annealing",
        penalty=20.0,
        reads=config.qubo_reads,
        sweeps=config.qubo_sweeps,
        seed=config.solver_seed,
        sweeps_completed=None,
        allocation_variables=None,
        qubo_variables=None,
        variable_names=None,
        raw_bits=None,
        allocation_bits=None,
        selected_options_by_group=None,
        energy=None,
        annealer_energy=None,
        raw_profit=None,
        raw_total_cost=None,
        invalid_groups=None,
        budget_excess=None,
    )
    meta = dict(
        source=dict(
            implementation="quresal.qubo.solve_qubo", algorithm="simulated_annealing"
        ),
        versions=dict(
            python=platform.python_version(),
            numpy=importlib.metadata.version("numpy"),
            mapper=importlib.metadata.version("qiskit-addon-opt-mapper"),
        ),
        config=dict(requested=asdict(config)),
        native=None,
        batches=[],
        hld=None,
        timings=dict(
            validation_s=validated - started,
            model_build_s=0.0,
            qubo_build_s=0.0,
            anneal_s=0.0,
            decode_s=0.0,
            postprocess_s=0.0,
        ),
        deadline_exceeded=False,
        error=None,
        qubo=raw,
    )
    choices = profit = cost = source = None
    feasible = False
    status = "timeout"

    def check_deadline():
        if time.perf_counter() >= deadline:
            raise TimeoutError("QUBO method deadline expired")

    def stage(key, function):
        begin = time.perf_counter()
        try:
            return function()
        finally:
            meta["timings"][key] = time.perf_counter() - begin

    try:
        check_deadline()
        model = stage("model_build_s", lambda: build_selective_mckp_model(data))
        raw["allocation_variables"] = model.problem.get_num_vars()
        check_deadline()
        qubo = stage("qubo_build_s", lambda: build_qubo(model))
        raw["qubo_variables"] = qubo.number_of_variables
        raw["variable_names"] = list(qubo.variable_names)
        if not all(
            np.isfinite(v).all()
            for v in (qubo.linear, qubo.quadratic, np.asarray(qubo.constant))
        ):
            raise ValueError("nonfinite QUBO coefficients")
        check_deadline()
        result = stage(
            "anneal_s",
            lambda: solve_qubo(
                qubo,
                reads=config.qubo_reads,
                sweeps=config.qubo_sweeps,
                seed=config.solver_seed,
                deadline=deadline,
            ),
        )
        meta["deadline_exceeded"] = result.timed_out
        raw["sweeps_completed"] = result.sweeps_completed

        def decode():
            bits = np.asarray(result.bits)
            if (
                bits.shape != (qubo.number_of_variables,)
                or not np.isfinite(bits).all()
                or not np.isin(bits, (0, 1)).all()
            ):
                raise ValueError("invalid QUBO solver bits")
            if not np.isfinite(result.energy):
                raise ValueError("nonfinite annealer energy")
            energy = qubo.energy(bits)
            if not np.isfinite(energy):
                raise ValueError("nonfinite recomputed QUBO energy")
            allocation = np.asarray(interpret_allocation(qubo, result))
            if (
                allocation.shape != (model.problem.get_num_vars(),)
                or not np.isin(allocation, (0, 1)).all()
            ):
                raise ValueError("invalid decoded allocation bits")
            allocation_bits = allocation.astype(int).tolist()
            selected, p, c, invalid, excess = _qubo_allocation_totals(
                data, allocation_bits
            )
            raw.update(
                raw_bits=bits.astype(int).tolist(),
                allocation_bits=allocation_bits,
                selected_options_by_group=selected,
                energy=energy,
                annealer_energy=float(result.energy),
                raw_profit=p,
                raw_total_cost=c,
                invalid_groups=invalid,
                budget_excess=excess,
            )
            return selected, p, c, not invalid and not excess

        selected, raw_profit, raw_cost, feasible = stage("decode_s", decode)
        source = "solver"
        if feasible:
            choices, profit, cost = (
                tuple(row[0] for row in selected),
                raw_profit,
                raw_cost,
            )
        status = "feasible" if feasible else "infeasible"
    except TimeoutError:
        meta["deadline_exceeded"] = True
    except (
        OptimizationError,
        ValueError,
        TypeError,
        RuntimeError,
        OverflowError,
    ) as exc:
        status = "error"
        meta["error"] = str(exc) or type(exc).__name__
        choices = profit = cost = source = None
        feasible = False
    postprocessing = time.perf_counter()
    meta["deadline_exceeded"] |= postprocessing >= deadline
    if meta["deadline_exceeded"] and status != "error":
        status = "timeout"
    result = BaselineResult(
        "qubo",
        status,
        choices,
        profit,
        cost,
        feasible,
        False,
        source,
        postprocessing - started,
        meta,
    )
    validate_baseline_result(data, result)
    finished = time.perf_counter()
    meta["timings"]["postprocess_s"] = finished - postprocessing
    meta["deadline_exceeded"] |= finished >= deadline
    if meta["deadline_exceeded"] and status != "error":
        result = replace(result, status="timeout")
    return replace(result, wall_time_s=finished - started)
