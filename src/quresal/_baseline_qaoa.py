"""Shared quantum allocation adapter and independent population accounting."""

import math
import platform
import time
from dataclasses import asdict, replace
from importlib.metadata import version

import numpy as np

from ._baseline_types import BaselineResult, _allocation_totals
from .ising import build_ising, finite
from .qaoa import QaoaResult, _counts, solve_qaoa
from .qubo import build_qubo, interpret_allocation
from .selective_mckp import build_selective_mckp_model


class _MethodDeadline(TimeoutError):
    """Only our cooperative deadline, distinct from backend execution errors."""


def account_population(data, qubo, counts):
    """Decode and independently account every measured logical bit string."""
    samples = []
    for label, count in sorted(counts.items()):
        bits = np.array([int(x) for x in label[::-1]], dtype=np.int8)
        allocation = interpret_allocation(qubo, bits).tolist()
        selected, profit, cost, invalid, excess = _allocation_totals(data, allocation)
        samples.append(
            dict(
                label=label,
                count=count,
                raw_bits=bits.astype(int).tolist(),
                allocation_bits=allocation,
                selected_options_by_group=selected,
                raw_profit=profit,
                raw_total_cost=cost,
                invalid_groups=invalid,
                budget_excess=excess,
                energy=qubo.energy(bits),
                feasible=not invalid and not excess,
            )
        )
    raw_minimum = (
        min(samples, key=lambda x: (x["energy"], x["raw_bits"])) if samples else None
    )
    valid = [x for x in samples if x["feasible"]]
    selected = (
        min(
            valid,
            key=lambda x: (
                -x["raw_profit"],
                x["raw_total_cost"],
                x["energy"],
                x["raw_bits"],
            ),
        )
        if valid
        else raw_minimum
    )
    return samples, selected, raw_minimum


CANDIDATE_KEYS = (
    "raw_bits",
    "allocation_bits",
    "selected_options_by_group",
    "raw_profit",
    "raw_total_cost",
    "invalid_groups",
    "budget_excess",
    "energy",
)


def solve_qaoa_baseline(data, config, *, started, validated):
    from ._baseline_types import validate_baseline_result

    deadline = started + config.qaoa.time_limit_s
    raw = dict(
        backend="aer_statevector",
        device="fake_kingston",
        penalty=1 + sum(p for group in data.items for p, _ in group),
        seed=config.solver_seed,
        counts={},
        samples=[],
        raw_minimum=None,
        sample_source=None,
        actual_shots=0,
        feasible_shots=0,
        feasibility_rate=None,
        allocation_variables=data.N * (data.M + 1),
        qubo_variables=None,
        variable_names=None,
        offset=None,
        scale=None,
        mean_energy=None,
        sampled_parameters=None,
        **{key: None for key in CANDIDATE_KEYS},
    )
    meta = dict(
        source=dict(implementation="quresal.qaoa.solve_qaoa", algorithm="qaoa"),
        versions=dict(
            python=platform.python_version(), mapper=version("qiskit-addon-opt-mapper")
        ),
        config=dict(requested=asdict(config)),
        native=None,
        batches=[],
        hld=None,
        timings=dict(
            validation_s=validated - started,
            model_build_s=0.0,
            qubo_build_s=0.0,
            ising_build_s=0.0,
            qaoa_s=0.0,
            decode_s=0.0,
            postprocess_s=0.0,
        ),
        deadline_exceeded=False,
        error=None,
        qaoa=raw,
    )
    choices = profit = cost = source = None
    feasible = False
    status = "timeout"

    def check():
        if time.perf_counter() >= deadline:
            raise _MethodDeadline("QAOA method deadline expired")

    def stage(key, function):
        begin = time.perf_counter()
        try:
            return function()
        finally:
            meta["timings"][key] += time.perf_counter() - begin

    try:
        check()
        model = stage("model_build_s", lambda: build_selective_mckp_model(data))
        check()
        qubo = stage("qubo_build_s", lambda: build_qubo(model))
        raw.update(
            qubo_variables=qubo.number_of_variables,
            variable_names=list(qubo.variable_names),
        )
        check()
        hamiltonian = stage("ising_build_s", lambda: build_ising(qubo))
        raw.update(offset=hamiltonian.offset, scale=hamiltonian.scale)
        check()
        result = stage(
            "qaoa_s",
            lambda: solve_qaoa(
                hamiltonian,
                config=config.qaoa,
                seed=config.solver_seed,
                deadline=deadline,
            ),
        )
        if (
            not isinstance(result, QaoaResult)
            or type(result.timed_out) is not bool
            or not isinstance(result.metadata, dict)
        ):
            raise ValueError("invalid QAOA result")
        meta["deadline_exceeded"] = result.timed_out
        # Keep engine diagnostics nested so they cannot replace encoding/accounting.
        raw["execution"] = result.metadata
        meta["versions"].update(result.metadata.get("versions", {}))
        if result.counts:
            expected = (
                config.qaoa.final_shots
                if result.sample_source == "final"
                else config.qaoa.shots
            )
            counts = _counts(result.counts, qubo.number_of_variables, expected)
            if result.sample_source not in ("final", "optimization_partial"):
                raise ValueError("invalid QAOA sample_source")
            if result.sample_source == "optimization_partial" and not result.timed_out:
                raise ValueError("partial population requires timeout")
            params = result.sampled_parameters
            if (
                not isinstance(params, tuple)
                or len(params) != 2 * config.qaoa.depth
                or not all(finite(x) for x in params)
            ):
                raise ValueError("invalid sampled_parameters")
            samples, candidate, minimum = stage(
                "decode_s", lambda: account_population(data, qubo, counts)
            )
            total = sum(counts.values())
            mean = sum(s["energy"] * s["count"] for s in samples) / total
            if not finite(result.mean_energy) or not math.isclose(
                mean, result.mean_energy, rel_tol=1e-12, abs_tol=1e-10
            ):
                raise ValueError("inconsistent QAOA mean_energy")
            if not all(finite(s["energy"]) for s in samples):
                raise ValueError("nonfinite sample energy")
            good = sum(s["count"] for s in samples if s["feasible"])
            raw.update(
                counts=counts,
                samples=samples,
                raw_minimum=minimum,
                sample_source=result.sample_source,
                actual_shots=total,
                requested_population_shots=expected,
                feasible_shots=good,
                feasibility_rate=good / total,
                mean_energy=mean,
                sampled_parameters=list(params),
                **{k: candidate[k] for k in CANDIDATE_KEYS},
            )
            source = "solver"
            feasible = candidate["feasible"]
            if feasible:
                choices = tuple(
                    row[0] for row in candidate["selected_options_by_group"]
                )
                profit, cost = candidate["raw_profit"], candidate["raw_total_cost"]
            status = "feasible" if feasible else "infeasible"
        elif (
            not result.timed_out
            or result.sample_source is not None
            or result.sampled_parameters is not None
            or result.mean_energy is not None
        ):
            raise ValueError("invalid empty QAOA population")
    except _MethodDeadline:
        meta["deadline_exceeded"] = True
    except Exception as exc:
        status = "error"
        meta["error"] = str(exc) or type(exc).__name__
        choices = profit = cost = source = None
        feasible = False
    post = time.perf_counter()
    meta["deadline_exceeded"] |= post >= deadline
    if status != "error" and meta["deadline_exceeded"]:
        status = "timeout"
    result = BaselineResult(
        "qaoa",
        status,
        choices,
        profit,
        cost,
        feasible,
        False,
        source,
        post - started,
        meta,
    )
    validate_baseline_result(data, result)
    finished = time.perf_counter()
    meta["timings"]["postprocess_s"] = finished - post
    meta["deadline_exceeded"] |= finished >= deadline
    if status != "error" and meta["deadline_exceeded"]:
        result = replace(result, status="timeout")
    return replace(result, wall_time_s=finished - started)
