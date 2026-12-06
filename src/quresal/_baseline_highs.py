"""Native selective MILP, adapted from knapsack-hld v1.1.2 highs.py.

Copyright (c) 2026 Jakub Krajniak. MIT; see the bundled third-party notice.
Quresal changes: native validation/certificates, zero caps, shared deadlines.
"""

from __future__ import annotations

import math
import time

import highspy

from ._baseline_types import NativeOutcome, jsonable, selection_totals

_new_highs = highspy.Highs


def _check(status):
    if status == highspy.HighsStatus.kError:
        raise ValueError("HiGHS option, model or run operation failed")


def skip_outcome(n, native=None):
    return NativeOutcome(
        "timeout", (0,) * n, 0, 0, False, False, "all_skip_fallback", native or {}
    )


def solve_native(items, budget, *, deadline, seed):
    """Solve one selective problem; its certificate is local to this call."""
    build_start = time.perf_counter()
    native = {}
    build_s = run_s = 0.0
    try:
        if time.perf_counter() >= deadline:
            return skip_outcome(len(items))
        h = _new_highs()
        for name, value in (
            ("output_flag", False),
            ("presolve", "on"),
            ("threads", 1),
            ("random_seed", seed),
            ("mip_rel_gap", 0.0),
            ("mip_abs_gap", 0.0),
        ):
            _check(h.setOptionValue(name, value))
        _check(h.changeObjectiveSense(highspy.ObjSense.kMaximize))
        indices = []
        costs = []
        for group in items:
            cols = []
            for profit, cost in group:
                col = len(costs)
                _check(h.addCol(float(profit), 0.0, 1.0, 0, [], []))
                costs.append(float(cost))
                cols.append(col)
            indices.append(cols)
        count = len(costs)
        _check(
            h.changeColsIntegrality(
                count, list(range(count)), [highspy.HighsVarType.kInteger] * count
            )
        )
        for cols in indices:
            _check(h.addRow(0.0, 1.0, len(cols), cols, [1.0] * len(cols)))
        _check(h.addRow(0.0, float(budget), count, list(range(count)), costs))
        build_s = time.perf_counter() - build_start
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return skip_outcome(len(items), {"model_build_s": build_s})
        _check(h.setOptionValue("time_limit", remaining))
        run_start = time.perf_counter()
        _check(h.run())
        run_s = time.perf_counter() - run_start
        status = h.getModelStatus()
        info = h.getInfo()
        sol = h.getSolution()
        label = h.modelStatusToString(status)
        native = jsonable(
            dict(
                status=label,
                primal_solution_status=int(info.primal_solution_status),
                solution_valid=bool(sol.value_valid),
                incumbent_available=bool(
                    info.valid
                    and sol.value_valid
                    and int(info.primal_solution_status) == 2
                ),
                objective_value=getattr(info, "objective_function_value", None),
                mip_dual_bound=getattr(info, "mip_dual_bound", None),
                mip_gap=getattr(info, "mip_gap", None),
                native_run_s=run_s,
                model_build_s=build_s,
            )
        )
        if any(
            word in label.lower()
            for word in ("error", "infeasible", "unbounded", "unknown", "not set")
        ):
            raise ValueError(f"HiGHS returned {label}")
        timed_out = (
            status == highspy.HighsModelStatus.kTimeLimit
            or time.perf_counter() >= deadline
        )
        if not native["incumbent_available"]:
            if timed_out:
                outcome = skip_outcome(len(items), native)
                return NativeOutcome(
                    **{**outcome.__dict__, "build_s": build_s, "run_s": run_s}
                )
            raise ValueError("HiGHS returned no valid incumbent")
        values = list(sol.col_value)
        if len(values) != count or any(
            not math.isfinite(v) or min(abs(v), abs(v - 1)) > 1e-6 for v in values
        ):
            raise ValueError("HiGHS incumbent is not a finite binary vector")
        choices = []
        for cols in indices:
            selected = [j + 1 for j, col in enumerate(cols) if round(values[col]) == 1]
            if len(selected) > 1:
                raise ValueError("HiGHS incumbent selects multiple items in a group")
            choices.append(selected[0] if selected else 0)
        choices = tuple(choices)
        profit, cost = selection_totals(items, choices, budget)
        objective = native["objective_value"]
        if objective is None or abs(objective - profit) > 1e-6:
            raise ValueError("HiGHS objective disagrees with recomputed profit")
        bound = native["mip_dual_bound"]
        certified = (
            status == highspy.HighsModelStatus.kOptimal
            and bound is not None
            and abs(bound - profit) <= 1e-6
            and not timed_out
        )
        return NativeOutcome(
            "timeout" if timed_out else "optimal" if certified else "feasible",
            choices,
            profit,
            cost,
            certified,
            True,
            "solver",
            native,
            build_s,
            run_s,
        )
    except (ValueError, TypeError, IndexError, RuntimeError, OverflowError) as exc:
        return NativeOutcome(
            "error",
            None,
            None,
            None,
            False,
            False,
            None,
            native,
            build_s,
            run_s,
            str(exc),
        )
