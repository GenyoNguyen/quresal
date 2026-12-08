"""Read a binary linear program with disjoint one-hot groups and budgets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import highspy
import numpy as np


@dataclass(frozen=True)
class Instance:
    names: tuple[str, ...]
    objective: np.ndarray
    offset: float
    groups: tuple[tuple[int, ...], ...]
    free_bits: tuple[int, ...]
    coefficients: np.ndarray
    bounds: np.ndarray


def load_lp(path: Path) -> Instance:
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    if highs.readModel(str(path)) != highspy.HighsStatus.kOk:
        raise ValueError(f"Could not read LP: {path}")
    highs.ensureRowwise()
    model = highs.getModel()
    lp = model.lp_
    n = lp.num_col_
    if model.hessian_.dim_ or n == 0:
        raise ValueError("Expected a nonempty binary LP with a linear objective")
    if (
        len(lp.integrality_) != n
        or any(kind != highspy.HighsVarType.kInteger for kind in lp.integrality_)
        or np.any(np.asarray(lp.col_lower_) != 0)
        or np.any(np.asarray(lp.col_upper_) != 1)
    ):
        raise ValueError("Every variable must have domain {0, 1}")

    matrix = lp.a_matrix_
    groups = []
    grouped = set()
    coefficients = []
    bounds = []
    for row, (low, high) in enumerate(zip(lp.row_lower_, lp.row_upper_, strict=True)):
        start, end = matrix.start_[row:row + 2]
        columns = np.asarray(matrix.index_[start:end], dtype=int)
        values = np.asarray(matrix.value_[start:end])
        if low == high:
            if high != 1 or not columns.size or np.any(values != 1):
                raise ValueError(f"Expected a one-hot equality in {lp.row_names_[row]}")
            if grouped.intersection(columns):
                raise ValueError("One-hot groups must be disjoint")
            groups.append(tuple(sorted(map(int, columns))))
            grouped.update(columns)
            continue

        # A two-sided row is two separate inequalities in Eq. (19).
        dense = np.zeros(n)
        dense[columns] = values
        if np.isfinite(high):
            coefficients.append(dense)
            bounds.append(high)
        if np.isfinite(low):
            coefficients.append(-dense)
            bounds.append(-low)

    coefficients = np.asarray(coefficients, dtype=float).reshape(-1, n)
    bounds = np.asarray(bounds, dtype=float)
    if np.any(coefficients != np.rint(coefficients)) or np.any(bounds != np.rint(bounds)):
        raise ValueError("Use integer budget coefficients and right-hand sides for the IF oracle")
    for vector, bound in zip(coefficients, bounds, strict=True):
        if sum(map(abs, map(int, vector))) + abs(int(bound)) >= 2**53:
            raise ValueError("Integer budget data exceed the exact float64 arithmetic range")
    sense = 1 if lp.sense_ == highspy.ObjSense.kMinimize else -1
    return Instance(
        tuple(lp.col_names_), sense * np.asarray(lp.col_cost_), sense * lp.offset_,
        tuple(groups), tuple(sorted(set(range(n)) - grouped)), coefficients, bounds,
    )
