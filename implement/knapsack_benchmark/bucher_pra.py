"""Evaluate the Bucher PRA IF-QAOA demo on a common 0–1 knapsack instance."""

import math


def run(problem, options):
    if not isinstance(options, dict):
        raise ValueError("Bucher PRA options must be a JSON object")
    unknown = options.keys() - {"depth", "maxiter", "qpe_ancillae", "shift"}
    if unknown:
        raise ValueError(f"Unknown Bucher PRA options: {', '.join(sorted(unknown))}")

    depth = options.get("depth", 1)
    maxiter = options.get("maxiter", 100)
    counts = options.get("qpe_ancillae", [4])
    shift = options.get("shift", 0.6)
    if type(depth) is not int or depth < 0:
        raise ValueError("Bucher PRA depth must be a nonnegative integer")
    if type(maxiter) is not int or not 1 <= maxiter < 2**31:
        raise ValueError("Bucher PRA maxiter must be a positive C int")
    # The original interpolator constructs a dense grid with 2**(count + 4)
    # samples. Keep that workspace at or below 2**20 samples.
    if not isinstance(counts, list) or any(type(count) is not int or not 1 <= count <= 16 for count in counts):
        raise ValueError("Bucher PRA qpe_ancillae must be a list of integers from 1 to 16")
    if len(set(counts)) != len(counts):
        raise ValueError("Bucher PRA qpe_ancillae must be distinct")
    if type(shift) not in (int, float) or not math.isfinite(shift):
        raise ValueError("Bucher PRA shift must be finite")
    if len(problem.weights) >= 31:
        raise ValueError("Bucher PRA requires fewer than 31 items because FastQAOA uses C int state indices")

    import numpy as np

    from implement.BucherPRA.run_demo import DEPTHS, Knapsack, evaluate, get_indicator_interpolator
    from fastqaoa.ctypes.lib import NP_REAL

    exact_integer_limit = 1 << (np.finfo(NP_REAL).nmant + 1)
    if max(sum(problem.weights), sum(problem.values), problem.capacity) > exact_integer_limit:
        raise ValueError("Bucher PRA instance exceeds FastQAOA's exact integer range")
    instance = Knapsack(
        id=-1,
        n_qubits=len(problem.weights),
        max_capacity=problem.capacity,
        weights=list(problem.weights),
        costs=list(problem.values),
    )
    subdivision = 4
    interpolators = {
        count: get_indicator_interpolator(count, subdiv=subdivision, shift=shift)
        for count in counts
    }
    depths = (*[stage for stage in DEPTHS if stage < depth], depth)
    rows = []
    for row in evaluate(
        instance, interpolators, depths=depths, maxiter=maxiter, include_details=True, last_only=True
    ):
        if row["optimal_value"] != problem.optimal_value:
            raise ValueError("Bucher PRA objective disagrees with the original knapsack optimum")
        count = row["qpe_ancillae"] or None
        rows.append({
            "variant": f"if_qpe_m{count}" if count else "if_exact",
            "p_retained": row["p_post"],
            "p_feasible_given_retained": row["p_feasible_given_post"],
            "p_opt_given_retained": row["p_opt_given_post"],
            "expected_feasible_value_given_retained": row["expected_feasible_value_given_post"],
            "p90_given_retained": row["p90_given_post"],
            "parameters": {
                "depth": depth,
                "optimizer": "native_lbfgs" if depth else None,
                "maxiter_per_stage": maxiter if depth else None,
                "training_depths": list(depths) if depth else [],
                "qpe_ancillae": count,
                "qpe_subdivision": subdivision if count else None,
                "shift": shift if count else None,
            },
            "details": row["details"],
        })
    return rows
