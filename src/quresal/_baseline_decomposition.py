"""Balanced partitioning adapted from knapsack-hld v1.1.2.

Copyright (c) 2026 Jakub Krajniak. MIT; see the bundled third-party notice.
Quresal changes: zero budgets, strict accounting, result/status normalization.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

from ._baseline_highs import skip_outcome, solve_native
from ._baseline_types import NativeOutcome, selection_totals


def split_classes(n, k):
    base, extra = divmod(n, k)
    start = 0
    batches = []
    for i in range(k):
        size = base + (i < extra)
        batches.append(list(range(start, start + size)))
        start += size
    return batches


def solve_decomposition(data, method, config, deadline, meta):
    k = min(config.partitions, data.N)
    batches = split_classes(data.N, k)
    caps = [data.B // k] * k
    if time.perf_counter() >= deadline:
        return skip_outcome(data.N)
    if method == "hld":
        try:
            caps = hld_budgets(data, batches, config, meta, deadline)
        except TimeoutError:
            return skip_outcome(data.N)
    if any(type(cap) is not int or cap < 0 for cap in caps) or sum(caps) > data.B:
        raise ValueError("invalid batch budgets")
    phase3 = time.perf_counter()

    def run_batch(b):
        indices, cap = batches[b], caps[b]
        if time.perf_counter() >= deadline:
            return skip_outcome(len(indices))
        items = tuple(data.items[i] for i in indices)
        return solve_native(items, cap, deadline=deadline, seed=config.solver_seed)

    jobs = min(config.batch_jobs, k)
    if jobs > 1:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            outcomes = list(pool.map(run_batch, range(k)))
    else:
        outcomes = [run_batch(b) for b in range(k)]
    meta["timings"]["phase3_s"] = time.perf_counter() - phase3
    for b, (indices, cap, result) in enumerate(
        zip(batches, caps, outcomes, strict=True)
    ):
        meta["batches"].append(
            dict(
                batch=b,
                class_indices=indices,
                B_k=cap,
                choices=result.choices,
                profit=result.profit,
                cost=result.total_cost,
                status=result.status,
                certified=result.certified,
                has_incumbent=result.has_incumbent,
                solution_source=result.source,
                native=result.native,
                model_build_s=result.build_s,
                native_run_s=result.run_s,
                error=result.error,
            )
        )
    meta["partition_subproblems_optimal"] = all(r.certified for r in outcomes)
    errors = [r.error for r in outcomes if r.status == "error"]
    if errors:
        return NativeOutcome(
            "error", None, None, None, False, False, None, error="; ".join(errors)
        )
    choices = [0] * data.N
    for indices, cap, result in zip(batches, caps, outcomes, strict=True):
        local = tuple(data.items[i] for i in indices)
        if selection_totals(local, result.choices, cap) != (
            result.profit,
            result.total_cost,
        ):
            raise ValueError("batch totals disagree with selections")
        for i, choice in zip(indices, result.choices, strict=True):
            choices[i] = choice
    choices = tuple(choices)
    profit, cost = selection_totals(data.items, choices, data.B)
    timeout = (
        any(r.status == "timeout" for r in outcomes) or time.perf_counter() >= deadline
    )
    fallbacks = [r.source != "solver" for r in outcomes]
    source = (
        "all_skip_fallback"
        if all(fallbacks)
        else "mixed_fallback"
        if any(fallbacks)
        else "solver"
    )
    return NativeOutcome(
        "timeout" if timeout else "feasible",
        choices,
        profit,
        cost,
        False,
        any(r.has_incumbent for r in outcomes),
        source,
    )


def lagrangian_cost(group, lam):
    best_value = 0.0
    best_cost = 0
    for profit, cost in group:
        value = float(profit) - lam * float(cost)
        if value > best_value:
            best_value = value
            best_cost = cost
    return best_cost


def hld_budgets(data, batches, config, meta, deadline):
    """Released phase-1 search and mixed allocation, with safe budget floors."""
    phase1 = time.perf_counter()
    sufficient = max(
        [1] + [(p + c - 1) // c for group in data.items for p, c in group if c > 0]
    )
    upper = float(
        sufficient if config.hld_lambda_max is None else config.hld_lambda_max
    )
    lo, hi = 0.0, upper
    trajectory = []
    meta["hld"] = dict(trajectory=trajectory, incomplete_phase="phase1")
    for iteration in range(config.hld_iterations):
        if time.perf_counter() >= deadline:
            meta["timings"]["phase1_s"] = time.perf_counter() - phase1
            raise TimeoutError("phase1 deadline")
        mid = (lo + hi) / 2
        total_cost = sum(lagrangian_cost(group, mid) for group in data.items)
        trajectory.append(
            dict(
                iter=iteration,
                lambda_lo=lo,
                lambda_mid=mid,
                lambda_hi=hi,
                total_cost=total_cost,
            )
        )
        if total_cost > data.B:
            lo = mid
        else:
            hi = mid
    meta["timings"]["phase1_s"] = time.perf_counter() - phase1
    phase2 = time.perf_counter()
    meta["hld"]["incomplete_phase"] = "phase2"
    estimated = []
    for indices in batches:
        if time.perf_counter() >= deadline:
            meta["timings"]["phase2_s"] = time.perf_counter() - phase2
            raise TimeoutError("phase2 deadline")
        estimated.append(sum(lagrangian_cost(data.items[i], hi) for i in indices))
    total = sum(estimated)
    k = len(batches)
    alpha = Fraction(str(config.hld_alpha))
    if k == 1:
        caps = [data.B]
    elif total == 0:
        caps = [data.B // k] * k
    else:
        caps = [
            int(data.B * (1 - alpha) / k + data.B * alpha * c / total)
            for c in estimated
        ]
    meta["hld"] = dict(
        lambda_est=hi,
        lambda_max=upper,
        trajectory=trajectory,
        estimated_costs=estimated,
        fallback_equal_split=total == 0,
        bracket_sufficient=upper >= sufficient,
        lambda_at_upper=hi == upper,
    )
    meta["timings"]["phase2_s"] = time.perf_counter() - phase2
    return caps
