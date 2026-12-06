"""Classical baselines for validated Selective-MCKP instances."""

import time
from dataclasses import asdict, replace

from ._baseline_types import (  # noqa: F401
    METHODS,
    BaselineComparison,
    BaselineConfig,
    BaselineResult,
    NativeOutcome,
    result_metadata,
    validate_baseline_result,
    validate_data,
)
from .selective_mckp import SelectiveMckpData

__all__ = [
    "BaselineConfig",
    "BaselineResult",
    "BaselineComparison",
    "solve_baseline",
    "compare_baselines",
    "validate_baseline_result",
]


def solve_baseline(
    data: SelectiveMckpData, method: str, *, config: BaselineConfig | None = None
) -> BaselineResult:
    started = time.perf_counter()
    config = BaselineConfig() if config is None else config
    if not isinstance(config, BaselineConfig):
        raise ValueError("config must be BaselineConfig")
    validate_data(data)
    if method not in METHODS:
        raise ValueError("unknown method")
    validated = time.perf_counter()
    if method == "qaoa":
        from ._baseline_qaoa import solve_qaoa_baseline

        return solve_qaoa_baseline(data, config, started=started, validated=validated)
    from ._baseline_highs import solve_native

    meta = result_metadata(data, config)
    meta["timings"]["validation_s"] = validated - started
    meta["timings"]["preparation_s"] = time.perf_counter() - started
    all_deviations = list(meta["source"]["deviations"])
    meta["source"]["applied_deviations"] = [
        d
        for d in all_deviations
        if method == "hld" or d != "DEV-4" and (method != "highs" or d != "DEV-2")
    ]
    try:
        if method == "highs":
            outcome = solve_native(
                data.items,
                data.B,
                deadline=started + config.time_limit_s,
                seed=config.solver_seed,
            )
        else:
            from ._baseline_decomposition import solve_decomposition

            outcome = solve_decomposition(
                data, method, config, started + config.time_limit_s, meta
            )
    except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
        outcome = NativeOutcome(
            "error", None, None, None, False, False, None, error=str(exc)
        )
    postprocessing = time.perf_counter()
    meta["native"] = outcome.native if method == "highs" else None
    if method == "highs":
        meta["timings"].update(
            model_build_s=outcome.build_s, native_run_s=outcome.run_s
        )
    else:
        meta["timings"].update(
            batch_model_build_sum_s=sum(b["model_build_s"] for b in meta["batches"]),
            batch_native_run_sum_s=sum(b["native_run_s"] for b in meta["batches"]),
        )
    meta["error"] = outcome.error
    meta["deadline_exceeded"] = time.perf_counter() >= started + config.time_limit_s
    if meta["deadline_exceeded"] and outcome.status != "error":
        outcome = replace(outcome, status="timeout", certified=False)
    result = BaselineResult(
        method,
        outcome.status,
        outcome.choices,
        outcome.profit,
        outcome.total_cost,
        outcome.status != "error",
        outcome.certified,
        outcome.source,
        time.perf_counter() - started,
        meta,
    )
    validate_baseline_result(data, result)
    finished = time.perf_counter()
    meta["timings"]["postprocess_s"] = finished - postprocessing
    meta["deadline_exceeded"] = finished >= started + config.time_limit_s
    if meta["deadline_exceeded"] and result.status != "error":
        result = replace(result, status="timeout", proven_optimal=False)
    return replace(result, wall_time_s=finished - started)


def _summarize(data, config, results):
    by_method = {}
    for result in results:
        validate_baseline_result(data, result)
        by_method[result.method] = result
    reference = by_method.get("highs")
    optimum = reference.profit if reference and reference.proven_optimal else None
    metrics = {}
    for result in results:
        absolute = percent = None
        reason = "no_certified_reference" if optimum is None else "invalid_candidate"
        if optimum is not None and result.feasible:
            absolute = optimum - result.profit
            if absolute < 0:
                raise ValueError(
                    f"{result.method} profit exceeds certified global optimum"
                )
            percent = 100 * absolute / optimum if optimum > 0 else None
            reason = None if optimum > 0 else "zero_reference"
        metrics[result.method] = dict(
            resource_utilization=result.total_cost / data.B
            if result.feasible
            else None,
            gap_absolute=absolute,
            gap_percent=percent,
            gap_reason=reason,
        )
    quantum = by_method.get("qaoa")
    if quantum:
        raw = quantum.metadata["qaoa"]
        shots = raw.get("actual_shots", 0)
        success = None
        reason = "no_samples" if not shots else "no_certified_reference"
        if shots and optimum is not None:
            success = (
                sum(
                    s["count"]
                    for s in raw["samples"]
                    if s["feasible"] and s["raw_profit"] == optimum
                )
                / shots
            )
            reason = None
        metrics["qaoa"].update(
            feasibility_rate=raw.get("feasibility_rate"),
            sample_optimal_success_rate=success,
            sample_rate_denominator=shots,
            sample_source=raw.get("sample_source"),
            sample_success_reason=reason,
        )
    po, hld = by_method.get("partition_optimal"), by_method.get("hld")
    gain = dict(gain_absolute=None, gain_percent=None, reason="unavailable_pair")
    if po and hld and po.feasible and hld.feasible:
        difference = hld.profit - po.profit
        gain = dict(
            gain_absolute=difference,
            gain_percent=100 * difference / po.profit if po.profit > 0 else None,
            reason=None if po.profit > 0 else "zero_partition_profit",
        )
    k = min(config.partitions, data.N)
    effective = dict(
        requested=asdict(config),
        effective_partitions=k,
        effective_batch_jobs=min(config.batch_jobs, k),
        native_threads=1,
        mip_rel_gap=0.0,
        mip_abs_gap=0.0,
    )
    return BaselineComparison(effective, tuple(results), metrics, gain)


def compare_baselines(
    data: SelectiveMckpData, *, config: BaselineConfig | None = None
) -> BaselineComparison:
    config = BaselineConfig() if config is None else config
    if not isinstance(config, BaselineConfig):
        raise ValueError("config must be BaselineConfig")
    validate_data(data)
    results = []
    for method in METHODS:
        result = solve_baseline(data, method, config=config)
        if result.method != method:
            raise ValueError("returned method does not match requested method")
        results.append(result)
    return _summarize(data, config, results)
