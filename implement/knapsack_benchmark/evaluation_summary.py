"""Aggregate SKP and MCKP evaluations under the same scoring convention."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path

from ..mckp_benchmark.__main__ import MCKP, write_csv
from ..mckp_benchmark.classical import solve_cp_sat


ATTEMPTS = 1024
TOLERANCE = 1e-9
SKP_VARIANTS = {
    ("heuvel", "slackless_uniform"): "heuvel_slackless",
    ("bucher_pra", "if_exact"): "bucher_pra_if_exact",
    ("bucher_pra", "if_qpe_m4"): "bucher_pra_if_qpe_m4",
    ("bucher_qce", "if_xy"): "bucher_qce_if_xy",
    ("mohseni", "product_warm_start"): "mohseni_copula",
    ("mohseni", "copula_theta_neg1"): "mohseni_copula",
    ("christiansen", "qtg_aam"): "christiansen_qtg",
}


def optional_mean(values):
    present = [value for value in values if value is not None]
    return statistics.mean(present) if present else None


@dataclass(frozen=True)
class SamplingScores:
    p_feasible: float
    r: float | None
    p90: float
    p_opt: float
    training_evaluations: int | None

    def __post_init__(self) -> None:
        p = self.p_feasible
        if (
            not all(math.isfinite(x) for x in (p, self.p90, self.p_opt))
            or not 0 <= self.p_opt <= self.p90 + TOLERANCE
            or not 0 <= self.p90 <= p + TOLERANCE
            or not 0 <= p <= 1 + TOLERANCE
        ):
            raise ValueError(f"Inconsistent sampling probabilities: {self}")
        guaranteed = self.p_opt + 0.9 * (self.p90 - self.p_opt)
        if self.r is not None and not guaranteed - TOLERANCE <= self.r <= p + TOLERANCE:
            raise ValueError(f"Inconsistent expected value ratio: {self}")

    @property
    def r_feasible(self) -> float | None:
        return self.r / self.p_feasible if self.p_feasible and self.r is not None else None

    @property
    def p_hit(self) -> float:
        if self.p_opt >= 1:
            return 1.0
        return -math.expm1(ATTEMPTS * math.log1p(-self.p_opt))


@dataclass(frozen=True)
class ClassicalScores:
    feasible: bool
    optimal: bool
    gap_pct: float | None
    solve_seconds: float


def uniform_scores(instance: dict, optimum: int) -> dict[str, SamplingScores]:
    """Enumerate original decisions to obtain the two uniform reference scores."""
    items = list(zip(instance["weights"], instance["values"], strict=True))
    feasible_values = []
    for bits in product((0, 1), repeat=len(items)):
        chosen = [item for bit, item in zip(bits, items, strict=True) if bit]
        if sum(weight for weight, _ in chosen) <= instance["capacity"]:
            feasible_values.append(sum(value for _, value in chosen))
    if max(feasible_values) != optimum:
        raise ValueError(f"SKP enumeration disagrees with verified optimum for {instance['id']}")
    p90_count = sum(10 * value >= 9 * optimum for value in feasible_values)
    opt_count = feasible_values.count(optimum)
    total_value = sum(feasible_values)
    return {
        method: SamplingScores(
            len(feasible_values) / count,
            total_value / count / optimum if optimum else None,
            p90_count / count,
            opt_count / count,
            0,
        )
        for method, count in (("uniform_bits", 2 ** len(items)), ("uniform_feasible", len(feasible_values)))
    }


def skp_reference_solvers(instance: dict) -> dict[str, ClassicalScores]:
    """Check the native optimum independently and time the very-greedy reference."""
    items = list(zip(instance["weights"], instance["values"], strict=True))
    groups = tuple(((0, 0), item) for item in items)
    problem = MCKP(instance["id"], groups, instance["capacity"])
    exact = solve_cp_sat(problem)
    optimum = instance["optimal_value"]
    if exact["details"]["original_objective_value"] != optimum:
        raise ValueError(f"CP-SAT disagrees with SKP DP for {instance['id']}")

    start = time.perf_counter()
    ordered = sorted(
        items,
        key=lambda item: (item[0] == 0, Fraction(item[1], item[0]) if item[0] else item[1]),
        reverse=True,
    )
    load = value = 0
    for weight, profit in ordered:
        if load + weight <= instance["capacity"]:
            load += weight
            value += profit
    solve_seconds = time.perf_counter() - start
    return {
        "cp_sat": ClassicalScores(True, True, 0.0, exact["solve_seconds"]),
        "very_greedy": ClassicalScores(
            True, value == optimum, 100 * (optimum - value) / optimum if optimum else 0.0, solve_seconds,
        ),
    }


def collect_score(buckets: dict, key: tuple, instance_id: str, score) -> None:
    bucket = buckets[key]
    if instance_id in bucket:
        raise ValueError(f"Duplicate score for {instance_id}: {key}")
    bucket[instance_id] = score


def add_skp(report: dict, sampling: dict, classical: dict, cohorts: dict) -> None:
    instances = {row["id"]: row for row in report["instances"]}
    for instance_id, instance in instances.items():
        cohort = "balanced" if instance_id.startswith("skp-") else "anchors"
        cohort_key = ("SKP", cohort)
        cohorts[cohort_key].add(instance_id)
        for method, score in uniform_scores(instance, instance["optimal_value"]).items():
            collect_score(sampling, (*cohort_key, method, 0), instance_id, score)
        for method, score in skp_reference_solvers(instance).items():
            collect_score(classical, (*cohort_key, method), instance_id, score)

    for row in report["results"]:
        instance_id = row["instance_id"]
        cohort_key = ("SKP", "balanced" if instance_id.startswith("skp-") else "anchors")
        if row["optimal_value"] != instances[instance_id]["optimal_value"]:
            raise ValueError(f"Inconsistent SKP optimum for {instance_id}")
        if row["solver_type"] == "classical":
            method = row["method"] if row["method"] != "krajniak" else row["variant"]
            score = ClassicalScores(
                bool(row["is_feasible"]), bool(row["is_optimal"]), row["gap_pct"], row["solve_seconds"]
            )
            collect_score(classical, (*cohort_key, method), instance_id, score)
            continue

        score = SamplingScores(
            row["p_feasible"], row["expected_value_ratio_per_attempt"], row["p90_per_attempt"],
            row["p_opt_per_attempt"], row["training_evaluations"],
        )
        method = SKP_VARIANTS.get((row["method"], row["variant"]))
        if row["method"] == "bucher_qce" and not row["run_id"].startswith("qce-mckp-p"):
            continue
        if row["depth"] in (0, 1) and method:
            collect_score(sampling, (*cohort_key, method, row["depth"]), instance_id, score)


def add_mckp(report: dict, sampling: dict, classical: dict, cohorts: dict) -> None:
    instances = {row["id"]: len(row["groups"]) for row in report["instances"]}
    for instance_id, group_count in instances.items():
        cohorts["MCKP", "all"].add(instance_id)
        cohorts["MCKP", f"groups_{group_count}"].add(instance_id)

    for row in report["results"]:
        method, instance_id = row["method"], row["instance_id"]
        group_count = instances[instance_id]
        if row["group_count"] != group_count:
            raise ValueError(f"Inconsistent MCKP group count for {instance_id}")
        if row["solver_type"] == "classical":
            score = ClassicalScores(
                row["best_cost"] <= row["capacity"], row["reached_optimum"], row["best_gap_pct"], row["solve_seconds"]
            )
            for cohort in ("all", f"groups_{group_count}"):
                collect_score(classical, ("MCKP", cohort, method), instance_id, score)
            continue

        profit, optimum, p_feasible = row["expected_feasible_profit"], row["optimal_value"], row["p_feasible"]
        ratio = p_feasible * profit / optimum if optimum and profit is not None else None
        if optimum and p_feasible == 0:
            ratio = 0.0
        score = SamplingScores(p_feasible, ratio, row["p_90"], row["p_opt_per_attempt"], row["objective_evaluations"])
        for cohort in ("all", f"groups_{group_count}"):
            collect_score(sampling, ("MCKP", cohort, method, row["depth"]), instance_id, score)


def summarize(output_dir: Path) -> None:
    sampling, classical, cohorts = defaultdict(dict), defaultdict(dict), defaultdict(set)
    for problem, collect in (("skp", add_skp), ("mckp", add_mckp)):
        report = json.loads((output_dir / problem / "results.json").read_text(encoding="utf-8"))
        collect(report, sampling, classical, cohorts)
    for key, values in [*sampling.items(), *classical.items()]:
        if set(values) != cohorts[key[:2]]:
            raise ValueError(f"Incomplete instance coverage for {key}")

    comparison_rows = []
    for (problem, cohort, method, depth), scores in sorted(sampling.items()):
        values = list(scores.values())
        comparison_rows.append({
            "problem": problem, "cohort": cohort, "method": method, "depth": depth, "instances": len(values),
            "mean_p_feasible": statistics.mean(x.p_feasible for x in values),
            "mean_r": optional_mean(x.r for x in values),
            "mean_r_feasible": optional_mean(x.r_feasible for x in values),
            "mean_p90": statistics.mean(x.p90 for x in values),
            "mean_p_opt": statistics.mean(x.p_opt for x in values),
            f"mean_p_hit_by_{ATTEMPTS}": statistics.mean(x.p_hit for x in values),
            "mean_training_evaluations": optional_mean(x.training_evaluations for x in values),
        })
    classical_rows = []
    for (problem, cohort, method), scores in sorted(classical.items()):
        values = list(scores.values())
        classical_rows.append({
            "problem": problem, "cohort": cohort, "method": method, "instances": len(values),
            "instances_feasible": sum(x.feasible for x in values),
            "instances_optimal": sum(x.optimal for x in values),
            "mean_gap_pct": optional_mean(x.gap_pct for x in values),
            "median_solve_seconds": statistics.median(x.solve_seconds for x in values),
        })
    write_csv(output_dir / "comparison.csv", comparison_rows)
    write_csv(output_dir / "classical.csv", classical_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="evaluation directory containing skp/results.json and mckp/results.json")
    args = parser.parse_args()
    summarize(args.output_dir)


if __name__ == "__main__":
    main()
