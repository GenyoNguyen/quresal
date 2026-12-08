from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .qtg import Knapsack, evaluate, make_qtg, optimize


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate QTG-based AAM-QAOA for 0–1 knapsack.")
    parser.add_argument("--instance", type=Path, default=Path(__file__).with_name("example.json"))
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--bias", type=int, default=2, help="weight of the very-greedy branch preference")
    parser.add_argument("--grid", type=int, default=24, help="points per angle in each layer's 2D grid")
    parser.add_argument("--eval-budget", type=int, default=1_000, help="maximum evaluations per Powell call")
    parser.add_argument("--restarts", type=int, default=0, help="extra random Powell starts per layer")
    parser.add_argument("--seed", type=int, default=7, help="seed for extra starts")
    parser.add_argument("--max-states", type=int, default=262_144)
    parser.add_argument("--uniform-feasible", action="store_true", help="use the Grover uniform-feasible control")
    parser.add_argument("--json", action="store_true", help="write metrics and angles as JSON")
    args = parser.parse_args()

    try:
        data = json.loads(args.instance.read_text(encoding="utf-8"))
        problem = Knapsack(data["weights"], data["values"], data["capacity"])
        support = make_qtg(problem, args.bias, uniform_feasible=args.uniform_feasible, max_states=args.max_states)
        fit = optimize(support, args.depth, grid=args.grid, eval_budget=args.eval_budget,
                       restarts=args.restarts, seed=args.seed)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    initial = evaluate(support, support.initial)
    settings = {
        "initialization": "uniform-feasible" if args.uniform_feasible else "qtg",
        "bias": None if args.uniform_feasible else args.bias,
        "depth": args.depth,
        "grid": args.grid,
        "eval_budget": args.eval_budget,
        "restarts": args.restarts,
        "seed": args.seed,
    }
    if args.json:
        result = {
            "items": len(problem.weights),
            "capacity": problem.capacity,
            "support_size": len(support.masks),
            "greedy_value": support.greedy_value,
            "optimum": support.optimum,
            "settings": settings,
            "initial": asdict(initial),
            "optimized": asdict(fit.metrics),
            "grid_evaluations": fit.grid_evaluations,
            "optimizer_evaluations": fit.optimizer_evaluations,
            "angles_gamma_beta": fit.angles.tolist(),
        }
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    print(f"{len(problem.weights)} items | capacity {problem.capacity} | {len(support.masks)} feasible states")
    print(f"Exact optimum {support.optimum} | very greedy {support.greedy_value}")
    print(f"{settings['initialization']} | p={args.depth} | grid={args.grid} | extra starts/layer={args.restarts}")
    print(f"{'State':<14} {'P(feasible)':>12} {'P(optimal)':>12} {'E[value]':>12} {'E[value]/opt':>14} {'P(>VG)':>11}")
    for label, metrics in (("Initial", initial), ("Optimized", fit.metrics)):
        print(f"{label:<14} {metrics.p_feasible:12.6f} {metrics.p_optimal:12.6f} {metrics.expected_value:12.6f} "
              f"{metrics.approximation_ratio:14.6f} {metrics.p_beat_greedy:11.6f}")
    print(f"Objective evaluations | grid {fit.grid_evaluations} | Powell {fit.optimizer_evaluations}")


if __name__ == "__main__":
    main()
