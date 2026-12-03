"""Run a Selective-MCKP or legacy RAM-allocation dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from qiskit_addon_opt_mapper.solvers import ScipyMilpSolver  # noqa: E402

from quresal.model import build_allocation_model, load_data  # noqa: E402
from quresal.qubo import build_qubo, interpret_allocation, solve_qubo  # noqa: E402
from quresal.selective_mckp import (  # noqa: E402
    SelectiveMckpModel,
    build_selective_mckp_model,
    load_selective_mckp_data,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a Selective-MCKP or RAM-allocation QUBO."
    )
    parser.add_argument("dataset", type=Path, help="Path to a JSON allocation dataset.")
    args = parser.parse_args()

    raw = json.loads(args.dataset.read_text())
    if not isinstance(raw, dict):
        parser.error("instance must be a JSON object")
    if any(field in raw for field in ("N", "M", "B", "items")):
        if "workloads" in raw:
            parser.error(
                "ambiguous instance: Selective-MCKP fields and workloads are mixed"
            )
        try:
            data = load_selective_mckp_data(args.dataset)
        except ValueError as exc:
            parser.error(str(exc))
        _run_selective_mckp(args.dataset, build_selective_mckp_model(data))
    else:
        _run_legacy(args.dataset)


def _run_selective_mckp(dataset: Path, model: SelectiveMckpModel) -> None:
    data = model.data
    penalty = 1 + sum(profit for group in data.items for profit, _ in group)
    qubo = build_qubo(model, penalty=penalty)
    result = solve_qubo(qubo, reads=256, sweeps=2000, seed=7)
    bits = interpret_allocation(qubo, result)
    feasible, _, _ = model.problem.get_feasibility_info(bits)

    print(f"Dataset: {dataset}")
    print("Method: simulated annealing")
    print(f"Groups: {data.N}")
    print(f"Original options per group: {data.M}")
    print(f"Budget: {data.B}")
    print(f"Allocation variables: {model.problem.get_num_vars()}")
    print(f"QUBO variables: {qubo.number_of_variables}")
    print(f"Penalty: {penalty}")
    print(f"QUBO energy: {result.energy:.1f}")
    print(f"Feasible allocation: {feasible}")
    print("\nAllocation")
    total_cost = total_profit = 0
    for i, names in enumerate(model.variables_by_group):
        options = ((0, 0),) + data.items[i]
        selected = [
            j
            for j, name in enumerate(names)
            if bits[model.problem.variables_index[name]] == 1
        ]
        profit = sum(options[j][0] for j in selected)
        cost = sum(options[j][1] for j in selected)
        total_profit += profit
        total_cost += cost
        status = ""
        if len(selected) != 1:
            status = "; INVALID: expected exactly one choice"
        elif selected == [0]:
            status = "; skipped"
        print(f"  Group {i}: selected {selected}; cost={cost}; profit={profit}{status}")
        for j in selected:
            option_profit, option_cost = options[j]
            print(
                f"    Group {i} option {j}: profit={option_profit}; cost={option_cost}"
            )

    print(f"\nRaw selected cost: {total_cost}/{data.B}")
    print(f"Raw selected profit: {total_profit}")
    if not feasible:
        print("INFEASIBLE: raw totals do not describe a valid allocation")


def _run_legacy(dataset: Path) -> None:
    model = build_allocation_model(load_data(dataset))
    qubo = build_qubo(model)
    qubo_result = solve_qubo(qubo)
    allocation_bits = interpret_allocation(qubo, qubo_result)
    feasible, _, _ = model.problem.get_feasibility_info(allocation_bits)
    reference = ScipyMilpSolver().solve(model.problem)

    utility = model.problem.objective.evaluate(allocation_bits)
    capacity_used = 0
    print(f"Dataset: {model.data.name}")
    print(f"QUBO variables: {qubo.number_of_variables}")
    print(f"QUBO energy: {qubo_result.energy:.1f}")
    print(f"Feasible allocation: {feasible}")
    print("\nAllocation")
    for workload, variable_names in zip(
        model.data.workloads, model.variables_by_workload, strict=True
    ):
        selected_gb = sum(
            allocation_bits[model.problem.variables_index[variable_name]]
            for variable_name in variable_names
        )
        allocated_gb = workload.minimum_ram_gb + selected_gb
        capacity_used += allocated_gb
        print(f"  {workload.name:10} {allocated_gb:2d} GB")

    print(f"\nRAM used: {capacity_used}/{model.data.capacity_gb} GB")
    print(f"QUBO utility: {utility:.1f}")
    print(f"Classical optimum: {reference.fval:.1f}")


if __name__ == "__main__":
    main()
