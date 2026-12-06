"""Shared CLI controls and quantum allocation presentation."""

from argparse import BooleanOptionalAction

from .qaoa import QaoaConfig


def qaoa_defaults_description():
    config = QaoaConfig()
    return (
        f"Quantum defaults: {config.simulator_device} simulation, "
        f"{config.max_active_qubits} active qubits, "
        f"{config.max_memory_mb} MiB Aer memory, {config.threads} threads. "
    )


def add_qaoa_arguments(parser):
    defaults = QaoaConfig()
    for flag, description in (
        ("depth", "Positive number of QAOA layers."),
        (
            "iterations",
            "Positive SPSA iterations; two probes per iteration plus final objective.",
        ),
        (
            "shots",
            "Positive shots per objective evaluation, including noisy trajectories.",
        ),
        (
            "final-shots",
            "Positive shots in the separate final measurement batch.",
        ),
    ):
        parser.add_argument(
            "--qaoa-" + flag,
            type=int,
            default=getattr(defaults, flag.replace("-", "_")),
            help=description,
        )
    for field, description in (
        ("optimization_level", "Compilation effort, 0–3; exact synthesis."),
        ("threads", "Positive maximum CPU/OpenMP threads."),
        (
            "parallel_shots",
            "Maximum concurrent shots, <= threads; omitted uses the profile cap.",
        ),
        ("fusion_max_qubit", "Maximum fused gate width, 2–5."),
    ):
        parser.add_argument(
            "--qaoa-" + field.replace("_", "-"),
            type=int,
            default=getattr(defaults, field),
            help=description,
        )
    parser.add_argument(
        "--qaoa-simulator-device",
        choices=("CPU", "GPU"),
        default=defaults.simulator_device,
        help="Execution device; no automatic fallback.",
    )
    for flag, field, description in (
        (
            "shot-branching",
            "shot_branching_enable",
            "Share states across noisy trajectories.",
        ),
        (
            "shot-branching-sampling",
            "shot_branching_sampling_enable",
            "Sample terminal measurements; requires branching.",
        ),
        (
            "gpu-batched-shots",
            "gpu_batched_shots",
            "Batch shots on GPU; requires branching disabled.",
        ),
    ):
        parser.add_argument(
            "--qaoa-" + flag,
            dest="qaoa_" + field,
            action=BooleanOptionalAction,
            default=getattr(defaults, field),
            help=description,
        )


def qaoa_config(args):
    return QaoaConfig(
        depth=args.qaoa_depth,
        iterations=args.qaoa_iterations,
        shots=args.qaoa_shots,
        final_shots=args.qaoa_final_shots,
        time_limit_s=args.time_limit if args.time_limit is not None else 300.0,
        **{
            name: getattr(args, "qaoa_" + name)
            for name in (
                "optimization_level",
                "simulator_device",
                "threads",
                "parallel_shots",
                "shot_branching_enable",
                "shot_branching_sampling_enable",
                "fusion_max_qubit",
                "gpu_batched_shots",
            )
        },
    )


def print_qaoa(result, budget, data=None):
    raw = result["metadata"]["qaoa"]
    print("Method: QAOA")
    print(f"Backend: {raw['backend']}; device: {raw['device']}")
    print(f"Status: {result['status']}")
    print(f"Allocation variables: {raw['allocation_variables']}")
    print(f"QUBO variables: {raw['qubo_variables']}")
    print(f"Penalty: {raw['penalty']}")
    config = result["metadata"]["config"]["requested"]["qaoa"]
    print(f"Quantum settings: {config}; seed: {raw['seed']}")
    print(f"Sample source: {raw['sample_source']}; shots: {raw['actual_shots']}")
    print(f"Feasibility rate: {raw['feasibility_rate']}")
    print(f"Method wall time: {result['wall_time_s']:.6f} seconds")
    print(f"Stage timings: {result['metadata']['timings']}")
    execution = raw.get("execution", {})
    print(f"Simulator device: {execution.get('simulator_device')}")
    print(f"Resolved execution settings: {execution.get('execution_options', {})}")
    print(f"Actual Aer execution: {execution.get('aer_execution', {})}")
    print(
        f"Quantum execution: active qubits={execution.get('active_qubits')}; "
        f"simulation qubits={execution.get('simulation_qubits')}; "
        f"objective evaluations={execution.get('objective_evaluations')}; "
        f"completed shots={execution.get('shots_completed')}"
    )
    print(f"Quantum stage timings: {execution.get('timings', {})}")
    print(f"QUBO energy: {raw['energy']}")
    print(f"Feasible allocation: {result['feasible']}")
    if raw["raw_bits"] is None:
        print("No QAOA candidate available")
        return
    print("\nAllocation")
    for i, selected in enumerate(raw["selected_options_by_group"]):
        suffix = ""
        if i in raw["invalid_groups"]:
            suffix = "; INVALID: expected exactly one choice"
        elif selected == [0]:
            suffix = "; skipped"
        if data is None:
            print(f"  Group {i}: selected {selected}{suffix}")
            continue
        options = ((0, 0),) + data.items[i]
        profit = sum(options[j][0] for j in selected)
        cost = sum(options[j][1] for j in selected)
        print(f"  Group {i}: selected {selected}; cost={cost}; profit={profit}{suffix}")
        for j in selected:
            p, c = options[j]
            print(f"    Group {i} option {j}: profit={p}; cost={c}")
    print(f"\nRaw selected cost: {raw['raw_total_cost']}/{budget}")
    print(f"Raw selected profit: {raw['raw_profit']}")
    if not result["feasible"]:
        print("INFEASIBLE: raw totals do not describe a valid allocation")
