"""Bounded, serial CPU-reference/GPU QAOA benchmark for spec 006."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SEEDS = (7, 11, 19)
SAMPLE_HASH = "54865813dd763cd0884cec0db3ee0bed3fc5982641878569f194725e8bca8a6f"
REFERENCE = dict(
    simulator_device="CPU",
    optimization_level=1,
    threads=1,
    parallel_shots=1,
    shot_branching_enable=True,
    shot_branching_sampling_enable=False,
    fusion_max_qubit=3,
    gpu_batched_shots=False,
)


def confirmation_schedule():
    return [
        (seed, device)
        for i, seed in enumerate(SEEDS)
        for device in (("CPU", "GPU") if i % 2 == 0 else ("GPU", "CPU"))
    ]


def _execution(trial):
    if trial["kind"] == "probe":
        return trial.get("result", {}).get("execution", {})
    return (
        trial.get("result", {}).get("metadata", {}).get("qaoa", {}).get("execution", {})
    )


def _complete(trial, device):
    result = trial.get("result", {})
    raw = result.get("metadata", {}).get("qaoa", {})
    execution = _execution(trial)
    c = trial["config"]
    return (
        trial["status"] == "completed"
        and result.get("status") in ("feasible", "infeasible")
        and raw.get("sample_source") == "final"
        and raw.get("actual_shots") == 1024
        and execution.get("objective_evaluations") == 51
        and execution.get("shots_completed") == 7552
        and execution.get("noise_ideal") is False
        and execution.get("execution_options", {}).get("precision") == "double"
        and 0 < execution.get("active_qubits", 0) <= 20
        and 0 < execution.get("simulation_qubits", 0) <= 20
        and all(
            execution.get(key, {}).get("device") == device
            and execution[key].get("method") == "statevector"
            for key in ("first_aer_execution", "aer_execution")
        )
        and all(
            c.get(k) == v
            for k, v in dict(
                depth=1,
                iterations=25,
                shots=128,
                final_shots=1024,
                max_memory_mb=2048,
                max_active_qubits=20,
                simulator_device=device,
            ).items()
        )
        and math.isfinite(result.get("wall_time_s", float("inf")))
    )


def summarize(trials):
    pairs = []
    for seed in SEEDS:
        found = {
            d: [
                t
                for t in trials
                if t["kind"] == "solve"
                and t["seed"] == seed
                and t["config"].get("simulator_device") == d
            ]
            for d in ("CPU", "GPU")
        }
        if all(len(found[d]) == 1 and _complete(found[d][0], d) for d in found):
            cpu, gpu = (found[d][0]["result"]["wall_time_s"] for d in ("CPU", "GPU"))
            pairs.append(
                dict(
                    seed=seed,
                    cpu_s=cpu,
                    gpu_s=gpu,
                    speedup=cpu / gpu if gpu > 0 else None,
                )
            )
    gpu = [p["gpu_s"] for p in pairs]
    cpu = [p["cpu_s"] for p in pairs]
    gpu_median = statistics.median(gpu) if gpu else None
    cpu_median = statistics.median(cpu) if cpu else None
    return dict(
        accepted=len(pairs) == 3
        and all(0 < s < 60 for s in gpu)
        and gpu_median < cpu_median,
        pairs=pairs,
        gpu_median_s=gpu_median,
        cpu_median_s=cpu_median,
        gpu_range_s=[min(gpu), max(gpu)] if gpu else None,
        cpu_range_s=[min(cpu), max(cpu)] if cpu else None,
    )


class TrialRunner:
    def __init__(self, dataset, *, budget_s=1800, started=None):
        self.dataset = str(Path(dataset).resolve())
        self.started = time.perf_counter() if started is None else started
        self.deadline = self.started + budget_s
        self.trials = []

    def run(self, kind, config, seed, *, shots=128, stop=None):
        now = time.perf_counter()
        limit = min(
            330.0,
            self.deadline - now - 5,
            stop - now - 2 if stop is not None else float("inf"),
        )
        trial = dict(
            kind=kind,
            config=config,
            seed=seed,
            shots=shots,
            elapsed_start_s=now - self.started,
        )
        if limit <= 1:
            trial["status"] = "not_started"
        else:
            request = dict(
                dataset=self.dataset, kind=kind, config=config, seed=seed, shots=shots
            )
            try:
                process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--worker"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                    cwd=ROOT,
                )
                output, errors = process.communicate(json.dumps(request), timeout=limit)
                trial.update(
                    status="completed" if process.returncode == 0 else "error",
                    stderr=errors,
                    returncode=process.returncode,
                )
                try:
                    trial["result"] = json.loads(output)
                except ValueError:
                    trial.update(status="error", stdout=output)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    output, errors = process.communicate(timeout=1)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    output, errors = process.communicate()
                trial.update(status="terminated", stderr=errors, stdout=output)
            except OSError as exc:
                trial.update(status="error", stderr=str(exc))
        trial["process_wall_s"] = time.perf_counter() - now
        trial["elapsed_end_s"] = time.perf_counter() - self.started
        self.trials.append(trial)
        print(
            f"{kind} seed={seed} device={config.get('simulator_device')} "
            f"status={trial['status']} elapsed={trial['process_wall_s']:.3f}s",
            file=sys.stderr,
            flush=True,
        )
        return trial


def _probe_key(trial):
    return (
        _execution(trial).get("wall_time_s", float("inf")),
        trial["config"]["threads"],
        trial["elapsed_start_s"],
    )


def screen(runner, config_class):
    stop = runner.started + 480
    good = []

    def probe(overrides, shots=128):
        config = asdict(config_class(**overrides))
        trial = runner.run("probe", config, 7, shots=shots, stop=stop)
        actual = _execution(trial)
        if (
            trial["status"] == "completed"
            and actual.get("aer_execution", {}).get("device") == "GPU"
        ):
            good.append(trial)
        return trial

    base = dict(REFERENCE, simulator_device="GPU")
    for level in range(4):
        probe(dict(base, optimization_level=level))
    if not good:
        return None
    best_level = min(good, key=_probe_key)["config"]["optimization_level"]
    base["optimization_level"] = best_level
    modes = [
        dict(
            shot_branching_enable=True,
            shot_branching_sampling_enable=False,
            gpu_batched_shots=False,
        ),
        dict(
            shot_branching_enable=True,
            shot_branching_sampling_enable=True,
            gpu_batched_shots=False,
        ),
        dict(
            shot_branching_enable=False,
            shot_branching_sampling_enable=False,
            gpu_batched_shots=False,
        ),
        dict(
            shot_branching_enable=False,
            shot_branching_sampling_enable=False,
            gpu_batched_shots=True,
        ),
    ]
    for mode in modes:
        for threads in (1, 2, 4):
            if threads <= len(os.sched_getaffinity(0)):
                probe(dict(base, **mode, threads=threads))
    best = min(good, key=_probe_key)["config"]
    for fusion in (2, 3, 4, 5):
        probe(dict(best, fusion_max_qubit=fusion))
    ranked = sorted(good, key=_probe_key)
    finalists = []
    seen = set()
    for trial in ranked:
        key = json.dumps(trial["config"], sort_keys=True)
        if key not in seen:
            seen.add(key)
            finalists.append(trial)
        if len(finalists) == 2:
            break
    scored = []
    for trial in finalists:
        final = probe(trial["config"], shots=1024)
        if (
            final["status"] == "completed"
            and _execution(final).get("aer_execution", {}).get("device") == "GPU"
        ):
            short = _execution(trial)
            estimated = (
                sum(
                    short["timings"].get(k, 0)
                    for k in ("backend_setup_s", "circuit_build_s", "transpile_s")
                )
                + 51 * short["timings"]["probe_execution_s"]
                + _execution(final)["timings"]["probe_execution_s"]
            )
            scored.append(
                (
                    estimated,
                    trial["config"]["threads"],
                    trial["elapsed_start_s"],
                    trial["config"],
                )
            )
    return min(scored, key=lambda x: x[:3])[3] if scored else ranked[0]["config"]


def write_report(path, report):
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with Path(path).open("x") as stream:
        stream.write(content)


def _hardware():
    query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,memory.total,memory.free,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if query.returncode:
        raise RuntimeError("GPU access must be working before starting the benchmark")
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        None,
    )
    return dict(
        platform=platform.platform(),
        python=platform.python_version(),
        cpu=cpu,
        affinity=sorted(os.sched_getaffinity(0)),
        load=os.getloadavg(),
        gpu=query.stdout.strip(),
        memory=Path("/proc/meminfo").read_text(),
        power_state={
            str(p): p.read_text().strip()
            for p in Path("/sys/class/power_supply").glob("*/online")
        },
    )


def _worker():
    started = time.perf_counter()
    from quresal.baselines import BaselineConfig, solve_baseline
    from quresal.ising import build_ising
    from quresal.qaoa import QaoaConfig, _probe_qaoa
    from quresal.qubo import build_qubo
    from quresal.selective_mckp import (
        build_selective_mckp_model,
        load_selective_mckp_data,
    )

    request = json.load(sys.stdin)
    data = load_selective_mckp_data(Path(request["dataset"]))
    config = QaoaConfig(**request["config"])
    loaded = time.perf_counter()
    try:
        if request["kind"] == "solve":
            result = solve_baseline(
                data,
                "qaoa",
                config=BaselineConfig(qaoa=config, solver_seed=request["seed"]),
            ).to_dict()
        else:
            h = build_ising(build_qubo(build_selective_mckp_model(data)))
            result = dict(
                execution=_probe_qaoa(
                    h, config=config, seed=request["seed"], shots=request["shots"]
                )
            )
        result["import_and_input_s"] = loaded - started
        print(json.dumps(result, allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps(dict(error=str(exc), error_type=type(exc).__name__)))
        return 1


def main(argv=None):
    started = time.perf_counter()
    if argv == ["--worker"]:
        return _worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        parser.error("output exists; benchmark reports are never overwritten")
    digest = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if digest != SAMPLE_HASH:
        parser.error("spec 006 benchmark requires the unchanged saved 4x2 dataset")
    from quresal.qaoa import QaoaConfig, _aer_provider

    runner = TrialRunner(args.dataset, started=started)
    report = dict(
        input=str(args.dataset.resolve()),
        input_sha256=digest,
        hardware=_hardware(),
        provider=_aer_provider(),
        benchmark_budget_s=1800,
        screening_budget_s=480,
        trials=runner.trials,
    )
    candidate = screen(runner, QaoaConfig)
    report["candidate"] = candidate
    if candidate:
        for seed, device in confirmation_schedule():
            config = asdict(QaoaConfig(**REFERENCE)) if device == "CPU" else candidate
            runner.run("solve", config, seed)
    report["summary"] = summarize(runner.trials)
    report["elapsed_s"] = time.perf_counter() - started
    report["remaining_s"] = max(0, 1800 - report["elapsed_s"])
    write_report(args.output, report)
    print(json.dumps(dict(output=str(args.output), **report["summary"])))
    return 0 if report["summary"]["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
