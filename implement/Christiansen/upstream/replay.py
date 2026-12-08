"""Build the pinned authors' C code and replay their depth-one 0–1 benchmark."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


REPOSITORY = "https://github.com/Damuna/QAOA-with-Grover-mixer.git"
COMMIT = "fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506"
NLOPT_COMMIT = "7218c80c082a174c8d2c0beb45b6b8bd7b129cca"
CONFIGURATIONS = {8: "n8_g2", 10: "n10_g3", 12: "n12_g3"}


@dataclass(frozen=True)
class Case:
    size: int
    instance: str
    method: str
    config: str
    grid: int
    qtg_bias: int
    copula_k: float
    copula_theta: float

    @property
    def results_file(self) -> Path:
        return Path("instances", self.instance, self.method, "p_1", "powell", "results.txt")


def run(command: list[str], cwd: Path) -> str:
    process = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    if process.returncode:
        sys.stderr.write(process.stdout)
        sys.stderr.write(process.stderr)
        raise subprocess.CalledProcessError(process.returncode, command)
    return process.stdout


def checkout(source: Path) -> None:
    source.mkdir()
    run(["git", "init", "--quiet"], source)
    run(["git", "fetch", "--depth=1", "--no-tags", REPOSITORY, COMMIT], source)
    run(["git", "checkout", "--detach", "--quiet", "FETCH_HEAD"], source)
    run(["git", "submodule", "update", "--init", "--depth=1", "extern/nlopt"], source)
    if run(["git", "rev-parse", "HEAD"], source).strip() != COMMIT:
        raise RuntimeError("Unexpected authors' commit")
    if run(["git", "rev-parse", "HEAD"], source / "extern/nlopt").strip() != NLOPT_COMMIT:
        raise RuntimeError("Unexpected NLopt commit")


def fix_copula_ring(source: Path) -> None:
    qaoa = source / "src/qaoa.c"
    code = qaoa.read_bytes()
    for even, odd in ((3, 2), (2, 3)):
        bound = f"kp->size - kp_size_even ? {even} : {odd}".encode()
        corrected = f"kp->size - (kp_size_even ? {even} : {odd})".encode()
        if code.count(bound) != 1:
            raise ValueError("Expected exactly one Copula mixer bound to repair")
        code = code.replace(bound, corrected)
    qaoa.write_bytes(code)


def build(source: Path, jobs: int) -> Path:
    if shutil.which("cmake"):
        cmake = ["cmake"]
    elif shutil.which("uvx"):
        cmake = ["uvx", "--from", "cmake==3.31.10", "cmake"]
    else:
        raise RuntimeError("Install CMake >= 3.16 or uv (for its uvx command).")

    build_tree = source.parent / "build"
    exe = source / "executables/main"
    # The repository contains a tracked precompiled binary. Always rebuild.
    exe.unlink(missing_ok=True)
    run([
        *cmake, "-S", str(source), "-B", str(build_tree),
        "-DCMAKE_BUILD_TYPE=Release", "-DGIT_SUBMODULE=OFF",
        "-DNLOPT_PYTHON=OFF", "-DNLOPT_OCTAVE=OFF", "-DNLOPT_MATLAB=OFF",
        "-DNLOPT_GUILE=OFF", "-DNLOPT_SWIG=OFF",
    ], source)
    run([*cmake, "--build", str(build_tree), "--target", "main", "--parallel", str(jobs)], source)
    return exe


def read_cases(source: Path, sizes: list[int]) -> list[Case]:
    cases = []
    for size in sorted(set(sizes)):
        config = source / "benchmark_instances" / f"benchmark_instance_{CONFIGURATIONS[size]}.txt"
        selected = {}
        for line in config.read_text().splitlines():
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            instance, method, depth, optimizer, grid, bias, k, theta, _ = fields
            if depth == "1" and optimizer == "powell":
                if method in selected:
                    raise ValueError(f"Repeated method {method} in {config.name}")
                selected[method] = Case(size, instance, method, line, int(grid), int(bias), float(k), float(theta))
        cases.extend(selected[method] for method in ("qtg", "copula"))
    return cases


def read_results(path: Path) -> tuple[int, int, float, float, float]:
    states, optimum, greedy, approximation, p_better = path.read_text().split()
    return int(states), int(optimum), float(greedy), float(approximation), float(p_better)


def replay(exe: Path, source: Path, work: Path, cases: list[Case], ring_fixed: bool) -> tuple[list[dict], str]:
    config = work / "benchmark_instances/replay.txt"
    config.parent.mkdir(parents=True)
    config.write_text("\n".join(case.config for case in cases) + "\n")
    for instance in {case.instance for case in cases}:
        input_file = Path("instances", instance, "test.in")
        (work / input_file).parent.mkdir(parents=True)
        shutil.copyfile(source / input_file, work / input_file)
    run_dir = work / "executables"
    run_dir.mkdir()
    log = run([str(exe), "replay"], run_dir)

    rows = []
    sections = log.split("===== Input parameters =====")[1:]
    for case, section in zip(cases, sections, strict=True):
        states, optimum, greedy, ratio, p_better = read_results(work / case.results_file)
        old_states, old_optimum, old_greedy, old_ratio, old_p_better = read_results(source / case.results_file)
        if (states, optimum, greedy) != (old_states, old_optimum, old_greedy):
            raise ValueError(f"Instance data differs from archived output for {case.instance}, {case.method}")
        greedy_profit = re.search(r"Integer greedy solution = (\d+)", section)
        objective = re.search(r"Objective function value for optimized angles = ([\d.]+)", section)
        angles = re.search(r"to gamma = \(([^)]+)\), beta = \(([^)]+)\)", section)
        if not (greedy_profit and objective and angles):
            raise ValueError(f"Missing optimizer output for {case.instance}, {case.method}\n{section}")
        rows.append({
            "items": case.size,
            "instance": case.instance,
            "method": case.method,
            "depth": 1,
            "grid_per_angle": case.grid,
            "qtg_bias": case.qtg_bias if case.method == "qtg" else "",
            "copula_k": case.copula_k if case.method == "copula" else "",
            "copula_theta": case.copula_theta if case.method == "copula" else "",
            "copula_ring": ("complete" if ring_fixed else "released") if case.method == "copula" else "",
            "basis_states": states,
            "optimum_combo": optimum,
            "very_greedy_value": int(greedy_profit[1]),
            "very_greedy_ratio": f"{greedy:.6f}",
            "expected_value": f"{float(objective[1]):.6f}",
            "expected_ratio": f"{ratio:.6f}",
            "p_beat_very_greedy": f"{p_better:.6f}",
            "gamma_printed": angles[1],
            "beta_printed": angles[2],
            "archived_expected_ratio": f"{old_ratio:.6f}",
            "archived_p_beat_very_greedy": f"{old_p_better:.6f}",
        })
    return rows, log


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", choices=CONFIGURATIONS, default=list(CONFIGURATIONS))
    parser.add_argument("--jobs", type=int, default=4, help="maximum number of concurrent compiler jobs")
    parser.add_argument("--csv", type=Path, help="write the results as CSV instead of using stdout")
    parser.add_argument("--log", type=Path, help="save stdout from the authors' executable")
    parser.add_argument(
        "--fix-copula-ring", action="store_true",
        help="run Copula only after correcting its two ring bounds in the temporary checkout",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    try:
        with TemporaryDirectory(prefix="qtg-aam-qaoa-") as tmp:
            path = Path(tmp)
            source = path / "source"
            print(f"Downloading {COMMIT[:7]} and pinned NLopt...", file=sys.stderr)
            checkout(source)
            cases = read_cases(source, args.sizes)
            if args.fix_copula_ring:
                fix_copula_ring(source)
                cases = [case for case in cases if case.method == "copula"]
            print("Building the authors' C executable...", file=sys.stderr)
            exe = build(source, args.jobs)
            print(f"Running {len(cases)} published depth-one cases...", file=sys.stderr)
            rows, log = replay(exe, source, path / "run", cases, args.fix_copula_ring)
        if args.log:
            args.log.write_text(log)
        output = args.csv.open("w", newline="", encoding="utf-8") if args.csv else sys.stdout
        try:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        finally:
            if args.csv:
                output.close()
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Replay error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
