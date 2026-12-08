"""Resume C replays of QTG and Copula configurations from the Figure 3–4 domain."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

from replay import COMMIT, NLOPT_COMMIT, build, checkout, read_results, run


@dataclass(frozen=True)
class MatrixCase:
    items: int
    depth: int
    fields: tuple[str, ...]
    config_origin: str
    config_file: str

    @property
    def instance(self) -> str:
        return self.fields[0]

    @property
    def method(self) -> str:
        return self.fields[1]

    @property
    def key(self) -> str:
        prefix = "qtg-" if self.method == "qtg" else ""
        return f"{prefix}n{self.items:02d}-p{self.depth:02d}"

    @property
    def results_file(self) -> Path:
        return Path("instances", self.instance, self.method, f"p_{self.depth}", "powell", "results.txt")


def all_cases(source: Path, method: str) -> list[MatrixCase]:
    cases = []
    max_items, max_depth = (34, 1) if method == "qtg" else (20, 10)
    rows = {}
    instance_sizes = {}
    for config in sorted((source / "benchmark_instances").glob("benchmark_instance_n*.txt")):
        for line in config.read_text().splitlines():
            fields = tuple(line.split())
            if not fields or fields[0].startswith("#") or fields[1] != method:
                continue
            instance = fields[0]
            if instance not in instance_sizes:
                data = source / "instances" / instance / "test.in"
                with data.open(encoding="utf-8") as input_file:
                    instance_sizes[instance] = int(input_file.readline())
            key = (instance_sizes[instance], int(fields[2]))
            if key in rows:
                raise ValueError(f"Duplicate configuration for {method}, {key}")
            rows[key] = (fields, config.name)

    for n in range(5, max_items + 1):
        for p in range(1, max_depth + 1):
            if method == "copula" and n == 5 and p > 1:
                template, config_file = rows[n, 1]
                fields = (*template[:2], str(p), *template[3:])
                origin = "n5-depth-inferred"
            else:
                fields, config_file = rows[n, p]
                origin = "published-config"
            if method == "qtg" and n in (33, 34):
                fields = (*fields[:3], "powell", *fields[4:])
                origin = "n33-n34-optimizer-inferred"
            if fields[3] != "powell":
                raise ValueError(f"Unexpected optimizer in {config_file} at depth {p}")
            case = MatrixCase(n, p, fields, origin, config_file)
            if not (source / case.results_file).is_file():
                raise ValueError(f"Missing archived result for {case.key}")
            cases.append(case)
    return cases


def replay_case(case: MatrixCase, source: Path, exe: Path, scratch: Path) -> dict:
    with TemporaryDirectory(prefix=f"{case.key}-", dir=scratch) as tmp:
        work = Path(tmp)
        config = work / "benchmark_instances/replay.txt"
        config.parent.mkdir()
        config.write_text(" ".join(case.fields) + "\n", encoding="utf-8")
        data = Path("instances", case.instance, "test.in")
        (work / data).parent.mkdir(parents=True)
        shutil.copyfile(source / data, work / data)
        run_dir = work / "executables"
        run_dir.mkdir()
        started = perf_counter()
        stdout = run([str(exe), "replay"], run_dir)
        seconds = perf_counter() - started
        states, optimum, greedy, ratio, p_beat = read_results(work / case.results_file)
    old_states, old_optimum, old_greedy, old_ratio, old_p_beat = read_results(source / case.results_file)
    if case.method == "copula" and states != 1 << case.items:
        raise ValueError(f"Unexpected number of Copula basis states for {case.key}")
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (greedy, ratio, p_beat)):
        raise ValueError(f"Invalid probabilities or ratios for {case.key}")
    angles = re.search(r"to gamma = \(([^)]+)\), beta = \(([^)]+)\)", stdout)
    failed = re.search(r"NLOpt failed with code (-\d+)", stdout)
    if not angles and not failed:
        raise ValueError(f"Missing optimizer output for {case.key}")
    return {
        "items": case.items,
        "depth": case.depth,
        "instance": case.instance,
        "config_origin": case.config_origin,
        "grid_per_angle": int(case.fields[4]),
        "basis_states": states,
        "optimum_combo": optimum,
        "very_greedy_ratio": f"{greedy:.6f}",
        "expected_ratio": f"{ratio:.6f}",
        "p_beat_very_greedy": f"{p_beat:.6f}",
        "gamma_printed": angles[1] if angles else "",
        "beta_printed": angles[2] if angles else "",
        "nlopt_failure_code": failed[1] if failed else "",
        "archived_expected_ratio": f"{old_ratio:.6f}",
        "archived_p_beat_very_greedy": f"{old_p_beat:.6f}",
        "seconds": f"{seconds:.3f}",
        "source": "fresh-c-replay",
        "source_commit": COMMIT,
        "nlopt_commit": NLOPT_COMMIT,
        "method": case.method,
        "archived_basis_states": old_states,
        "archived_optimum_combo": old_optimum,
        "archived_very_greedy_ratio": f"{old_greedy:.6f}",
        "config_file": case.config_file,
    }


def read_checkpoint(path: Path, case: MatrixCase, source: Path) -> dict:
    row = json.loads(path.read_text())
    row.setdefault("method", "copula")
    if (row["source_commit"], row["nlopt_commit"], row["instance"], row["depth"], row["config_origin"]) != (
        COMMIT, NLOPT_COMMIT, case.instance, case.depth, case.config_origin,
    ):
        raise ValueError(f"Incompatible checkpoint {path}")
    if row["method"] != case.method:
        raise ValueError(f"Incorrect method in {path}")
    old_states, old_optimum, old_greedy, _, _ = read_results(source / case.results_file)
    row.setdefault("archived_basis_states", old_states)
    row.setdefault("archived_optimum_combo", old_optimum)
    row.setdefault("archived_very_greedy_ratio", f"{old_greedy:.6f}")
    row.setdefault("config_file", case.config_file)
    return row


def write_csv(path: Path, results: dict[str, dict]) -> None:
    if not results:
        return
    with NamedTemporaryFile("w", newline="", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=list(next(iter(results.values()))), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results[k] for k in sorted(results))
    Path(tmp.name).replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True, help="checkpoint directory")
    parser.add_argument("--csv", type=Path, required=True, help="fresh results for selected rows")
    parser.add_argument("--method", choices=("copula", "qtg"), default="copula")
    parser.add_argument("--min-items", type=int, default=5)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--min-depth", type=int, default=1)
    parser.add_argument("--max-depth", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--collect-only", action="store_true", help="export available checkpoints without replaying missing cases")
    args = parser.parse_args()
    item_limit, depth_limit = (34, 1) if args.method == "qtg" else (20, 10)
    max_items = item_limit if args.max_items is None else args.max_items
    max_depth = depth_limit if args.max_depth is None else args.max_depth
    if not 5 <= args.min_items <= max_items <= item_limit:
        parser.error(f"{args.method} item bounds must be within [5, {item_limit}].")
    if not 1 <= args.min_depth <= max_depth <= depth_limit:
        parser.error(f"{args.method} depth bounds must be within [1, {depth_limit}].")
    if args.workers < 1:
        parser.error("--workers must be positive.")
    args.state_dir.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="christiansen-matrix-") as tmp:
        work = Path(tmp)
        source = work / "source"
        checkout(source)
        cases = [
            case for case in all_cases(source, args.method)
            if args.min_items <= case.items <= max_items and args.min_depth <= case.depth <= max_depth
        ]
        results = {}
        queued = []
        for case in cases:
            checkpoint = args.state_dir / f"{case.key}.json"
            if checkpoint.is_file():
                results[case.key] = read_checkpoint(checkpoint, case, source)
            else:
                queued.append(case)
        write_csv(args.csv, results)
        if args.collect_only or not queued:
            print(f"{len(results)}/{len(cases)} replays available", file=sys.stderr)
            return 0
        queued.sort(key=lambda case: (1 << case.items) * case.depth**2)
        exe = build(source, min(args.workers, 4))
        print(f"{len(results)}/{len(cases)} replays available, running {len(queued)}", file=sys.stderr)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(replay_case, case, source, exe, work): case for case in queued}
            for future in as_completed(futures):
                case = futures[future]
                try:
                    row = future.result()
                except (OSError, ValueError, RuntimeError, CalledProcessError) as exc:
                    print(f"{case.key}: {exc}", file=sys.stderr)
                    continue
                checkpoint = args.state_dir / f"{case.key}.json"
                with NamedTemporaryFile("w", dir=args.state_dir, delete=False, encoding="utf-8") as tmp_file:
                    json.dump(row, tmp_file)
                Path(tmp_file.name).replace(checkpoint)
                results[case.key] = row
                write_csv(args.csv, results)
                print(f"{len(results)}/{len(cases)}  {case.key}  {row['seconds']} s", file=sys.stderr)
    return 0 if len(results) == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
