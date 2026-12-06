"""Run classical Selective-MCKP baselines and optionally save a JSON report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quresal._baseline_types import validate_data  # noqa: E402
from quresal.baselines import (  # noqa: E402
    BaselineConfig,
    _summarize,
    compare_baselines,
    solve_baseline,
)
from quresal.selective_mckp import load_selective_mckp_data  # noqa: E402


class OutputConflict(ValueError):
    pass


def _check_output(output, dataset, overwrite):
    if output is None:
        return
    for protected in (dataset, dataset.with_suffix(".provenance.json")):
        if output.resolve() == protected.resolve() or (
            output.exists() and protected.exists() and output.samefile(protected)
        ):
            raise OutputConflict("output must not alias the dataset or provenance")
    if os.path.lexists(output) and not overwrite:
        raise OutputConflict(f"output exists: {output}; use --overwrite")
    if output.is_dir():
        raise OutputConflict(f"output is a directory: {output}")


def _publish(output, content, overwrite, dataset):
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent, prefix=".quresal-baseline-", delete=False
        ) as handle:
            staged = Path(handle.name)
            handle.write(content.encode("utf-8"))
        _check_output(output, dataset, overwrite)
        if overwrite:
            os.replace(staged, output)
        else:
            # Same-directory hard link publishes the completed bytes exclusively.
            try:
                os.link(staged, output)
            except FileExistsError as exc:
                raise OutputConflict(
                    f"output appeared during publication: {output}"
                ) from exc
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def _text(report):
    print(f"Dataset: {report['dataset']['path']}")
    print("Method              status      profit  cost/budget  gap (%)  seconds")
    for result in report["results"]:
        metric = report["metrics"][result["method"]]
        gap = metric["gap_percent"]
        gap_label = f"{gap:.4f}" if gap is not None else "unavailable"
        kind = (
            "exact reference"
            if result["proven_optimal"]
            else "uncertified"
            if result["method"] == "highs"
            else "heuristic"
        )
        print(
            f"{result['method']:19} {result['status']:11} {result['profit']}  "
            f"{result['total_cost']}/{report['dataset']['B']}  {gap_label}  "
            f"{result['wall_time_s']:.6f} ({kind}; {result['solution_source']})"
        )
        print(f"  Choices (0=skip): {result['choices']}")
    print("Settings: " + json.dumps(report["config"], sort_keys=True))
    print(
        "HLD versus partition: "
        + json.dumps(report["hld_vs_partition"], sort_keys=True)
    )


def main(argv=None):
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--method",
        choices=("compare", "highs", "partition_optimal", "hld"),
        default="compare",
    )
    parser.add_argument("--partitions", type=int, default=2)
    parser.add_argument("--hld-iterations", type=int, default=20)
    parser.add_argument("--hld-alpha", type=float, default=0.9)
    parser.add_argument("--hld-lambda-max", type=float)
    parser.add_argument("--time-limit", type=float, default=60)
    parser.add_argument("--solver-seed", type=int, default=7)
    parser.add_argument("--batch-jobs", type=int, default=1)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.overwrite and args.output is None:
            raise ValueError("--overwrite requires --output")
        config = BaselineConfig(
            args.partitions,
            args.hld_iterations,
            args.hld_alpha,
            args.hld_lambda_max,
            args.time_limit,
            args.solver_seed,
            args.batch_jobs,
        )
        _check_output(args.output, args.dataset, args.overwrite)
        loading = time.perf_counter()
        data = load_selective_mckp_data(args.dataset)
        validate_data(data)
        dataset_bytes = args.dataset.read_bytes()
        load_s = time.perf_counter() - loading
    except (ValueError, UnicodeError) as exc:
        print(
            f"{parser.format_usage().rstrip()}\n{parser.prog}: error: {exc}",
            file=sys.stderr,
        )
        return 2
    except OSError as exc:
        print(f"baseline input/output error: {exc}", file=sys.stderr)
        return 1
    try:
        if args.method == "compare":
            comparison = compare_baselines(data, config=config)
        else:
            comparison = _summarize(
                data, config, [solve_baseline(data, args.method, config=config)]
            )
        preparation = time.perf_counter()
        report = dict(
            schema_version=1,
            dataset=dict(
                path=str(args.dataset.resolve()),
                sha256=hashlib.sha256(dataset_bytes).hexdigest(),
                N=data.N,
                M=data.M,
                B=data.B,
                correlation=data.correlation,
                f=data.f,
                seed=data.seed,
                generator_version=data.generator_version,
            ),
            **comparison.to_dict(),
        )
        report["timings"] = dict(
            load_s=load_s,
            report_s=time.perf_counter() - preparation,
            end_to_end_s=time.perf_counter() - started,
        )
        content = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            _publish(args.output, content, args.overwrite, args.dataset)
        if args.json:
            print(content, end="")
        else:
            _text(report)
        failed = any(result.status == "error" for result in comparison.results)
        if failed:
            print(
                "one or more baseline methods failed; see result diagnostics",
                file=sys.stderr,
            )
        return 1 if failed else 0
    except OutputConflict as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"baseline execution/report error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
