"""Run both compressed author-benchmark branches against pinned NLopt."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .replay import build, checkout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    with TemporaryDirectory(prefix="christiansen-compressed-") as temp:
        workspace = Path(temp)
        source = workspace / "source"
        checkout(source)
        build(source, min(args.workers, 4))
        library = workspace / "build/extern/nlopt/libnlopt.so"
        if not library.is_file():
            raise RuntimeError("Expected the pinned NLopt shared library from the Linux build")
        for method in ("qtg", "copula"):
            parallel_options = ["--workers", str(args.workers)] if method == "copula" else []
            subprocess.run([
                sys.executable, "-m", f"upstream.{method}_compressed", "--source", str(source),
                "--nlopt", str(library), "--csv", str(output_dir / f"{method}-compressed.csv"),
                *parallel_options,
            ], check=True, env=environment)


if __name__ == "__main__":
    main()
