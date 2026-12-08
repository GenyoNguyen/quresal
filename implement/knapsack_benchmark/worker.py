"""Run one method using its own Python environment."""

from contextlib import redirect_stdout
from importlib import import_module
import json
import sys

from .contract import Knapsack01, METHODS


def main() -> None:
    method, = sys.argv[1:]
    if method not in METHODS:
        raise SystemExit(f"Unknown method: {method}")
    request = json.load(sys.stdin)
    data = request["problem"]
    problem = Knapsack01(
        tuple(data["weights"]), tuple(data["values"]), data["capacity"], data["optimal_value"]
    )
    try:
        with redirect_stdout(sys.stderr):
            adapter = import_module(f".{method}", package=__package__)
            rows = adapter.run(problem, request["options"])
        json.dump(rows, sys.stdout, allow_nan=False)
    except (OSError, ImportError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
