"""Summarize the local Fig. 5(c) rerun using complete, paired depth sweeps."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from archive_tts import IF_QAOA, VIRTUAL_PENALTY, IntegerKnapsack, add_lengths_to_df


WORKSPACE = Path(__file__).resolve().parent
SIZES = tuple(range(6, 23, 2))
DEPTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
INSTANCES_PER_SIZE = 128
ROWS_PER_PAIR = len(DEPTHS) * 2
INSTANCE_COLUMNS = ["n_qubits", "problem_id"]
KEY_COLUMNS = [*INSTANCE_COLUMNS, "qaoa", "cost", "depth"]


def read_rows(directory: Path) -> pd.DataFrame:
    records = []
    for path in sorted(directory.glob("n*-i*.json")):
        records.extend(json.loads(path.read_text(encoding="utf-8")))
    if not records:
        return pd.DataFrame(columns=[*KEY_COLUMNS, "p_opt"])
    frame = pd.DataFrame.from_records(records)
    return frame.sort_values(KEY_COLUMNS, ignore_index=True)


def paired_tts_wins(frame: pd.DataFrame) -> pd.Series:
    method = frame["qaoa"] + "_" + frame["cost"]
    supported = (
        method.isin([IF_QAOA, VIRTUAL_PENALTY])
        & frame["depth"].isin(DEPTHS)
        & frame["n_qubits"].isin(SIZES)
    )
    if not supported.all() or frame.duplicated(KEY_COLUMNS).any():
        raise ValueError("Unexpected method, size, depth or duplicate record in the local sweep")

    row_counts = frame.groupby(INSTANCE_COLUMNS)["depth"].transform("size")
    complete = frame.loc[row_counts == ROWS_PER_PAIR].assign(method=method)
    if complete.empty:
        empty_index = pd.MultiIndex.from_arrays([[], []], names=INSTANCE_COLUMNS)
        return pd.Series(index=empty_index, dtype=bool)

    success = complete["p_opt"].to_numpy(dtype=float)
    if not np.isfinite(success).all():
        raise ValueError("Every completed sweep must contain finite optimal probabilities")
    with redirect_stdout(StringIO()):
        add_lengths_to_df(complete, IntegerKnapsack)
    if not np.isfinite(complete["clops"]).all():
        raise ValueError("Cannot estimate circuit layer counts for the completed rows")

    # As in archive_tts.py, count integer shots for 99% success, then take min over p.
    with np.errstate(divide="ignore"):
        shots = np.maximum(1, np.ceil(np.log(0.01) / np.log1p(-np.clip(success, 0, 1))))
    complete["tts"] = complete["clops"] * shots
    best = complete.groupby([*INSTANCE_COLUMNS, "method"])["tts"].min().unstack()
    return best[IF_QAOA] < best[VIRTUAL_PENALTY]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=WORKSPACE / ".deps" / "full-main" / "rows")
    parser.add_argument("--export", type=Path, help="Write all recorded local rows to this CSV path")
    parser.add_argument("--require-complete", action="store_true", help="Require all 1,152 paired sweeps")
    args = parser.parse_args()

    frame = read_rows(args.rows)
    wins = paired_tts_wins(frame)
    if args.require_complete:
        expected_pairs = pd.MultiIndex.from_product([SIZES, range(INSTANCES_PER_SIZE)], names=INSTANCE_COLUMNS)
        if not wins.index.equals(expected_pairs):
            parser.error(f"full sweep incomplete ({len(wins)}/{len(expected_pairs)} complete pairs)")
    counts = frame.groupby("n_qubits").size().to_dict()
    by_size = wins.groupby(level="n_qubits").agg(["size", "sum"])
    expected_rows = INSTANCES_PER_SIZE * ROWS_PER_PAIR
    print("Local progress and strict IF-QAOA wins in modeled TTS")
    print(f"{'Items':>5} {'Rows':>12} {'Complete pairs':>15} {'IF wins':>8} {'Win share':>10}")
    for size in (*SIZES, "All"):
        if size == "All":
            rows = f"{len(frame)}/{expected_rows * len(SIZES)}"
            pairs = f"{len(wins)}/{INSTANCES_PER_SIZE * len(SIZES)}"
            pair_count = len(wins)
            win_count = int(wins.sum())
        else:
            rows = f"{counts.get(size, 0)}/{expected_rows}"
            pair_count, win_count = by_size.loc[size] if size in by_size.index else (0, 0)
            pairs = f"{pair_count}/{INSTANCES_PER_SIZE}"
        share = f"{win_count / pair_count:.2%}" if pair_count else "—"
        print(f"{size:>5} {rows:>12} {pairs:>15} {win_count:>8} {share:>10}")

    if args.export:
        frame.to_csv(args.export, index=False)
        print(f"Wrote {len(frame)} local rows to {args.export}")


if __name__ == "__main__":
    main()
