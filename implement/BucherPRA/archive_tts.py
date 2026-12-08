"""Recompute the PRA Fig. 5(c) TTS comparison from the authors' saved results."""

from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from subprocess import check_output
import sys

import numpy as np
import pandas as pd


UPSTREAM = Path(__file__).resolve().parent / ".deps" / "fast-qaoa-c"
if not (UPSTREAM / "fastqaoa").is_dir():
    raise SystemExit("Run ./setup.sh to fetch and build FastQAOA v0.2.0.")
sys.path.insert(0, str(UPSTREAM))

from notebooks.circuit_lengths import add_lengths_to_df
from problems import IntegerKnapsack


IF_QAOA = "masked_cost_default"
VIRTUAL_PENALTY = "quad_penalty_cost_masked_cost"


def main() -> None:
    # Read the result blob without checking out the full upstream results directory.
    archived = check_output([
        "git", "-C", str(UPSTREAM), "show", "HEAD:results/int_main4.feather",
    ])
    columns = ["n_qubits", "problem_id", "depth", "qaoa", "cost", "p_opt"]
    frame = pd.read_feather(BytesIO(archived), columns=columns)
    frame["method"] = frame["qaoa"] + "_" + frame["cost"]
    frame = frame[frame["n_qubits"].notna() & frame["method"].isin([IF_QAOA, VIRTUAL_PENALTY])].copy()
    frame = frame.astype({"n_qubits": int, "problem_id": int, "depth": int})

    # Match the authors' notebook, which retains complete 128-instance groups.
    groups = frame.groupby(["method", "n_qubits", "depth"])
    frame = frame[groups["problem_id"].transform("count") >= 128].copy()
    with redirect_stdout(StringIO()):
        add_lengths_to_df(frame, IntegerKnapsack)

    # For P*=0 the target confidence is unreachable. P*=1 takes one shot.
    success = np.clip(frame["p_opt"].to_numpy(), 0, 1)
    with np.errstate(divide="ignore"):
        shots = np.maximum(1, np.ceil(np.log(0.01) / np.log1p(-success)))
    frame["tts"] = frame["clops"] * shots
    paired = frame.groupby(["n_qubits", "problem_id", "method"])["tts"].min().unstack()
    paired = paired.dropna(subset=[IF_QAOA, VIRTUAL_PENALTY])
    lower_tts = paired[IF_QAOA] < paired[VIRTUAL_PENALTY]

    print("IF-QAOA with lower modeled TTS than virtual penalty")
    print(f"{'Items':>5} {'Wins':>6} {'Total':>6} {'Share':>9}")
    for size, wins in lower_tts.groupby(level="n_qubits"):
        print(f"{size:>5} {wins.sum():>6} {wins.size:>6} {wins.mean():>9.2%}")
    print(f"{'All':>5} {lower_tts.sum():>6} {lower_tts.size:>6} {lower_tts.mean():>9.2%}")


if __name__ == "__main__":
    main()
