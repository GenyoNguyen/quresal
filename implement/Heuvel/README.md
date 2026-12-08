# 0–1 knapsack formulations from van den Heuvel et al.

The demo implements three QUBO encodings for a knapsack with one capacity
constraint. Full slack represents the entire range of unused capacity.
Reduced slack uses fewer bits and retains the original optimum. The
slackless formulation runs one QUBO per candidate target load. Each QUBO
runs through ideal statevector LR-QAOA with an X mixer and a linear
schedule for its cost and mixer angles.
[Van den Heuvel et al., arXiv:2611.06797v1](https://arxiv.org/abs/2611.06797v1).

## Run the demo

Run from `implement/Heuvel` with Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python van_den_heuvel_demo.py --instance example.json --depth 10
```

Omit `--instance` to use the built-in example, or supply another JSON file
with `weights`, `values`, and `capacity`. All three use positive integers.
Every item must weigh less than the capacity, and the sum of all item
weights must exceed it. The demo caps the full-slack encoding at 20 bits.
The statevector has $2^n$ amplitudes, where $n$ counts decision and slack
bits together.

## Interpret the results

The example has capacity 10. Exhaustive enumeration finds an optimum of
28 at load 8 by selecting the first two items. `QUBO min x` is an item
assignment that minimizes the QUBO energy. $P_F$ and $P_*$ are the
probabilities of obtaining a feasible solution and an optimal solution
to the original knapsack, respectively. Both probabilities sum over all
slack assignments associated with the corresponding item selections.

A slackless QUBO at a particular target load can have an energy minimum
that exceeds capacity. When pooling candidates across target loads, retain
only assignments whose load is within budget and rank them by original
knapsack value.

At depth 10, full slack with the $v_{\max}$ penalty uses seven bits and
gives a 14.77% probability of an optimum. Reduced slack with the same
penalty uses five bits and gives 1.35%. Slackless uses three bits per
target load and gives about 0.00389% when choosing uniformly among four
target loads. These values apply to this three-item example and angle
schedule. [Complete example output](example-p10.txt).

This example minimizes energy with the negative mixer sign obtained
from Equation (23). With the positive mixer sign in the cited LR-QAOA
protocol, the relative probabilities of the encodings can change.
[Results for Figures 3, 5, and 7(a)](results/README.md).
