# Python QTG-based AAM-QAOA simulator

Run from `implement/Christiansen`.

```bash
python -m pip install -r demo/requirements.txt
python -m demo --instance demo/example.json --depth 3 --bias 2
python -m unittest demo.test_qtg
```

The JSON input includes `weights`, `values`, and `capacity`. The eight-item example has 54 feasible assignments, an optimum of 22, and a Very Greedy (VG) value of 21. Use `--json` to expose angles as $(\gamma,\beta)$ pairs, probabilities, and objective-evaluation counts. `--depth 0` scores the initial state. `--uniform-feasible` uses a Grover mixer over the uniform feasible state. `--bias 0` still uses the QTG tree and splits every genuine branch evenly. Total leaf probabilities can differ because leaves can require different numbers of splits.

The simulator applies $e^{-i\gamma V(x)}$ and mixes with a rank-one projector onto the initial state. It stores amplitudes only for feasible assignments, with a default limit of 262,144. A two-dimensional grid initializes each new layer, then SciPy Powell refines the active angles. The original C implementation evaluates its layerwise grids before a single NLopt BOBYQA refinement. Grid and Powell evaluation counts are recorded separately. [Paper, §IV](https://arxiv.org/html/2411.00518v2#S4) · [Pinned C simulator](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c)

## Fixed-angle cross-check

```bash
python -m demo.crosscheck > demo/fixed_angles.csv
```

The checker fetches the pinned inputs and replays the C angles in `upstream/replay.csv`. Pass `--checkout PATH` to use a local copy. On instances with 8, 10, and 12 items, the feasible count, optimal value, and VG value agree. Absolute differences are at most $4.8\times10^{-7}$ for expected-profit ratios and $3.2\times10^{-5}$ for the probability of beating VG. The input angles use the C executable's rounded print format. [Cross-check results](fixed_angles.csv)
