# Selective-MCKP data and allocation model

Source: [selective_mckp.py](../../src/quresal/selective_mckp.py).
Related: [CLI](cli.md), [QUBO](qubo.md),
[sample provenance and regeneration](../../data/README.md).

## Data interface

`load_selective_mckp_data(path: Path) -> SelectiveMckpData` reads uncompressed
JSON with required fields `N`, `M`, `B`, `items`, `correlation`, `f`, `seed`,
and `generator_version`. Extra top-level fields are ignored.

`SelectiveMckpData` is a frozen dataclass with those same fields: `N`, `M`,
`B`, `seed` are integers; `correlation`, `generator_version` are strings;
`f` is a numeric budget factor annotated as `float`; and `items` is
`tuple[tuple[tuple[int, int], ...], ...]` in original group/option order.
Each pair is **profit first, cost second**. No skips are inserted into `items`.
Direct dataclass construction does not validate types or values; use the loader
for validation. The builder assumes a valid data container.

Loader validation:

- `N`, `M`, `B`: positive integers; `seed`: nonnegative integer.
- `items`: exactly `N` lists of exactly `M` two-element lists, containing
  nonnegative integer profits/costs. Original zero coefficients are retained.
- Boolean, fractional, and string integer coefficients are rejected without
  coercion. Boolean numeric metadata is also rejected.
- `f`: positive finite integer or float; `correlation`: `uncorrelated`,
  `weakly`, `strongly`, or `inversely_strongly`.
- `generator_version`: nonempty string. It need not equal the release tag.

Invalid root/fields/shapes raise `ValueError` naming the field or item location.
Filesystem, decoding, and JSON syntax errors propagate. Compression, remote
downloads, budget recomputation, and generator execution are not loader features.

## Model interface

`build_selective_mckp_model(data: SelectiveMckpData) -> SelectiveMckpModel`
returns a frozen dataclass with `data`, mutable mapper `problem`, and
`variables_by_group: tuple[tuple[str, ...], ...]`. Callers must keep the
problem and mapping consistent if mutating the mapper problem.

For each group, model option `0` is a synthetic `(profit=0, cost=0)` skip;
original JSON option `j` maps to model option `j+1`. Original options are not
reordered or deduplicated, even if an original option also has zero values.
The builder registers every binary `choice_{i}_{j}` variable before constraints,
in group-major, then option-major order, including skips.

```text
maximize    sum(profit[i,j] * choice[i,j])
subject to  sum_j choice[i,j] == 1              (group_i_choice)
            sum(cost[i,j] * choice[i,j]) <= B  (resource_budget)
```

The problem is named `Selective-MCKP`. It uses generic resource units and
`N*(M+1)` decision variables; the saved 4×2 sample has 12. A zero choice
corresponds to skipping that group in the original selective model. There
are no RAM minima or independently additive unit increments.

## Example and tested limits

```python
from pathlib import Path
from quresal.selective_mckp import (
    build_selective_mckp_model,
    load_selective_mckp_data,
)
from quresal.qubo import build_qubo, interpret_allocation, solve_qubo

data = load_selective_mckp_data(Path("data/selective_mckp_4x2.json"))
model = build_selective_mckp_model(data)
qubo = build_qubo(model)  # Fixed API default 20.0; feasibility is checked below.
bits = interpret_allocation(qubo, solve_qubo(qubo))
feasible, _, _ = model.problem.get_feasibility_info(bits)
```

[Tests](../../tests/test_selective_mckp.py) independently enumerate every
binary vector of a two-group model to check weighted capacity, exactly-one
constraints, objective values, and skip feasibility. Loader/provenance tests
and a real saved-sample QUBO round trip cover the workflow. The latter does
not require a feasible or optimal annealing result. This is not full QUBO
energy-equivalence certification, a general solver-quality guarantee, or QAOA.
The [shared comparison API](baselines.md) runs this QUBO method alongside HLD,
partition-optimal and certified full-instance HiGHS. Both CLIs use fixed penalty
20.0; it may admit infeasible global minima. Bounded independent QUBO energy
and minimum tests are documented in the [QUBO reference](qubo.md).
