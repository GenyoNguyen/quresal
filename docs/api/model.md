# Data and allocation model

Source: [src/quresal/model.py](../../src/quresal/model.py).
Related references: [API index](README.md), [QUBO and solver](qubo.md).

This module remains the legacy RAM API. Upstream weighted configuration JSON
uses the separate [Selective-MCKP API](selective-mckp.md); the CLI detects
which path to use.

## Data format

`load_data` reads the legacy JSON shape below. Array order determines
workload and increment order in the model.

```json
{
  "name": "Example",
  "capacity_gb": 5,
  "workloads": [
    {
      "name": "web",
      "minimum_ram_gb": 2,
      "incremental_utilities": [10, 7, 4]
    }
  ]
}
```

`capacity_gb`, `minimum_ram_gb`, and each incremental utility are annotated
as integers. Every utility represents a separate optional 1 GB increment;
there is no cost field. Minimum RAM is reserved before these decisions, and
its utility is not included in the objective. Additional JSON fields are
ignored. This schema does not accept the target benchmark's `N`, `M`,
`items[i][j] = [profit, cost]`, and `B` as an allocation instance.

## Public data classes

All three classes use `@dataclass(frozen=True)`, with no field defaults.
The annotations describe intended types; they do not enforce validation at
construction. Frozen fields do not make the contained optimization problem
immutable.

```python
Workload(
    name: str,
    minimum_ram_gb: int,
    incremental_utilities: tuple[int, ...],
)
```

- `name`: display label; model variable names use indices instead.
- `minimum_ram_gb`: baseline allocation reserved for this workload.
- `incremental_utilities`: utility of each independently selectable
  additional GB, in input order. Different workloads may have different
  tuple lengths.

```python
AllocationData(
    name: str,
    capacity_gb: int,
    workloads: tuple[Workload, ...],
)
```

| Property | Type | Calculation |
| --- | --- | --- |
| `minimum_allocation_gb` | `int` | Sum of all `minimum_ram_gb` values |
| `additional_capacity_gb` | `int` | `capacity_gb - minimum_allocation_gb` |

Neither property clamps or validates its result. A negative additional
capacity remains negative.

```python
AllocationModel(
    data: AllocationData,
    problem: OptimizationProblem,
    variables_by_workload: tuple[tuple[str, ...], ...],
)
```

`problem` is a `qiskit_addon_opt_mapper.OptimizationProblem`.
`variables_by_workload[i][j]` contains the name of workload `i`'s increment
`j`, preserving both input orders. The returned problem remains mutable;
callers that mutate it must keep this mapping consistent themselves.

## `load_data`

```python
load_data(path: pathlib.Path) -> AllocationData
```

Reads `path.read_text()`, parses it with `json.loads`, constructs a
`Workload` for each entry, and converts the workloads and utility sequences
to tuples. Supply a `Path`, not a plain string. There are no optional
arguments, schema-version handling, unit conversions, or explicit runtime
type checks.

Exceptions are propagated rather than wrapped. They include filesystem or
text-decoding errors from `read_text`, `json.JSONDecodeError` for invalid
JSON, `KeyError` for missing required fields, and `TypeError` for some
incompatible container shapes. Wrong scalar types can survive loading and
fail later. Negative capacities or minima, excessive minima, empty
collections, duplicate names, and negative or unordered utilities are not
explicitly rejected.

## `build_allocation_model`

```python
build_allocation_model(data: AllocationData) -> AllocationModel
```

Creates an `OptimizationProblem(data.name)` with one binary variable
`ram_{i}_{j}` per utility. Variables are inserted in workload-major order:
all increments of workload 0, then all of workload 1, and so on. The
original decision vector uses that order. Its length is
`sum(len(w.incremental_utilities) for w in data.workloads)`.

For bit `x[i, j]` and utility `u[i, j]`, the model is:

```text
maximize    sum(u[i, j] * x[i, j])
subject to  sum(x[i, j]) <= data.additional_capacity_gb
            x[i, j] in {0, 1}
```

The single capacity constraint is named `additional_ram_capacity`; each
increment has unit cost. Choosing a later increment does not require any
earlier increment, and there are no per-workload one-hot or precedence
constraints. Decreasing utilities in the checked-in examples do not turn
these independent decisions into mutually exclusive configurations.

For any decoded vector, a workload's reported RAM is its minimum plus the
sum of its increment bits. The builder does not solve the problem, certify
feasibility, or validate the data first. Invalid coefficients or other
unsupported inputs may fail in the mapper dependency; those exceptions
are not caught. In particular, minima exceeding total capacity are not
repaired or rejected by a project-level validation step.

## Minimal example

```python
from pathlib import Path

from quresal.model import build_allocation_model, load_data

data = load_data(Path("data/ram_allocation_3x3.json"))
model = build_allocation_model(data)
assert data.minimum_allocation_gb == 6
assert data.additional_capacity_gb == 5
assert model.problem.get_num_vars() == 9
```

See [test_qubo.py](../../tests/test_qubo.py) for the current fixture-based
classical objective and feasibility checks.
