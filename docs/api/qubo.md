# QUBO conversion and simulated annealing

Source: [src/quresal/qubo.py](../../src/quresal/qubo.py).
Related references: [allocation model](model.md), [CLI](cli.md),
[API index and tested guarantees](README.md).

## Public data classes

Both classes use `@dataclass(frozen=True)` with no field defaults. Their
NumPy arrays and contained converter/model objects remain mutable; frozen
fields provide no deep immutability or array validation.

```python
QuboModel(
    allocation_model: AllocationModel | SelectiveMckpModel,
    converter: OptimizationProblemToQubo,
    linear: numpy.ndarray,
    quadratic: numpy.ndarray,
    constant: float,
)
```

For `n = number_of_variables`, `linear` has shape `(n,)` and `quadratic`
has shape `(n, n)` when produced by `build_qubo`. `constant` is the
converted objective's offset. The converter retains the interpretation
mapping back to the original model. QUBO variables can include auxiliary
slack bits, so `n` can exceed the original decision-variable count.

| Member | Signature/type | Behavior |
| --- | --- | --- |
| `number_of_variables` | Property returning `int` | `len(self.linear)` |
| `energy` | `energy(bits: numpy.ndarray) -> float` | Evaluates `constant + linear @ bits + bits @ quadratic @ bits` |

For `energy`, supply a one-dimensional binary vector of length `n` in
converted-variable order. The method performs no binary-value or shape
validation; compatible nonbinary numeric values are evaluated too, and
incompatible shapes/types may fail in NumPy. Use the entire quadratic
matrix exactly as returned. The energy is a penalized minimization
objective, not the original utility.

```python
QuboResult(bits: numpy.ndarray, energy: float)
```

`bits` from `solve_qubo` is a copied one-dimensional `numpy.int8` vector
of length `n`. `energy` is its incrementally tracked final energy. Results
constructed by callers are not checked for consistency between these
fields. No feasibility, optimality, sample history, or timing metadata is
stored.

## `build_qubo`

```python
build_qubo(
    model: AllocationModel | SelectiveMckpModel,
    penalty: float = 20.0,
) -> QuboModel
```

Constructs `OptimizationProblemToQubo(penalty=penalty)`, converts
`model.problem` to an unconstrained minimization problem, and extracts its
linear vector, quadratic matrix, and constant into a `QuboModel`. The
original allocation model and the configured converter are retained for
decoding.

`AllocationModel` is the [legacy RAM model](model.md);
`SelectiveMckpModel` is the [weighted exactly-one model](selective-mckp.md).
Both use the same conversion, annealing, and interpretation implementation.

Constraint elimination, slack-variable construction, variable ordering,
and maximization-to-minimization conversion are delegated to the installed
mapper. Do not hard-code slack counts or decode by slicing the QUBO vector;
use `interpret_allocation`. The existing fixtures yield 12 and 28 total
QUBO variables with the current converter, including 3 slack bits each.
The saved Selective-MCKP sample yields 16 QUBO variables from 12 decision
variables, including 4 slack bits with the current converter.

The function does not compute or validate a sufficient penalty. The default
`20.0` is used in legacy regressions. The Selective-MCKP CLI explicitly passes
`1 + sum(original profits)` (60 for the saved sample), following the conservative
integer-constraint bound in the problem statement. The function default is
unchanged; callers must select an appropriate penalty. Full QUBO equivalence
and penalty-bound certification are not covered by the workflow tests.
Approximate minimization can still return an
infeasible result even with a sufficient penalty. Conversion errors,
including mapper incompatibility errors, propagate to the caller.

## `solve_qubo`

```python
solve_qubo(
    qubo: QuboModel,
    reads: int = 256,
    sweeps: int = 2_000,
    seed: int = 7,
) -> QuboResult
```

Runs vectorized simulated annealing with `numpy.random.default_rng(seed)`:

1. Initialize `reads` independent random binary states, shape `(reads, n)`,
   and evaluate their initial energies.
2. Compute `scale = max(abs(linear).max(), abs(quadratic).max(), 1.0)`.
   Build `sweeps` geometrically spaced temperatures from `2 * scale`
   to `0.01`.
3. At each temperature, propose one randomly selected bit flip per read.
   Accept non-increasing energy changes, and accept increases with
   probability `exp(-change / temperature)`. Update the accepted states
   and their tracked energies.
4. Return the final state with the smallest tracked energy across reads
   (`numpy.argmin`, so the first final read wins a tie).

Here one "sweep" proposes one flip per read; it does not visit every bit.
Only final states are compared. The solver does not retain the best state
visited earlier, so the returned state need not be the best encountered
during annealing. Its reported energy is not recomputed on return and can
reflect floating-point accumulation.

A fixed seed makes random choices repeatable in the same numerical
environment; the default seed is `7`. The solver is heuristic: it does
not guarantee a global minimum, feasibility of the original constraints,
or optimal utility. It is a classical annealer, not QAOA or a quantum
execution backend.

Use a nonempty QUBO, a positive integer `reads`, and a nonnegative integer
`sweeps`. A zero-sweep call returns the best initial random state. There
are no explicit argument checks: empty coefficient arrays, zero reads,
invalid dimensions, invalid seeds, or negative sweep counts can fail in
NumPy. NumPy exceptions propagate; no project-specific exception type is
defined. There is no timeout, progress callback, feasible-sample filter,
or repair procedure.

## `interpret_allocation`

```python
interpret_allocation(qubo: QuboModel, result: QuboResult) -> numpy.ndarray
```

Calls `qubo.converter.interpret(result.bits)`, rounds with `numpy.rint`,
and casts to integers. It maps away auxiliary bits and returns the original
allocation variables in insertion order: workload-major/increment-major for
[RAM](model.md), or group-major/option-major (including skip at zero) for
[Selective-MCKP](selective-mckp.md). The output is a one-dimensional
integer array with length `qubo.allocation_model.problem.get_num_vars()`
for an unmodified model/converter pair.

Use the result from the same QUBO and converter. The function ignores
`result.energy`; it does not check vector compatibility, enforce capacity,
validate binary values, repair an allocation, or compute per-workload RAM.
Converter and NumPy errors propagate. Check feasibility explicitly:

```python
from quresal.qubo import build_qubo, interpret_allocation, solve_qubo

qubo = build_qubo(model)
result = solve_qubo(qubo)
allocation = interpret_allocation(qubo, result)
feasible, _, _ = model.problem.get_feasibility_info(allocation)
utility = model.problem.objective.evaluate(allocation)
```

The example assumes `model` was built as shown in [model.md](model.md).
See the [API index](README.md#existing-examples-and-tests) for the narrow
scope of the existing regression evidence.
