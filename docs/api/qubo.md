# QUBO conversion and simulated annealing

Source: [qubo.py](../../src/quresal/qubo.py). Related:
[allocation model](selective-mckp.md), [shared comparisons](baselines.md),
[CLI](cli.md), [API index and tested guarantees](README.md).

## Public data classes

Both classes are frozen dataclasses. Contained arrays and model/converter objects
remain mutable; direct construction performs no deep validation.

```python
QuboModel(
    allocation_model: SelectiveMckpModel,
    converter: OptimizationProblemToQubo,
    linear: numpy.ndarray,
    quadratic: numpy.ndarray,
    constant: float,
    variable_names: tuple[str, ...] = (),
)
QuboResult(
    bits: numpy.ndarray,
    energy: float,
    timed_out: bool = False,
    sweeps_completed: int | None = None,
)
```

The appended defaults preserve existing positional construction. For a built
QUBO with `n` variables, `linear` has shape `(n,)`, `quadratic` has shape `(n,n)`,
and `variable_names` identifies every converted bit in order. Auxiliary names
are emitted by the installed mapper; their spelling is not a separate stable
Quresal convention. `number_of_variables` returns `len(linear)`.

`energy(bits)` evaluates `constant + linear @ bits + bits @ quadratic @ bits`.
Use the entire quadratic matrix and a one-dimensional binary vector of length
`n`. This low-level method does not validate shape or binary values. The energy
is a penalized minimization objective, not original profit.

Solver results contain a copied `numpy.int8` binary vector, incrementally tracked
energy, deadline flag, and actual number of completed sweeps. Directly constructed
results may leave the count unknown (`None`). They contain no feasibility,
optimality certificate, sample history, or wall time. Shared comparisons add
those diagnostics and independently recompute the energy.

## `build_qubo`

```python
build_qubo(model: SelectiveMckpModel, penalty: float = 20.0) -> QuboModel
```

Converts `model.problem` using `OptimizationProblemToQubo(penalty=penalty)`,
extracts its linear/quadratic coefficients, constant and names, and retains the
original model and converter for interpretation. Maximization becomes
minimization. The API accepts an explicit scalar override; both CLIs and the
shared `qubo` method use the fixed API default **20.0**. There is no automatic
bound, penalty tuning, normalization, retry, or CLI penalty override.

For the general weighted budget, with zero choices included, the formulation is

\[
E(x,z)=-\sum_{i,j}p_{ij}x_{ij}
 +P\sum_i(\sum_jx_{ij}-1)^2
 +P(\sum_{i,j}c_{ij}x_{ij}+s(z)-B)^2.
\]

The installed mapper represents slack `0..B` with bounded binary weights:
for `k=floor(log2(B))`, use the powers `2**0` through `2**(k-1)` followed by
`B-(2**k-1)`. The prefix is empty for `B=1`. For example, `B=4` gives
`(1,2,1)` and `B=10` gives `(1,2,4,3)`. Duplicate representations are possible.
The saved sample has 12 allocation variables and 16 converted variables.

The mapper can use equivalent constraint penalties without slack for special
cases. A unit-cost budget `sum(x)<=1` with at least two nonzero terms uses
`P*sum(x[a]*x[b] for a<b)`. Its zero-penalty set expresses the same constraint,
but energies on invalid assignments can differ from the slack polynomial.
Count actual converted bits and use the converter to decode them.

A fixed penalty does not guarantee feasible global minima. For one group with
options `[[21,1],[21,1]]` and `B=2`, a legal choice has energy -21, while selecting
both gives `-42+20=-22`. The problem statement's conservative sufficient bound
is `P > sum(original profits)`; default 20 does not meet that bound for every
input. Not meeting a sufficient bound alone does not prove failure on a given
instance. Even a sufficient penalty cannot guarantee that annealing finds a
feasible or optimal result. Conversion errors propagate from this low-level API;
the shared adapter reports execution errors explicitly.

## `solve_qubo`

```python
solve_qubo(
    qubo: QuboModel,
    reads: int = 256,
    sweeps: int = 2_000,
    seed: int = 7,
    *,
    deadline: float | None = None,
) -> QuboResult
```

Runs vectorized classical simulated annealing with `numpy.random.default_rng(seed)`:

1. Initialize `reads` independent random binary states and evaluate energies.
2. Set `scale=max(max(abs(linear)), max(abs(quadratic)), 1)` and create
   `sweeps` geometric temperatures from `2*scale` to `0.01`.
3. At each temperature, propose one bit flip per read. Accept non-increasing
   changes and probabilistically accept increases using `exp(-change/T)`.
4. Return the lowest-energy current read; the first read wins a tie.

One sweep is one proposed flip per read, not a visit to every bit. Only current
states are compared; the solver does not retain the best previously visited
state or filter for feasibility. Tracked energy can accumulate floating-point
roundoff. A fixed seed is repeatable in the same numerical environment;
unexpired deadline calls preserve the original random sequence and schedule.
This is not QAOA or a quantum execution backend.

`deadline=None` keeps work-count-only behavior. Otherwise pass a finite Python
int/float absolute `time.perf_counter()` deadline; Boolean/nonfinite values raise
`ValueError`. Expiry before initialization raises `TimeoutError`. Checks before
each sweep and before return stop with the best current read, `timed_out=True`,
and actual completed count. Initialization and other in-flight vector operations
can overrun; this is a cooperative deadline, not process termination.

Use a nonempty QUBO, positive integer reads, and nonnegative integer sweeps.
Zero sweeps returns the best initialized read. Apart from deadline validation,
the low-level API retains NumPy's argument/error behavior. The shared configuration
validates work counts and seeds. There is no progress callback or repair.

## `interpret_allocation`

```python
interpret_allocation(qubo: QuboModel, result: QuboResult) -> numpy.ndarray
```

Uses `qubo.converter.interpret(result.bits)`, rounds with `numpy.rint`, and casts
to integers. The result follows original variable insertion order: group-major,
option-major, including the skip. Auxiliary bits are mapped away. Use the model,
converter and result from the same conversion, not a sliced QUBO vector.

The function ignores result energy/deadline fields and does not validate or
repair feasibility or compute totals. Check original constraints explicitly,
or use the shared [baseline interface](baselines.md), which validates bits,
decodes through this API and independently computes integer totals.

## Verification boundary

[QUBO tests](../../tests/test_qubo.py) exhaustively compare tiny-case energies
against independent arithmetic, including constants, signs, slack boundaries,
unit-budget shortcuts, feasible optima and the fixed-penalty counterexample.
Every enumerated QUBO has at most 10 bits. Controlled-clock tests cover deadlines
and seeded regressions. The existing sample round-trip test also exercises an
explicit custom penalty; its override does not change the runners' fixed default.
These are bounded correctness checks, not universal numerical certification,
annealing quality guarantees, or paper-scale experiments. See
[spec 004](../specs/004-integrate-qubo-comparisons.md) for execution evidence.
