# QUBO conversion and allocation decoding

Source: [qubo.py](../../src/quresal/qubo.py). Related:
[model](selective-mckp.md), [Ising](ising.md), [QAOA](qaoa.md).

`QuboModel` is a frozen container holding the original allocation model,
mapper converter, linear vector, full quadratic matrix, constant and converted
variable names. Its contained arrays/converter remain mutable.
`number_of_variables` counts allocation and auxiliary variables.
`energy(bits)` evaluates `constant + linear @ bits + bits @ quadratic @ bits`;
it is a penalized minimization objective, not original profit.

## Construction and penalties

`build_qubo(model: SelectiveMckpModel, penalty: float | None = None) -> QuboModel`

The automatic penalty is one plus the Python integer sum of all original
profits. Explicit overrides must be finite, representable Python int/float
values strictly greater than that sum; Boolean, nonfinite, insufficient and
overflowing values raise `ValueError` naming penalty. Nonfinite converted
coefficients are rejected. Both CLIs always use automatic penalties.

With bounded integer slack, the energy is

```text
-profit + P*sum((group_choice_count-1)**2)
        + P*(selected_cost+slack-B)**2
```

The mapper's special unit-budget shortcut can omit slack and use pairwise
constraint penalties. Its invalid-state energies can differ from the slack
polynomial. Preserve converted names/order and use the converter for decoding.
For budget B, ordinary bounded slack weights are powers of two followed by the
remaining weight: B=4 gives (1,2,1); B=10 gives (1,2,4,3).
The saved sample has 12 allocation variables and 16 converted bits.

The sufficient penalty protects feasible global minima in exact arithmetic;
squared floating-point coefficients are not universally certified, and QAOA
can still return infeasible or suboptimal samples. Historically P=20 permitted
a double selection of two profit-21 items at energy -22, below legal -21.
That explicit override is now rejected; automatic P=43 gives double-selection
energy 1 and legal global minimum -21.

## Decoding

`interpret_allocation(qubo: QuboModel, bits: numpy.ndarray) -> numpy.ndarray`

Requires a one-dimensional binary vector of the full converted width. Invalid
shape/nonbinary values raise `ValueError`. Converter interpretation removes
auxiliaries; the output is rounded to integer allocation bits in original
group-major/option-major order, including skips. It does not repair or certify
feasibility. The shared adapter independently checks original integer totals.

The annealing solver and `QuboResult` were removed, without aliases.
Tiny exhaustive tests check independent energies/minima, slack, shortcuts and
strict penalties; they do not establish general numerical certification.
