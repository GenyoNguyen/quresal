# Ising Hamiltonians

Source: [ising.py](../../src/quresal/ising.py). Related: [QUBO](qubo.md),
[quantum execution](qaoa.md), [spec 005](../specs/005-replace-annealing-with-qaoa.md).

`build_ising(qubo: QuboModel) -> IsingHamiltonian` converts the entire stored
quadratic matrix. For `E=c+l·x+xᵀQx`, collect `a_i=l_i+Q_ii` and
`b_ij=Q_ij+Q_ji` for i<j. With `x_i=(1-Z_i)/2`:

```text
offset = c + sum(a_i)/2 + sum(b_ij)/4
h_i = -a_i/2 - sum(incident b_ij)/4
J_ij = b_ij/4
scale = max(1, largest absolute h_i or J_ij)
operator = (sum(h_i Z_i) + sum(J_ij Z_i Z_j)) / scale
```

The frozen `IsingHamiltonian(operator, offset, scale, variable_names)` retains
a diagonal real `SparsePauliOp`, original energy offset, positive scale and
a unique name for every qubit. Zero coefficients do not remove variables;
a constant Hamiltonian retains a zero operator at full width.
Contained Qiskit objects remain mutable and execution revalidates them. Pauli
phases must remain canonical (zero); express signs in coefficients, as Qiskit's
normal `SparsePauliOp("-Z")` construction does. Direct phase mutation is rejected.

`energy(bits)` evaluates diagonal Pauli parities directly and restores
`offset + scale*normalized_energy` without constructing a dense matrix.
It requires binary bits in converted variable order. Invalid widths, nonfinite
or symbolic coefficients, non-diagonal/complex operators, duplicate/mismatched names and
invalid scale/offset raise `ValueError`.

A count string writes qubit 0 on the right. Convert it to a vector by reversing
the label; do not reverse the model's variable list. The quantum layer preserves
logical classical-bit meaning through physical routing.

Independent tests cover both QUBO triangles/diagonal, constants, slack and
special mapper shortcuts, and full-width constant operators. For
c=5, l=(-1,2), Q=[[2,3],[7,-4]], offset=7 and scale=3; the original energies
of vectors 00,10,01,11 are 5,6,3,14.
