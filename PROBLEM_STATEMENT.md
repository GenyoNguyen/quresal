# Static Discrete Resource Allocation with Multiple-Choice Knapsack

This document defines the resource-allocation problem, its QUBO formulation,
and the plan for evaluating a QAOA implementation against the selected
classical baseline.

## 1. Problem Statement

This project studies **static, discrete resource allocation under a single
shared budget**. Each recipient has a finite set of configurations. Each
configuration has a known resource cost and a known utility. The objective
is to select configurations that maximize total utility without exceeding
the available budget.

The selected benchmark is the **Selective Multiple-Choice Knapsack Problem
(Selective-MCKP)**: at most one configuration may be selected per recipient,
and a recipient may be skipped. An equivalent exactly-one MCKP formulation
adds a zero-cost, zero-utility option to each recipient. That option makes
skipping explicit without changing the original optimization problem.

All recipients, costs, utilities, and the budget are fixed before solving.
There is no time index, scheduling decision, or assignment of tasks to
individual cluster nodes. Costs are generic resource units; the benchmark
does not require interpreting them as measured RAM consumption.

## 2. Selected Dataset and Baseline Paper

The dataset source and algorithmic baseline are from Jakub Krajniak (2026),
[*A hybrid Lagrangian-decomposition algorithm for the large-scale selective
multiple-choice knapsack problem*](https://doi.org/10.1111/itor.70276),
International Transactions in Operational Research.

Use the paper's reproducibility package,
[`knapsack-hld`, release v1.1.2](https://github.com/jkrajniak/knapsack-hld/releases/tag/v1.1.2),
and its
[deterministic instance generator](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/instances/generator.py).
The [data archive](https://doi.org/10.5281/zenodo.20722280) contains results
and a seed/checksum manifest; the benchmark instances are regenerated rather
than distributed as materialized instance files.

The quantum experiments will use **small instances generated with this
released generator**. These are adaptations of the paper's benchmark family,
not a reproduction of its large-scale experiments.

### 2.1 Dataset interpretation

Each upstream JSON instance contains:

| Field | Meaning |
| --- | --- |
| `N` | Number of recipient groups (decision classes) |
| `M` | Number of generated configurations per group, excluding the added zero option |
| `items[i][j]` | `[profit, cost]` for configuration `j` of group `i` |
| `B` | Total resource budget |
| `correlation` | Profit/cost regime: `uncorrelated`, `weakly`, `strongly`, or `inversely_strongly` |
| `f` | Budget factor used to generate `B` |
| `seed`, `generator_version` | Generation metadata |

Profit is the allocation utility, and cost is its resource consumption.
Configurations are mutually exclusive alternatives, not increments that can
be added together. The data do not assume diminishing marginal utility or
any continuous utility curve.

The generator draws positive integer profits and costs bounded by an
amplitude parameter `R` (default 1000). Its budget is

\[
B = \max\left(1,\operatorname{round}(f N \bar c)\right),
\]

where \(\bar c\) is the mean cost over all generated configurations, before
adding zero options. Smaller `f` gives a tighter budget. Preserve the
upstream `[profit, cost]` order. Record `R` separately alongside the saved
instance and generator parameters, since the upstream JSON schema does not
include it.

## 3. Technical Formulation

Let:

- \(N\) be the number of recipient groups.
- \(M\) be the number of generated configurations per group.
- \(p_{ij}\) be the profit of configuration \(j\) in group \(i\).
- \(c_{ij}\) be its integer resource cost.
- \(B\) be the fixed shared budget.
- \(x_{ij}\in\{0,1\}\) indicate whether that configuration is selected.

The upstream Selective-MCKP is

\[
\begin{aligned}
\max_x\quad & \sum_{i=1}^{N}\sum_{j=1}^{M} p_{ij}x_{ij} \\
\text{subject to}\quad
& \sum_{j=1}^{M}x_{ij}\le 1, && i=1,\ldots,N, \\
& \sum_{i=1}^{N}\sum_{j=1}^{M}c_{ij}x_{ij}\le B, \\
& x_{ij}\in\{0,1\}.
\end{aligned}
\]

### 3.1 Equivalent exactly-one allocation model

Add configuration \(j=0\) to each group with
\(p_{i0}=c_{i0}=0\). The quantum allocator then solves

\[
\begin{aligned}
\max_x\quad & \sum_{i=1}^{N}\sum_{j=0}^{M} p_{ij}x_{ij} \\
\text{subject to}\quad
& \sum_{j=0}^{M}x_{ij}=1, && i=1,\ldots,N, \\
& \sum_{i=1}^{N}\sum_{j=0}^{M}c_{ij}x_{ij}\le B, \\
& x_{ij}\in\{0,1\}.
\end{aligned}
\]

Selecting option zero corresponds exactly to skipping a group upstream.
Dropping zero selections recovers the original solution with the same cost
and profit. Requiring one of the original positive-cost options instead
would change the benchmark and can make a tight-budget instance infeasible.

If a later application requires guaranteed minimum resources, fixed minima
can be reserved before allocating the remaining budget. Such minima are
not part of the selected benchmark data.

### 3.2 Objective and resource interpretation

The objective maximizes total profit, not the amount of resource consumed.
An optimal allocation may leave some budget unused. Use the supplied
profits and costs directly; adding priority weights, imposing concavity,
or replacing configuration costs with unit costs changes the problem.

This is a single pooled-resource model. Task placement would additionally
require node-assignment variables and separate capacity constraints for
each node, which are outside the present experiment.

### 3.3 From the Allocation Model to QUBO

The configuration choices are already discrete, so no discretization of a
continuous allocation is needed. Use one binary variable for each option,
including option zero, and a nonnegative integer slack \(s\) to turn the
budget inequality into an equality:

\[
\sum_{i=1}^{N}\sum_{j=0}^{M}c_{ij}x_{ij}+s=B.
\]

Represent \(s\) with binary variables covering every integer from zero to
\(B\). A penalty-based QUBO minimizes

\[
\begin{aligned}
E(x,s)={}&-\sum_{i=1}^{N}\sum_{j=0}^{M}p_{ij}x_{ij} \\
&+A\sum_{i=1}^{N}\left(\sum_{j=0}^{M}x_{ij}-1\right)^2 \\
&+D\left(\sum_{i=1}^{N}\sum_{j=0}^{M}c_{ij}x_{ij}+s-B\right)^2.
\end{aligned}
\]

The negative profit term converts maximization to minimization. The two
penalties enforce exactly one option per group and the shared budget.
Because all coefficients in the constraints are integers, choosing both
penalties greater than \(\sum_{i,j}p_{ij}\) is a conservative sufficient
bound for a feasible global minimum. Smaller penalties may be investigated
only after checking that they preserve the constrained optimum.

The one-hot representation uses \(N(M+1)\) allocation bits, plus slack bits.
Count every auxiliary bit when sizing a QAOA simulation. Validate the QUBO's
minimum against the exact constrained solution on small instances before
evaluating approximate solvers.

## 4. Research Plan

### 4.1 Research objective

The central research question is:

> How effectively can QAOA solve static Selective-MCKP resource allocation,
> compared with HLD and an exact classical reference, in terms of solution
> quality, feasibility, computational cost, and scalability?

The work proceeds through the following stages:

1. Generate and save small instances from the pinned upstream generator,
   recording all generation parameters and checksums.
2. Construct the equivalent exactly-one model with explicit zero options.
3. Obtain exact classical solutions and verify the conversion preserves
   costs, profits, and feasible decisions.
4. Encode the model as a QUBO and validate its penalties and slack encoding.
5. Map the QUBO to an Ising Hamiltonian and implement QAOA using Qiskit.
6. Run HLD and the exact reference on the same instances.
7. Evaluate repeated quantum runs and increase problem size within the
   available simulation or hardware limits.

The current code supports generated/saved inputs, weighted mutually exclusive
configurations with explicit skips, sufficient-penalty QUBO conversion,
normalized Ising Hamiltonians and local Aer QAOA (GPU default, explicit CPU)
with FakeKingston connectivity, native gates and packaged noise. HiGHS, HLD and partition-optimal
comparisons retain original coefficients/budgets. Annealing and RAM compatibility
are removed. Bounded exact checks, sample accounting and cooperative deadlines
are implemented. Spec 005 records observed verification and saved-sample resource
acceptance; broader numerical certification, repeated experiments and hardware
execution remain research work. Spec 006 records configurable compilation,
threading, branching/fusion and GPU batching, GPU setup/integration evidence
and bounded performance acceptance without reducing work or noise fidelity.

### 4.2 Evaluation and baselines

Compare all methods on identical costs, profits, and budgets:

1. **HLD (selected paper baseline):** Use the released implementation. HLD
   estimates a Lagrangian resource price, partitions groups into batches,
   allocates batch budgets using the estimated demand, and solves the
   resulting subproblems with an open-source MILP solver such as HiGHS.
   Run it on the original selective instance and map skipped groups to
   zero options for comparison.
2. **Exact HiGHS reference:** Solve the complete constrained instance to
   proven optimality. This supplies the reference objective for the small
   quantum experiments; an HLD result is not an optimality certificate.
3. **QAOA:** Solve the equivalent one-hot QUBO and evaluate decoded samples
   against the original allocation constraints.

Record the HLD configuration, partition count, solver versions, thread
counts, and time limits. Keep the partition count no greater than `N` and
identify changes from the paper's released settings. With one partition,
HLD reduces to a full-instance MILP solve; tiny instances cannot establish
the paper's claimed large-scale decomposition benefits. If the released
`guarded_hld` wrapper is evaluated, label it separately from raw HLD.

Useful evaluation metrics include:

- **Total profit:** Report for feasible allocations in original units.
- **Optimality gap:** For positive exact optimum \(P^*\), report
  \(100(P^*-P)/P^*\) percent. If \(P^*=0\), report the absolute gap.
- **Feasibility rate:** Fraction of samples satisfying both group choices
  and the shared budget. Report any repair procedure separately.
- **Optimal-solution success rate:** Fraction of runs or samples attaining
  the exact optimum, with the denominator stated.
- **Resource utilization:** Selected cost divided by `B`.
- **Runtime:** Separate encoding, classical optimization, quantum circuit
  execution, and post-processing; include end-to-end wall time.
- **Scalability:** Vary group count, options per group, budget factor, and
  coefficient range; report the resulting total qubit count.

Use multiple instance seeds and independent quantum runs. Report average
performance and variability alongside the best feasible sample. Small-instance
comparisons do not establish quantum advantage at the paper's original scale.

### 4.3 Initial experimental configuration

| Parameter | Initial value |
| --- | --- |
| Dataset family | Released Selective-MCKP generator, v1.1.2 |
| Recipient groups `N` | 4 |
| Generated options per group `M` | 2 |
| Explicit zero options | 1 per group, added after generation |
| Profit/cost amplitude `R` | 10 |
| Correlation | `uncorrelated` |
| Budget factor `f` | 0.5 |
| Instance seed | 7 |
| Budget `B` | Computed by the generator from the generated costs |
| Allocation bits | 12, plus budget-slack bits |
| Quantum algorithm | QAOA |
| Quantum simulation | GPU Qiskit Aer by default (explicit CPU alternative), FakeKingston native gates/connectivity/noise |
| Classical comparisons | Released HLD and exact HiGHS |

Start by validating this instance. Then expand to `N` from 3 to 5, `M` from
2 to 3, all four correlation regimes, `f` in {0.25, 0.5, 0.75}, and instance
seeds 0 through 9 as the qubit budget permits. Save the generated inputs so
all methods receive the same instances. These reduced sizes and `R=10`
are project settings, not the paper's original benchmark configuration.

### 4.4 Scope and assumptions

- One fixed shared resource budget and a known set of recipient groups.
- Finite, deterministic configuration costs and profits, with no time index.
- At most one original option per group, represented by exactly one option
  after adding the explicit zero choice.
- Additive profit with no cross-recipient interactions.
- Arbitrary integer option costs; no unit-increment or concavity assumption.
- Synthetic benchmark data, without claims of measured application performance.
- No task placement, migration, workload arrivals, or multiple resource types.

These assumptions define a controlled allocation benchmark for evaluating
the quantum formulation against reproducible classical methods.
