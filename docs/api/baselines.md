# Classical Selective-MCKP baselines

Public module: [baselines.py](../../src/quresal/baselines.py). Related:
[input/model](selective-mckp.md), [CLI](cli.md),
[spec 003 and evidence](../specs/003-classical-baseline-algorithms.md),
[upstream attribution](../../third_party/knapsack-hld/README.md).

## Python interface

```python
from pathlib import Path
from quresal.selective_mckp import load_selective_mckp_data
from quresal.baselines import (
    BaselineConfig,
    compare_baselines,
    solve_baseline,
    validate_baseline_result,
)

data = load_selective_mckp_data(Path("data/selective_mckp_4x2.json"))
comparison = compare_baselines(data, config=BaselineConfig(time_limit_s=5))
exact = solve_baseline(data, "highs")
validate_baseline_result(data, exact)
report = comparison.to_dict()
```

`solve_baseline(data: SelectiveMckpData, method: str, *, config: BaselineConfig |
None = None) -> BaselineResult` accepts `highs`, `partition_optimal`, or `hld`.
`compare_baselines(data, *, config=None) -> BaselineComparison` runs all three
in that order on identical data, with separate time limits. No package-root
re-exports, runtime downloads, upstream checkout, or isolated solver runtime
are required. The direct dependency is highspy1.15.1, already present in the
project lock graph; Python support remains >=3.11,<3.14.

The frozen `BaselineConfig` fields/defaults are:

| Field | Default | Validation/effect |
| --- | --- | --- |
| `partitions` | 2 | Positive int; effective K=min(value,N) |
| `hld_iterations` | 20 | Positive int |
| `hld_alpha` | .9 | Finite numeric in [0,1] |
| `hld_lambda_max` | None | Derived bound; optional finite positive numeric override |
| `time_limit_s` | 60.0 | Finite positive seconds per method |
| `solver_seed` | 7 | Integer in [0,2**31-2] |
| `batch_jobs` | 1 | Positive int; effective workers=min(value,K) |

Booleans are rejected as numeric arguments. Invalid configuration/method/input
raises `ValueError` naming the field. Direct data containers are revalidated,
including their nested tuple structure; the JSON loader contract remains
unchanged. The baseline-only numerical envelope requires B, coefficients and
all-profit/all-cost sums <=2**53-1. Backend model/numerical errors inside that
boundary are still possible and reported; it is not a guarantee for huge inputs.

Native settings are fixed: maximize, presolve on, output off, threads=1,
mip_rel_gap=0 and mip_abs_gap=0, with an explicit seed. Requested/effective
configuration and library versions are recorded. Defaults differ from the
paper's tuned parameters and its highspy1.14.0 environment.

## Algorithms and allocation semantics

HiGHS directly solves the selective binary MILP with N*M variables, one <=1
constraint per group and a weighted budget constraint. No QUBO conversion is
used. Public result choices use 0 for skip and j+1 for original JSON option j;
there is one index per group, preserving original ordering and duplicate options.

Partition-optimal uses K consecutive balanced batches, with the first N mod K
receiving one extra group. Each gets floor(B/K); integer remainder is unused.
Its name does not certify the original global problem. Metadata distinguishes
whether every partition subproblem was certified.

HLD preserves the released three phases: bounded bisection on lambda, per-batch
estimated Lagrangian demand and mixed budget allocation, then independent MILPs.
Per-class search uses strictly positive `p-lambda*c`, with original-order ties.
The default bracket upper bound is ceil(max p/c) over positive costs, floored
at 1; free-profit items are excluded from that bound. Overrides are used unchanged
and diagnostic flags record sufficient-bound comparison and upper-end saturation.

For positive total estimated demand C, batch k receives
floor(B*(1-alpha)/K + B*alpha*C_k/C); otherwise it receives floor(B/K).
Budget floors use rational arithmetic from str(alpha). Internal zero caps remain
zero and permit zero-cost choices; all caps sum to at most B. K=1 gets exactly
B. Both methods then recover the full-instance profit when their native solve
certifies, while retaining heuristic method/certificate labels.

Raw HLD uses sequential ordering, zero rebalance rounds, and no guarded maximum
against partition-optimal. HLD may underperform that comparator. Tiny instances
establish correctness, not paper-scale performance or quantum advantage.

## Results, validation and timeouts

`BaselineResult` is frozen, with these fields:

| Field | Meaning |
| --- | --- |
| `method`, `status` | Method; `optimal`, `feasible`, `timeout`, or `error` |
| `choices` | Length-N tuple of model indices, or None for error |
| `profit`, `total_cost` | Independently recomputed integers, or None for error |
| `feasible` | True only for a validated returned allocation |
| `proven_optimal` | Certified full-instance HiGHS only |
| `solution_source` | `solver`, `all_skip_fallback`, `mixed_fallback`, or None |
| `wall_time_s` | Entire method call through final validation |
| `metadata` | Source, versions, settings, native/batch/phase diagnostics and errors |

Frozen dataclasses do not make contained metadata dictionaries deeply immutable.
`to_dict()` produces JSON-compatible copies with array choices, null missing/
nonfinite diagnostics, and no nonfinite JSON numbers.

Native incumbents require validity/primal-status flags, a finite binary vector
within 1e-6 of 0/1, at most one original choice per group, independently feasible
integer cost, and consistent profit. Fractional relaxations are not repaired.
A full-instance certificate additionally requires native optimal termination,
a finite dual bound matching profit within 1e-6, and no method timeout/error.
Heuristic subproblem certificates never become global certificates. As with
MILP software generally, certification is under numerical solver tolerances.

A timeout without an incumbent returns explicit all-skip fallback. Decomposition
may mix validated native batches with skip fallbacks. Neither fallback certifies
optimality, including when its profit is zero. Invalid/fractional solutions or
native errors produce status error and null allocations/totals. A native
infeasible status is an error because all-skip is feasible for valid input.

One monotonic deadline includes validation, price search, allocation, model
construction, native work and postprocessing. Queued batches do not start native
work after expiry; native calls receive actual remaining time. In-flight calls
finish and are checked. Time limits are cooperative, with actual overruns
recorded; they are not process-kill deadlines. Error outranks timeout. A
certificate obtained after the deadline remains diagnostic, not an exact
reference for that run.

Metadata keys are `source`, `versions`, `config`, `native`, `timings`, `batches`,
`hld`, `deadline_exceeded`, and `error`; partition methods additionally expose
`partition_subproblems_optimal`. Non-applicable objects are null and batch lists
empty. Source includes the release/commit, original source SHA-256 hashes,
adaptation revision and applicable deviation IDs. Timings distinguish validation,
preparation, global build/native run or HLD phases, summed batch build/run, and
postprocessing. Overlapping timings are not additive; batch sums can exceed wall
time. Partial HLD diagnostics identify an incomplete phase after expiry.

`validate_baseline_result(data, result) -> None` raises ValueError for inconsistent
indices, totals, feasibility/status/certificate/fallback combinations or timing.
It independently checks full input schema and allocation arithmetic. Original
input files and budgets are never changed. No RAM compatibility layer remains.

## Comparison and persistence

`BaselineComparison` contains `config` (requested/effective), `results` (tuple
in method order), `metrics` (keyed by method), and `hld_vs_partition`.
Its `to_dict()` uses the same JSON conventions as individual results.

For a validated candidate P and certified global reference P*, absolute gap is
P*-P; percentage gap is 100*(P*-P)/P* for P*>0. A zero optimum has a null
percentage and an absolute gap. An unavailable certificate or candidate gives
null exact gaps and a reason. Candidate profit above a certified optimum raises
ValueError rather than being clamped. Resource utilization is cost/B.

HLD gain is P_HLD-P_PO; percentage uses P_PO only when positive. Negative gains
are retained. Zero denominators or unavailable pairs have null percentages and
explicit reasons. Fallback sources remain on the results. A single run does
not produce feasibility/success rates or aggregate benchmark claims.

The [CLI](cli.md) wraps results in a version1 JSON envelope with exact input-byte
hash, dataset metadata and CLI timings, and optionally persists it with overwrite
protection. Python callers can serialize `to_dict()` with `allow_nan=False`.

## Tests and source adaptations

Tests cover strict input/result/native checks, independently enumerated tiny
optima, the four-iteration HLD example, zero/free/tied cases, partition maps,
cooperative expiry, real/fake parallel execution, metric boundaries and CLI
publication failures. The saved 4x2 sample has exact profit34; a configured tiny
case has global/HLD profit10 and equal-partition profit5. These are independently
checked examples, not a general heuristic-optimality assertion.

The [attribution record](../../third_party/knapsack-hld/README.md) lists the
pinned sources and deviations: Quresal/Python adaptation, zero caps, strict
incumbents/certificates, rational floors/K=1, project/native settings and deadlines.
MIT notices and attribution are bundled in the wheel. See spec003 for actual
TDD, integration, compatibility and required-check evidence.
