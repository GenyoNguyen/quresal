# knapsack-hld attribution and adaptation

Pinned release **v1.1.2**, commit `c1764180c027f7e24ae8b134c01b96b15bc291df`.
Source: https://github.com/jkrajniak/knapsack-hld; paper DOI 10.1111/itor.70276.

MIT copyright (c) 2026 Jakub Krajniak; see LICENSE.

| Original source | SHA-256 | Quresal adaptation |
| --- | --- | --- |
| `code/solvers/hld.py` | `b2846bb94a3f49b59dfbf806d5944472a41bc3646ca2ab9d16121a5d196561a2` | `_baseline_decomposition.py` |
| `code/solvers/highs.py` | `5630244ace889c97cf088a35576d16dc80e29e79e820bab6e918b62c4f5eda74` | `_baseline_highs.py` |
| `code/heuristics/partition_optimal.py` | `5371e5aa5965afdb42f615d6fedb7191cc1d26b4b384aa7de606fde00dfb02c2` | `_baseline_decomposition.py` |
| `code/solvers/_milp_common.py` | `ec6dc9ca5d074c15eefc5a8a6472a22d1c3c14d652858f529d18eae34a4420bb` | `_baseline_types.py` |
| `code/solvers/base.py` | `23ab07f48f2b17c1fe38eb00baa8e161ae34394f77ec853f1c643a3473715ba1` | `_baseline_types.py` |
| `LICENSE` | `84a92984456d40f38f798c9cc699807a3f2af428b3dd233e4bd197018b9573c3` | `LICENSE` |

The adapter uses Quresal data/result types instead of importing the upstream
package or its Pydantic/registry dependencies. The MILP formulation, balanced
partitioning, lambda bisection and mixed allocation derive from these sources.

- **DEV-1:** Quresal data types and Python/dependency adaptation.
- **DEV-2:** Zero batch budgets; remove minimum-one clamps.
- **DEV-3:** Strict incumbent, certificate and merged-result validation.
- **DEV-4:** Rational budget floors and full-budget K=1.
- **DEV-5:** Project defaults and HiGHS 1.15.1 with one thread and zero MIP gaps.
- **DEV-6:** Shared cooperative deadlines and propagated termination status.

Defaults: K=2, iterations=20, alpha=.9, derived lambda maximum, seed7,
60s per method, one batch worker and one native thread. This is raw HLD with
no guarded wrapper or rebalancing. These adapted runs are not bit-for-bit
reproduction of the paper, whose lock used HiGHS 1.14.0.
