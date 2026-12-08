# HLD for Selective Multiple-Choice Knapsack

Jakub Krajniak's Hybrid Lagrangian Decomposition (HLD) uses a Lagrangian
dual price to distribute the common budget across batches. Each batch solves
a smaller MILP under its own budget. The decomposition lets batches run
independently and measures the profit lost when the budget is split equally.
The paper appeared in Early View on September 28, 2026. Wiley identifies the
MIT-licensed v1.1.2 code at commit `c1764180c027f7e24ae8b134c01b96b15bc291df`.
[Paper and Data Availability](https://onlinelibrary.wiley.com/doi/10.1111/itor.70276#data-availability-statement) ·
[GitHub v1.1.2](https://github.com/jkrajniak/knapsack-hld/releases/tag/v1.1.2) ·
[Zenodo code archive](https://doi.org/10.5281/zenodo.21924747).

## Problem and algorithm

For $N$ groups, option $j$ in group $i$ has profit $p_{ij}$ and cost
$c_{ij}$. Set $x_{ij}=1$ when that option is selected. Each group may be
skipped, and the total cost must fit the budget $B$.

$$
\max_{x\in\{0,1\}^{N\times M}}\ \sum_{i,j}p_{ij}x_{ij},
\qquad \sum_j x_{ij}\leq 1\ \ (i=1,\ldots,N),
\qquad \sum_{i,j}c_{ij}x_{ij}\leq B.
$$

```mermaid
flowchart LR
    A[Groups and budget B] --> B[Estimate the dual price by bisection]
    B --> C[Estimate costs and split the budget across batches]
    C --> D[Solve each batch MILP under its budget]
    D --> E[Combine the selections and check the original budget]
```

1. **Estimate the dual price.** For a price $\lambda\geq0$, each group
   selects the option with the largest $p_{ij}-\lambda c_{ij}$ if that
   value is positive. The total cost of the dual selections is nonincreasing
   in $\lambda$, so the implementation uses bisection. The function
   $U(\lambda)=\lambda B+\sum_i\max(0,\max_j(p_{ij}-\lambda c_{ij}))$
   upper-bounds the optimal profit. For every feasible solution,
   $\lambda(B-\sum c_{ij}x_{ij})$ is nonnegative, and $U(\lambda)$ maximizes
   the resulting objective after relaxing the budget constraint.
   [HLD phase 1](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/solvers/hld.py#L307-L362).
2. **Split the budget.** If the dual selections in batch $k$ cost $C_k$ and
   $\sum_\ell C_\ell>0$, its budget before rounding is
   $B[(1-\alpha)/K+\alpha C_k/\sum_\ell C_\ell]$. The solver splits the
   budget equally if the total estimated cost is zero. Partition-Optimal
   always uses equal shares and provides a baseline for the allocation step.
   [HLD allocation](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/solvers/hld.py#L365-L406) ·
   [Partition-Optimal](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/heuristics/partition_optimal.py).
3. **Optimize each batch.** HiGHS uses the original profit and a hard budget
   constraint in each batch. The combined solution is heuristic for the full
   problem because the allocation restricts transfers between batches. Phase 1
   scans $NM$ options per bisection step. Phase 3 solves NP-hard subproblems
   and typically dominates runtime. All three phases are classical.
   [HiGHS MILP](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/solvers/highs.py#L131-L152) ·
   [HLD phases 2–3](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/solvers/hld.py#L165-L278).

**Guarded HLD** runs Partition-Optimal first. The guard skips HLD when
$(U-P_{\mathrm{PO}})/U$ is below $0.5\%$. When the guard runs HLD, it gives
HLD the remaining time, then chooses the higher-profit solution and breaks
ties in favor of Partition-Optimal. The bound certifies the quality of a
feasible Partition-Optimal solution. The runtime includes that initial solver
call. [Guard implementation](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/solvers/guarded_hld.py#L138-L198).

## Configuration and commands

| Configuration | Bisection steps | $\alpha$ | Requested batches | Upper endpoint for $\lambda$ |
|---|---:|---:|---:|---|
| `HldAdapter()` | 20 | 0.9 | 8 | Computed per instance |
| `GuardedHldAdapter()` | 35 | 0.998 | 8 | Computed per instance |
| Paper's SMAC configuration | 35 | 0.998 | 58 | 80.745 |

The number of batches is capped at the number of groups. The computed upper
endpoint is $\lceil\max_{c_{ij}>0}p_{ij}/c_{ij}\rceil$ for positive-cost
data. A manually configured endpoint can be too low, in which case the search
may reach it without raising a warning. Version v1.1.2 corrects the bound's
description in the code and changes the chart to report the median.
[Author configuration](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/configs/hld_smac_best.json) ·
[Release notes](https://github.com/jkrajniak/knapsack-hld/releases/tag/v1.1.2#changes-since-v111).

From `implement/Krajniak`, use Git, `uv`, and Python 3.12. The runner uses
the original adapters in the official checkout and the upstream `uv.lock`.
Pass `--data` to download the Zenodo archive for the manifest-selected cases.

```bash
bash setup.sh --data
PYTHONPATH=.upstream/code .upstream/.venv/bin/python -B run_study.py demo
PYTHONPATH=.upstream/code .upstream/.venv/bin/python -B run_study.py archive
PYTHONPATH=.upstream/code .upstream/.venv/bin/python -B run_study.py rounding
```

Each solver call uses one HiGHS 1.14.0 thread and a configured limit of
10 seconds. The runner recomputes profit and cost from the selected options
in the original instance. For feasible solutions with a HiGHS optimality
certificate, `gap_pct` is $100(P^*-P)/P^*$. The `wall_s` field measures the
whole solver call, including model construction. [Runner](run_study.py).

## Worked example

The example has four groups with two options each, all costing 4. The highest
profit in each group is 12, 11, 3, and 2, respectively. It splits the groups
in order into two batches under a total budget of 9. An equal split $(4,4)$
leaves room for only one of the two high-profit groups. HLD allocates $(8,1)$
and selects both. [Detailed results](demo.csv).

| Method | Profit | Cost | Gap (%) |
|---|---:|---:|---:|
| Global HiGHS | 23 | 8 | 0 |
| Partition-Optimal | 15 | 8 | 34.78 |
| HLD | 23 | 8 | 0 |
| Guarded HLD | 23 | 8 | 0 |

### Benchmark with 200 groups

The runner selects all 24 `test` instances in the manifest with $N=200$,
$M=5$, and $f\in\{0.25,\,0.50\}$, covering four correlation types and three
seeds per combination. It runs all four methods on each instance. HLD,
Guarded HLD, and Partition-Optimal use $K=58$, sequential batches, and HiGHS.
HLD uses the archived SMAC configuration. Global HiGHS certifies 22 of 24
optima. [Per-instance results](benchmark.csv).

| Method | Feasible solutions | Median gap on 22 paired cases (%) | Median time over 24 runs (s) |
|---|---:|---:|---:|
| Global HiGHS | 24/24 | 0 | 0.528 |
| Partition-Optimal | 24/24 | 11.864 | 0.447 |
| HLD | 24/24 | 0.660 | 0.284 |
| Guarded HLD | 24/24 | 0.660 | 0.698 |

The guard chose HLD on all 24 runs, returning the same profit as HLD and
taking longer because it also ran Partition-Optimal. These results use
the small-instance set on an Intel Xeon Silver 4514Y with Python 3.12.13.
The CSV retains the two feasible HiGHS incumbents that reached the time
limit. The gap calculation uses the 22 certified optima.

### Main benchmark from the paper

The replay uses the 6,300 test instances listed in the Zenodo CSV. HLD and
Partition-Optimal run at all three sizes of 1,000, 10,000, and 100,000 groups.
Global HiGHS runs at the two smaller sizes. This totals 16,800 solves.
Each solve regenerates the instance from its configuration and seed, uses a
single HiGHS thread, and has a 60-second solver limit. HLD uses the SMAC
configuration with $K=58$, and Partition-Optimal uses $K=8$. Batches run
sequentially per instance, with parallelism across solves. Outer wall time
includes instance generation and model construction.
[Paper protocol, sections 3.7 and 4.7](https://onlinelibrary.wiley.com/doi/pdfdirect/10.1111/itor.70276#page=12) ·
[Full benchmark runner](run_full_benchmark.py).

From `implement/Krajniak`, inspect progress and export completed runs.

```bash
.upstream/.venv/bin/python -B run_full_benchmark.py status
.upstream/.venv/bin/python -B run_full_benchmark.py export
```

The reference run used 16 worker processes. The runner saves completed
solves in `.full-run/results.sqlite3`. The `export` command writes
`.full-run/partial.csv`, and the runner writes `.full-run/results.csv`
after completing all solves. Resume an interrupted session with the same
state directory and code version.

```bash
PYTHONPATH=.upstream/code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .upstream/.venv/bin/python -B run_full_benchmark.py run --jobs 16
```

## Reproduced limitation in v1.1.2

Applying `max(1, floor(share))` can make the total batch budget exceed $B$.
With $B=10$, $K=3$, and (profit, cost) pairs $(100,9),(1,1),(1,1)$,
HLD assigns $(9,1,1)$. HLD and Guarded HLD both return profit 102,
cost 11, and status `feasible`. The validator flags both allocations as
over budget. Global HiGHS returns optimal profit 101 at cost 10. The
upstream benchmark validates solutions before writing results.
[Reproduction case](rounding.csv) ·
[Budget rounding](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/solvers/hld.py#L387-L406) ·
[Upstream benchmark validation](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/scripts/run_final_experiments.py#L245-L272).

## Data provenance and reproduction

The CC BY 4.0 v1.2 archive contains per-instance results, aggregate tables,
and a bounded manifest. Its manifest has 218 entries: 200 instances of 200
groups, three of 10,000 groups, and 15 of 100,000 groups. The main upstream
grid contains 9,000 instances before splitting. The archive's `instances/`
directory contains the manifest and schema.
[Data archive v1.2](https://doi.org/10.5281/zenodo.21107049) ·
[Main grid configuration](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/scripts/configs/archive_full.yaml).

Regenerating the same instance twice gives identical decompressed JSON and
different SHA-256 hashes for the gzip files. The v1.1.2 writer stores the
temporary filename and timestamp in the gzip header. The manifest hashes
the compressed file on disk, so a newly generated manifest verifies the
new archive. The benchmark records separate checksum columns for the
regenerated JSON and the gzip hash from the published manifest.
[Instance writer](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/instances/io.py#L35-L56) ·
[Manifest verification](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/instances/manifest.py#L116-L145).

Under the authors' benchmark design, the paper reports a paired median gap
below 0.1% against HiGHS up to 10,000 groups. At 100,000 groups, HLD
improves over Partition-Optimal by a median of 17.19% across 2,046 comparable
pairs, and 81.14% of the HLD runs at that size reach the 60-second limit.
Reproducing the ECDF with the v1.1.2 script and Zenodo CSV yields the same
median gain. The `savefig.bbox: tight` setting keeps the full title in the PDF.
[Paper abstract](https://onlinelibrary.wiley.com/doi/10.1111/itor.70276#abstract) ·
[Reproduced figure](paper_figures/hld_vs_partition_paired_gains.pdf) ·
[Figure statistics](paper_figures/hld_vs_partition_paired_gains.meta.json).

```bash
tar --warning=no-unknown-keyword -xOzf .zenodo-data.tar.gz \
  knapsack-hld-dataset-v1.2/results/final_experiments_pinned_unpacked/paired_profit_gaps.csv \
  > .upstream/published-pairs.csv
MPLBACKEND=Agg MATPLOTLIBRC=paper_figures/matplotlibrc \
  .upstream/.venv/bin/python -B .upstream/scripts/make_figures.py \
  --only hld_vs_partition_paired_gains --paired-csv .upstream/published-pairs.csv \
  --archive-id 21107049 --archive-sha256 4863538aabd841629f580bd7737a4db830e105012b59e10d57e9461e00476647 \
  --out-dir paper_figures
```

## Relationship to Quresal

Quresal solves the same Selective-MCKP. Its QUBO formulation adds a
zero-profit, zero-cost option to represent skipping a group. Its raw HLD
adapter follows v1.1.2 and defaults to $K=2$, 20 steps, $\alpha=0.9$, and
HiGHS 1.15.1. The adapter removes the minimum budget of 1 per batch and
validates the combined solution. On Quresal's example with four groups and
two options per group, HiGHS reaches profit 34, and HLD and Partition-Optimal
both reach 26. To compare QUBO with HLD, use the same profit–cost pairs and
budget and score the decoded selections by their original profit, feasibility,
and gap against HiGHS. [HLD adapter changes](https://github.com/GenyoNguyen/quresal/blob/05de589d659b125a44f03bb208f07847d1725ac3/third_party/knapsack-hld/README.md) ·
[Quresal example results](https://github.com/GenyoNguyen/quresal/blob/05de589d659b125a44f03bb208f07847d1725ac3/docs/specs/003-classical-baseline-algorithms.md#L789-L801).
