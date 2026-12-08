# SKP and MCKP Benchmarks

| Dataset | Instances | Per-instance results |
|---|---:|---|
| [Synthetic SKP and reference examples](skp-instances.json) | 24 generated instances at 6, 8, and 10 items, plus four examples including the 10-item Christiansen instance | [CSV](skp/results.csv) · [JSON](skp/results.json) |
| [SKP at 10–22 items](skp-scaling/instances.json) | 24 generated instances at 10, 14, 18, and 22 items, including six 10-item instances from the smaller set | [Seven-method comparison](skp-scaling/seven-by-size.csv) · [Per instance](skp-scaling/seven-per-instance.csv) · [Protocol](skp-scaling/README.md) |
| [Published SKP benchmarks](official-instances.json) | Six 50-item KPLIB instances and three 400-item Jooken instances | [CSV](official/results.csv) · [JSON](official/results.json) |
| [Pisinger MCKP](mckp-instances.json) | 54 instances from the Python port of Pisinger's generator | [CSV](mckp/results.csv) · [JSON](mckp/results.json) |
| [Krajniak MCKP](hld-generated/mandatory-instances.json) | 72 instances from the HLD generator with mandatory selection and adjusted budgets | [CSV](hld-generated/mandatory/results.csv) · [JSON](hld-generated/mandatory/results.json) |
| [Javaudin transport subsidies](transport-subsidy/instances.json) | One published example with three people and four options per person, evaluated at nine budgets | [Results](transport-subsidy/mckp/results.csv) · [Exact objective by budget](transport-subsidy/frontier.csv) · [Authors' greedy algorithm](transport-subsidy/javaudin_greedy.csv) |
| [Krajniak MCKP with optional selection](hld-generated/selective-instances.json) | 72 instances from the same generator with the original budgets and a zero-cost, zero-profit option per group | [CSV](hld-generated/selective/results.csv) · [JSON](hld-generated/selective/results.json) |
| [Large Krajniak instances](hld-scale/instances.json.gz) | 16 instances at 1,000 and 10,000 groups, with five real options per group | [CSV](hld-scale/results.csv) · [Protocol](hld-scale/protocol.json) |

[Sampling metrics](comparison.csv) average over instances and distinguish
expected profit per attempt, expected profit conditional on feasibility,
probability of feasibility, and probabilities of reaching 90% and 100% of the
optimum. [Classical results](classical.csv) report the number of optima found,
the optimality gap on the original problem, and solver time.

Run the commands from the repository root. Use a separate Python environment for
these experiments. See the [SKP](../../implement/knapsack_benchmark/README.md)
and [MCKP](../../implement/mckp_benchmark/README.md) setup instructions.

```bash
python3.12 -m venv .venv-mckp
.venv-mckp/bin/python -m pip install \
  -r implement/mckp_benchmark/requirements.txt qiskit==2.6.3 qiskit-aer==0.18.4
bash implement/BucherPRA/setup.sh
bash implement/Krajniak/setup.sh

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-mckp/bin/python -m implement.knapsack_benchmark \
  --instance results/skp-mckp-evaluation/skp-instances.json \
  --config results/skp-mckp-evaluation/skp-config.json \
  --evaluation-attempts 1 16 64 1024 \
  --output-dir results/skp-mckp-rerun/skp

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-mckp/bin/python -m implement.mckp_benchmark \
  --instances results/skp-mckp-evaluation/mckp-instances.json \
  --grid 24 --attempts 1024 --sampling-seed 2026 --hld-seed 0 \
  --output-dir results/skp-mckp-rerun/mckp

.venv-mckp/bin/python -m implement.knapsack_benchmark.evaluation_summary \
  --output-dir results/skp-mckp-rerun
```

## Published SKP datasets

The [source manifest](official-instances.json) identifies six 50-item KPLIB
instances and three 400-item Jooken instances. The KPLIB coefficients are
included under CC BY 4.0. The reproduction command retrieves the Jooken
coefficients from the pinned commit and checks their SHA-256 hashes. It
preserves item order, profit, and weight. The reference values for Jooken
were checked against the authors' published optima.
[KPLIB](https://github.com/likr/kplib/tree/c5bea0df8169749caaba5ce7dfcf21437aa1ca5c) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ·
[Jooken dataset](https://github.com/JorikJooken/knapsackProblemInstances/tree/df45dfade087aa3aa4ec8665e157efe362d20df7).

The [CSV](official/results.csv) and [JSON](official/results.json) provide
per-instance results. Copula uses MPS on all nine instances. QTG uses
load-moment dynamic programming at depth one on the six KPLIB instances,
with two phase domains. Sampling-based success probabilities use 1,024
shots per instance.

```bash
official_out=$(mktemp -d)
.venv-mckp/bin/python -m implement.knapsack_benchmark.fetch_official_instances \
  --manifest results/skp-mckp-evaluation/official-instances.json \
  --output "$official_out/instances.json"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-mckp/bin/python -m implement.knapsack_benchmark.official_evaluation \
  --instances "$official_out/instances.json" \
  --output-dir "$official_out/official"
```

## Krajniak HLD generator

The v1.1.2 generator produces the option tables for the mandatory and optional
selection experiments. The two small panels use 3, 5, and 7 groups, three real
options per group, four correlation families, two budget factors, and three
seeds. [Quantum results](hld-generated/comparison.csv) ·
[Classical results](hld-generated/classical.csv) ·
[Upstream generator](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/instances/generator.py).

```bash
bash implement/Krajniak/setup.sh
hld_out=results/hld-generated-rerun
.venv-mckp/bin/python -m implement.mckp_benchmark.hld_datasets --output-dir "$hld_out"
for panel in mandatory selective; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-mckp/bin/python -m implement.mckp_benchmark \
    --instances "$hld_out/$panel-instances.json" --output-dir "$hld_out/$panel" \
    --grid 24 --attempts 1024 --sampling-seed 2026 --hld-seed 0
done
.venv-mckp/bin/python -m implement.mckp_benchmark.hld_scale \
  --output-dir results/hld-scale-rerun --sizes 1000 10000 --seeds 2026 2027 --time-limit 15 --jobs 3
```

## Javaudin transport subsidies

Each person has four travel options. The cost is the loss in utility to
compensate when switching from the default option. The profit is the resulting
reduction in the energy indicator. Budgets 1 through 8 probe tight constraints,
and 10,000 is the example budget in the authors' repository. The reference
enumerates all 64 assignments. Options retain their original order and results
use zero-based option indices.
[Model, equation (9)](https://lucasjavaudin.com/research/personalized-incentives/javaudin_et_al_2023.pdf#page=10) ·
[Original sample](https://github.com/LucasJavaudin/individualized-incentives-algorithm/blob/3098805039477f5241f24e71cfaea694236fcbfe/python/sample_data.txt) ·
[GPLv3 license for the original sample](transport-subsidy/LICENSE).

```bash
transport_input=results/skp-mckp-evaluation/transport-subsidy/sample_data.txt
transport_out=results/transport-subsidy-rerun
.venv-mckp/bin/python -m implement.mckp_benchmark.transport_subsidy \
  --sample "$transport_input" --output-dir "$transport_out"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-mckp/bin/python -m implement.mckp_benchmark \
  --instances "$transport_out/instances.json" --output-dir "$transport_out/mckp" \
  --grid 24 --attempts 1024 --sampling-seed 2026 --hld-seed 0
```

To include the authors' greedy algorithm, install `matplotlib`, `pandas`, and
`progressbar2` in the benchmark environment. Pass `--upstream-algorithm` with the
pinned source file listed in the [provenance record](transport-subsidy/source.json).
