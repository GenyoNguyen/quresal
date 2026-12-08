# SKP Scaling Benchmarks

The shared set contains 24 instances with 10, 14, 18, and 22 items. Each size
uses three data seeds (2026–2028) for each of two families. Item weights are
integers sampled from 8 to 50. The uncorrelated family draws independent
profits from 8 to 60, and the strongly correlated family sets profit to
weight plus 12. Capacity is 45% of total weight, rounded down. Dynamic
programming and CP-SAT agree on all 24 optima.

- Christiansen AAM uses QTG with bias 2. At depth one, both variants search
  a 24 × 24 grid using expected profit from load moments. The L2 variant
  divides the phase range by the L2 norm of the profit vector. Threshold
  probabilities use 1,024 draws after fixing the angles.
- Mohseni Copula-QAOA uses the full qubit ring and Aer MPS. At depth one,
  each angle pair on the 5 × 5 grid uses 128 training shots. The selected
  circuit is evaluated with 1,024 shots independent of training.
- Bucher IF-QAOA (PRA) uses an exact indicator. FastQAOA retains the phase
  scale $n/V^\star$ from the reference implementation, where $V^\star$ is
  computed by enumerating feasible states. At depth one, L-BFGS uses at
  most 100 iterations. The four quality metrics come from the statevector.
  Optimal hits are the count from 1,024 Bernoulli draws per instance using
  its exact $P_\star$. The random generator seed string combines seed
  2026, the instance ID, and the depth.
- Bucher IF-QAOA (QCE) uses one binary decision per item, equivalent to the
  take/skip sector. At depth one, BFGS minimizes the expectation of the
  Hamiltonian with an over-budget indicator.
- van den Heuvel LR-QAOA uses a slackless formulation at depth one. Its
  target load comes from greedy packing by profit-to-weight ratio.
  The QCE and LR-QAOA circuits use statevector probabilities and draw 1,024
  additional samples to count optimum hits.
- Pawlewicz uses exact MCKP dynamic programming on take/skip pairs.
  Krajniak HLD uses one optional real choice per item, two batches, solver
  seed 0, and a 10-second limit on one thread.

`seven-per-instance.csv` contains 168 results for the seven methods.
`seven-by-size.csv` averages equally over instances, with rows by size
and family. $R$ is expected feasible profit per attempt divided by the
optimum. $P_F$ is the probability of feasibility. $P_{90}$ and $P_\star$
count feasible outcomes reaching at least 90% of the optimum and reaching
the exact optimum, respectively. For HLD and Pawlewicz, these metrics
use the single returned assignment per instance.

Classical timings measure the solve call. PRA timings include worker
startup, preparation, fitting, and evaluation. QCE and LR-QAOA timings
measure angle fitting where applicable and statevector evolution.

## Reproduction

Use Python 3.12 from the repository root. The runs used Python 3.12.13,
NumPy 2.5.5, OR-Tools 9.15.6755, Qiskit 2.6.3, Aer 0.18.4, and a
separate FastQAOA v0.2.0 environment built in 64-bit precision.

```bash
python -m pip install -r implement/mckp_benchmark/requirements.txt qiskit==2.6.3 qiskit-aer==0.18.4
bash implement/BucherPRA/setup.sh
bash implement/Krajniak/setup.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
output_dir=$(mktemp -d)
PYTHONPATH=implement/Christiansen python -m implement.knapsack_benchmark.scaling_data generate \
  --output "$output_dir/instances.json" --pra-output "$output_dir/pra-instances.json"
python -m implement.knapsack_benchmark.official_evaluation \
  --instances "$output_dir/instances.json" --output-dir "$output_dir/evaluation" \
  --seed 2026 --attempts 1024
python -m implement.knapsack_benchmark \
  --instance "$output_dir/pra-instances.json" \
  --config results/skp-mckp-evaluation/skp-scaling/pra-config.json \
  --output-dir "$output_dir/pra-evaluation"
python -m implement.knapsack_benchmark.scaling_data summary \
  --evaluation "$output_dir/evaluation/results.json" \
  --pra-evaluation "$output_dir/pra-evaluation/results.json" \
  --output "$output_dir/macro-by-size.csv"
implement/BucherPRA/.deps/fast-qaoa-c/.venv/bin/python \
  -m implement.knapsack_benchmark.scaling_direct \
  --instances "$output_dir/instances.json" --output-prefix "$output_dir/qce-heuvel"
cat > "$output_dir/classical-config.json" <<'JSON'
{"runs":[{"method":"pawlewicz"},{"method":"krajniak","options":{"k":2,"alpha":0.9,"n_iter":20,"seed":0,"time_limit_s":10}}]}
JSON
python -m implement.knapsack_benchmark \
  --instance "$output_dir/pra-instances.json" \
  --config "$output_dir/classical-config.json" \
  --output-dir "$output_dir/classical-evaluation"
python -m implement.knapsack_benchmark.scaling_comparison --scaling-dir "$output_dir"
```
