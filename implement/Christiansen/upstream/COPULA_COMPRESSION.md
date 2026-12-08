# Replaying Copula-QAOA in a compressed state space

At commit `fa15d73`, the ternary expressions in the Copula mixer loop
bounds yield two fixed bounds whenever the number of items is $n\ge5$.
A layer operates on four pairs $(1,2),(3,4),(0,1),(2,3)$ and the
wraparound pair $(n-1,0)$, with order determined by parity. Only bits
$0,1,2,3,4,n-1$ enter the mixer. At $n=5$, the last bit is already
among bits 0–4. The compressed simulation evaluates the exact gate
sequence at the pinned revision.
[Mixer loop](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L301-L317).

## Exact compression

Let $A$ be the bits that enter the mixer and $B$ the remaining bits.
Copula initializes a product of single-qubit states. The profit phase
factors because $V(x)=V_A(x_A)+V_B(x_B)$, and the mixer has the form
$U_A\otimes I_B$. The state remains a product across $A$ and $B$,
so bits in $B$ retain their initial Bernoulli distribution at every
layer. The simulation only evolves at most $2^6=64$ amplitudes on $A$.
[Initialization and profit phase](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L239-L250) ·
[Phase separator](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L327-L331).

To compute feasible profit, dynamic programming convolves the weight
and profit distributions of the individual bits in $B$. For assignment
$a$ on $A$, the precomputed score is

$$
M(a)=\sum_{w,v} \Pr[W_B=w,V_B=v]\,
\mathbf 1_{w+W_A(a)\le C}\,(v+V_A(a)).
$$

The expectation after the circuit is $\sum_a\Pr[x_A=a]M(a)$. Dropping
the profit factor gives the feasibility probability. Adding the
indicator $v+V_A(a)=V^*$ or $v+V_A(a)>V_{\mathrm{VG}}$ gives the
probability of an optimum or of beating Very Greedy. The dynamic
program runs once per instance. Each angle evaluation uses the
precomputed table $M(a)$ and exact evolution of the smaller circuit.
The table size depends on the number of reachable weight–profit pairs.

## Replay scope and results

The replay covers 179 archived `powell` configurations, including
all depths 1–10 for sizes 5–20 and the archived depths for sizes
21–24. The configuration files named n16 and n17 refer to each
other's inputs. Reported sizes come from the actual inputs. Five-item
configurations at depths 2–10 reuse the initialization parameters
published for depth 1. Each angle pair uses 50 grid points per axis.
The refinement uses BOBYQA from the NLopt version pinned by the
authors. [179 run results](copula-compressed.csv).

The mean and median absolute differences in expected ratio from the
archived results are 0.001888 and 0.000011. Of 179 cases, 140 differ
by at most 0.001. The largest difference is 0.038056 at five items
and depth 10. Because grid points can have nearly identical scores,
different floating-point evaluation orders can change the
initializer, BOBYQA trajectory, or local optimum. The fixed-angle
comparison evaluates both simulators with the same parameters and
gate sequence.

The fixed-angle comparison uses the original C functions with full
statevectors. Across nine configurations, including 20 items at depth
10 and 24 items at depth 3, maximum absolute differences are
$3.71\cdot10^{-10}$ in expected profit and $6.67\cdot10^{-13}$ in
probability. [Fixed-angle results](copula-fixed-angles.csv) ·
[Reference driver](copula_reference_check.c).

## Run the replay

From `implement/Christiansen`, point to the `fa15d73` checkout and its
built NLopt library. The command requires a C compiler and NumPy.

```bash
OPENBLAS_NUM_THREADS=1 python -m upstream.copula_compressed \
    --source "$CHRISTIANSEN_C_SRC" \
    --nlopt "$CHRISTIANSEN_C_BUILD/extern/nlopt/libnlopt.so" \
    --workers 4 --csv upstream/copula-compressed.csv
```

Add `--sizes 8 10 12 --max-depth 1` for a three-configuration replay.
The CSV records angle pairs $(\gamma_1,\beta_1,\ldots)$, expected value
ratio, feasibility, optimum and above-VG probabilities, and archived
reference values. BOBYQA optimizes feasible expected profit. The two
success probabilities are evaluated afterwards at the same angles.
