# QTG-based AAM-QAOA for 0–1 knapsack

Paul Christiansen, Lennart Binkowski, Debora Ramacciotti, and Sören Wilkening. *Quantum Tree Generator Improves QAOA State-of-the-Art for the Knapsack Problem*. IEEE International Conference on Quantum Computing and Engineering (QCE), 2025. [Published article](https://doi.org/10.1109/QCE65121.2025.00011) · [arXiv v2](https://arxiv.org/html/2411.00518v2)

## Formulation

Each item $i$ has value $v_i$, weight $w_i$, and selection bit $x_i$. The optimal value $V^*$ is the maximum of $V(x)=\sum_i v_i x_i$ over bit strings satisfying $W(x)=\sum_i w_i x_i\le C$. Write $S$ for this feasible set. The Quantum Tree Generator (QTG) prepares positive amplitudes over $S$. AAM-QAOA forms a rank-one mixer from the prepared state and retains the linear objective $V(x)$. Both the objective phase and the mixer preserve the span of $S$, so noiseless measurements satisfy the capacity constraint. [Formulation, §III.A](https://arxiv.org/html/2411.00518v2#S3.SS1) · [Mixer, §IV.A](https://arxiv.org/html/2411.00518v2#S4.SS1)

## QTG branch probabilities

The authors' code traverses items in decreasing $v_i/w_i$. Its reference string $g$ comes from **Very Greedy** (VG), which takes each fitting item and continues to later items after a non-fitting one. Given previous load $L$, the conditional probability of taking item $i$ is

$$
p_i(L)=
\begin{cases}
0 & L+w_i>C,\\
\dfrac{1+b\,g_i}{b+2} & L+w_i\le C,
\end{cases}
$$

where the C code uses integer bias $b\ge 0$. At a fitting branch, a controlled $R_y(2\arcsin\sqrt{p_i})$ prepares amplitudes $\sqrt{1-p_i}$ and $\sqrt{p_i}$. Selection updates the load to $L+w_i$. If the item does not fit, omission receives the entire prefix probability. Every feasible assignment has a unique path with positive probability. [Original QTG appendix](https://arxiv.org/html/2310.06623v2#A1.SS2) · [Pinned branch rule](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/stategen.c#L43-L138) · [Reference-state heuristic](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L660-L691)

Leaf probabilities can differ at $b=0$. Take weights $(3,2,1)$, values $(4,2,1)$, capacity 3, and the item order as given. Selecting the first item uses the entire capacity, so $100$ receives probability $1/2$. After omitting the first item, all four selections of the remaining items are feasible and each receives probability $1/8$. The uniform feasible state would assign probability $1/5$ to each leaf. [Figure 1 and §III.B](https://arxiv.org/html/2411.00518v2#S3.SS2)

```mermaid
flowchart LR
  root["Capacity 3"] -->|x₁ = 1 · 1/2| full["Capacity exhausted"]
  root -->|x₁ = 0 · 1/2| branch["Consider both remaining items"]
  full -->|Both items omitted| single["100 · probability 1/2"]
  branch --> leaves["000, 001, 010, 011 · probability 1/8 each"]
```

## One layer of AAM-QAOA

Let $|a\rangle=\sum_{x\in S}\sqrt{\pi(x)}|x\rangle$ be the QTG state on decision bits, with leaf probabilities $\pi(x)$. Under the pinned C convention, layer $j$ applies

$$
\begin{aligned}
\psi'_x &= \exp[-i\gamma_j V(x)]\,\psi_x,\\
|\psi_{j+1}\rangle
  &= |\psi'\rangle+(e^{-i\beta_j}-1)\langle a|\psi'\rangle\,|a\rangle .
\end{aligned}
$$

The second expression follows from $P^2=P$ for $P=|a\rangle\langle a|$. The value phase changes relative phases, then the mixer uses $\langle a|\psi'\rangle$ to redistribute amplitude. Both $|\psi'\rangle$ and $|a\rangle$ are supported on $S$. With Pauli convention $Z|0\rangle=|0\rangle$, a bit is $(I-Z)/2$. Dropping the constant changes the global phase. To reproduce the numerical results, apply $\exp[-i\gamma V(x)]$ directly to integer total profits. [Equations (4)–(5)](https://arxiv.org/html/2411.00518v2#S3.SS3) · [Equations (21)–(22)](https://arxiv.org/html/2411.00518v2#S4) · [C layer order and phase](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L327-L358)

The quantum circuit implements the mixer as $\mathcal G e^{-i\beta|0\rangle\langle0|}\mathcal G^\dagger$, controlling the phase on the item and load registers. Christiansen's circuit initializes used load to zero. The C tree follows remaining capacity and implements the same branching. Profit is computed from selection bits, which removes the separate profit register used in the original QTG maximum-finding circuit. [Circuit and simulation, §IV](https://arxiv.org/html/2411.00518v2#S4) · [Original QTG article](https://doi.org/10.1038/s41534-025-01097-8) · [Original QTG code](https://github.com/SoerenWilkening/QTG_0-1Knapsack)

## Comparison with the published code

| Component | Implementation at `fa15d73` | Consequence for replay |
|---|---|---|
| QTG state | Propagates probabilities over feasible prefixes and takes square roots. [Initialization](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L200-L218) | Positive amplitudes depend on item order and bias. |
| Copula baseline | Starts from a Bernoulli product distribution biased toward high profit-to-weight ratios, and mixes pairs of neighboring items. [Copula implementation](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L228-L317) | The $2^n$ statevector includes overweight bit strings. Overweight measurements contribute zero profit to the expectation. |
| Angle search | Runs one two-dimensional grid per layer over $[0,2\pi)$, fixes earlier layers, and sets later angles to zero. The `powell` configuration calls NLopt BOBYQA jointly after the grids. [Angle search](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L412-L516) | Section IV.B describes a joint refinement after each layer, which differs at $p>1$. |
| Reference optimum and score | COMBO returns $V^*$ and the score uses the full statevector distribution. [Scoring implementation](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L718-L749) | Match instances, item order, angles or the optimizer, and scoring of overweight samples. |

At depth $p$ there are $2p$ angles. An $m\times m$ layerwise grid costs approximately $pm^2$ evaluations before refinement, whereas a joint grid costs $m^{2p}$. In simulation, the expectation is exact up to floating-point error. Hardware estimates depend on shot count, noise, and angle-optimization costs. [Angle fitting and simulation, §IV.B–C](https://arxiv.org/html/2411.00518v2#S4.SS2)

Equation (16) applies a copula operation to every adjacent pair on a ring. The pinned C expression `kp->size - kp_size_even ? 3 : 2` is evaluated as `(kp->size - kp_size_even) ? 3 : 2`. At 8, 10, or 12 items the two loops apply only pairs $(1,2)$, $(3,4)$, $(n-1,0)$, $(0,1)$, and $(2,3)$, using zero-based indices. [C loops](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/qaoa.c#L302-L316) · [Equation (16)](https://arxiv.org/html/2411.00518v2#S3.E16)

Correcting the loop bounds to apply all ring pairs improves the Copula expected approximation ratio by 10.16, 4.13, and 5.69 percentage points on those instances. QTG retains a higher expected ratio in all three comparisons. With 12 items, full-ring Copula beats VG with 1.4148% probability, compared with 0.7512% for QTG. The experiment shares the pinned C $R_Z$ convention and BOBYQA settings. [Full-ring results](upstream/replay-ring.csv) · [Replay details](upstream/README.md)

## Complexity and experiments

Let $F=|S|$ and let $F_i$ count feasible prefixes of length $i$. Traversing layer by layer processes $\sum_{i=0}^n F_i\le (n+1)F$ nodes because each feasible prefix extends to a full feasible string by omitting the remaining items. The reduced simulator stores $O(F)$ values and amplitudes. Each layer uses $O(F)$ operations for phases, an inner product, and a vector addition. $F$ can equal $2^n$ when capacity accommodates every item. [Simulation, §IV.C](https://arxiv.org/html/2411.00518v2#S4.SS3)

The selection and load registers use $n+\lceil\log_2(C+1)\rceil$ qubits. Circuit costs also include ancillas, comparisons, conditional additions, and state preparation with its inverse in every mixer. The paper estimates cycles under all-to-all connectivity with disjoint gates run in parallel. Equation (28) includes initial preparation. The pinned cycle counter multiplies the layer count by phase and mixer costs. [Cycle estimates, §V.B](https://arxiv.org/html/2411.00518v2#S5.SS2) · [Pinned cycle counter](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/general_count.c#L29-L37)

Figure 3 measures $E[V(x)\mathbf 1_{x\in S}]/V^*$. Figure 4 measures the probability of a feasible shot strictly improving VG and excludes instances where VG is already optimal. The probability of an exact optimum is separately defined as $\Pr[x\in S, V(x)=V^*]$. [Figures 3 and 4](https://arxiv.org/html/2411.00518v2#S5.SS2)

The paper compares AAM-QAOA and Copula-QAOA on hard Jooken instances through 20 items. QTG's expected approximation ratio ranges roughly from 0.75 to 0.97 and approaches 0.9 on the larger comparison sizes. Copula can lead on very small instances before dropping toward 0.4. Improving VG is rare on most larger instances considered. Section V.B discusses 34 items as the specialized QTG simulator's scale. The convergence result guarantees the existence of suitable angles at sufficient depth. Finding them and achieving hardware speedups remain distinct research questions. [Study results](https://arxiv.org/html/2411.00518v2#S5) · [Jooken instances](https://doi.org/10.1016/j.ejor.2021.12.009) · [Copula-QAOA](https://doi.org/10.1109/QCE52317.2021.00033)

The published ten-item configuration uses $C=1023$, depth 1, a 50-point grid on each axis, and $b=2$. COMBO returns 1,040 and VG returns 1,038. Only one feasible selection beats VG, with load 1,018 and value 1,040. QTG reports an expected ratio of 0.834432 over 499 feasible states and a 1.0532% probability of beating VG. Copula reports 0.752981 and a probability of beating VG rounded to 0.0000%. In this instance the probability of beating VG is the probability of sampling the optimum. [Configuration](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/benchmark_instances/benchmark_instance_n10_g3.txt#L1-L4) · [Input](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/instances/n_10_c_1023_g_3_f_0.3_eps_0_s_50/test.in) · [QTG results](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/instances/n_10_c_1023_g_3_f_0.3_eps_0_s_50/qtg/p_1/powell/results.txt) · [Copula results](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/instances/n_10_c_1023_g_3_f_0.3_eps_0_s_50/copula/p_1/powell/results.txt)

## Grouped resource allocation

Selective multiple-choice knapsack uses decision bits $x_{ij}$, with $\sum_j x_{ij}\le 1$ for group $i$ and $\sum_{ij}w_{ij}x_{ij}\le C$. A grouped preparation tree could branch over skipping the group and taking each individual option that fits. Any positive distribution over the feasible leaves gives a state for a rank-one mixer of the same form. Circuit cost then depends on conditional distribution preparation, group width, and the budget register. The grouped benchmark in this PR uses CPU enumeration to prepare a uniform state over feasible assignments. [Selective-MCKP and HLD](https://doi.org/10.1111/itor.70276) · [Rank-one mixer conditions](https://arxiv.org/html/2411.00518v2#S5.SS1)

## Upstream version

The authors' repository contains the C simulator, configurations, instances, and original results. Commit `fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506` pins the 0–1 configuration used here. Commit `b388573` adds quadratic knapsack and changes the default ten-item configuration to include pair profits. The pinned repository has no general license file, and the COMBO header limits use to academic or noncommercial purposes. The replay tools fetch an external checkout, while the benchmark contains an independent Python implementation. [Pinned repository](https://github.com/Damuna/QAOA-with-Grover-mixer/tree/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506) · [Quadratic-knapsack commit](https://github.com/Damuna/QAOA-with-Grover-mixer/commit/b3885737271bbcf85ca2fc2c2ab826a65a4a480f) · [COMBO notice](https://github.com/Damuna/QAOA-with-Grover-mixer/blob/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/src/combo.c#L8-L15)
