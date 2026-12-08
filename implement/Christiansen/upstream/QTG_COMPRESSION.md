# Reproducing depth-1 QTG by profit level

Figure 3 in arXiv v2 shows 31 QTG points from 5 to 35 items. Section
V-B describes the simulator through 34 items. Figure 4 shows 25 QTG
points after excluding cases where Very Greedy (VG) is already optimal.
The repository configuration names for 16 and 17 items are exchanged.
The table and CSV use the sizes from the original inputs and retain the
configuration names for comparison. The configurations for 33–35 items
specify `bfgs`, and the plotted results come from the `powell`
directories. The replay uses the C implementation's `powell` mapping
to BOBYQA for those three points.
[Figure 3](https://arxiv.org/html/2411.00518v2/approximation_ratio_powell.svg) ·
[Figure 4](https://arxiv.org/html/2411.00518v2/better_than_greedy_powell.svg) ·
[C benchmark configurations](https://github.com/Damuna/QAOA-with-Grover-mixer/tree/fa15d737f68adc6bbe0ed58f47ec5deb1b8b6506/benchmark_instances).

## Simulation by profit level

Let $D_i(w,v)$ be the total probability of all paths through the first
$i$ items at load $w$ and profit $v$. Initialize $D_0(0,0)=1$. For next
item $i$ with weight $w_i$ and profit $v_i$, if $w+w_i\le C$,
transfer $p_iD_i(w,v)$ to $(w+w_i,v+v_i)$ and the remaining mass to
$(w,v)$. Here $p_i=(1+b g_i)/(2+b)$, where $g_i$ is the VG bit and
$b$ is the bias. If the item exceeds capacity, transfer all mass to
the skip branch. Summing over $w$ after the final layer gives
probability mass $m_v$ at each profit level $v$.

Let $|\phi\rangle$ be the QTG state and $\Pi_v$ project onto
assignments with profit $v$. For $m_v>0$, the vector
$|v;\phi\rangle=\Pi_v|\phi\rangle/\sqrt{m_v}$ has unit norm. The
vectors are orthogonal and
$|\phi\rangle=\sum_v\sqrt{m_v}|v;\phi\rangle$. The phase multiplies
all terms of profit $v$ by $e^{-i\gamma v}$. The mixer
$I+(e^{-i\beta}-1)|\phi\rangle\langle\phi|$ adds only a component
along $|\phi\rangle$. Both gates preserve the span of
$|v;\phi\rangle$, so simulation in this basis gives the exact profit
distribution up to floating-point error. The identity applies at any
depth. The replay uses $p=1$ to match the QTG curve in the figure.
[Cost phase and mixer, Sections III-C and IV-C](https://arxiv.org/html/2411.00518v2#S4).

For capacity $C$, optimum $V^*$, and $K$ profit levels with positive
probability, the preprocessing table takes $O(nCV^*)$ time and
$O(CV^*)$ memory. Each circuit layer then takes $O(K)$ time and stores
only the profit-level amplitudes. For $n=35$, the simulation stores
1,235 amplitudes for a feasible set of 378,862,375 assignments. The
dynamic program is pseudopolynomial in the numeric weights and profits.

## Comparison

Dynamic programming matches the archived feasible counts, optima, and
VG ratios on all 31 instances. On eight instances with 5–12 items, the
final distribution by profit also matches enumeration at the same
angles to an absolute error below $10^{-14}$. After reoptimization
with a $50\times50$ grid and BOBYQA, 28 of 31 expected ratios and 27
of 31 probabilities of beating VG differ from the archive by at most
$5\times10^{-6}$.

| Items | Feasible assignments | Profit levels | Simulated expected ratio | Archived ratio | Simulated probability of beating VG |
|---:|---:|---:|---:|---:|---:|
| 8 | 80 | 64 | 0.851236 | 0.840848 | 12.0230% |
| 10 | 499 | 394 | 0.834432 | 0.834432 | 1.0532% |
| 34 | 229,866,846 | 1,266 | 0.902874 | 0.902874 | 1.6519% |
| 35 | 378,862,375 | 1,235 | 0.919423 | 0.919423 | 0.0000% |

At eight items, the full and compressed simulators select the same grid
point with expectations differing by about $10^{-13}$. BOBYQA then
takes different optimization trajectories. Full enumeration gives an
expectation of 780.306562 after 39 evaluations, matching C. The compressed
version gives 789.946747 after 68 evaluations, and its probability of
beating VG falls from 13.6611% to 12.0230%. The local search is sensitive
to floating-point details. Improving expectation can decrease the
probability of exceeding a particular threshold.
[C replay](replay.csv) ·
[Comparison at the printed C angles](../demo/fixed_angles.csv) ·
[CSV for 31 instances](qtg-compressed.csv).
