/* Evaluate fixed angles with objects compiled from the authors' unmodified C. */
#include "qaoa.h"

int main(int argc, char **argv) {
    if (argc < 8 || (argc - 6) % 2 != 0) {
        fprintf(stderr, "usage: %s instance optimum greedy k theta gamma beta ...\n", argv[0]);
        return 2;
    }

    kp = create_jooken_knapsack(argv[1]);
    sort_knapsack(kp, RATIO);
    const num_t optimum = strtol(argv[2], NULL, 10);
    const num_t greedy = strtol(argv[3], NULL, 10);
    qaoa_type = COPULA;
    depth = (argc - 6) / 2;
    k = strtod(argv[4], NULL);
    theta = strtod(argv[5], NULL);
    num_states = (size_t) 1 << kp->size;
    prob_dist_vals = malloc(kp->size * sizeof(*prob_dist_vals));
    sol_profits = malloc(num_states * sizeof(*sol_profits));
    sol_feasibilities = malloc(num_states * sizeof(*sol_feasibilities));
    double *angles = malloc(2 * depth * sizeof(*angles));
    if (prob_dist_vals == NULL || sol_profits == NULL || sol_feasibilities == NULL || angles == NULL) {
        fputs("unable to allocate full Copula arrays\n", stderr);
        free_global_variables();
        free(angles);
        free_knapsack(kp);
        return 1;
    }

    for (bit_t i = 0; i < kp->size; ++i) {
        prob_dist_vals[i] = prob_dist(i);
    }
    for (size_t i = 0; i < num_states; ++i) {
        sol_profits[i] = objective_func(kp, i);
        sol_feasibilities[i] = sol_cost(kp, i) <= kp->capacity;
    }
    for (int i = 0; i < 2 * depth; ++i) {
        angles[i] = strtod(argv[6 + i], NULL);
    }

    cbs_t *state = quasiadiabatic_evolution(angles);
    double feasible = 0;
    double optimal = 0;
    for (size_t i = 0; i < num_states; ++i) {
        if (!sol_feasibilities[i]) {
            continue;
        }
        const double probability = prob_for_amplitude(state, i);
        feasible += probability;
        if (sol_profits[i] == optimum) {
            optimal += probability;
        }
    }
    printf("%.17g,%.17g,%.17g,%.17g\n",
           expectation_value(state), feasible, optimal, prob_beating_greedy(state, greedy));
    free(state);
    free(angles);
    free_global_variables();
    free_knapsack(kp);
}
