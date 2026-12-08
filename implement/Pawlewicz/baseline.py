"""Exact capacity-indexed dynamic programming for multiple-choice knapsack."""

from collections.abc import Sequence


def capacity_dp(
    groups: Sequence[Sequence[tuple[int, int]]], capacity: int,
) -> tuple[int, tuple[int, ...]]:
    """Return the maximum value and one original item index from every group.

    Weights must be nonnegative integers. Values may be negative. A mandatory
    group with no possible selection makes the instance infeasible.
    """
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative integer")

    minimum_weights = []
    spans = []
    for group in groups:
        if not group:
            raise ValueError("each group must contain an item")
        weights = []
        for weight, value in group:
            if type(weight) is not int or weight < 0 or type(value) is not int:
                raise ValueError("weights must be nonnegative integers and values must be integers")
            weights.append(weight)
        minimum_weight = min(weights)
        minimum_weights.append(minimum_weight)
        spans.append(max(weights) - minimum_weight)

    # Reserve the mandatory minimum weight from each group before indexing loads.
    budget = min(capacity - sum(minimum_weights), sum(spans))
    if budget < 0:
        raise ValueError("no feasible selection under the capacity")

    best: list[int | None] = [0]
    selections = []
    for group, minimum_weight, span in zip(groups, minimum_weights, spans):
        row_size = min(budget + 1, len(best) + span)
        next_best: list[int | None] = [None] * row_size
        chosen = [-1] * row_size
        for index, (weight, value) in enumerate(group):
            extra = weight - minimum_weight
            for load in range(extra, min(row_size, len(best) + extra)):
                previous = best[load - extra]
                if previous is None:
                    continue
                candidate = previous + value
                current = next_best[load]
                if current is None or candidate > current:
                    next_best[load] = candidate
                    chosen[load] = index
        best = next_best
        selections.append(chosen)

    # Iterating in load order breaks value ties in favor of lower weight.
    best_value = None
    best_load = 0
    for load, value in enumerate(best):
        if value is not None and (best_value is None or value > best_value):
            best_value = value
            best_load = load
    if best_value is None:
        raise ValueError("no feasible selection under the capacity")

    indices = []
    for group, minimum_weight, chosen in zip(
        reversed(groups), reversed(minimum_weights), reversed(selections),
    ):
        index = chosen[best_load]
        indices.append(index)
        best_load -= group[index][0] - minimum_weight
    return best_value, tuple(reversed(indices))
