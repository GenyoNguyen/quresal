"""Exact single-capacity MCKP following Pawlewicz, ESA 2026, Sections 4 and 6."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import pairwise
from operator import itemgetter
from pathlib import Path
from typing import TypeVar


@dataclass(frozen=True, slots=True)
class Item:
    index: int | None
    weight: int
    profit: int


@dataclass(frozen=True, slots=True)
class Change:
    group: int
    item: Item
    delta: int
    gain: int


@dataclass(frozen=True, slots=True)
class Trace:
    change: Change
    previous: Trace | None


@dataclass(frozen=True, slots=True)
class Result:
    profit: int
    weight: int
    choices: tuple[int | None, ...] | None
    anchor_profit: int
    anchor_weight: int
    w_max: int
    window: int
    candidate_changes: int
    retained_changes: int
    peak_states: int


Score = TypeVar("Score", int, Fraction)


def _weighted_rank(entries: list[tuple[Score, int]], rank: int) -> Score:
    """Select a descending rank, counting each score by its positive multiplicity."""
    while len(entries) > 5:
        medians = []
        for start in range(0, len(entries), 5):
            block = sorted(entries[start : start + 5], key=itemgetter(0))
            medians.append((block[len(block) // 2][0], 1))
        pivot = _weighted_rank(medians, (len(medians) + 1) // 2)

        greater, smaller = [], []
        greater_weight = equal_weight = 0
        for score, weight in entries:
            if score > pivot:
                greater.append((score, weight))
                greater_weight += weight
            elif score < pivot:
                smaller.append((score, weight))
            else:
                equal_weight += weight

        if rank <= greater_weight:
            entries = greater
        elif rank <= greater_weight + equal_weight:
            return pivot
        else:
            rank -= greater_weight + equal_weight
            entries = smaller

    for score, weight in sorted(entries, key=itemgetter(0), reverse=True):
        rank -= weight
        if rank <= 0:
            return score
    raise ValueError("weighted rank exceeds the total weight")


def _frontier(group: Sequence[Sequence[int]], selective: bool) -> list[Item]:
    """Keep the increasing weight/profit frontier and original option indices."""
    items = [Item(None, 0, 0)] if selective else []
    for index, (weight, profit) in enumerate(group):
        if type(weight) is not int or weight < 0 or type(profit) is not int:
            raise ValueError("items need a nonnegative integer weight and an integer profit")
        items.append(Item(index, weight, profit))
    if not items:
        raise ValueError("each mandatory group must contain an option")
    if any(left.weight > right.weight for left, right in pairwise(items)):
        items.sort(key=lambda item: item.weight)

    frontier: list[Item] = []
    for item in items:
        if frontier and item.profit <= frontier[-1].profit:
            continue
        if frontier and item.weight == frontier[-1].weight:
            frontier[-1] = item
        else:
            frontier.append(item)
    return frontier


def _upper_hull(group: list[Item]) -> list[Item]:
    hull: list[Item] = []
    for item in group:
        while len(hull) >= 2:
            first, middle = hull[-2:]
            previous_rise = (middle.profit - first.profit) * (item.weight - middle.weight)
            new_rise = (item.profit - middle.profit) * (middle.weight - first.weight)
            if previous_rise > new_rise:
                break
            hull.pop()
        hull.append(item)
    return hull


def _greedy_anchor(groups: list[list[Item]], budget: int) -> list[Item]:
    """Include all upgrades above the slope cutoff, then take fitting cutoff ties."""
    upgrades = []
    ranks = []
    for group in groups:
        edges = []
        for start, end in pairwise(_upper_hull(group)):
            delta = end.weight - start.weight
            slope = Fraction(end.profit - start.profit, delta)
            edges.append((slope, delta, end))
            ranks.append((slope, delta))
        upgrades.append(edges)

    cutoff = _weighted_rank(ranks, budget + 1)
    anchor = [group[0] for group in groups]
    ties = []
    for index, edges in enumerate(upgrades):
        for slope, delta, end in edges:
            if slope > cutoff:
                anchor[index] = end
                budget -= delta
                continue
            if slope == cutoff:
                ties.append((index, delta, end))
            break

    for index, delta, end in ties:
        if delta <= budget:
            anchor[index] = end
            budget -= delta
    return anchor


def _retained_changes(
    groups: list[list[Item]], anchor: list[Item], w_max: int,
) -> tuple[int, dict[int, list[Change]]]:
    buckets: dict[int, list[Change]] = defaultdict(list)
    for group_index, (group, initial) in enumerate(zip(groups, anchor, strict=True)):
        for item in group:
            delta = item.weight - initial.weight
            if delta:
                buckets[delta].append(Change(group_index, item, delta, item.profit - initial.profit))

    limit = 2 * w_max
    total = 0
    by_group: dict[int, list[Change]] = defaultdict(list)
    for changes in buckets.values():
        total += len(changes)
        if len(changes) > limit:
            cutoff = _weighted_rank([(change.gain, 1) for change in changes], limit)
            chosen = [change for change in changes if change.gain > cutoff]
            ties_left = limit - len(chosen)
            for change in changes:
                if change.gain == cutoff:
                    chosen.append(change)
                    ties_left -= 1
                    if ties_left == 0:
                        break
        else:
            chosen = changes
        for change in chosen:
            by_group[change.group].append(change)
    return total, by_group


def _repair(
    grouped: dict[int, list[Change]], window: int, residual: int, value_only: bool,
) -> tuple[int, int, Trace | None, int]:
    states: dict[int, tuple[int, Trace | None]] = {0: (0, None)}
    peak = 1
    for changes in grouped.values():
        next_states = states.copy()  # The zero change retains the anchor item in this class.
        for change in changes:
            for offset, (gain, trace) in states.items():
                new_offset = offset + change.delta
                if not -window <= new_offset <= window:
                    continue
                new_gain = gain + change.gain
                known = next_states.get(new_offset)
                if known is None or new_gain > known[0]:
                    next_states[new_offset] = (new_gain, None if value_only else Trace(change, trace))
        states = next_states
        peak = max(peak, len(states))

    best = max(
        (offset for offset in states if offset <= residual),
        key=lambda offset: (states[offset][0], -offset),
    )
    gain, trace = states[best]
    return best, gain, trace, peak


def solve(
    groups: Sequence[Sequence[Sequence[int]]], capacity: int, *,
    selective: bool = False, value_only: bool = False,
) -> Result:
    """Solve one integer-capacity MCKP. Choices are zero-based, with None for skips."""
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative integer")
    frontiers = [_frontier(group, selective) for group in groups]
    minimum = sum(group[0].weight for group in frontiers)
    if minimum > capacity:
        raise ValueError("capacity is smaller than the total minimum weight")

    maximum = sum(group[-1].weight for group in frontiers)
    w_max = max((group[-1].weight - group[0].weight for group in frontiers), default=0)
    window = w_max * max(0, w_max - 1)
    if maximum <= capacity:
        anchor = [group[-1] for group in frontiers]
    else:
        anchor = _greedy_anchor(frontiers, capacity - minimum)

    anchor_weight = sum(item.weight for item in anchor)
    anchor_profit = sum(item.profit for item in anchor)
    offset = gain = candidates = retained = 0
    trace = None
    peak = 1
    if anchor_weight < capacity < maximum:
        candidates, grouped = _retained_changes(frontiers, anchor, w_max)
        retained = sum(map(len, grouped.values()))
        offset, gain, trace, peak = _repair(grouped, window, capacity - anchor_weight, value_only)

    choices = None
    if not value_only:
        indices = [item.index for item in anchor]
        while trace is not None:
            change = trace.change
            indices[change.group] = change.item.index
            trace = trace.previous
        choices = tuple(indices)

    return Result(
        profit=anchor_profit + gain,
        weight=anchor_weight + offset,
        choices=choices,
        anchor_profit=anchor_profit,
        anchor_weight=anchor_weight,
        w_max=w_max,
        window=window,
        candidate_changes=candidates,
        retained_changes=retained,
        peak_states=peak,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path, help="JSON with capacity and groups of [weight, profit]")
    parser.add_argument("--selective", action="store_true", help="allow each group to be skipped")
    parser.add_argument("--value-only", action="store_true", help="omit reconstruction of item choices")
    args = parser.parse_args()
    try:
        instance = json.loads(args.instance.read_text(encoding="utf-8"))
        result = solve(
            instance["groups"], instance["capacity"], selective=args.selective, value_only=args.value_only,
        )
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
