"""Pareto front of the code composite against mean cost per request."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ParetoPoint:
    arm: str
    label: str
    composite: float
    mean_cost: float


def pareto_front(points: list[ParetoPoint]) -> list[ParetoPoint]:
    """Return the non-dominated points, cheapest first.

    A point is dominated when another point has a composite at least as
    high and a cost no higher, and is strictly better on one of those.
    """
    front: list[ParetoPoint] = []
    for point in points:
        dominated = False
        for other in points:
            if other.arm == point.arm:
                continue
            cheaper_or_equal = other.mean_cost <= point.mean_cost
            better_or_equal = other.composite >= point.composite
            strictly_better = (
                other.composite > point.composite or other.mean_cost < point.mean_cost
            )
            if cheaper_or_equal and better_or_equal and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(point)
    return sorted(front, key=lambda item: (item.mean_cost, -item.composite))
