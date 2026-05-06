"""Small math helpers kept dependency-free for the simulation core."""

from __future__ import annotations

from math import cos, pi, sin, sqrt
from typing import Iterable, Iterator


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def phase_gate(phase: int, phase_count: int) -> float:
    return 1.0 - ((phase % phase_count) / float(phase_count))


def population_std(values: Iterable[float]) -> float:
    vals = list(values)
    if len(vals) <= 1:
        return 0.0
    avg = sum(vals) / len(vals)
    return sqrt(sum((value - avg) ** 2 for value in vals) / len(vals))


def circular_coherence(phases: Iterable[int], phase_count: int) -> float:
    vals = list(phases)
    if not vals:
        return 0.0
    angles = [2.0 * pi * (phase % phase_count) / phase_count for phase in vals]
    x = sum(cos(angle) for angle in angles) / len(vals)
    y = sum(sin(angle) for angle in angles) / len(vals)
    return clamp(sqrt(x * x + y * y), 0.0, 1.0)


def in_bounds(x: int, y: int, width: int, height: int) -> bool:
    return 0 <= x < width and 0 <= y < height


def disc_cells(
    cx: int,
    cy: int,
    radius: int,
    width: int,
    height: int,
) -> Iterator[tuple[int, int]]:
    radius_sq = radius * radius
    for y in range(cy - radius, cy + radius + 1):
        for x in range(cx - radius, cx + radius + 1):
            if not in_bounds(x, y, width, height):
                continue
            dx = x - cx
            dy = y - cy
            if dx * dx + dy * dy <= radius_sq:
                yield x, y


def ring_cells(
    cx: int,
    cy: int,
    inner_radius: int,
    outer_radius: int,
    width: int,
    height: int,
) -> Iterator[tuple[int, int]]:
    inner_sq = inner_radius * inner_radius
    outer_sq = outer_radius * outer_radius
    for y in range(cy - outer_radius, cy + outer_radius + 1):
        for x in range(cx - outer_radius, cx + outer_radius + 1):
            if not in_bounds(x, y, width, height):
                continue
            dx = x - cx
            dy = y - cy
            dist_sq = dx * dx + dy * dy
            if inner_sq < dist_sq <= outer_sq:
                yield x, y


def bresenham_line(x0: int, y0: int, x1: int, y1: int) -> Iterator[tuple[int, int]]:
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    err = dx + dy

    while True:
        yield x0, y0
        if x0 == x1 and y0 == y1:
            break
        err2 = 2 * err
        if err2 >= dy:
            err += dy
            x0 += sx
        if err2 <= dx:
            err += dx
            y0 += sy
