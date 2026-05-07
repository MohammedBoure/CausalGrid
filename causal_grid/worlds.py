"""World-region detection for chaotic genesis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import pi

import numpy as np

from .constants import MOORE_NEIGHBORS
from .math_utils import clamp

Coordinate = tuple[int, int]


@dataclass
class WorldRegion:
    id: int
    cells: list[Coordinate]
    cell_set: set[Coordinate] = field(repr=False)
    center: tuple[float, float] = (0.0, 0.0)
    size: int = 0
    order: float = 0.0
    leakage: float = 0.0
    activity: float = 0.0
    space_ratio: float = 0.0
    kind: str = "Chaotic Cluster"
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def score(self) -> float:
        return self.order * 0.62 + self.activity * 0.24 + (1.0 - self.leakage) * 0.14

    def contains(self, x: int, y: int) -> bool:
        return (x, y) in self.cell_set


def detect_worlds(
    charges: np.ndarray,
    capacities: np.ndarray,
    phases: np.ndarray,
    wave_magnitude: np.ndarray,
    control_memory: np.ndarray,
    phase_count: int,
    min_size: int = 10,
    max_regions: int = 32,
) -> list[WorldRegion]:
    """Find coherent or energetic regions born from the chaotic field."""

    charge_array = np.asarray(charges)
    capacity_array = np.asarray(capacities)
    phase_array = np.asarray(phases)
    wave_array = np.asarray(wave_magnitude)
    memory_array = np.asarray(control_memory)
    height, width = charge_array.shape

    energetic_mask = (
        (capacity_array >= 5.20)
        | (np.abs(charge_array) >= 1.05)
        | (wave_array >= 0.22)
        | (memory_array >= 0.20)
    )
    organized_mask = (
        (memory_array >= 0.12)
        | ((memory_array >= 0.06) & (capacity_array >= 6.20))
        | (wave_array >= 0.35)
    )
    active_mask = energetic_mask & organized_mask
    seen = np.zeros((height, width), dtype=np.bool_)
    regions: list[WorldRegion] = []
    next_id = 1

    for y in range(height):
        for x in range(width):
            if seen[y, x] or not active_mask[y, x]:
                continue

            queue: deque[Coordinate] = deque([(x, y)])
            seen[y, x] = True
            cells: list[Coordinate] = []

            while queue:
                px, py = queue.popleft()
                cells.append((px, py))
                for dx, dy in MOORE_NEIGHBORS:
                    nx = px + dx
                    ny = py + dy
                    if not (0 <= nx < width and 0 <= ny < height):
                        continue
                    if seen[ny, nx] or not active_mask[ny, nx]:
                        continue
                    seen[ny, nx] = True
                    queue.append((nx, ny))

            if len(cells) < min_size:
                continue

            regions.append(
                _score_region(
                    next_id,
                    cells,
                    active_mask,
                    charge_array,
                    capacity_array,
                    phase_array,
                    wave_array,
                    memory_array,
                    phase_count,
                )
            )
            next_id += 1

    regions.sort(key=lambda item: (item.score, item.size), reverse=True)
    return regions[:max_regions]


def _score_region(
    region_id: int,
    cells: list[Coordinate],
    active_mask: np.ndarray,
    charges: np.ndarray,
    capacities: np.ndarray,
    phases: np.ndarray,
    wave_magnitude: np.ndarray,
    control_memory: np.ndarray,
    phase_count: int,
) -> WorldRegion:
    size = len(cells)
    xs = np.fromiter((x for x, _ in cells), dtype=np.intp, count=size)
    ys = np.fromiter((y for _, y in cells), dtype=np.intp, count=size)
    charge_values = charges[ys, xs]
    capacity_values = capacities[ys, xs]
    phase_values = phases[ys, xs] % phase_count
    wave_values = wave_magnitude[ys, xs]
    memory_values = control_memory[ys, xs]

    angles = 2.0 * pi * phase_values / phase_count
    phase_order = float(np.hypot(np.mean(np.cos(angles)), np.mean(np.sin(angles))))
    capacity_focus = float(clamp((np.mean(capacity_values) - 4.0) / 5.4, 0.0, 1.0))
    memory_focus = float(clamp(np.mean(memory_values) * 2.0, 0.0, 1.0))
    charge_texture = float(clamp(np.std(charge_values) / 1.4, 0.0, 1.0))
    activity = float(
        clamp(
            np.mean(np.abs(charge_values)) * 0.24
            + np.mean(capacity_values) / 10.0 * 0.48
            + np.mean(wave_values) * 0.18
            + np.mean(memory_values) * 0.35,
            0.0,
            1.0,
        )
    )

    boundary_edges = _boundary_edges(cells, active_mask)
    leakage = float(clamp(boundary_edges / max(1.0, size * 8.0), 0.0, 1.0))
    order = float(
        clamp(
            phase_order * 0.34
            + capacity_focus * 0.28
            + memory_focus * 0.22
            + (1.0 - leakage) * 0.10
            + (1.0 - charge_texture) * 0.06,
            0.0,
            1.0,
        )
    )

    min_x = int(np.min(xs))
    max_x = int(np.max(xs))
    min_y = int(np.min(ys))
    max_y = int(np.max(ys))
    box_capacity = capacities[min_y : max_y + 1, min_x : max_x + 1]
    space_ratio = float(np.count_nonzero(box_capacity <= 2.15) / max(1, box_capacity.size))
    kind = _classify_region(size, order, leakage, activity, space_ratio)

    return WorldRegion(
        id=region_id,
        cells=cells,
        cell_set=set(cells),
        center=(float(np.mean(xs)), float(np.mean(ys))),
        size=size,
        order=order,
        leakage=leakage,
        activity=activity,
        space_ratio=space_ratio,
        kind=kind,
        bounds=(min_x, min_y, max_x, max_y),
    )


def _boundary_edges(cells: list[Coordinate], active_mask: np.ndarray) -> int:
    height, width = active_mask.shape
    boundary = 0
    for x, y in cells:
        for dx, dy in MOORE_NEIGHBORS:
            nx = x + dx
            ny = y + dy
            if not (0 <= nx < width and 0 <= ny < height) or not active_mask[ny, nx]:
                boundary += 1
    return boundary


def _classify_region(
    size: int,
    order: float,
    leakage: float,
    activity: float,
    space_ratio: float,
) -> str:
    if size >= 150 and order >= 0.62 and leakage <= 0.30:
        return "Structured Formation"
    if order >= 0.48 and activity >= 0.44:
        return "Forming Formation"
    if space_ratio >= 0.36:
        return "Sparse Basin"
    if activity >= 0.60:
        return "Energetic Storm"
    return "Chaotic Cluster"
