"""Conscious entity detection and scoring."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import pi

import numpy as np

from .constants import MOORE_NEIGHBORS
from .math_utils import clamp

Coordinate = tuple[int, int]


@dataclass(frozen=True)
class ControlPoint:
    x: int
    y: int
    kind: str
    score: float


@dataclass
class Entity:
    id: int
    cells: list[Coordinate]
    cell_set: set[Coordinate] = field(repr=False)
    center: tuple[float, float] = (0.0, 0.0)
    size: int = 0
    stability: float = 0.0
    coherence: float = 0.0
    plasticity: float = 0.0
    conscious: bool = False
    kind: str = "Dormant"
    control_points: list[ControlPoint] = field(default_factory=list)

    @property
    def score(self) -> float:
        return (self.stability + self.coherence + self.plasticity) / 3.0

    def contains(self, x: int, y: int) -> bool:
        return (x, y) in self.cell_set


def detect_entities(
    charges: list[list[float]],
    capacities: list[list[float]],
    phases: list[list[int]],
    phase_count: int,
    min_size: int = 5,
) -> list[Entity]:
    charge_array = np.asarray(charges)
    capacity_array = np.asarray(capacities)
    phase_array = np.asarray(phases)
    height, width = charge_array.shape
    seen = np.zeros((height, width), dtype=np.bool_)
    candidate_mask = (capacity_array >= 6.15) & (
        (np.abs(charge_array) >= 0.12) | (capacity_array >= 7.35)
    )
    entities: list[Entity] = []
    next_id = 1

    for y in range(height):
        for x in range(width):
            if seen[y, x] or not candidate_mask[y, x]:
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
                    if seen[ny, nx] or not candidate_mask[ny, nx]:
                        continue
                    seen[ny, nx] = True
                    queue.append((nx, ny))

            if len(cells) < min_size:
                continue

            entity = _score_entity(
                next_id,
                cells,
                charge_array,
                capacity_array,
                phase_array,
                phase_count,
            )
            entities.append(entity)
            next_id += 1

    entities.sort(key=lambda item: (item.conscious, item.score, item.size), reverse=True)
    return entities


def _score_entity(
    entity_id: int,
    cells: list[Coordinate],
    charges: np.ndarray,
    capacities: np.ndarray,
    phases: np.ndarray,
    phase_count: int,
) -> Entity:
    size = len(cells)
    xs = np.fromiter((x for x, _ in cells), dtype=np.intp, count=size)
    ys = np.fromiter((y for _, y in cells), dtype=np.intp, count=size)
    charge_values = charges[ys, xs]
    capacity_values = capacities[ys, xs]
    phase_values = phases[ys, xs] % phase_count
    max_abs_charge = max(float(np.max(np.abs(charge_values))), 0.001)
    max_capacity = max(float(np.max(capacity_values)), 0.001)

    stability = 1.0
    stability -= float(np.std(charge_values)) / max_abs_charge
    stability -= float(np.std(capacity_values)) / max_capacity
    stability = float(clamp(stability, 0.0, 1.0))

    angles = 2.0 * pi * phase_values / phase_count
    coherence = float(clamp(np.hypot(np.mean(np.cos(angles)), np.mean(np.sin(angles))), 0.0, 1.0))
    plasticity = float(np.count_nonzero(capacity_values > 7.0) / size)
    conscious = stability > 0.6 and coherence > 0.7 and plasticity > 0.4
    kind = _classify(size, stability, coherence, plasticity, conscious)
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    control_points = _find_control_points(cells, charges, capacities, phases, cx, cy, phase_count)

    return Entity(
        id=entity_id,
        cells=cells,
        cell_set=set(cells),
        center=(cx, cy),
        size=size,
        stability=stability,
        coherence=coherence,
        plasticity=plasticity,
        conscious=conscious,
        kind=kind,
        control_points=control_points,
    )


def _classify(
    size: int,
    stability: float,
    coherence: float,
    plasticity: float,
    conscious: bool,
) -> str:
    if size >= 40 and stability > 0.85 and coherence > 0.85 and plasticity > 0.65:
        return "Complex Consciousness"
    if size >= 15 and stability > 0.75 and coherence > 0.75 and plasticity > 0.5:
        return "Distributed Awareness"
    if conscious:
        return "Simple Awareness"
    if size >= 40:
        return "Proto-complex"
    if size >= 15:
        return "Proto-distributed"
    return "Proto-awareness"


def _find_control_points(
    cells: list[Coordinate],
    charges: np.ndarray,
    capacities: np.ndarray,
    phases: np.ndarray,
    cx: float,
    cy: float,
    phase_count: int,
) -> list[ControlPoint]:
    candidates: list[ControlPoint] = []
    cell_set = set(cells)

    for x, y in cells:
        capacity = capacities[y][x]
        if capacity < 8.0:
            continue
        neighbor_count = 0
        for dx, dy in MOORE_NEIGHBORS:
            if (x + dx, y + dy) in cell_set:
                neighbor_count += 1
        edge_score = 1.0 - (neighbor_count / 8.0)
        center_distance = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
        charge_bias = min(abs(charges[y][x]) / 3.0, 1.0)
        phase_bias = 1.0 - ((phases[y][x] % phase_count) / phase_count)
        score = capacity + edge_score * 2.0 + charge_bias + phase_bias
        kind = "relay"
        if edge_score > 0.35:
            kind = "sensor"
        elif center_distance < 2.5:
            kind = "anchor"
        elif charge_bias > 0.45:
            kind = "driver"
        candidates.append(ControlPoint(x=x, y=y, kind=kind, score=score))

    candidates.sort(key=lambda point: point.score, reverse=True)
    chosen: list[ControlPoint] = []
    for point in candidates:
        if any((point.x - other.x) ** 2 + (point.y - other.y) ** 2 < 9 for other in chosen):
            continue
        chosen.append(point)
        if len(chosen) >= 8:
            break
    return chosen
