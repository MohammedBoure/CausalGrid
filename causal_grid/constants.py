"""Shared constants for the Causal Grid world."""

from __future__ import annotations

import os


def _env_int(name: str, default: int, minimum: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


GRID_WIDTH = _env_int("CAUSAL_GRID_WIDTH", 192, 32)
GRID_HEIGHT = _env_int("CAUSAL_GRID_HEIGHT", 128, 24)
CHUNK_SIZE = _env_int("CAUSAL_GRID_CHUNK_SIZE", 16, 4)

PHASE_COUNT = 8
MAX_CAPACITY = 10.0
MIN_CAPACITY = 0.0

CHARGE_LIMIT = 3.0

MOORE_NEIGHBORS = (
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
)

UNIQUE_NEIGHBOR_LINKS = (
    (1, 0),
    (0, 1),
    (1, 1),
    (1, -1),
)

MOTIVATIONS = (
    "GROWTH",
    "COMMUNICATION",
    "EXPLORATION",
    "EVASION",
    "HARMONY",
)

SIGNAL_TYPES = (
    "accelerate",
    "decelerate",
    "emit_wave",
    "redirect",
    "balance",
)
