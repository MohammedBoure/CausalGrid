"""Shared constants for the Causal Grid world."""

GRID_WIDTH = 192
GRID_HEIGHT = 128
CHUNK_SIZE = 16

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
