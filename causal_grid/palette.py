"""Color mapping for visualizing the mathematical fields."""

from __future__ import annotations

import colorsys

from .constants import CHARGE_LIMIT, MAX_CAPACITY
from .math_utils import clamp

Color = tuple[int, int, int]


def _mix(a: Color, b: Color, t: float) -> Color:
    t = clamp(t, 0.0, 1.0)
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def _dim(color: Color, capacity: float) -> Color:
    factor = 0.34 + 0.66 * clamp(capacity / MAX_CAPACITY, 0.0, 1.0)
    return (int(color[0] * factor), int(color[1] * factor), int(color[2] * factor))


def charge_color(charge: float, capacity: float) -> Color:
    neutral = (21, 25, 31)
    positive = (252, 113, 76)
    negative = (68, 157, 255)
    if charge >= 0.0:
        color = _mix(neutral, positive, min(charge / CHARGE_LIMIT, 1.0))
    else:
        color = _mix(neutral, negative, min(abs(charge) / CHARGE_LIMIT, 1.0))
    return _dim(color, capacity)


def capacity_color(capacity: float) -> Color:
    low = (20, 22, 27)
    mid = (58, 194, 154)
    high = (244, 209, 93)
    t = clamp(capacity / MAX_CAPACITY, 0.0, 1.0)
    if t < 0.72:
        return _mix(low, mid, t / 0.72)
    return _mix(mid, high, (t - 0.72) / 0.28)


def phase_color(phase: int, phase_count: int, capacity: float) -> Color:
    hue = (phase % phase_count) / float(phase_count)
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.62, 0.95)
    return _dim((int(red * 255), int(green * 255), int(blue * 255)), capacity)


def composite_color(charge: float, capacity: float, phase: int, phase_count: int) -> Color:
    base = charge_color(charge, capacity)
    phase_tint = phase_color(phase, phase_count, capacity)
    return _mix(base, phase_tint, 0.28)
