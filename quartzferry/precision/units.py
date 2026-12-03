"""Signed range and one explicit rounding convention."""
import math


LIMIT = 127
FALLBACK_SCALE = 1 / LIMIT


def rounded(number):
    absolute = abs(number)
    base = math.floor(absolute)
    magnitude = base + (absolute - base >= 0.5)
    return -magnitude if number < 0 else magnitude


def encode(values, unit=1.0):
    raw = [rounded(value / unit) for value in values]
    clipped = sum(abs(value) > LIMIT for value in raw)
    return [max(-LIMIT, min(LIMIT, value)) for value in raw], clipped


def scale(magnitude):
    return max(magnitude / LIMIT, 1e-200) if magnitude else FALLBACK_SCALE
