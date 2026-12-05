"""Exact integer rounding conventions shared by the two edge runners.

The runners have no floating-point fallback on the operator path: every
accumulation is Python arbitrary-precision integer arithmetic and every
requantization is an exact rational rounding of the manifest scale ratios.
Floating point only appears at the evidence boundary (dequantized readouts),
mirroring the reference CPU kernel in ``quartzferry.precision``.
"""
from fractions import Fraction

INT8_LIMIT = 127
INT16_MIN = -(2**15)
INT16_MAX = 2**15 - 1
INT32_MAX = 2**31 - 1

ROUND_AWAY = 'half_away_from_zero'
ROUND_EVEN = 'half_to_even'


def round_ratio(value, mode):
    """Round an exact :class:`Fraction` to the nearest integer.

    ``half_away_from_zero`` sends exact ties away from zero (the canonical
    Quartz Ferry convention). ``half_to_even`` sends exact ties to the even
    integer (Target B's every requantization step).
    """
    if not isinstance(value, Fraction):
        value = Fraction(value)
    if mode == ROUND_AWAY:
        magnitude = abs(value.numerator)
        q, r = divmod(magnitude, value.denominator)
        if 2 * r >= value.denominator:
            q += 1
        return q if value >= 0 else -q
    if mode == ROUND_EVEN:
        magnitude = abs(value.numerator)
        q, r = divmod(magnitude, value.denominator)
        twice = 2 * r
        if twice > value.denominator or (twice == value.denominator and q % 2 == 1):
            q += 1
        return q if value >= 0 else -q
    raise ValueError(f'未知舍入约定：{mode}')


def round_half_away(num, den=1):
    return round_ratio(Fraction(num, den), ROUND_AWAY)


def round_half_even(num, den=1):
    return round_ratio(Fraction(num, den), ROUND_EVEN)


def as_fraction(scale):
    """Rationalize a serialized scale (the exact binary float carried in JSON)."""
    return Fraction(scale)


def clamp_int8(values):
    """Clamp integer codes to the symmetric INT8 range and count clips."""
    clipped = sum(abs(value) > INT8_LIMIT for value in values)
    return [max(-INT8_LIMIT, min(INT8_LIMIT, value)) for value in values], clipped


def encode_features(features, scale, mode):
    """Quantize raw float features with the target's rounding convention."""
    unit = as_fraction(scale)
    codes = [round_ratio(Fraction(item) / unit, mode) for item in features]
    return clamp_int8(codes)
