"""Bounded value contracts at the JSON boundary."""
import math
import re


class Rejected(ValueError):
    def __init__(self, message, status=422):
        super().__init__(message)
        self.status = status


def mapping(value, field):
    if not isinstance(value, dict):
        raise Rejected(f'{field} 必须为对象')
    return value


def sequence(value, field, lower, upper):
    if not isinstance(value, list) or not lower <= len(value) <= upper:
        raise Rejected(f'{field} 长度必须介于 {lower} 和 {upper}')
    return value


def integer(value, field, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise Rejected(f'{field} 必须为 {lower} 至 {upper} 的整数')
    return value


def number(value, field, lower=-32, upper=32):
    if type(value) not in (int, float) or not lower <= value <= upper or not math.isfinite(value):
        raise Rejected(f'{field} 必须为 {lower} 至 {upper} 的有限数')
    return float(value) or 0.0


def key(value, field):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,39}', value):
        raise Rejected(f'{field} 仅接受 1 至 40 位字母、数字、点、短横或下划线')
    return value


def title(value, field):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 72:
        raise Rejected(f'{field} 必须有 1 至 72 个字符')
    return value.strip()


def vector(value, width, field='向量'):
    return [number(item, field) for item in sequence(value, field, width, width)]
