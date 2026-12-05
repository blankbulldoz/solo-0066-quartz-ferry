"""The two certified edge-runner target contracts.

Both targets consume the same content-addressed INT8 plan produced by
``quartzferry.precision.plan``. They differ only in the lowering constraints
and the exact integer semantics recorded here; the release artifact is the
single executable handoff between the acceptance bench and each runner.
"""
from dataclasses import dataclass, asdict

from quartzferry.targets.rounding import (
    INT16_MAX,
    INT16_MIN,
    INT32_MAX,
    ROUND_AWAY,
    ROUND_EVEN,
)

TARGET_A = 'jingdu-a'
TARGET_B = 'jingdu-b'


@dataclass(frozen=True)
class TargetSpec:
    id: str
    name: str
    runner: str
    weight_scale: str          # per_output_channel | per_layer
    bias_storage: str          # int32_accumulator_offset | signed_int16
    bias_min: int | None
    bias_max: int | None
    accumulator_bits: int
    requant_rounding: str
    add_rule: str              # unified_round_once | split_round_then_add_clip
    supported_ops: tuple[str, ...]

    def public(self):
        data = asdict(self)
        data['supported_ops'] = list(self.supported_ops)
        return data


SPECS = {
    TARGET_A: TargetSpec(
        id=TARGET_A,
        name='晶渡 A 边端运行器',
        runner='jingdu-edge-a / qf-target-a-v1',
        weight_scale='per_output_channel',
        bias_storage='int32_accumulator_offset',
        bias_min=-(2**31),
        bias_max=INT32_MAX,
        accumulator_bits=32,
        requant_rounding=ROUND_AWAY,
        add_rule='unified_round_once',
        supported_ops=('dense', 'relu', 'add', 'concat'),
    ),
    TARGET_B: TargetSpec(
        id=TARGET_B,
        name='晶渡 B 边端运行器',
        runner='jingdu-edge-b / qf-target-b-v1',
        weight_scale='per_layer',
        bias_storage='signed_int16',
        bias_min=INT16_MIN,
        bias_max=INT16_MAX,
        accumulator_bits=32,
        requant_rounding=ROUND_EVEN,
        add_rule='split_round_then_add_clip',
        supported_ops=('dense', 'relu', 'add', 'concat'),
    ),
}


def get_spec(target):
    try:
        return SPECS[target]
    except KeyError:
        from quartzferry.values import Rejected
        raise Rejected(f'未知目标运行器：{target}（可选 {", ".join(SPECS)}）') from None


def target_ids():
    return tuple(SPECS)
