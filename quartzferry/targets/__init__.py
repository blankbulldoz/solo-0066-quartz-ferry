"""晶渡双目标边端适配、目标执行器、留出资格与通道绑定。

Public entry points:
- :func:`quartzferry.targets.adapt.adapt_target` lower a canonical plan to a target release.
- :func:`quartzferry.targets.runtime.run_release` execute a release with target integer semantics.
- :func:`quartzferry.targets.study.build` paired holdout evidence from the target executor.
- :func:`quartzferry.targets.qualify.evaluate` target qualification verdict.
- :mod:`quartzferry.targets.__main__` runs release files from the command line.
"""
from quartzferry.targets.adapt import adapt_target, suggest_b_remediation
from quartzferry.targets.qualify import evaluate as evaluate_qualification
from quartzferry.targets.runtime import RUNTIME_ID, RELEASE_ABI, run_release
from quartzferry.targets.specs import SPECS, TARGET_A, TARGET_B, get_spec, target_ids
from quartzferry.targets.study import build as build_target_study

__all__ = ['adapt_target', 'suggest_b_remediation', 'evaluate_qualification', 'run_release',
           'RUNTIME_ID', 'RELEASE_ABI', 'SPECS', 'TARGET_A', 'TARGET_B', 'get_spec', 'target_ids',
           'build_target_study']
