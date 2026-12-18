"""Compatibility adapter for standalone PACE, with the embedded backend
retained until external package installation is established.
"""
import importlib
import sys

try:
    if __name__ == "pace":
        # Script-mode imports put inference/ first on sys.path, so importing
        # pace again would return this partially initialized adapter.
        raise ModuleNotFoundError("Script mode uses embedded PACE", name="pace")
    _external = importlib.import_module("pace")
except ModuleNotFoundError as exc:
    if exc.name != "pace":
        raise  # An installed package with a broken dependency must be fixed.
    USING_EXTERNAL_PACE = False
    PaceExecutor = None
else:
    USING_EXTERNAL_PACE = True
    PaceExecutor = _external.PaceExecutor
    core = _external.core
    # Legacy imports and monkeypatches must see the same module and cache.
    sys.modules[__name__ + ".core"] = core

from .core import (
    PACE_DIR_ENV_VAR,
    PaceBudget,
    PaceDecision,
    PaceMetadata,
    PacePlan,
    PaceStructure,
    StalePaceError,
    build_pace,
    classify_for_pace,
    decide_for_pace,
    load_pace_from_env,
    split_pipeline_stages,
    verify_natively,
    verify_natively_streaming,
)

__all__ = [
    "PACE_DIR_ENV_VAR",
    "PaceBudget",
    "PaceDecision",
    "PaceMetadata",
    "PacePlan",
    "PaceStructure",
    "StalePaceError",
    "build_pace",
    "classify_for_pace",
    "decide_for_pace",
    "load_pace_from_env",
    "split_pipeline_stages",
    "verify_natively",
    "verify_natively_streaming",
    "USING_EXTERNAL_PACE",
    "PaceExecutor",
]
