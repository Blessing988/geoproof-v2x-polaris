"""World-state task readouts and supervision-only target interfaces."""

from geoproof.task_heads.heads import WorldStateTaskHeads
from geoproof.task_heads.matching import (
    match_detection_supervision,
    match_semantic_supervision,
)
from geoproof.task_heads.supervision import (
    build_physical_task_supervision,
    build_trajectory_task_supervision,
    empty_forecast_query,
    forecast_query_from_history_windows,
    history_only_trajectory_window,
    mark_history_only_trajectory_batch,
)
from geoproof.task_heads.types import *  # noqa: F403
from geoproof.task_heads.types import __all__ as _types_all
from geoproof.task_heads.validation import (
    validate_task_head_output,
    validate_task_supervision,
)

__all__ = [
    *_types_all,
    "WorldStateTaskHeads",
    "build_physical_task_supervision",
    "build_trajectory_task_supervision",
    "empty_forecast_query",
    "forecast_query_from_history_windows",
    "history_only_trajectory_window",
    "mark_history_only_trajectory_batch",
    "match_detection_supervision",
    "match_semantic_supervision",
    "validate_task_head_output",
    "validate_task_supervision",
]
