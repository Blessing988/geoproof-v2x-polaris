"""Dataset-independent GeoProof model-input interface v1."""

from geoproof.model_input.cooperative import build_cooperative_batch
from geoproof.model_input.census import CooperativeCensusAccumulator
from geoproof.model_input.inference import target_free_inference_view
from geoproof.model_input.memory import MemoryAccounting, account_batch_memory
from geoproof.model_input.payloads import PayloadRootKey, payload_root_key
from geoproof.model_input.spec import (
    MODEL_INPUT_SCHEMA_ID,
    MODEL_INPUT_SCHEMA_ID_V1_0_0,
    MODEL_INPUT_SCHEMA_ID_V1_0_1,
    MODEL_INPUT_SCHEMA_ID_V1_0_2,
    MODEL_INPUT_SCHEMA_ID_V1_1_0,
    model_input_spec,
    write_model_input_spec,
)
from geoproof.model_input.temporal import (
    build_cooperative_windows,
    build_trajectory_windows,
)
from geoproof.model_input.timing import (
    PAYLOAD_TIMING_STAGES,
    PayloadStageTiming,
    PayloadTimingCollector,
    PayloadTimingSnapshot,
    collect_payload_timing,
)
from geoproof.model_input.trajectory import build_trajectory_batch
from geoproof.model_input.types import *  # noqa: F403
from geoproof.model_input.validation import validate_batch

__all__ = [
    "MemoryAccounting",
    "MODEL_INPUT_SCHEMA_ID",
    "MODEL_INPUT_SCHEMA_ID_V1_0_0",
    "MODEL_INPUT_SCHEMA_ID_V1_0_1",
    "MODEL_INPUT_SCHEMA_ID_V1_0_2",
    "MODEL_INPUT_SCHEMA_ID_V1_1_0",
    "PayloadRootKey",
    "PAYLOAD_TIMING_STAGES",
    "PayloadStageTiming",
    "PayloadTimingCollector",
    "PayloadTimingSnapshot",
    "CooperativeCensusAccumulator",
    "account_batch_memory",
    "build_cooperative_batch",
    "build_cooperative_windows",
    "build_trajectory_batch",
    "build_trajectory_windows",
    "collect_payload_timing",
    "model_input_spec",
    "payload_root_key",
    "target_free_inference_view",
    "validate_batch",
    "write_model_input_spec",
]
