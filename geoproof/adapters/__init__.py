"""Dataset-family adapters producing Dataset Contract v1.4.1 scenes."""

from geoproof.adapters.dair_v2x import (
    DAIRAdapterConfig,
    DAIRCooperativeAdapter,
    DAIRSingleProduct,
    DAIRSingleSideAdapter,
    SensorMode as DAIRSensorMode,
)

from geoproof.adapters.opv2v import (
    OPV2VAdapter,
    OPV2VAdapterConfig,
    OPV2VReceiverPolicy,
)
from geoproof.adapters.v2v4real import (
    V2V4RealAdapter,
    V2V4RealAdapterConfig,
    V2V4RealReceiverPolicy,
)
from geoproof.adapters.v2xreal import (
    V2XRealAdapter,
    V2XRealAdapterConfig,
    V2XRealMode,
)
from geoproof.adapters.v2x_seq_spd import (
    SPDAdapterConfig,
    V2XSeqSPDAdapter,
)
from geoproof.adapters.v2x_seq_tfd import (
    TFDAdapterConfig,
    V2XSeqTFDAdapter,
)
from geoproof.adapters.tumtraf_v2x import (
    TUMTrafAdapterConfig,
    TUMTrafOpenLABELExporter,
    TUMTrafV2XAdapter,
)

from geoproof.adapters.v2xset import (
    V2XSetAdapter,
    V2XSetAdapterConfig,
    V2XSetReceiverPolicy,
)

__all__ = [
    "DAIRAdapterConfig",
    "DAIRCooperativeAdapter",
    "DAIRSensorMode",
    "DAIRSingleProduct",
    "DAIRSingleSideAdapter",
    "OPV2VAdapter",
    "OPV2VAdapterConfig",
    "OPV2VReceiverPolicy",
    "SPDAdapterConfig",
    "TFDAdapterConfig",
    "TUMTrafAdapterConfig",
    "TUMTrafOpenLABELExporter",
    "TUMTrafV2XAdapter",
    "V2V4RealAdapter",
    "V2V4RealAdapterConfig",
    "V2V4RealReceiverPolicy",
    "V2XRealAdapter",
    "V2XRealAdapterConfig",
    "V2XRealMode",
    "V2XSeqSPDAdapter",
    "V2XSeqTFDAdapter",
    "V2XSetAdapter",
    "V2XSetAdapterConfig",
    "V2XSetReceiverPolicy",
]
