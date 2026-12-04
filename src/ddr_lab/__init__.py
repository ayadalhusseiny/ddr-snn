"""
ddr_lab: Core library for Dynamic Dendritic Routing (DDR) and local SNN plasticity.
"""

from .neurons.lif import (
    SurrogateSpike,
    ift_spike_sensitivity,
    lif_step,
    proximity_gate,
    smooth_nmda_gate,
)
from .plasticity.ddr import (
    DDRRecurrentSNN,
    DDRv3RecurrentSNN,
    DDRv4RecurrentSNN,
    ESTDDRRecurrentSNN,
    quantize_symmetric,
    row_normalize,
)
from .data.loaders import (
    get_data_root,
    get_mnist_loaders,
    encode_poisson_spikes,
    encode_progressive_temporal_mnist,
    generate_temporal_xor,
    generate_cochlear_shd_digits,
    load_shd_split,
    get_shd_loaders,
    load_nmnist_split,
    get_nmnist_loaders,
    get_dvs128_loaders,
    generate_spike_latency_yinyang,
    generate_dvs_gesture_streams,
)
from .analysis.metrics import (
    alignment_cosine,
    extract_feedback_tensors,
    fit_depth_power_law,
    paired_significance,
    svd_feedback_diagnostics,
)

__all__ = [
    "SurrogateSpike",
    "ift_spike_sensitivity",
    "lif_step",
    "proximity_gate",
    "smooth_nmda_gate",
    "DDRRecurrentSNN",
    "DDRv3RecurrentSNN",
    "DDRv4RecurrentSNN",
    "ESTDDRRecurrentSNN",
    "quantize_symmetric",
    "row_normalize",
    "get_data_root",
    "get_mnist_loaders",
    "encode_poisson_spikes",
    "encode_progressive_temporal_mnist",
    "generate_temporal_xor",
    "generate_cochlear_shd_digits",
    "load_shd_split",
    "get_shd_loaders",
    "load_nmnist_split",
    "get_nmnist_loaders",
    "get_dvs128_loaders",
    "generate_spike_latency_yinyang",
    "generate_dvs_gesture_streams",
    "alignment_cosine",
    "extract_feedback_tensors",
    "fit_depth_power_law",
    "paired_significance",
    "svd_feedback_diagnostics",
]
