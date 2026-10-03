"""Independent motion adaptation modules."""
from .fast_weights import FastWeightMLP, clone_fast_weights, fast_forward, functional_update, relative_weight_distance
from .motion_encoder import MotionEncoder
from .motion_refiner import AdapterConfig, MotionRefiner

__all__ = ["FastWeightMLP", "clone_fast_weights", "fast_forward", "functional_update",
           "relative_weight_distance", "MotionEncoder", "AdapterConfig", "MotionRefiner"]
