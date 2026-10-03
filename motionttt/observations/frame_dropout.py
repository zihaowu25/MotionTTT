"""Frame dropout on released conditions, distinct from an RGB occlusion protocol."""
import torch

def remove_frames(batch, missing):
    result = {key:value.clone() for key,value in batch.items()}
    if missing.dtype != torch.bool or missing.ndim != 1:
        raise ValueError("Expected a one-dimensional boolean time mask")
    # Camera calibration and background/sensor camera motion remain fixed.
    for key in ["lo6d_mesh2d", "imgfeat", "valid_frame"]:
        if key not in result:
            raise ValueError(f"Missing required released-feature input: {key}")
        result[key][:, missing] = 0
    return result
