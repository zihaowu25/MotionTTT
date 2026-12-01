"""Load a deployment mask stored as a dense array or packed bits."""

import hashlib
import numpy as np


def load_mask(path):
    with np.load(path, allow_pickle=False) as data:
        if "mask" in data:
            mask = np.asarray(data["mask"], dtype=bool)
        else:
            shape = tuple(map(int, data["shape"]))
            mask = (
                np.unpackbits(data["packed"], count=int(np.prod(shape))).reshape(shape).astype(bool)
            )
            if "sha256" in data:
                checksum = hashlib.sha256(
                    str(shape).encode() + np.packbits(mask).tobytes()
                ).hexdigest()
                if str(data["sha256"]) != checksum:
                    raise ValueError("Deployment mask checksum mismatch")
    if mask.ndim != 3:
        raise ValueError("Expected a deployment mask with shape [frames, height, width]")
    return mask
