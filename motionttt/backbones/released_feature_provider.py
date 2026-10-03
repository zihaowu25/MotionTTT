"""Thin diagnostic integration; all reconstruction algorithms remain upstream."""
import sys
import torch

def create_provider(upstream_root, checkpoint_root):
    sys.path.insert(0, str(upstream_root))
    from src.models.duomo_diffusion import Mesh_Motion_Diffusion

    class MeshOnlyProvider(Mesh_Motion_Diffusion):
        def create_utilities(self, device):
            # Utility models are used for optional SMPL conversion, not sparse mesh inference.
            pass

    return MeshOnlyProvider(str(checkpoint_root / "duomo_cam"),
                            str(checkpoint_root / "duomo_world"), device="cuda")

def released_batch(observations):
    import numpy as np
    points = torch.from_numpy(observations["lo6d_mesh2d"]).float().clone()
    points[points[..., -1] <= 10] = 0
    length = len(points)
    def expand_camera(name, shape):
        value = torch.from_numpy(np.asarray(observations[name])).float()
        return value.expand(length, *shape) if value.ndim == 2 else value
    from motionttt.data.geometry import first_camera_reference
    ext = expand_camera("cam_ext", (3, 4))
    cam_motion = first_camera_reference(ext)[..., :3, :]
    batch = {"cam_k":expand_camera("cam_k", (3,3)), "cam_motion":cam_motion,
             "lo6d_mesh2d":points, "imgfeat":torch.from_numpy(observations["features"]).float(),
             "body_height":torch.tensor(-1.0),
             "valid_frame":torch.from_numpy(observations["frame_valid"]).float()}
    return {key:value.unsqueeze(0).cuda() for key,value in batch.items()}
