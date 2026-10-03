"""Camera transforms with an explicit world-to-camera input convention."""
import torch

def first_camera_reference(camera_from_world):
    matrix = camera_from_world
    if matrix.shape[-2:] == (3, 4):
        last = torch.zeros(*matrix.shape[:-2], 1, 4, dtype=matrix.dtype, device=matrix.device)
        last[..., 0, 3] = 1
        matrix = torch.cat([matrix, last], dim=-2)
    if matrix.shape[-2:] != (4, 4):
        raise ValueError("Expected world-to-camera extrinsics")
    return matrix[0:1] @ torch.linalg.inv(matrix)

def project_reference_mesh(mesh, camera_from_reference, intrinsics):
    camera_mesh = mesh @ camera_from_reference[..., :3, :3].transpose(-1,-2)
    camera_mesh = camera_mesh + camera_from_reference[..., :3, 3].unsqueeze(-2)
    depth = camera_mesh[..., 2]
    image = camera_mesh @ intrinsics.transpose(-1,-2)
    denominator = torch.where(depth.abs() > 1e-6, depth, torch.ones_like(depth))
    return image[..., :2] / denominator[..., None], depth
