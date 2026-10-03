"""A root-centered motion proposal with per-frame displacement, not velocity."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class MotionProposal:
    centered_mesh: np.ndarray
    root_step: np.ndarray
    root0: np.ndarray

    @classmethod
    def from_world_mesh(cls, mesh, root_weights):
        mesh=np.asarray(mesh,dtype=np.float32)
        weights=np.asarray(root_weights,dtype=np.float32)
        if mesh.ndim!=3 or mesh.shape[-1]!=3 or weights.shape!=(mesh.shape[1],):
            raise ValueError("Invalid mesh or root-regressor shape")
        if not np.isfinite(mesh).all() or not np.isfinite(weights).all():
            raise ValueError("Proposal has nonfinite values")
        root=np.einsum("n,tnc->tc",weights,mesh)
        step=np.zeros_like(root);step[1:]=root[1:]-root[:-1]
        return cls(mesh-root[:,None,:],step,root[0].copy())

    def root_world(self):
        return self.root0[None,:]+np.cumsum(self.root_step,axis=0)

    def mesh_world(self):
        return self.centered_mesh+self.root_world()[:,None,:]
