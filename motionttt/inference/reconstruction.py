"""Combine residual windows before integrating root displacement once."""
import torch
from motionttt.contracts import MotionPrediction, MotionProposal


def fuse_window_residuals(base:MotionProposal,windows,root_weights,joint_regressor=None):
    """windows: iterable (start, stop, MotionPrediction), same global reference.

    Each window prediction must have been based on the matching base slice.
    Root positions and window root0 are deliberately not blended.
    """
    t,n,_=base.centered_mesh.shape
    pose=torch.zeros_like(base.centered_mesh);step=torch.zeros_like(base.root_step)
    counts=base.centered_mesh.new_zeros(t)
    step_counts=base.root_step.new_zeros(t)
    for start,stop,pred in windows:
        if not (0<=start<stop<=t) or pred.centered_mesh.shape!=(stop-start,n,3):
            raise ValueError("Invalid window or incompatible topology")
        length=stop-start
        weight=torch.sin(torch.linspace(0,torch.pi,length+2,device=pose.device)[1:-1]).square().clamp_min(1e-3)
        pose[start:stop]+=(pred.centered_mesh-base.centered_mesh[start:stop])*weight[:,None,None]
        counts[start:stop]+=weight
        # Local d[0] is zero and carries no global boundary-displacement evidence.
        if length>1:
            step[start+1:stop]+=(pred.root_step[1:]-base.root_step[start+1:stop])*weight[1:,None]
            step_counts[start+1:stop]+=weight[1:]
    if bool((counts==0).any()):
        raise ValueError("Windows do not cover the whole clip")
    pose=pose/counts[:,None,None]
    pose=pose-torch.einsum("n,tnc->tc",root_weights,pose)[:,None,:]
    step=torch.where(step_counts[:,None]>0,step/step_counts[:,None].clamp_min(1e-12),torch.zeros_like(step))
    step[0]=0
    centered=base.centered_mesh+pose
    displacement=base.root_step+step
    root=base.root0[None,:]+displacement.cumsum(0)
    mesh=centered+root[:,None,:]
    joints=None if joint_regressor is None else torch.einsum("jn,tnc->tjc",joint_regressor,mesh)
    return MotionPrediction(centered,displacement,root,mesh,joints)
