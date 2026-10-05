"""Frozen released surface-to-SMPL-X converter, isolated from the TTT loss.

The pre-existing slim neutral asset is a usable model schema, not a verified
identity of an official SMPL-X release. Its original path and hash are recorded.
"""
from pathlib import Path
import importlib,json
import torch
from motionttt.runtime import sha256_file

class BodyExporter:
 def __init__(self,upstream_root,asset_root,device='cuda'):
  root=Path(upstream_root);source=root/'data/body_models/smplx/SMPLX_neutral_array_f32_slim.npz'
  if not source.exists():raise FileNotFoundError(source)
  directory=Path(asset_root)/'body_models/converter_neutral';directory.mkdir(parents=True,exist_ok=True);alias=directory/'SMPLX_NEUTRAL.npz'
  if not alias.exists():alias.symlink_to(source)
  if alias.resolve()!=source.resolve():raise ValueError('Neutral converter alias has unexpected provenance')
  module=importlib.import_module('src.models.converter.lod6_to_smplx');module.SMPLX_MODEL_DIR=str(directory)
  checkpoint=root/'data/checkpoints/converter/converter.pth.tar';state=torch.load(checkpoint,map_location='cpu',weights_only=True)
  self.converter=module.LOD2SMPLX().to(device);self.converter.load_state_dict(state['model']);self.converter.eval()
  for p in self.converter.parameters():p.requires_grad_(False)
  self.provenance={'converter_sha256':sha256_file(checkpoint),'body_model_path':str(source),'body_model_sha256':sha256_file(source),'official_body_identity_verified':False,'post_optimization':False,'shared_for_all_methods':True}
  (directory/'source.json').write_text(json.dumps(self.provenance,indent=2)+'\n')
 @torch.no_grad()
 def convert(self,world):
  grot,pose,betas,trans,left,right=self.converter(world,inference=True,post_optimization=False)
  out=self.converter.smplx(global_orient=grot[:,None],body_pose=pose,betas=betas,transl=trans,left_hand_pose=left,right_hand_pose=right)
  return {'vertices_world':out.vertices,'joints_world':out.joints,'global_orient_matrix':grot,'body_pose_matrix':pose,'betas':betas,'transl':trans,'left_hand_pose_matrix':left,'right_hand_pose_matrix':right,'faces':torch.as_tensor(self.converter.smplx.faces,device=world.device)}
