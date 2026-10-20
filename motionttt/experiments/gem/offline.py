"""Label-bearing code; imported only by training and post-seal evaluation."""
import json
from pathlib import Path
import numpy as np
import torch
import joblib
from .runtime import ROOT,OUT,sha
from motionttt.observations.raster_occlusion import load_mask
from motionttt.backbones.gem.conditioning import joint_hits
from motionttt.ttt.episodic import AdaptationFailure


class Geometry:
    def __init__(self,device='cuda'):
        root=ROOT/'assets/topology/external/reconstruction'
        matrix=joblib.load(root/'smplx_to_lod6.pkl').float().to(device)
        self.mapping=matrix if matrix.layout==torch.strided else matrix.to_sparse_coo().coalesce()
        self.regressor=torch.load(root/'lod6_to_joints.pt',map_location=device,weights_only=False).to_dense().float()
        assert self.mapping.shape==(595,10475) and self.regressor.shape==(21,595)
        self.binding={str(p):sha(p) for p in [root/'smplx_to_lod6.pkl',root/'lod6_to_joints.pt']}

    def sparse(self,vertices):
        flat=vertices.permute(1,0,2).reshape(10475,-1)
        mapped=self.mapping@flat
        return mapped.reshape(595,len(vertices),3).permute(1,0,2)

    def root(self,sparse):
        return torch.einsum('v,tvc->tc',self.regressor[12],sparse)


class Labels:
    def __init__(self,geometry):
        self.geometry=geometry
        self.index=json.loads((OUT/'offline_labels.json').read_text())

    def load(self,row,episode,training=False,full=False):
        record=self.index[row['job']['row']['candidate_id']]
        if (record['split']=='train')!=training:
            raise ValueError('Labels crossed the train/evaluation boundary')
        path=Path(record['labels'])
        if sha(path)!=record['labels_sha256']:raise ValueError('Label checksum mismatch')
        with np.load(path,allow_pickle=False) as z:
            if not np.array_equal(z['frame_ids'],episode['frame_ids'].numpy()):raise ValueError('Label frame mismatch')
            sparse=torch.from_numpy(z['mesh_world'].copy()).cuda()
            valid=torch.from_numpy(z['label_valid'].copy()).cuda()
            root=torch.from_numpy(z['root_world'].copy()).cuda()
        result=dict(sparse=sparse,root=root,valid=valid,label_sha256=sha(path))
        K=episode['final']['K'].cuda();T=episode['final']['T_camera_from_world'].cuda()
        raster=load_mask(row['deployment_raster'])
        def hidden(points):
            cam=torch.einsum('tij,tnj->tni',T[:,:3,:3],points)+T[:,None,:3,3]
            hom=torch.einsum('tij,tnj->tni',K,cam)
            uv=(hom[...,:2]/hom[...,2:]).cpu().numpy()
            return torch.from_numpy(joint_hits(uv,raster,margin=0)).cuda()&(cam[...,2]>.01)
        result['hidden']=hidden(sparse)&valid
        if full:
            path=path.parent.parent/'full_labels'/path.name
            if sha(path)!=json.loads(path.with_suffix('.json').read_text())['sha256']:
                raise ValueError('Full label checksum mismatch')
            with np.load(path,allow_pickle=False) as z:
                if not np.array_equal(z['frame_ids'],episode['frame_ids'].numpy()):raise ValueError('Full frames mismatch')
                vertices=torch.from_numpy(z['vertices_world'].copy()).cuda()
                result['faces']=z['faces'].copy()
            result.update(vertices=vertices,full_hidden=hidden(vertices),full_label_sha256=sha(path))
            error=(self.geometry.sparse(vertices)-sparse).abs().max()
            if error>1e-4:raise ValueError(f'Full/sparse reference disagreement {error}')
        return result


def outer_loss(prediction,label,geometry):
    sparse=geometry.sparse(prediction['vertices_world'])
    centered=sparse-geometry.root(sparse)[:,None]
    gt=label['sparse']-label['root'][:,None]
    if not label['hidden'].any():raise AdaptationFailure('No valid hidden supervision in this training condition')
    return torch.linalg.vector_norm(centered-gt,dim=-1)[label['hidden']].mean()
