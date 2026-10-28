"""The same formal method on independently sealed native input panels."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import torch
import paper_eval_worker as base
import ttt_support_infer as support
from ttt_horizon_panel import read
OriginalRuntime=base.Runtime
OriginalRead=base.read

def read_online(path):
    """Derive metadata without changing sealed numerical inputs."""
    value=OriginalRead(path)
    if isinstance(value,dict) and value.get('schema')=='paper_evaluation_sealed_case_index_v1':
        value=dict(value,cases=[dict(row,dataset=OriginalRead(row['path'])['dataset']) for row in value['cases']])
    if isinstance(value,dict) and value.get('split')=='sealed_test' and value.get('dataset')=='bedlam' and value.get('panel') is None:
        value=dict(value,panel='independent_7source',input_status={
            bone:value['bindings'][bone]['status'] for bone in ['duomo','genmo']})
    return value

class PanelRuntime(OriginalRuntime):
    def __init__(self,bone):
        super().__init__(bone)
        h=base.io.sha(__file__);self.sources['scripts/paper_eval_panel_worker.py']=h
        snapshot=base.OUT/'source_versions'/(h+'.py')
        if not snapshot.exists():snapshot.write_bytes(Path(__file__).read_bytes())
    def bundle(self,case,cfg):
        if case.get('panel') in ['observed_development','known_camera_chunks']:
            return super().bundle(case,cfg)
        refs=case['bindings'][self.bone]
        receipt=read(refs['receipt']['path'])
        assert base.io.sha(refs['receipt']['path'])==refs['receipt']['sha256']
        assert receipt.get('labels_read',receipt.get('contains_labels',False)) is False
        b=support.Bundle.__new__(support.Bundle);b.case=case;b.bone=self.bone;b.device=self.device;b.a=self.a
        b.config=dict(self.cfg,loss_mode=cfg['loss_mode']);b.n=cfg['N']
        if self.bone=='duomo':
            from motionttt.ttt.inputs import load_inputs
            row={key:refs[key]['path'] for key in ['bank','cache']}
            row.update({key+'_sha256':refs[key]['sha256'] for key in ['bank','cache']})
            b.ep,b.cache=load_inputs(row,self.device);assert b.ep.labels is None
            b.available=len(b.ep.support)
            binding=dict(receipt_sha256=refs['receipt']['sha256'],bank_sha256=row['bank_sha256'],cache_sha256=row['cache_sha256'],final_cache_sha256=support.tree_sha(b.cache['final']))
        else:
            from motionttt.ttt.episodic import restrict_recovery_observations
            assert base.io.sha(refs['episode']['path'])==refs['episode']['sha256']
            ep=torch.load(refs['episode']['path'],map_location='cpu',weights_only=True)
            assert ep['contains_labels'] is False
            b.ep=restrict_recovery_observations(ep);b.available=len(b.ep['supports'])
            self.a.visible_weight=float(cfg.get('visible_weight',1.))
            binding=dict(receipt_sha256=refs['receipt']['sha256'],episode_sha256=refs['episode']['sha256'],final_role_sha256=support.tree_sha(b.ep['final']))
        b.input_binding=binding;b.ep=b.prefix(b.n);b.selected=list(range(min(b.n,b.available)))
        b.failure=None if b.available>=b.n else f'Insufficient reliable support views: {b.available} < {b.n}'
        b.basis_sha=support.tree_sha(self.a.basis);b.basis_version=self.a.basis._version
        return b

if __name__=='__main__':
    base.Runtime=PanelRuntime
    base.read=read_online
    base.main()
