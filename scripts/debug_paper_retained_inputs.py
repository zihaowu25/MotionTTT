"""GPU regression for retained empty-support and empty-offline-target presentations."""
from pathlib import Path
import sys,json,shutil,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import train_paper_ttt as train
from prepare_paper_ttt import OUT,write,gate
from motionttt.ttt.inputs import load_inputs
from motionttt.ttt.geometry import recovery_residual,InvalidObservationGeometry
from motionttt.paths import ProjectPaths
from motionttt.workflow import provider_from_config
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.ttt.engine import predict

gate();rows=json.loads((OUT/'episode_index.json').read_text());row=next(r for r in rows if r['job']['split']=='train' and r['status']=='fallback');dest=OUT/'debug/retained_inputs';dest.mkdir(parents=True,exist_ok=True)
for filename in ['preparation_plan.json','frontend_provider_config.json','offline_labels.json']:shutil.copyfile(OUT/filename,dest/filename)
write(dest/'episode_index.json',[row]);train.OUT=dest;train.sample_order=lambda rows,seed,steps:[0]*steps
train.train('M1',11,True);meta=json.loads((dest/'training/M1_seed_11/smoke.json').read_text());assert meta['optimizer_updates']==0 and meta['retained_no_update_presentations']==1 and meta['trace'][0]['basis_relative_change']==0
train.train('B1',11,True);static=json.loads((dest/'training/B1_seed_11/smoke.json').read_text());assert static['optimizer_updates']==1
original=train.offline_targets
def no_targets(row,ep,labels):
 gt,mask=original(row,ep,labels);return gt,torch.zeros_like(mask)
train.offline_targets=no_targets;train.train('B1',29,True);empty=json.loads((dest/'training/B1_seed_29/smoke.json').read_text());assert empty['optimizer_updates']==0 and empty['trace'][0]['loss_m'] is None
cfg=json.loads((OUT/'frontend_provider_config.json').read_text());a=DiffusionAdapter(provider_from_config(cfg,ProjectPaths.load(),torch.device('cuda')));ep,cache=load_inputs(row);base,_=predict(a,cache,ep,steps=0);prediction,detail=predict(a,cache,ep);assert detail['status']=='fallback' and torch.equal(base.mesh_world,prediction.mesh_world)
target=torch.zeros_like(ep.targets.confidence,dtype=torch.bool);target[0,0]=True
try:recovery_residual(base,ep.targets,torch.zeros_like(target),target)
except InvalidObservationGeometry as exc:assert str(exc)=='No visible anchors in a target frame'
else:raise AssertionError('Missing anchors accepted')
a.close();write(OUT/'debug/retained_inputs.json',{'complete':True,'empty_support_M1_optimizer_updates':meta['optimizer_updates'],'valid_offline_static_updates':static['optimizer_updates'],'empty_offline_targets_no_update':empty['optimizer_updates']==0,'fallback_prediction_bitwise_equal_frozen':True,'no_anchor_rejected':True,'full_condition_retained':row['job']['id']});print('retained input regressions passed',flush=True)
