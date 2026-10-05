"""Train-only O1 step strength and actual-time O2 budget registration."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,gate,write
from motionttt.runtime import sha256_file
from motionttt.workflow import provider_from_config
from motionttt.paths import ProjectPaths
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.ttt.inputs import load_inputs
from motionttt.ttt.engine import predict
from motionttt.ttt.state_control import optimize_condition
from train_paper_ttt import offline_targets

def calibrate():
 gate();rows=[r for r in json.loads((OUT/'episode_index.json').read_text()) if r['job']['split']=='train' and r['status']=='ready'];groups={}
 for r in rows:groups.setdefault(r['job']['source_group'],[]).append(r)
 chosen=[min(v,key=lambda r:r['job']['id']) for _,v in sorted(groups.items())];labels=json.loads((OUT/'offline_labels.json').read_text());cfg=json.loads((OUT/'frontend_provider_config.json').read_text());torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);a=DiffusionAdapter(provider_from_config(cfg,ProjectPaths.load(),torch.device('cuda')));torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;records=[]
 for row in chosen:
  ep,cc=load_inputs(row);gt,mask=offline_targets(row,ep,labels);_,tttmeta=predict(a,cc,ep);trials={}
  for lr in [.01,.1,1.,10.]:
   p,meta=optimize_condition(a,cc,ep,lr=lr);trials[str(lr)]={'hidden_error_mm':float(torch.linalg.vector_norm(p.centered_mesh-gt,dim=-1)[mask].mean()*1000),'seconds':meta['seconds'],'status':meta['status']}
  budgets={}
  for steps in [100,200,400,800]:
   a.provider.steps=steps;start=time.perf_counter();p,_=a.generate(cc['final'],a.initial_weight());torch.cuda.synchronize();budgets[str(steps)]={'seconds':time.perf_counter()-start,'finite':bool(torch.isfinite(p.mesh_world).all())}
  a.provider.steps=50;record={'condition_id':row['job']['id'],'source_group':row['job']['source_group'],'split':'train','M0_seconds':tttmeta['seconds'],'O1':trials,'O2':budgets};records.append(record);write(OUT/'controls/calibration_progress.json',records);print('calibrated controls',len(records),len(chosen),flush=True)
 lr=min([.01,.1,1.,10.],key=lambda lr:np.mean([r['O1'][str(lr)]['hidden_error_mm'] for r in records]));median_ttt=float(np.median([r['M0_seconds'] for r in records]));steps=min([100,200,400,800],key=lambda s:abs(np.median([r['O2'][str(s)]['seconds'] for r in records])-median_ttt))
 write(OUT/'controls/config.json',{'O1_lr':lr,'O1_steps':3,'O2_steps':steps,'M0_median_seconds':median_ttt,'O2_median_seconds':float(np.median([r['O2'][str(steps)]['seconds'] for r in records])),'time_scope':'hot-cache update plus final generation; fixed common cached frontend, cold frontend separately','time_is_exactly_equal':False,'selection_split':'train','labels_used_for_online_update':False,'GT_used_for_train_only_O1_strength_selection':True,'calibration_conditions':len(records),'calibration_sources':len(groups),'records_sha256':sha256_file(OUT/'controls/calibration_progress.json'),'candidate_grid_frozen_in_source':True});a.close()
if __name__=='__main__':calibrate()
