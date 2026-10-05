"""Runtime label access rejection and native-encoded state-control validation."""
from pathlib import Path
import sys,json,time
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,write
from motionttt.workflow import provider_from_config
from motionttt.paths import ProjectPaths
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.ttt.inputs import load_inputs
from motionttt.ttt.engine import predict
from motionttt.ttt.state_control import condition_cache,optimize_condition

def deny_labels(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  path=str(args[0])
  if '/labels/' in path or path.endswith('offline_labels.json'):raise PermissionError('Prediction-side GT read rejected: '+path)

sys.addaudithook(deny_labels)
torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
cfg=json.loads((OUT/'frontend_provider_config.json').read_text());a=DiffusionAdapter(provider_from_config(cfg,ProjectPaths.load(),torch.device('cuda')));row=json.loads((OUT/'episode_index.json').read_text())[0];ep,cache=load_inputs(row)
base,_=a.generate(cache['final'],a.initial_weight());zero=condition_cache(a,cache['final'],torch.zeros_like(base.centered_mesh,requires_grad=True));diff=float((zero['batch']['lo6d_mesh_lift']-cache['final']['batch']['lo6d_mesh_lift']).abs().max());assert diff<1e-5
p,meta=predict(a,cache,ep);assert torch.equal(p.root_world,base.root_world);control,cmeta=optimize_condition(a,cache,ep);assert torch.isfinite(control.mesh_world).all() and torch.equal(control.root_world,base.root_world);assert cmeta['status']=='complete' and cmeta['delta_norm_m']>0
write(OUT/'debug/controls.json',{'passed':True,'label_file_access_denied_during_prediction':True,'M0':meta,'O1':cmeta,'O1_zero_condition_max_abs':diff,'labels_read':False});print('controls and GT read denial passed',flush=True);a.close()
