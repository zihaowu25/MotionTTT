"""Seal label-free paired predictions before the independent metric stage."""
from pathlib import Path
import sys,json,argparse,time,fcntl,traceback
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,gate,write
from paper_unavailable import unavailable,seal_na
from motionttt.runtime import sha256_file
from motionttt.paths import ProjectPaths
from motionttt.workflow import provider_from_config
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.ttt.inputs import load_inputs,save_prediction
from motionttt.ttt.engine import predict

VARIANTS={'B0':('full2d',0,20261005),'T2':('full2d',3,20261005),'T3':('translation',3,20261005),'M0':('similarity',3,20261005),'M0_1':('similarity',1,20261005),'M0_5':('similarity',5,20261005),'M0_basis20261006':('similarity',3,20261006),'M0_basis20261007':('similarity',3,20261007)}

def inference(rank,workers,trained=True,limit=None):
 gate();torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((OUT/'frontend_provider_config.json').read_text());a=DiffusionAdapter(provider_from_config(cfg,ProjectPaths.load(),torch.device('cuda')))
 rows=[r for r in json.loads((OUT/'episode_index.json').read_text()) if r['job']['split']!='train'];rows=rows[rank::workers]
 if limit:rows=rows[:limit]
 weights={}
 if trained:
  for method in ['B1','M1']:
   for seed in [11,29,47]:
    f=OUT/'training'/f'{method}_seed_{seed}'/'step_1024.pt';assert sha256_file(f)==json.loads(f.with_suffix('.json').read_text())['sha256'];ck=torch.load(f,map_location='cuda',weights_only=True);assert ck['step']==1024;weights[f'{method}_{seed}']=ck
 for row in rows:
  dest=OUT/'predictions'/row['job']['id'];dest.mkdir(parents=True,exist_ok=True)
  if unavailable(row):
   write(dest/'receipt.json',seal_na(row,set(VARIANTS)|set(weights)));print('retained unavailable prediction',row['job']['id'],flush=True);continue
  with (dest/'prediction.lock').open('a+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   receipt_path=dest/'receipt.json';receipt=json.loads(receipt_path.read_text()) if receipt_path.exists() else {'labels_read':False,'bank_sha256':row['bank_sha256'],'variants':{}}
   ep,cache=load_inputs(row)
   for name,(mode,steps,seed) in VARIANTS.items():
    if name in receipt['variants']:
     assert sha256_file(dest/(name+'.npz'))==receipt['variants'][name]['sha256'];continue
    g=torch.Generator(device='cpu').manual_seed(seed);a.basis=torch.linalg.qr(torch.randn(512,96,generator=g),mode='reduced').Q.to('cuda')
    prediction,meta=predict(a,cache,ep,mode=mode,steps=steps);save_prediction(dest/(name+'.npz'),prediction,ep.targets,{'method':name,'bank_sha256':row['bank_sha256'],'labels_read':False,'known_camera':True,'fixed_root':True});receipt['variants'][name]={**meta,'sha256':sha256_file(dest/(name+'.npz'))};write(receipt_path,receipt)
   for name,ck in weights.items():
    if name in receipt['variants']:
     assert sha256_file(dest/(name+'.npz'))==receipt['variants'][name]['sha256'];continue
    a.basis=ck['basis']
    if name.startswith('M1'):prediction,meta=predict(a,cache,ep)
    else:
     start=time.perf_counter();prediction,_=a.generate(cache['final'],ck['weight']);meta={'status':'complete','seconds':time.perf_counter()-start,'labels_read':False,'steps':0}
    save_prediction(dest/(name+'.npz'),prediction,ep.targets,{'method':name,'bank_sha256':row['bank_sha256'],'labels_read':False,'checkpoint_step':1024,'fixed_root':True});receipt['variants'][name]={**meta,'sha256':sha256_file(dest/(name+'.npz'))};write(receipt_path,receipt)
   expected=set(VARIANTS)|set(weights);extra=set(receipt['variants'])-expected
   assert expected<=set(receipt['variants']) and extra<= {'O1','O2_time_budget','T2_legacy_lr','T3_legacy_lr'}
   for name in extra:assert sha256_file(dest/(name+'.npz'))==receipt['variants'][name]['sha256']
   receipt['complete']=True;write(receipt_path,receipt);print('predicted',row['job']['id'],len(expected),flush=True)
 a.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--untrained-only',action='store_true');p.add_argument('--limit',type=int);x=p.parse_args();inference(x.rank,x.workers,not x.untrained_only,x.limit)
