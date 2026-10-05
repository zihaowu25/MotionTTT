"""Convert all paired sealed predictions through the same frozen full-body map."""
from pathlib import Path
import sys,json,argparse
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,write
from paper_unavailable import unavailable
from motionttt.paths import ProjectPaths
from motionttt.workflow import provider_from_config
from motionttt.runtime import sha256_file
from motionttt.backbones.body_export import BodyExporter

def export(rank,workers,limit=None):
 torch.set_num_threads(2);cfg=json.loads((OUT/'frontend_provider_config.json').read_text());provider=provider_from_config(cfg,ProjectPaths.load(),torch.device('cuda'));exporter=BodyExporter(provider.upstream_root,ROOT/'assets')
 rows=[r for r in json.loads((OUT/'episode_index.json').read_text()) if r['job']['split']!='train'][rank::workers]
 if limit:rows=rows[:limit]
 for r in rows:
  dest=OUT/'predictions'/r['job']['id'];receipt=json.loads((dest/'receipt.json').read_text());assert receipt['complete']
  if unavailable(r):assert receipt['input_unavailable'];continue
  for name,meta in receipt['variants'].items():
   source=dest/(name+'.npz');assert sha256_file(source)==meta['sha256'];output=OUT/'body_predictions'/r['job']['id']/(name+'.npz');output.parent.mkdir(parents=True,exist_ok=True)
   if output.exists():assert json.loads(output.with_suffix('.json').read_text())['source_prediction_sha256']==meta['sha256'];continue
   with np.load(source,allow_pickle=False) as z:
    vertices=torch.as_tensor(z['mesh_world'],device='cuda');ids=z['frame_ids'];times=z['timestamps']
   converted={k:v.cpu().numpy() for k,v in exporter.convert(vertices).items()};np.savez_compressed(output,**converted,frame_ids=ids,timestamps=times,metadata_json=json.dumps(exporter.provenance));write(output.with_suffix('.json'),{'sha256':sha256_file(output),'source_prediction_sha256':meta['sha256'],'labels_read':False,'converter':exporter.provenance})
  print('converted',r['job']['id'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int);x=p.parse_args();export(x.rank,x.workers,x.limit)
