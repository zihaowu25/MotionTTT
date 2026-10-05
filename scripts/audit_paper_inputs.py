"""Dataset diagnostics independent of the label-free prediction entry point."""
from pathlib import Path
import sys,json,argparse
import torch
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,gate,write
from motionttt.ttt.inputs import load_inputs
from motionttt.ttt.geometry import recovery_residual,InvalidObservationGeometry
from motionttt.runtime import sha256_file

def audit(rank,workers):
 gate();torch.set_num_threads(1);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);rows=json.loads((OUT/'episode_index.json').read_text());records=[]
 for row in rows[rank::workers]:
  record={'id':row['job']['id'],'input_status':row['status'],'split':row['job']['split'],'source_group':row['job']['source_group'],'deployment_part':row['job']['part_id']}
  if row['status']=='input_failure':record['input_failure_reason']=row['reason']
  else:
   ep,cc=load_inputs(row,'cpu');metadata=row['metadata'];record.update(support_part=metadata['selection']['selected_part_id'],support_matches_deployment=metadata['selection']['selected_part_id']==row['job']['part_id'],support_durations=[x['duration'] for x in metadata['support']],observed_missing_duration=metadata['selection']['duration_seconds'],support_points=[int(s.target_mask.sum()) for s in ep.support],allowed_anchor_points=[int(s.task.context.allowed.sum()) for s in ep.support],condition_seconds=row['seconds']);record['baseline_support_geometry']=[]
   for i,s in enumerate(ep.support):
    try:
     loss,detail=recovery_residual(SimpleNamespace(mesh_world=cc[f'support_{i}']['baseline_mesh']),ep.targets,s.task.context.allowed,s.target_mask);record['baseline_support_geometry'].append({'legal':True,'loss':float(loss),**detail})
    except InvalidObservationGeometry as exc:record['baseline_support_geometry'].append({'legal':False,'reason':str(exc)})
  records.append(record)
 write(OUT/'input_audit'/f'rank_{rank}.json',{'index_sha256':sha256_file(OUT/'episode_index.json'),'records':records,'labels_read':False});print('audited',rank,len(records),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=4);x=p.parse_args();audit(x.rank,x.workers)
