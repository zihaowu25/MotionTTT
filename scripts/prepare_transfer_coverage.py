"""Source/motion coverage ablation with unchanged historical masked RGB protocol."""
from pathlib import Path
import argparse,json,sys,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_observation_adaptation as prep
import validate_diffusion_adaptation as d
OUT=ROOT/'assets/diagnostics/diffusion_transfer_v2'
def plan():
 rows=[json.loads(x) for x in (prep.d.DATA/'manifests/clips.jsonl').read_text().splitlines()];old=d.binding()['rows'];hold=json.loads((ROOT/'assets/diagnostics/diffusion_holdout_v1/episode_index.json').read_text());train=[r for r in old if r['job']['split']=='train' and r['job']['duration']==1.];val=[r for r in old if r['job']['split']=='validation']+hold;groups={}
 for r in rows:
  if r['split']=='train':groups.setdefault(r['source_group'],[]).append(r)
 largest=max(groups,key=lambda g:len(groups[g]));selected={r['job']['source_group']:r['job']['row'] for r in train};oldgroups=set(selected)
 for g,sub in groups.items():
  if g not in selected:selected[g]=min(sub,key=lambda r:prep.d.digest(r['clip_id']))
 baseclips=list(selected.values());motion_groups={}
 for r in groups[largest]:motion_groups.setdefault(r['source_motion_id'],[]).append(r)
 bigfirst=selected[largest];extra=[]
 for mid in sorted(motion_groups,key=prep.d.digest):
  if mid==bigfirst['source_motion_id']:continue
  extra.append(min(motion_groups[mid],key=lambda r:prep.d.digest(r['clip_id'])))
  if len(extra)==15:break
 chosen=baseclips+extra;usedval={r['job']['source_group'] for r in val};valgroups={}
 for r in rows:
  if r['split']=='validation' and r['source_group'] not in usedval:valgroups.setdefault(r['source_group'],[]).append(r)
 valextra=[min(sub,key=lambda r:prep.d.digest(r['clip_id'])) for sub in valgroups.values()];reused=train+val;reuseids={r['job']['id'] for r in reused};jobs=[];poolclips={'old8':{r['job']['clip_id'] for r in train},'source25':{r['clip_id'] for r in baseclips},'motion40':{r['clip_id'] for r in chosen}}
 for row in chosen+valextra:
  side=int(prep.d.digest(row['clip_id'])[:8],16)%2
  for name,pid in [('leg',4+side),('arm',2+side)]:
   identity=row['candidate_id']+'_'+name+str(pid)+'_D1'
   if identity in reuseids:continue
   jobs.append({'row':row,'split':row['split'],'source_group':row['source_group'],'clip_id':row['clip_id'],'part':name,'part_id':pid,'duration':1.,'seed':202610050100+len(jobs)*100,'id':identity})
 p=json.loads((prep.OUT/'preparation_plan.json').read_text());p.update({'jobs':jobs,'reused':reused,'pool_clips':{k:sorted(v) for k,v in poolclips.items()},'teacher_seeds':[4101],'photometric_factors':[],'teacher_used_for_training':False,'selection':'fixed SHA; old8 subset, all25 source groups and 16 distinct motions in largest connected component; no metric selection','source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_files':{str(Path(__file__).relative_to(ROOT)):d.sha256_file(__file__)},'largest_training_component':{'id':largest,'clips':len(groups[largest]),'motion_ids':len(motion_groups)},'document_sha256':d.sha256_file(ROOT/'skills/plan/031_20261005_transfer_convergence_protocol.md'),'formal_test_accessed':False});d.write(OUT/'preparation_plan.json',p);print({'new_rgb_conditions':len(jobs),'reused':len(reused),'train_clips':len(chosen),'new_val_clips':len(valextra),'pools':{k:len(v)*2 for k,v in poolclips.items()}})
def index():
 p=json.loads((OUT/'preparation_plan.json').read_text());new=[json.loads((OUT/'receipts'/(j['id']+'.json')).read_text()) for j in p['jobs']];unavailable=[r for r in new if r['status']!='complete'];rows=p['reused']+[r for r in new if r['status']=='complete'];d.write(OUT/'episode_index.json',rows);d.write(OUT/'preparation_summary.json',{'new_requested':len(new),'new_complete':len(new)-len(unavailable),'unavailable':unavailable,'rows':len(rows),'GT_read_by_frontend':False});print({'rows':len(rows),'unavailable':len(unavailable)})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','worker','index']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
 if a.mode=='plan':plan()
 elif a.mode=='index':index()
 else:prep.OUT=OUT;prep.worker(a.rank,a.workers,None)
