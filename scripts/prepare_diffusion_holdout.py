"""Prepare new validation sources without reading motion labels; review required."""
from pathlib import Path
import argparse,json,sys,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import prepare_observation_adaptation as prep
import diagnose_recovery_updates as d
OUT=ROOT/'assets/diagnostics/diffusion_holdout_v1'
def plan():
 old=json.loads((d.OUT/'plan.json').read_text());used={r['source_group'] for r in old['jobs'] if r['split']=='validation'};rows=[json.loads(s) for s in (d.DATA/'manifests/clips.jsonl').read_text().splitlines()];groups={}
 for r in rows:
  if r['split']=='validation' and r['source_group'] not in used:groups.setdefault(r['source_group'],[]).append(r)
 jobs=[]
 for group in sorted(groups,key=d.digest):
  r=min(groups[group],key=lambda x:d.digest(x['clip_id']));side=int(d.digest(r['clip_id'])[:8],16)%2
  for name,pid in [('leg',4+side),('arm',2+side)]:jobs.append({'row':r,'split':'validation','source_group':group,'clip_id':r['clip_id'],'part':name,'part_id':pid,'duration':1.,'seed':2026100500+len(jobs)*100,'id':r['candidate_id']+'_'+name+str(pid)+'_D1'})
 p=json.loads((prep.OUT/'preparation_plan.json').read_text());p.update({'jobs':jobs,'selection':'All validation groups absent from recovery_bottleneck_v1 diagnostics; one SHA-selected clip per group, arm/leg one second','parent_plan_sha256':d.sha256_file(prep.OUT/'preparation_plan.json'),'used_diagnostic_validation_sources':sorted(used),'formal_test_accessed':False,'reference_docs':'skills/plan/029_20261005_diffusion_validation_protocol.md','document_sha256':d.sha256_file(ROOT/'skills/plan/029_20261005_diffusion_validation_protocol.md'),'not_official_test':True})
 d.write(OUT/'preparation_plan.json',p);print({'sources':len(groups),'conditions':len(jobs)},flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','worker','index']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=5);a=p.parse_args()
 if a.mode=='plan':plan()
 else:
  prep.OUT=OUT
  if a.mode=='worker':prep.worker(a.rank,a.workers,None)
  else:prep.index()
