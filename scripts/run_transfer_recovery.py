"""Explicit numerical-preparation migration; failed coverage v2 stays immutable."""
from pathlib import Path
import sys,json,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import run_transfer_coverage as c
import validate_diffusion_adaptation as d
OLD=c.OUT;OUT=ROOT/'assets/diagnostics/diffusion_transfer_recovery_v2';old_cache_path=c.cache_path;c.OUT=OUT

def initialize():
 repaired=json.loads((OUT/'repaired_row.json').read_text());p=json.loads((OLD/'preparation_plan.json').read_text());p['numerical_migration']={'original_plan_sha256':d.sha256_file(OLD/'preparation_plan.json'),'original_index_sha256':d.sha256_file(OLD/'episode_index.json'),'original_failure_exit_codes':json.loads((OLD/'coverage_training_exit_codes.json').read_text()),'repair_attempts_sha256':d.sha256_file(OUT/'repair_attempts.json'),'repaired_condition_id':repaired['job']['id'],'repaired_bank_sha256':repaired['sha256'],'deployment_input_unchanged':True,'labels_unchanged':True,'selection_reads_GT':False,'rule':'first of four deterministic auxiliary torso-check interval retries with fixed bounded geometry and positive support projections; all old failures retained'};d.write(OUT/'preparation_plan.json',p);rs=json.loads((OLD/'episode_index.json').read_text());references={}
 for i,r in enumerate(rs):
  if r['job']['id']==repaired['job']['id']:rs[i]=repaired
  else:
   original_path=OLD/'cache'/(r['job']['id']+'.pt');legacy=d.OUT/'cache'/(r['job']['id']+'.pt');original_path=legacy if legacy.exists() else original_path;assert original_path.exists();references[r['job']['id']]={'path':str(original_path),'bank_sha256':r['sha256'],'file_sha256':d.sha256_file(original_path)}
 d.write(OUT/'episode_index.json',rs);d.write(OUT/'cache_references.json',references);c.config_plan();cfg=json.loads((OUT/'training_config.json').read_text());cfg['source_files'].update({str(f.relative_to(ROOT)):d.sha256_file(f) for f in [Path(__file__),ROOT/'scripts/repair_support_geometry.py',ROOT/'scripts/train_sampling_alignment.py',ROOT/'scripts/validate_diffusion_adaptation.py']});cfg['numerical_migration']=p['numerical_migration'];cfg['cache_references_sha256']=d.sha256_file(OUT/'cache_references.json');d.write(OUT/'training_config.json',cfg);print('initialized migrated protocol',len(rs),flush=True)
def cache_path(r):
 refs=json.loads((OUT/'cache_references.json').read_text());ref=refs.get(r['job']['id'])
 if ref is None:return OUT/'cache'/(r['job']['id']+'.pt')
 assert ref['bank_sha256']==r['sha256'];return Path(ref['path'])
c.cache_path=cache_path
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['initialize','cache','train','evaluate','summary']);p.add_argument('--pool',default='motion40');p.add_argument('--seed',type=int,default=11);p.add_argument('--steps',type=int,default=256);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--budgets',type=int,nargs='+',default=[64,256]);a=p.parse_args();{'initialize':initialize,'cache':lambda:c.cache_worker(a.rank,a.workers),'train':lambda:c.train(a.pool,a.seed,a.steps),'evaluate':lambda:c.evaluate(a.rank,a.workers,a.budgets),'summary':lambda:c.summarize(a.budgets)}[a.mode]()
