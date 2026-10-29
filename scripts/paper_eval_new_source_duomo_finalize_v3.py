"""Resume native v2 preparation with a strictly diagnostic JSON serialization bridge."""
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import torch
import paper_eval_new_source_duomo_finalize_v2 as native
import paper_eval_diagnostic_json as diagnostic
from motionttt.experiments.gem.inference import forbid_labels

def install():
 # Both the frozen Builder.extract global and its audited case copy invoke the
 # same strict writer. Their scientific source and AST are unchanged.
 original=native.base.write
 writer=diagnostic.make_writer(original,__file__)
 native.base.write=writer
 native.Builder.case.__globals__['write']=writer
 return writer

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',default='u007_bedlam_leg');p.add_argument('--all',action='store_true');p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
 torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);native.base.common.precision();write=install()
 b=native.Builder();jobs=b.jobs['jobs'] if a.all else [j for j in b.jobs['jobs'] if j['name']==a.case];jobs=jobs[a.rank::a.workers]
 if not jobs:raise ValueError('No declared jobs selected')
 torch.cuda.reset_peak_memory_stats();before=time.monotonic()
 with forbid_labels():
  for j in jobs:b.case(j)
 if b.runtime is not None:b.runtime.frozen_check()
 write(native.base.OUT/'duomo_worker_receipts'/('finalize_v3_rank'+str(a.rank)+'.json' if a.all else 'finalize_v3_'+a.case+'.json'),dict(
   complete=True,cases=[x['name'] for x in jobs],source_audit=native.CASE_AUDIT,
   serializer=diagnostic.ref(diagnostic.__file__),entrypoint=diagnostic.ref(__file__),
   seconds=time.monotonic()-before,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),labels_read=False))
if __name__=='__main__':main()
