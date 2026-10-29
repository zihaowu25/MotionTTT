"""Explicit v2 termination for unavailable extra-support evidence; original N2/final remain immutable."""
import ast,copy,inspect,json,sys,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import torch
import paper_eval_support_prepare as base
RUN=base.RUN;OUT=RUN/'data/supports';original_audited=base.audited_functions
class StopOnMissingEvidence(ast.NodeTransformer):
 changed=0
 def visit_ExceptHandler(self,node):
  self.generic_visit(node)
  if isinstance(node.type,ast.Tuple) and [getattr(x,'id',None) for x in node.type.elts]==['InsufficientObservations','ValueError']:
   assert node.name=='exc';self.changed+=1
   node.body=ast.parse("""if not isinstance(exc,InsufficientObservations) and str(exc) not in ['No permitted real RGB frame is available for extraction','No permitted person was detected; dense correspondences cannot be fabricated']:
 raise
failures.append(dict(index=i,draw_seed=draw,reason=str(exc),seconds=time.monotonic()-begin,terminal_missing_evidence=True))
break
""").body
  return node
def functions():
 source=inspect.getsource(original_audited)
 marker="    ns=dict(vars(legacy));ns['profiled_raster']=profiled_raster"
 assert source.count(marker)==1
 insert="    changer=StopOnMissingEvidence()\n    funcs=[changer.visit(n) for n in funcs]\n    assert changer.changed==1\n"
 code=source.replace(marker,insert+marker)
 namespace=dict(vars(base));namespace['StopOnMissingEvidence']=StopOnMissingEvidence
 exec(compile(code,str(Path(__file__))+'[frozen_v1_AST_with_terminal_insufficiency]', 'exec'),namespace)
 f,audit=namespace['audited_functions']()
 audit['transformations'].append(dict(kind='terminal_missing_fresh_evidence',handler='InsufficientObservations and two declared empty-evidence ValueErrors',candidate_budget_unchanged=256,interpretation='Conservative availability termination, not exhaustive support search'))
 audit['exception_semantics_v2']=dict(source_helper=dict(path=str(Path(__file__)),sha256=base.sha(__file__)),frozen_caller=dict(path=str(base.__file__),sha256=base.sha(base.__file__)),
     native_scientific_function_logic_unchanged=True,AST_change='Only except InsufficientObservations/known-empty ValueError handler: stop extra-support search and finalize partial, unknown ValueError rethrows',
     no_blind_frontend_retry=True,existing_N2_and_final_unchanged=True)
 return f,audit
def remaining():
 paths=base.cases_from(types.SimpleNamespace(case_json=None,case_list=OUT/'bedlam224_cases.json'));done=[];todo=[]
 for p in paths:
  case=base.read(p);receipt=OUT/'prepared/duomo'/case['name']/'receipt.json'
  if receipt.exists():
   r=base.read(receipt);assert r.get('complete')
   for key in ['bank','cache']:
    if key in r:assert base.sha(r[key])==r[key+'_sha256']
   done.append(dict(path=str(receipt),sha256=base.sha(receipt),case=case['name']))
  else:todo.append(dict(path=str(p),sha256=base.sha(p),case=case['name']))
 return done,todo
def prepare_args(case_list):
 return types.SimpleNamespace(backbone='duomo',case_json=None,case_list=case_list,device='cuda:0',output_root=OUT,rank=0,workers=1,limit=None)
def run():
 old=base.read(OUT/'preparation_execution.json');assert old['exit_codes']['duomo']==1
 done,todo=remaining();assert len(done)+len(todo)==224
 plan=OUT/'resume_v2/remaining_cases.json';plan.parent.mkdir(parents=True,exist_ok=True)
 value=dict(schema='support_preparation_exception_recovery_v2',cases=todo,old_complete=done,old_status=dict(path=str(OUT/'preparation_execution.json'),sha256=base.sha(OUT/'preparation_execution.json')),
    source=dict(path=str(Path(__file__)),sha256=base.sha(__file__)),scientific_inputs_unchanged=True)
 if plan.exists():
  previous=base.read(plan);assert previous['source']==value['source'] and previous['old_status']==value['old_status']
  for r in previous['old_complete']:assert base.sha(r['path'])==r['sha256']
  done=previous['old_complete']
 else:base.write(plan,value)
 base.audited_functions=functions
 base.execute(prepare_args(plan))
 after,todo=remaining();assert not todo
 assert all(base.sha(p['path'])==p['sha256'] for p in done)
 base.write(OUT/'resume_v2/complete.json',dict(complete=True,expected=224,completed=len(after),original_v1_receipts_unchanged=True,
    v1_receipts=len(done),v2_receipts=len(after)-len(done),source=dict(path=str(Path(__file__)),sha256=base.sha(__file__)),old_plan=dict(path=str(plan),sha256=base.sha(plan))))
 print('N4_V2_COMPLETE',len(after),flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-audit',action='store_true');a=p.parse_args()
 if a.cpu_audit:
  f,audit=functions();base.write(OUT/'resume_v2/AST_audit.json',dict(complete=True,audit=audit,model_loaded=False));print(json.dumps(audit))
 else:run()

