"""Deterministically freeze one new BEDLAM target per source component, then audit GT correspondence only."""
import os,sys,json,hashlib,time,copy,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ['CUDA_VISIBLE_DEVICES']=''
import paper_eval_new_source_repair as base
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def write(p,x):base.write(p,x)
def main():
 out=base.OUT;planpath=out/'qualification_plan.json';plan=base.plan();seen=set();selected=[]
 for row in plan['rows']:
  if row['source_group'] in seen:continue
  seen.add(row['source_group']);selected.append(row)
 selected=selected[:7]
 binding=dict(script=ref(__file__),projection_helper=ref(base.__file__),qualification_plan=ref(planpath))
 target=out/'seven_source_selection.json'
 record=dict(complete=True,binding=binding,selection='Lowest SHA-qualified identity in each connected component, then first seven components by that ordering; frozen before frontend/TTT outcomes',
   selected_cases=['c%03d'%x['ordinal'] for x in selected],rows=selected,
   sources=len(selected),failed_targets_retained=True,TTT_predictions_or_metrics_read=False,GT_only_for_offline_correspondence=True)
 if target.exists():
  if base.read(target)!=record:raise ValueError('Seven-source selection binding changed')
 else:write(target,record)
 statuses=[]
 original=base.plan
 for row in selected:
  case='c%03d'%row['ordinal'];d=copy.deepcopy(plan);d['rows']=[row];base.plan=lambda:d
  try:
   base.project(1);statuses.append(dict(case=case,status='projection_exported',export=ref(out/'projection'/case/'export.json')))
  except Exception as e:
   statuses.append(dict(case=case,status='projection_failure',exception=type(e).__name__,reason=str(e),traceback=traceback.format_exc()))
  write(out/'seven_source_projection_status.json',dict(complete=False,binding=binding,selection=ref(target),cases=statuses,actual_image_inspection=False))
 base.plan=original
 write(out/'seven_source_projection_status.json',dict(complete=True,binding=binding,selection=ref(target),cases=statuses,actual_image_inspection=False))
if __name__=='__main__':main()

