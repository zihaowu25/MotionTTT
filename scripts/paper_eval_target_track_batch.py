"""Finite CPU RGB-only tracking for all seven prospectively locked source targets."""
import os,sys,json,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ['CUDA_VISIBLE_DEVICES']=''
import paper_eval_target_track_probe as base
def main():
 p=base.OUT/'seven_source_selection.json';d=base.read(p);binding=dict(selection=base.ref(p),tracking_helper=base.ref(base.__file__),script=base.ref(__file__))
 rows=[]
 for case in d['selected_cases']:
  try:
   base.detect(case,4);base.export(case);rows.append(dict(case=case,status='RGB_tracks_exported',export=base.ref(base.OUT/'rgb_tracking'/case/'RGB_track_export.json')))
  except Exception as e:rows.append(dict(case=case,status='RGB_tracking_failed',exception=type(e).__name__,reason=str(e),traceback=traceback.format_exc()))
  base.write(base.OUT/'seven_source_RGB_tracking_status.json',dict(complete=False,binding=binding,cases=rows,labels_loaded=False,TTT_generated=False))
 base.write(base.OUT/'seven_source_RGB_tracking_status.json',dict(complete=True,binding=binding,cases=rows,labels_loaded=False,TTT_generated=False))
if __name__=='__main__':main()

