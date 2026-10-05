"""Explicit unavailable-input retention; never invent a motion or observation."""
from prepare_paper_ttt import write
METRICS=('hidden_pve_mm','visible_pve_mm','all_pve_mm','world_pve_mm','root_error_mm','velocity_error_mm_s')
BODY_METRICS=('full_centered_pve_mm','full_hidden_pve_mm','full_world_pve_mm','lod21_centered_mpjpe_mm','boundary_velocity_error_mm_s')
def unavailable(row):
 if row['status']!='input_failure':return False
 assert row.get('declared_missing_evidence') is True,'Unexpected preparation error must be repaired, not treated as NA'
 return True

def seal_na(row,names):
 return {'complete':True,'labels_read':False,'input_unavailable':True,'input_failure_reason':row['reason'],'variants':{n:{'status':'unavailable','seconds':0.,'steps':0,'labels_read':False,'sha256':None} for n in names}}

def na_metrics(names,body=False):
 return {n:{**{k:None for k in (BODY_METRICS if body else METRICS)},'prediction_status':'unavailable','online_seconds':0.,'hidden_points':0,'visible_points':0,'valid_points':0} for n in names}
