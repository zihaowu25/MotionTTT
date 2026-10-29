"""Strict JSON-only encoding of an unavailable native GENMO RGB-track diagnostic distance.

No association score, winner, measurement, tensor or scientific source changes.
"""
import copy,hashlib,json,math
from pathlib import Path
SOURCE=Path(__file__).resolve()

def ref(path):
 p=Path(path).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def normalize(value):
 edits=[]
 def visit(x,path=(),track_context=False):
  if isinstance(x,dict):
   context=x.get('protocol')=='gem_rgb_tracked_target_v1' and 'selected_track_id' in x and 'candidates' in x
   result={}
   for key,item in x.items():
    if key=='candidates' and context:
     if not isinstance(item,list):raise ValueError('Track candidates diagnostic is not a list')
     rows=[]
     for i,row in enumerate(item):
      r=copy.deepcopy(row)
      distance=r.get('distance') if isinstance(r,dict) else None
      if isinstance(distance,float) and distance==math.inf:
       if r.get('score')!=0 or r.get('matching_frames')!=0:
        raise ValueError('Nonfinite RGB distance is not the no-informative-frame sentinel')
       r['distance']=None;r['distance_unavailable_reason']='no_informative_detection'
       edits.append(dict(path=list(path+(key,i,'distance')),original_type='positive_infinity',encoded_value=None,reason='no_informative_detection',track_id=r.get('track_id'),selected_track_id=x['selected_track_id']))
      rows.append(visit(r,path+(key,i)))
     result[key]=rows
    else:result[key]=visit(item,path+(key,))
   return result
  if isinstance(x,list):return [visit(item,path+(i,)) for i,item in enumerate(x)]
  if isinstance(x,tuple):return [visit(item,path+(i,)) for i,item in enumerate(x)]
  if isinstance(x,float) and not math.isfinite(x):raise ValueError('Nonfinite scientific or unrelated diagnostic JSON value at '+str(path))
  return x
 result=visit(value)
 # Check all output with the original strict JSON rule, never permissive NaN.
 json.dumps(result,allow_nan=False)
 return result,edits

def make_writer(original_writer,entrypoint):
 entry=ref(entrypoint);source=ref(SOURCE)
 def write(path,value):
  clean,edits=normalize(value)
  if isinstance(clean,dict):
   if 'execution_serializer' in clean:raise ValueError('Already serialized artifact cannot be silently re-signed')
   clean['execution_serializer']=dict(schema='rgb_candidate_distance_json_bridge_v1',source=source,entrypoint=entry,
       edits=edits,scientific_values_changed=False,association_thresholds_or_ranking_changed=False)
  return original_writer(path,clean)
 return write
