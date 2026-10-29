"""CPU-only dry-run of full real tracked bridge requests. No model construction or mock pose evidence."""
from pathlib import Path
import argparse,hashlib,json,os,sys,copy,inspect
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,numpy as np,cv2
import paper_eval_tracked_bridge as b
import paper_eval_tracked_frontend as tracked
from motionttt.experiments.gem.inference import forbid_labels
def main(case):
 folder=b.OUT/'tracked_bridge'/case/'duomo';d=b.read(folder/'preparation.json');binding=d['binding'];selection=b.read(binding['selection']['path']);rows=[]
 assert b.sha(binding['script']['path'])==binding['script']['sha256']
 assert b.sha(binding['tracked_frontend']['path'])==binding['tracked_frontend']['sha256']
 cap=cv2.VideoCapture(selection['RGB_video']['path']);raw=[]
 for _ in selection['frame_ids']:
  ok,f=cap.read();assert ok;raw.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
 cap.release();pixels=np.stack(raw);assert hashlib.sha256(pixels.tobytes()).hexdigest()==selection['RGB_pixel_sha256']
 T,H,W=pixels.shape[:3];boxes=np.asarray(selection['boxes_xyxy'],np.float32);observed=np.asarray(selection['observed'],bool)
 p=binding['mask_policy'];masks={'original':np.zeros((T,H,W),bool),'deployment':b.raster_box(boxes,observed,(T,H,W),*p['D_frames'])}
 for i,span in enumerate(p['S_frames']):masks['support'+str(i)]=masks['deployment']|b.raster_box(boxes,observed,(T,H,W),*span)
 with forbid_labels():
  for role in ['original','deployment','support0','support1']:
   targets=np.zeros((T,595),bool)
   if role=='original':association=tracked.association_from_selection(binding['selection']['path']);allowed=np.ones((T,595),bool)
   else:
    source='original' if role=='deployment' else 'deployment';rp=folder/(source+'_receipt.json');receipt=b.read(rp)
    assert b.sha(receipt['evidence']['path'])==receipt['evidence']['sha256']
    e=torch.load(receipt['evidence']['path'],map_location='cpu',weights_only=True);assert e['contains_labels'] is False
    extra=masks[role] if role=='deployment' else masks[role]&~masks['deployment'];hidden=e['reliable_visible'].numpy()&b.lookup(e['uv'].numpy(),extra)
    allowed=e['reliable_visible'].numpy()&~hidden
    if role.startswith('support'):targets=hidden
    association=dict(uv=e['uv'].numpy(),allowed=allowed,source_kind='rgb_dense_observations',source_receipt=b.ref(rp),target_identity=selection['target_identity'],frame_ids=np.arange(T))
    if role.startswith('support'):
     assert not np.any(targets&b.lookup(e['uv'].numpy(),masks['deployment']))
     assert not np.any(allowed&b.lookup(e['uv'].numpy(),masks[role]))
   permitted,am=tracked.checked_association(association,T);assert not np.any(permitted[~am])
   raster=masks[role];masked=pixels.copy();masked[raster]=0
   assert not np.any(masked[raster]) and np.array_equal(masked[~raster],pixels[~raster])
   with np.load(binding['camera']['path'],allow_pickle=False) as camera:
    cal=dict(K=torch.from_numpy(camera['K'][:T].copy()).float(),image_size=torch.from_numpy(camera['image_size'][:T].copy()).float(),
       frame_ids=torch.arange(T),frame_valid=torch.ones(T,dtype=torch.bool),allowed_mask=torch.from_numpy(allowed),seed=11)
   inspect.signature(tracked.TrackedRGBPlugin.extract).bind(None,torch.from_numpy(masked),cal,association)
   assert cal['K'].shape==(T,3,3) and cal['allowed_mask'].shape==(T,595) and cal['image_size'].shape==(T,2)
   rb=dict(role=role,actual119_frame_request=True,RGB_shape=list(masked.shape),masked_RGB_sha256=tracked.array_sha(masked),
      raster_sha256=tracked.array_sha(raster),targets_sha256=tracked.array_sha(targets),anchors_sha256=tracked.array_sha(allowed),
      permitted_uv_sha256=tracked.array_sha(permitted),allowed_sha256=tracked.array_sha(am),targets=int(targets.sum()),allowed=int(allowed.sum()))
   if (folder/(role+'_receipt.json')).exists():
    saved=b.read(folder/(role+'_receipt.json'))['role_binding']
    for k in ['masked_RGB_sha256','raster_sha256','targets_sha256','anchors_sha256','permitted_uv_sha256','allowed_sha256']:assert rb[k]==saved[k]
   rows.append(rb)
 assert not torch.cuda.is_initialized()
 b.write(folder/'full_CPU_request_acceptance.json',dict(complete=True,binding=binding,checker=b.ref(__file__),roles=rows,
      actual_inputs_not_mocked=True,actual_saved_RGB_evidence_used=True,GT_loader_forbidden=True,CUDA_initialized=False,
      model_constructor_or_forward_called=False,assertions_executed_for_all_roles=True,
      note='First run validates already produced original/deployment real evidence; rerun before any future model load or role/config expansion.'))
 print('FULL_CPU_REQUEST_ACCEPTANCE',case,len(rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',default='c000');a=p.parse_args();main(a.case)

