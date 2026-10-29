"""CPU RGB-only contact export for immutable new-source native frontend inputs."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import cv2,numpy as np
from PIL import Image,ImageDraw
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import load_mask
from render_motion_demo import fit,font
import paper_eval_tracked_bridge as b
OUT=b.OUT/'formal'
def export(name):
 job=next(x for x in b.read(OUT/'jobs.json')['jobs'] if x['name']==name);F=OUT/'duomo_inputs'/name;receipt=b.read(F/'receipt.json')
 assert receipt['status'] in ['ready','fallback'];D=load_mask(receipt['deployment_mask']['path']);masks=[D]+[D|load_mask(F/f'support_{i}.npz') for i in range(len(receipt['supports']))]
 times=[]
 for m in [D]+[load_mask(F/f'support_{i}.npz') for i in range(len(receipt['supports']))]:
  ids=np.flatnonzero(m.any((1,2)));times.append(int(ids[len(ids)//2]))
 times=sorted(set(times));sel=b.read(job['RGB_track_selection']['path']);raw=[];cap=cv2.VideoCapture(job['source']['video']['path'])
 for t in times:
  cap.set(cv2.CAP_PROP_POS_FRAMES,t);ok,x=cap.read();assert ok;raw.append(cv2.cvtColor(x,cv2.COLOR_BGR2RGB))
 cap.release();roles=[('original',OUT/'original'/job['source_case']/'original_observations.npz',np.zeros_like(D)),('deployment',F/'deployment_observations.npz',D)]
 roles += [(f'support{i}',F/(f'support{i}_observations.npz'),mask) for i,mask in enumerate(masks[1:])]
 page=Image.new('RGB',(640*len(times),80+300*len(roles)),'white');draw=ImageDraw.Draw(page);draw.text((10,8),'FORMAL FRESH SOURCE | ACTUAL RGB AND NATIVE D/S | '+name,font=font(21),fill='black');draw.text((10,42),job['RGB_identity'],font=font(14),fill='black')
 for row,(role,path,mask) in enumerate(roles):
  obs=load_observation_bundle(path)
  for col,t in enumerate(times):
   im=raw[col].copy();im[mask[t]]=0
   for q in obs.uv[t,obs.reliable_visible[t]].numpy():cv2.circle(im,tuple(np.rint(q).astype(int)),1,(0,255,0),-1)
   boxes=np.asarray([q if q is not None else [np.nan]*4 for q in sel['boxes_xyxy']],np.float64);valid=np.isfinite(boxes).all(1)
   box=np.array([np.interp(t,np.flatnonzero(valid),boxes[valid,k]) for k in range(4)])
   lo=np.maximum(np.floor(box[:2]-[50,30]).astype(int),0);hi=np.minimum(np.ceil(box[2:]+[50,30]).astype(int),[im.shape[1],im.shape[0]])
   x=col*640;y=80+row*300;draw.text((x+8,y+2),role+f' f{t} | reliable {int(obs.reliable_visible[t].sum())}',font=font(17),fill='black')
   page.paste(fit(im[lo[1]:hi[1],lo[0]:hi[0]],(640,264),bg=(245,245,245)),(x,y+30))
 dest=OUT/'input_visual'/name;dest.mkdir(parents=True,exist_ok=True);p=dest/'duomo_native_contact.jpg';page.save(p,quality=97)
 b.write(dest/'export.json',dict(complete=True,actual_image_inspection=False,approved=False,source_script=b.ref(__file__),job=name,input_receipt=b.ref(F/'receipt.json'),
    sheet=b.ref(p),source_RGB=job['source']['video'],source_frame_ids=times,RGB_crop_source='Selected RGB detection boxes only; interpolation for display only, not observations',labels_read=False))
 print(p)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',default='u001_bedlam_arm');a=p.parse_args();export(a.case)

