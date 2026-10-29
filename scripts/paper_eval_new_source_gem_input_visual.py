"""Actual RGB-only GENMO formal input contacts; tracked boxes never represent GT."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import cv2,numpy as np,torch
from PIL import Image,ImageDraw
from motionttt.observations.raster_occlusion import load_mask
from render_motion_demo import fit,font
import paper_eval_tracked_bridge as b
OUT=b.OUT/'formal'
def export(name):
 job=next(x for x in b.read(OUT/'jobs.json')['jobs'] if x['name']==name);F=OUT/'genmo_inputs'/name;r=b.read(F/'receipt.json');assert r['status'] in ['ready','fallback']
 D=load_mask(r['deployment_mask']['path']);masks=[D]+[D|load_mask(s['mask']['path']) for s in r['support']];times=[]
 for x in [D]+[load_mask(s['mask']['path']) for s in r['support']]:
  ids=np.flatnonzero(x.any((1,2)));times.append(int(ids[len(ids)//2]))
 times=sorted(set(times));cap=cv2.VideoCapture(job['source']['video']['path']);raw=[]
 for t in times:
  cap.set(cv2.CAP_PROP_POS_FRAMES,t);ok,f=cap.read();assert ok;raw.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
 cap.release();sel=b.read(job['RGB_track_selection']['path']);ep=torch.load(r['episode'],map_location='cpu',weights_only=True)
 tracks=[b.read(r['deployment_tracking']['path'])]+[b.read(s['tracking']['path']) for s in r['support']]
 page=Image.new('RGB',(640*len(times),90+300*len(masks)),'white');draw=ImageDraw.Draw(page);draw.text((10,8),'FORMAL GENMO | ACTUAL D/S RGB AND FRESH RGB-SELECTED TARGET BOXES | '+name,font=font(20),fill='black');draw.text((10,42),'Green points: VD saved reliable17 only. Support panels display boxes, not invented fresh observations.',font=font(16),fill='black')
 for row,(mask,tr) in enumerate(zip(masks,tracks)):
  role='deployment' if row==0 else f'support{row-1}'
  for col,t in enumerate(times):
   im=raw[col].copy();im[mask[t]]=0;box=np.rint(tr['selected_boxes'][t]).astype(int);cv2.rectangle(im,tuple(box[:2]),tuple(box[2:]),(255,170,0),2)
   if row==0:
    for pt in ep['target_uv'][t,ep['reliable_visible'][t]].numpy():cv2.circle(im,tuple(np.rint(pt).astype(int)),3,(0,255,0),-1)
   orig=np.asarray(sel['boxes_xyxy'][t]);lo=np.maximum(np.floor(orig[:2]-[50,30]).astype(int),0);hi=np.minimum(np.ceil(orig[2:]+[50,30]).astype(int),[im.shape[1],im.shape[0]])
   x=col*640;y=90+row*300;draw.text((x+8,y+2),role+f' f{t} | RGB track {tr["selected_track_id"]}',font=font(17),fill='black');page.paste(fit(im[lo[1]:hi[1],lo[0]:hi[0]],(640,264),bg=(245,245,245)),(x,y+30))
 dest=OUT/'input_visual'/name;dest.mkdir(parents=True,exist_ok=True);p=dest/'genmo_native_contact.jpg';page.save(p,quality=97)
 b.write(dest/'genmo_export.json',dict(complete=True,approved=False,actual_image_inspection=False,source_script=b.ref(__file__),input_receipt=b.ref(F/'receipt.json'),sheet=b.ref(p),source_video=job['source']['video'],source_frame_ids=times,labels_read=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--case',default='u001_bedlam_arm');a=p.parse_args();export(a.case)

