"""Proportional prepared-RGB/GT projection export; approval remains manual."""
from pathlib import Path
import sys,json,cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.contracts import RecoveryTargets
from motionttt.losses.observation_recovery import project_world
from motionttt.runtime import sha256_file
A=ROOT/'assets/preparation/confirmation_v2'
D=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_confirmation_v2')
def main():
 rows=[json.loads(x) for x in (D/'manifests/clips.jsonl').read_text().splitlines()];dest=A/'visual_audit';dest.mkdir(exist_ok=True);pages=[]
 for n,r in enumerate(rows,1):
  obs=load_observation_bundle(r['observations']);lab=load_motion_labels(r['labels'],obs.frame_ids);uv,_,legal=project_world(lab.mesh_world,RecoveryTargets.from_observations(obs));panels=[]
  for t in [0,len(obs.frame_ids)//2,len(obs.frame_ids)-1]:
   rgb=cv2.imread(obs.rgb_paths[t]);assert rgb is not None;h,w=rgb.shape[:2];marked=rgb.copy()
   for v,q in enumerate(uv[t].numpy()):
    if bool(legal[t,v]&lab.label_valid[t,v]) and 0<=q[0]<w and 0<=q[1]<h:cv2.circle(marked,tuple(np.rint(q).astype(int)),1,(30,230,40),-1)
   pair=[]
   for name,im in [('RGB',rgb),('GT projection',marked)]:
    canvas=np.full((470,360,3),248,np.uint8);scale=min(350/w,425/h);small=cv2.resize(im,(round(w*scale),round(h*scale)));x=(360-small.shape[1])//2;y=35+(425-small.shape[0])//2;canvas[y:y+small.shape[0],x:x+small.shape[1]]=small;cv2.putText(canvas,f'Clip {n} f{t} {name}',(5,22),0,.55,(20,20,20),1);pair.append(canvas)
   panels.append(np.concatenate(pair,1))
  file=dest/f'clip_{n:02d}.jpg';assert cv2.imwrite(str(file),np.concatenate(panels,0));pages.append({'path':str(file),'sha256':sha256_file(file),'clip_id':r['clip_id'],'source_group':r['source_group'],'frames':[0,len(obs.frame_ids)//2,len(obs.frame_ids)-1],'observation_sha256':r['observations_sha256'],'labels_sha256':r['labels_sha256']})
 (dest/'export.json').write_text(json.dumps({'actual_visual_approval':False,'plan_sha256':sha256_file(A/'plan.json'),'selection_sha256':sha256_file(A/'selection.json'),'manifest_sha256':sha256_file(D/'manifests/clips.jsonl'),'renderer_sha256':sha256_file(__file__),'pages':pages},indent=2))
if __name__=='__main__':main()
