"""Preselected source examples, paired actual encoded frames and motion traces."""
from pathlib import Path
import json,sys
import av,cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import diagnose_recovery_updates as d
from prepare_observation_adaptation import OUT
from visualize_recovery_diagnostics import panel,encode
from motionttt.observations.raster_occlusion import load_mask
from motionttt.data.clip_dataset import load_observation_bundle

def main():
 index=json.loads((OUT/'episode_index.json').read_text());groups={}
 for r in index:
  if r['job']['split']=='validation':groups.setdefault(r['job']['source_group'],[]).append(r)
 chosen=[min(rows,key=lambda r:d.digest(r['job']['id'])) for _,rows in sorted(groups.items(),key=lambda x:d.digest(x[0]))];dest=OUT/'visual_review';dest.mkdir(exist_ok=True);exports=[]
 for no,r in enumerate(chosen):
  job=r['job'];case=OUT/'cases'/job['id'];record=json.loads((case/'diagnostics.json').read_text());obs=load_observation_bundle(job['row']['observations']);z=np.load(case/'static.npz');gt=z['gt_centered_mesh'];base=z['centered_mesh'];rotation=obs.T_camera_from_world[0,:3,:3].numpy();gt=gt@rotation.T;base=base@rotation.T;mask=load_mask(r['metadata']['deployment_mask_path']);interval=r['metadata']['deployment_interval'];first,stop=interval['first_frame'],interval['stop_frame'];T=len(gt)
  for series,methods in [('objects',['visible_state','visible_weights','recovery_2d']),('targets',['pseudo_unfiltered','pseudo_filtered','GT_S3D','GT_H3D'])]:
   meshes=[base]+[np.load(case/f'{m}_3steps_1mm.npz')['centered_mesh']@rotation.T for m in methods];extent=max(.5,float(np.abs(gt[:,:,:2]).max()),*[float(np.abs(m[:,:,:2]).max()) for m in meshes]);frames=[]
   for t,path in enumerate(obs.rgb_paths):
    image=cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB);image[mask[t]]=0;inp=np.full((320,300,3),248,np.uint8);scale=min(290/image.shape[1],255/image.shape[0]);small=cv2.resize(image,(round(image.shape[1]*scale),round(image.shape[0]*scale)));inp[50:50+small.shape[0],(300-small.shape[1])//2:(300-small.shape[1])//2+small.shape[1]]=small;cv2.putText(inp,f'Masked RGB frame {t}',(6,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(20,20,20),1)
    panels=[inp]
    for m,mesh in zip(['static']+methods,meshes):
     score=record['base_metrics']['erased_pve_mm'] if m=='static' else record['variants'][f'{m}_3steps_1mm']['final_metrics']['erased_pve_mm'];title=('GT DIAGNOSTIC '+m[3:]) if m.startswith('GT_') else m;panels.append(panel(mesh[t],gt[t],extent,title,f'Erased PVE {score:.2f} mm',(190,70,60)))
    frames.append(np.concatenate(panels,axis=1))
   video=dest/f'case_{no+1:02d}_{series}.mp4';encode(video,frames)
   with av.open(str(video)) as c:decoded=[f.to_ndarray(format='rgb24') for f in c.decode(video=0)]
   assert len(decoded)==T
   times=sorted({0,T//3,2*T//3,T-1,max(0,first-1),first,(first+stop-1)//2,stop-1,min(T-1,stop)});pages=[]
   for pi,start in enumerate(range(0,len(times),5)):
    path=dest/f'case_{no+1:02d}_{series}_page_{pi+1}.jpg';cv2.imwrite(str(path),cv2.cvtColor(np.concatenate([decoded[t] for t in times[start:start+5]],axis=0),cv2.COLOR_RGB2BGR));pages.append({'sheet':str(path),'sha256':d.sha256_file(path),'decoded_frames':times[start:start+5]})
   exports.append({'condition_id':job['id'],'series':series,'selection':'one SHA-selected condition per fixed validation source, no result selection','video':str(video),'video_sha256':d.sha256_file(video),'decoded_frame_count':T,'pages':pages})
 d.write(dest/'export.json',{'approved':False,'requires_actual_image_inspection':True,'cases':exports});print({'videos':len(exports),'pages':sum(len(x['pages']) for x in exports)})
if __name__=='__main__':main()
