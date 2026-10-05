"""All new conditions; fixed seed11; front and side point-cloud views."""
from pathlib import Path
import sys,json,av,cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import validate_diffusion_adaptation as d
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import load_mask
from visualize_recovery_diagnostics import panel,encode
OUT=ROOT/'assets/diagnostics/diffusion_holdout_v1'
def main():
 rows=json.loads((OUT/'episode_index.json').read_text());dest=OUT/'visual_review';dest.mkdir(parents=True,exist_ok=True);exports=[]
 for no,r in enumerate(rows):
  job=r['job'];folder=OUT/'evaluation'/job['id'];result=json.loads((folder/'results.json').read_text());gt=np.load(folder/'reference.npz')['gt_centered_mesh'];keys=['fp32_frozen','fp32_11_projection_meta_static','fp32_11_projection_meta_ttt','fp32_zero_normalized'];names=['Frozen','Meta static','Meta TTT','Zero-init TTT'];methods=[(name,np.load(folder/(key+'.npz'))['centered_mesh'],result['variants'][key]['erased_pve_mm']) for name,key in zip(names,keys)];obs=load_observation_bundle(job['row']['observations']);mask=load_mask(r['metadata']['deployment_mask_path']);iv=r['metadata']['deployment_interval'];first,stop=iv['first_frame'],iv['stop_frame'];extent=max(.5,float(np.abs(gt).max()),*[float(np.abs(mesh).max()) for _,mesh,_ in methods]);frames=[]
  for t,path in enumerate(obs.rgb_paths):
   image=cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB);image[mask[t]]=0;inp=np.full((640,300,3),248,np.uint8);scale=min(290/image.shape[1],480/image.shape[0]);small=cv2.resize(image,(round(image.shape[1]*scale),round(image.shape[0]*scale)));x=(300-small.shape[1])//2;inp[70:70+small.shape[0],x:x+small.shape[1]]=small;cv2.putText(inp,f'Case {no+1} / f{t}',(5,22),cv2.FONT_HERSHEY_SIMPLEX,.48,(20,20,20),1);cols=[inp]
   for name,mesh,score in methods:
    front=panel(mesh[t]*[1,-1,1],gt[t]*[1,-1,1],extent,name+' / XY',f'Erased PVE {score:.2f} mm',(190,70,60));side=panel(mesh[t][:,[2,1,0]]*[1,-1,1],gt[t][:,[2,1,0]]*[1,-1,1],extent,'Side / ZY','Green: GT; red: prediction',(190,70,60));cols.append(np.concatenate([front,side],axis=0))
   frames.append(np.concatenate(cols,axis=1))
  video=dest/f'case_{no+1:02d}.mp4';encode(video,frames)
  with av.open(str(video)) as container:decoded=[f.to_ndarray(format='rgb24') for f in container.decode(video=0)]
  assert len(decoded)==len(gt);times=sorted({max(0,first-1),first,(first+stop-1)//2,stop-1,min(len(gt)-1,stop)});pages=[]
  for pi,start in enumerate(range(0,len(times),3)):
   path=dest/f'case_{no+1:02d}_page_{pi+1}.jpg';cv2.imwrite(str(path),cv2.cvtColor(np.concatenate([decoded[t] for t in times[start:start+3]],axis=0),cv2.COLOR_RGB2BGR));pages.append({'sheet':str(path),'sha256':d.sha256_file(path),'decoded_frames':times[start:start+3]})
  exports.append({'condition_id':job['id'],'source_group':job['source_group'],'video':str(video),'sha256':d.sha256_file(video),'pages':pages,'decoded_frames':len(decoded),'selection':'all ten fixed new-source conditions; seed11 before image inspection','scope':'root-centered front/side sparse surface point clouds; no world trajectory/contact claim'})
 d.write(dest/'export.json',{'cases':exports,'approved':False,'source_sha256':d.sha256_file(__file__)});print({'videos':len(exports),'sheets':sum(len(x['pages']) for x in exports)})
if __name__=='__main__':main()
