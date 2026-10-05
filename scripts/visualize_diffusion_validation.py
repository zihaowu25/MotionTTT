"""SHA-selected source examples and actual encoded boundary frames."""
from pathlib import Path
import json,sys
import av,cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import validate_diffusion_adaptation as d
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import load_mask
from visualize_recovery_diagnostics import panel,encode

def main():
 p=d.binding();groups={}
 for r in p['rows']:
  if r['job']['split']=='validation':groups.setdefault(r['job']['source_group'],[]).append(r)
 chosen=[min(rows,key=lambda r:__import__('hashlib').sha256(r['job']['id'].encode()).hexdigest()) for _,rows in sorted(groups.items())];dest=d.OUT/'visual_review';dest.mkdir(parents=True,exist_ok=True);exports=[];html=[]
 for no,r in enumerate(chosen):
  job=r['job'];case=d.OUT/'cases'/job['id'];data=np.load(case/'reference.npz');gt=data['gt_centered_mesh'];base=data['centered_mesh'];obs=load_observation_bundle(job['row']['observations']);mask=load_mask(r['metadata']['deployment_mask_path']);interval=r['metadata']['deployment_interval'];first,stop=interval['first_frame'],interval['stop_frame'];T=len(gt)
  original=json.loads((case/'results.json').read_text());pilot=d.OUT/'training/2d/evaluation'/job['id'];pilot_results=json.loads((pilot/'results.json').read_text());aligned=d.OUT/'sampling_alignment/evaluation'/job['id'];aligned_results=json.loads((aligned/'results.json').read_text())
  series=[('signals',[('Frozen',base,original['baseline']['erased_pve_mm'])]+[(name,np.load(case/(key+'.npz'))['centered_mesh'],original['variants'][key]['metrics']['erased_pve_mm']) for name,key in [('2D recovery','denoiser_r96_2d_s0.01'),('Teacher 3D','denoiser_r96_teacher3d_s0.01'),('GT S DIAGNOSTIC','denoiser_r96_GT_S3D_s0.01')]]),('training',[('Frozen',base,original['baseline']['erased_pve_mm'])]+[(name,np.load(folder/(key+'.npz'))['centered_mesh'],result['variants'][key]['erased_pve_mm']) for name,folder,result,key in [('Replay meta+TTT',pilot,pilot_results,'11_meta_ttt'),('Full meta static',aligned,aligned_results,'11_projection_meta_static'),('Full meta+TTT',aligned,aligned_results,'11_projection_meta_ttt')]])]
  for kind,methods in series:
   extent=max(.5,float(np.abs(gt[:,:,:2]).max()),*[float(np.abs(mesh[:,:,:2]).max()) for _,mesh,_ in methods]);frames=[]
   for t,path in enumerate(obs.rgb_paths):
    image=cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB);image[mask[t]]=0;inp=np.full((320,300,3),248,np.uint8);scale=min(290/image.shape[1],255/image.shape[0]);small=cv2.resize(image,(round(image.shape[1]*scale),round(image.shape[0]*scale)));inp[50:50+small.shape[0],(300-small.shape[1])//2:(300-small.shape[1])//2+small.shape[1]]=small;cv2.putText(inp,f'RGB / source {no+1} / f{t}',(5,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(20,20,20),1)
    cols=[inp]
    for name,mesh,score in methods:cols.append(panel(mesh[t]*[1,-1,1],gt[t]*[1,-1,1],extent,name,f'Erased PVE {score:.2f} mm',(190,70,60)))
    frames.append(np.concatenate(cols,axis=1))
   video=dest/f'case_{no+1:02d}_{kind}.mp4';encode(video,frames)
   with av.open(str(video)) as container:decoded=[f.to_ndarray(format='rgb24') for f in container.decode(video=0)]
   assert len(decoded)==T;times=sorted({0,T//3,2*T//3,T-1,max(0,first-1),first,(first+stop-1)//2,stop-1,min(T-1,stop)});pages=[]
   for pi,start in enumerate(range(0,len(times),5)):
    path=dest/f'case_{no+1:02d}_{kind}_page_{pi+1}.jpg';cv2.imwrite(str(path),cv2.cvtColor(np.concatenate([decoded[t] for t in times[start:start+5]],axis=0),cv2.COLOR_RGB2BGR));pages.append({'sheet':str(path),'sha256':d.sha256_file(path),'decoded_frames':times[start:start+5]})
   exports.append({'condition_id':job['id'],'source_group':job['source_group'],'kind':kind,'video':str(video),'sha256':d.sha256_file(video),'pages':pages,'decoded_frames':T,'selection':'one SHA-selected condition per validation source; seed11 fixed before visual inspection','root_protocol':'root-centered first-camera y-down; not contact/world-trajectory validation'})
   html.append(f'<section><h2>Source {no+1}: {kind}</h2><video controls muted src="{video.name}"></video></section>')
 d.write(dest/'export.json',{'cases':exports,'approved':False,'source_sha256':d.sha256_file(Path(__file__))});(dest/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:24px}video{width:100%}</style><h1>Motion diffusion diagnostics</h1><p>Green: independent GT. Root-centered point clouds; teacher is not GT. Accurate S update is offline diagnostic.</p>'+''.join(html));print({'videos':len(exports),'pages':sum(len(x['pages']) for x in exports)})
if __name__=='__main__':main()
