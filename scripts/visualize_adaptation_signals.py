"""Fixed-source and fixed-seed paired videos, with actual decoded audit frames."""
from pathlib import Path
import sys,json,argparse,av,cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import run_transfer_recovery
import run_transfer_coverage as c
import validate_diffusion_adaptation as d
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import load_mask
from visualize_recovery_diagnostics import panel,encode

def main(mode="capacity"):
 out=ROOT/'assets/diagnostics'/('sampler_capacity_v8' if mode=='capacity' else 'sampler_meta_v6');rs=[r for r in c.rows() if r['job']['split']=='validation']
 groups={}
 for r in rs:groups.setdefault(r['job']['source_group'],[]).append(r)
 rs=[min(v,key=lambda r:d.hashlib.sha256(r['job']['id'].encode()).hexdigest()) for k,v in sorted(groups.items())]
 dest=out/('prediction_visual_review' if mode=='capacity' else 'prediction_visual_review_'+mode);dest.mkdir(parents=True,exist_ok=True);exports=[]
 for no,r in enumerate(rs):
  job=r['job'];prior=ROOT/'assets/diagnostics/sampler_transfer_v5/evaluation'/job['id'];priorrec=json.loads((prior/'results.json').read_text());ref=np.load(prior/'reference.npz');gt=ref['gt_centered_mesh'];base=ref['centered_mesh'];methods=[('Frozen',base,priorrec['baseline']['erased_pve_mm']),('Full2D old meta',np.load(prior/'motion40_11_256_full.npz')['centered_mesh'],priorrec['variants']['motion40_11_256_full']['metrics']['erased_pve_mm'])]
  if mode=='capacity':
   f=out/'evaluation'/job['id'];rec=json.loads((f/'results.json').read_text());methods += [(key+' DIAGNOSTIC',np.load(f/(key+'.npz'))['centered_mesh'],rec['variants'][key]['metrics']['erased_pve_mm']) for key in ['GT_S','GT_D']]
  else:
   budget=int(mode.removeprefix('meta'));f=out/f'evaluation_{budget}'/job['id'];rec=json.loads((f/'results.json').read_text());key=f'fullmeta_11_{budget}';methods += [('Full2D random',np.load(prior/'untrained_full.npz')['centered_mesh'],priorrec['variants']['untrained_full']['metrics']['erased_pve_mm']),('Full2D aligned meta '+str(budget),np.load(f/(key+'.npz'))['centered_mesh'],rec['variants'][key]['metrics']['erased_pve_mm'])]
  obs=load_observation_bundle(job['row']['observations']);mask=load_mask(r['metadata']['deployment_mask_path']);iv=r['metadata']['deployment_interval'];first,stop=iv['first_frame'],iv['stop_frame'];extent=max(.5,float(np.abs(gt).max()),*[float(np.abs(mesh).max()) for _,mesh,_ in methods]);frames=[]
  for t,path in enumerate(obs.rgb_paths):
   image=cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB);image[mask[t]]=0;inp=np.full((640,300,3),248,np.uint8);scale=min(290/image.shape[1],480/image.shape[0]);small=cv2.resize(image,(max(1,round(image.shape[1]*scale)),max(1,round(image.shape[0]*scale))));x=(300-small.shape[1])//2;inp[70:70+small.shape[0],x:x+small.shape[1]]=small;cv2.putText(inp,f'Case {no+1} / f{t}',(5,22),cv2.FONT_HERSHEY_SIMPLEX,.48,(20,20,20),1);cols=[inp]
   for name,mesh,score in methods:
    front=panel(mesh[t]*[1,-1,1],gt[t]*[1,-1,1],extent,name+' / XY',f'Erased PVE {score:.2f} mm',(190,70,60));side=panel(mesh[t][:,[2,1,0]]*[1,-1,1],gt[t][:,[2,1,0]]*[1,-1,1],extent,'Side / ZY','Green GT; red prediction',(190,70,60));cols.append(np.concatenate([front,side],0))
   frames.append(np.concatenate(cols,1))
  video=dest/f'case_{no+1:02d}.mp4';encode(video,frames)
  with av.open(str(video)) as container:decoded=[f.to_ndarray(format='rgb24') for f in container.decode(video=0)]
  assert len(decoded)==len(gt);pages=[]
  for title,times in [('boundary',sorted({max(0,first-1),first,(first+stop-1)//2,stop-1,min(len(gt)-1,stop)})),('temporal',[0,len(gt)//3,2*len(gt)//3,len(gt)-1])]:
   images=[cv2.resize(decoded[t],(round(decoded[t].shape[1]*400/decoded[t].shape[0]),400)) for t in times];file=dest/f'case_{no+1:02d}_{title}.jpg';cv2.imwrite(str(file),cv2.cvtColor(np.concatenate(images,0),cv2.COLOR_RGB2BGR));pages.append({'path':str(file),'sha256':d.sha256_file(file),'decoded_frames':times,'kind':title})
  exports.append({'condition_id':job['id'],'source_group':job['source_group'],'video':str(video),'video_sha256':d.sha256_file(video),'decoded_video_frames':len(decoded),'pages':pages,'seed':11,'selection':'SHA-selected one condition/source','diagnostic_GT_update':mode=='capacity','scope':'root-centered 595point surface clouds; front/side; no global/contact claim'});d.write(dest/'export_progress.json',{'complete_cases':no+1,'total_cases':len(rs)});print('visualized',no+1,job['id'],flush=True)
 d.write(dest/'export.json',{'approved':False,'actual_image_inspection':False,'cases':exports,'source_sha256':d.sha256_file(__file__)})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['capacity','meta64','meta256']);x=p.parse_args();main(x.mode)
