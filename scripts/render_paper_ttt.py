"""Paired full-mesh videos and deterministic boundary/temporal contact sheets."""
from pathlib import Path
import sys,json,argparse,hashlib,concurrent.futures,subprocess
import numpy as np
import cv2,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,write
from motionttt.runtime import sha256_file
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import load_mask

METHODS=['B0','T2','M0','B1_11','M1_11','O1']
COLORS={'B0':(225,85,65),'T2':(200,135,45),'M0':(30,170,225),'B1_11':(210,135,30),'M1_11':(175,95,210),'O1':(90,145,155),'GT':(50,185,80)}

def project(vertices,K,T):
 camera=vertices@T[:3,:3].T+T[:3,3];hom=camera@K.T
 return hom[:,:2]/np.maximum(hom[:,2:3],1e-6),camera

def raster(image,vertices,faces,K,T,color):
 uv,camera=project(vertices,K,T);h,w=image.shape[:2];tri=uv[faces];depth=camera[faces][:,:,2];finite=np.isfinite(tri).all((1,2))&(depth.min(1)>.01);valid=finite&(tri[:,:,0].max(1)>=0)&(tri[:,:,0].min(1)<w)&(tri[:,:,1].max(1)>=0)&(tri[:,:,1].min(1)<h)
 ids=np.flatnonzero(valid);order=ids[np.argsort(depth[ids].mean(1))[::-1]];canvas=image.copy();mask=np.zeros((h,w),np.uint8);base=np.asarray(color,dtype=float)
 # Vectorize per-face arithmetic; preserve the original painter order and pixels.
 vertices_per_face=camera[faces];normals=np.cross(vertices_per_face[:,1]-vertices_per_face[:,0],vertices_per_face[:,2]-vertices_per_face[:,0]);shades=.5+.5*np.abs(normals[:,2]).astype(np.float64)/np.maximum(1e-10,np.linalg.norm(normals,axis=1).astype(np.float64));colors=np.clip(base[None]*shades[:,None],0,255).astype(np.int32);points=np.clip(tri,-10000,10000).round().astype(np.int32)
 for i in order:
  cv2.fillConvexPoly(canvas,points[i],tuple(int(x) for x in colors[i]));cv2.fillConvexPoly(mask,points[i],1)
 output=image.copy();output[mask>0]=(.8*canvas[mask>0]+.2*image[mask>0]).astype(np.uint8);return output

def tile(image,title,width=260,height=300):
 h,w=image.shape[:2];factor=min((width-8)/w,(height-32)/h);small=cv2.resize(image,(max(1,round(w*factor)),max(1,round(h*factor))));out=np.full((height,width,3),245,np.uint8);yy=29+(height-32-small.shape[0])//2;xx=(width-small.shape[1])//2;out[yy:yy+small.shape[0],xx:xx+small.shape[1]]=small;cv2.putText(out,title,(5,17),cv2.FONT_HERSHEY_SIMPLEX,.43,(15,15,15),1);return out

def render(row):
 torch.set_num_threads(1);job=row['job'];ep,_=load_episode_bank(row['bank']);obs=load_observation_bundle(job['row']['observations']);D=load_mask(Path(row['bank']).parent/'deployment.npz');labels=json.loads((OUT/'offline_labels.json').read_text());lp=Path(labels[job['row']['candidate_id']]['labels']);gtfile=lp.parent.parent/'full_labels'/lp.name
 with np.load(gtfile,allow_pickle=False) as z:gt=z['vertices_world'];faces=z['faces']
 vertices={'GT':gt}
 for method in METHODS:
  p=OUT/'body_predictions'/job['id']/(method+'.npz');assert sha256_file(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
  with np.load(p,allow_pickle=False) as z:vertices[method]=z['vertices_world'];assert np.array_equal(z['faces'],faces)
 dest=OUT/'visualization'/job['id'];dest.mkdir(parents=True,exist_ok=True);times=ep.targets.timestamps.numpy();K=ep.targets.K.numpy();T=ep.targets.T_camera_from_world.numpy();deployment=row['metadata']['deployment'];start,stop=deployment['first_frame'],deployment['stop_frame'];boundary=sorted({max(0,start-1),start,(start+stop-1)//2,stop-1,min(len(times)-1,stop)});temporal=sorted(set(range(0,len(times),4))|set(boundary));frames=[];boundary_frames=[];movie=dest/'paired_camera.mp4';fourcc=cv2.VideoWriter_fourcc(*'mp4v');writer=cv2.VideoWriter(str(movie),fourcc,1/np.median(np.diff(times)),(260*(len(METHODS)+2),300));assert writer.isOpened()
 # World front/side views use fixed clip-wide limits from all predictions and GT.
 allverts=np.concatenate([v[::10,::20] for v in vertices.values()]);center=np.median(allverts.reshape(-1,3),0);extent=max(2.,float(np.quantile(abs(allverts-center),.99))*2.4);world_movie=dest/'paired_world.mp4';world_writer=cv2.VideoWriter(str(world_movie),fourcc,1/np.median(np.diff(times)),(260*6,300));assert world_writer.isOpened()
 worldframes=[]
 for t,path in enumerate(obs.rgb_paths):
  rgb=cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB);rgb[D[t]]=0;panels=[tile(rgb,f'input f{t} {times[t]:.2f}s')]
  for method in METHODS+['GT']:panels.append(tile(raster(rgb,vertices[method][t],faces,K[t],T[t],COLORS[method]),method))
  page=np.concatenate(panels,1);writer.write(cv2.cvtColor(page,cv2.COLOR_RGB2BGR))
  if t in boundary:boundary_frames.append((t,page))
  if t in temporal:frames.append((t,page))
  worldpanels=[]
  for axes,title in [((0,1),'front X/Y'),((2,1),'side Z/Y')]:
   for method in ['B0','M0','GT']:
    # Orthographic painter-rendered faces, same center and scale for all methods.
    verts=vertices[method][t]-center;cam=np.zeros((len(verts),3));cam[:,:2]=verts[:,axes];cam[:,2]=verts[:,2 if axes[0]==0 else 0]+extent*2.;cameraK=np.array([[230/extent,0,130],[0,230/extent,160],[0,0,1.]])
    # Use a long focal distance to approximate orthographic projection.
    cam[:,:2]*=20.;cam[:,2]=20.+verts[:,2 if axes[0]==0 else 0]*.001
    blank=np.full((300,260,3),246,np.uint8);im=raster(blank,cam,faces,cameraK,np.eye(4),COLORS[method]);cv2.putText(im,f'{method} {title}',(4,18),cv2.FONT_HERSHEY_SIMPLEX,.38,(10,10,10),1);worldpanels.append(im)
  worldpage=np.concatenate(worldpanels,1);world_writer.write(cv2.cvtColor(worldpage,cv2.COLOR_RGB2BGR))
  if t in boundary:worldframes.append((t,worldpage))
 writer.release();world_writer.release()
 for video in [movie,world_movie]:
  encoded=video.with_name(video.stem+'_encoded.mp4');subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-i',str(video),'-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-preset','veryfast','-threads','2',str(encoded)],check=True);encoded.replace(video)
 sheets=[]
 for kind,selected in [('boundary',boundary_frames),('temporal',frames),('world_boundary',worldframes)]:
  for i in range(0,len(selected),4):
   group=selected[i:i+4];sheet=np.concatenate([p for _,p in group],0);p=dest/f'{kind}_{i//4+1:02d}.jpg';cv2.imwrite(str(p),cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR));sheets.append({'path':str(p),'sha256':sha256_file(p),'frame_ids':[t for t,_ in group],'kind':kind})
 result={'id':job['id'],'source_group':job['source_group'],'sheets':sheets,'videos':[{'path':str(p),'sha256':sha256_file(p)} for p in [movie,world_movie]],'actual_image_inspection':False,'continuous_video_watched':False,'renderer':'CPU painter triangles; shared camera/frame/root; all 10475 vertices','methods':METHODS,'temporal_stride_frames':4};write(dest/'export.json',result);return result

def main(workers):
 all_rows=[r for r in json.loads((OUT/'episode_index.json').read_text()) if r['job']['split']!='train'];unavailable_ids=[r['job']['id'] for r in all_rows if r['status']=='input_failure'];rows=[r for r in all_rows if r['status']!='input_failure'];groups={}
 for r in rows:groups.setdefault((r['job']['source_group'],r['job']['part']),[]).append(r)
 chosen=[min(v,key=lambda r:hashlib.sha256(r['job']['id'].encode()).hexdigest()) for _,v in sorted(groups.items())];chosen=chosen[:40]
 # Predeclared failure examples: append the two largest paired regressions.
 records=json.loads((OUT/'evaluation/records.json').read_text());eligible=[r for r in records if r['metrics']['M0']['hidden_pve_mm'] is not None and r['metrics']['B0']['hidden_pve_mm'] is not None];worst=sorted(eligible,key=lambda r:r['metrics']['M0']['hidden_pve_mm']-r['metrics']['B0']['hidden_pve_mm'],reverse=True)[:2];ids={r['job']['id'] for r in chosen};byid={r['job']['id']:r for r in rows}
 for record in worst:
  if record['id'] not in ids:chosen.append(byid[record['id']]);ids.add(record['id'])
 outputs=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
  for result in pool.map(render,chosen):outputs.append(result);print('rendered',len(outputs),len(chosen),result['id'],flush=True)
 write(OUT/'visualization/export.json',{'approved':False,'actual_image_inspection':False,'continuous_video_watched':False,'selection':'SHA source/limb representatives capped40 + 2 worst paired regressions, no training selection','cases':outputs,'unavailable_conditions_without_fabricated_video':unavailable_ids,'records_sha256':sha256_file(OUT/'evaluation/records.json')})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);x=p.parse_args();main(x.workers)
