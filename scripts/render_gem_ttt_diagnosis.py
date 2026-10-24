"""Matched-frame mesh media for the independently locked diagnostic candidates."""
import sys,json,os,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch,cv2
from PIL import Image
from motionttt.experiments.gem import runtime as rt
from motionttt.experiments.gem.visual import raster,panel
from motionttt.experiments.gem.evaluation import body_model
from motionttt.experiments.gem.offline import Geometry,Labels
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import load_mask
OUT=ROOT/'assets/runs/gem_ttt_diagnosis_v2'

def selection():
 complete=(OUT/'development/summary.json').exists()
 if complete:summary=json.loads((OUT/'development/summary.json').read_text());first=summary['results'][0]
 else:
  configs=json.loads((OUT/'selection.json').read_text())['configs']
  from gem_ttt_diagnosis import name
  summary={'results':[{'name':name(c)} for c in configs]};first={'pairs':[]}
 rows=rt.rows('development');groups={}
 for row in sorted(rows,key=lambda r:rt.digest(r['job']['id'])):groups.setdefault(row['job']['source_group'],row)
 selected=sorted(groups.values(),key=lambda r:rt.digest(r['job']['source_group']))[:4]
 ordered=sorted(first['pairs'],key=lambda r:r['pve_h_mm']);extremes=ordered[:2]+ordered[-2:]
 ids=[r['job']['id'] for r in selected]
 for r in extremes:
  if r['id'] not in ids:ids.append(r['id'])
 value=dict(ids=ids,representative_ids=[r['job']['id'] for r in selected],worst_ids=[r['id'] for r in ordered[:2]],best_ids=[r['id'] for r in ordered[-2:]],methods=['g0','fixed_k3']+[r['name'] for r in summary['results']],summary_sha=rt.sha(OUT/('development/summary.json' if complete else 'selection.json')),continuous_playback=False)
 rt.write(OUT/'visual'/('selection.json' if complete else 'representative_selection.json'),value);return value

def run(rank,workers):
 rt.precision();sel=selection();body=body_model();geom=Geometry();labels=Labels(geom);lookup={r['job']['id']:r for r in rt.rows('development')}
 for ident in sel['ids'][rank::workers]:
  folder=OUT/'visual'/ident;folder.mkdir(parents=True,exist_ok=True)
  if (folder/'manifest.json').exists():continue
  row=lookup[ident];ep,inp=rt.load_episode(row)
  if ep is None:rt.write(folder/'manifest.json',dict(id=ident,unavailable=True));continue
  obs=load_observation_bundle(row['job']['row']['observations']);D=load_mask(row['deployment_raster']);label=labels.load(row,ep,full=True)
  vertices={'GT':label['vertices'].cpu().numpy()};roots={'GT':label['root'].cpu().numpy()};bindings={}
  for method in sel['methods']:
   root=Path(sel.get('method_roots',{}).get(method,rt.OUT if method in ['g0','fixed_k3'] else OUT))
   path=root/'predictions'/method/ident/'body.npz'
   if not path.exists():break
   with np.load(path) as z:params={k:torch.from_numpy(z[k].copy()).cuda() for k in ['betas','body_pose','global_orient','transl']}
   with torch.no_grad():
    v=body(**params).vertices;T=ep['final']['T_camera_from_world'].cuda();v=torch.einsum('tnc,tcd->tnd',v-T[:,None,:3,3],T[:,:3,:3]);root=geom.root(geom.sparse(v))
   vertices[method]=v.cpu().numpy();roots[method]=root.cpu().numpy();bindings[method]=rt.sha(path)
  if len(vertices)!=len(sel['methods'])+1:continue
  names=list(vertices);aliases=sel.get('aliases') or dict(zip(names,['GT','G0','Old TTT']+[f'C{i+1}' for i in range(len(names)-3)]));n=len(D);edges=np.flatnonzero(D.reshape(n,-1).any(1)[1:]!=D.reshape(n,-1).any(1)[:-1])+1
  boundaries=sorted(set([0,n//2,n-1]+[int(np.clip(e+d,0,n-1)) for e in edges for d in [-1,0,1]]));media={};ordered=[];error_curves={m:[] for m in names if m!='GT'}
  fps=1/float(np.median(np.diff(ep['timestamps'].numpy())));video=folder/'paired.mp4';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),fps,(len(names)*240,240))
  assert writer.isOpened()
  for t in range(n):
   raw=cv2.cvtColor(cv2.imread(str(obs.rgb_paths[t])),cv2.COLOR_BGR2RGB);raw[D[t]]=0
   K=obs.K[t].numpy();T=obs.T_camera_from_world[t].numpy();tiles=[];views=[];heats=[]
   for method in names:
    verts=vertices[method][t];color=(60,185,90) if method=='GT' else (40,160,220)
    image=raster(raw,verts,label['faces'],K,T,color);tiles.append(np.asarray(panel(image,f'{aliases[method]} | frame {t}').resize((240,240))))
    centered=verts-roots[method][t]
    if method!='GT':error_curves[method].append(float(np.linalg.norm(centered-(vertices['GT'][t]-roots['GT'][t]),axis=-1).mean()*1000))
    if t in boundaries:
     heat=raw.copy()
     if method!='GT':
      truth=vertices['GT'][t]-roots['GT'][t]
      base_centered=vertices['g0'][t]-roots['g0'][t]
      gain=(np.linalg.norm(base_centered-truth,axis=-1)-np.linalg.norm(centered-truth,axis=-1))*1000
      gtcam=vertices['GT'][t]@T[:3,:3].T+T[:3,3];hom=gtcam@K.T;uv=hom[:,:2]/hom[:,2:]
      for j in range(0,len(uv),20):
       x,y=uv[j]
       if gtcam[j,2]>.01 and np.isfinite([x,y]).all() and 0<=x<heat.shape[1] and 0<=y<heat.shape[0]:
        amount=min(1.,abs(gain[j])/10);point_color=np.array([170,170,170])*(1-amount)+np.array([20,185,70] if gain[j]>=0 else [225,30,40])*amount
        cv2.circle(heat,(round(x),round(y)),2,tuple(int(v) for v in point_color),-1)
     heats.append(np.asarray(panel(heat,'GT error gain: green + / red -; 10mm').resize((240,240))))
     local=[]
     for axes in [(0,1),(2,1)]:
      camera=np.zeros_like(centered);camera[:,0]=centered[:,axes[0]]*20;camera[:,1]=centered[:,axes[1]]*20;camera[:,2]=20+centered[:,2 if axes[0]==0 else 0]*.001
      intr=np.array([[95,0,120],[0,95,120],[0,0,1.]])
      local.append(raster(np.full((240,240,3),246,np.uint8),camera,label['faces'],intr,np.eye(4),color))
     views.append(np.concatenate(local))
   line=np.concatenate(tiles,axis=1);writer.write(cv2.cvtColor(line,cv2.COLOR_RGB2BGR));ordered.append(cv2.resize(line,(len(names)*160,160)))
   if len(ordered)==12 or t==n-1:
    path=folder/f'ordered_{t//12:03}.jpg';Image.fromarray(np.concatenate(ordered)).save(path,quality=92);media[str(path)]=rt.sha(path);ordered=[]
   if t in boundaries:
    path=folder/f'boundary_{t:03}.jpg';Image.fromarray(np.concatenate([line,np.concatenate(views,axis=1),np.concatenate(heats,axis=1)])).save(path,quality=94);media[str(path)]=rt.sha(path)
  writer.release();media[str(video)]=rt.sha(video)
  rt.write(folder/'errors.json',dict(full_root_centered_error_mm=error_curves))
  rt.write(folder/'manifest.json',dict(id=ident,frames=n,fps=fps,methods=names,aliases=aliases,media=media,predictions=bindings,boundaries=boundaries,actual_review_required=True,continuous_playback=False))
  print('rendered',ident,n,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args();run(a.rank,a.workers)
