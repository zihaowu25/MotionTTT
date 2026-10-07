"""Correct display orientation; preserve failed v1 media and all numerical outputs."""
import sys,json,time,subprocess
import numpy as np,torch,cv2
from .common import *
from .visual import chosen,COLORS
from motionttt.data.clip_dataset import load_motion_labels

def worker(rank=0,workers=8):
 sys.path.insert(0,str(ROOT/'scripts'))
 from render_paper_ttt import raster
 torch.set_num_threads(1);rows,candidate,_,_=chosen()
 for row in rows[rank::workers]:
  ident=row['job']['id'];oldpath=OUT/'visualization'/ident/'export.json'
  while not oldpath.exists():time.sleep(5)
  old=json.loads(oldpath.read_text());dest=OUT/'visualization_world_corrected_v2'/ident;dest.mkdir(parents=True,exist_ok=True)
  if (dest/'export.json').exists():continue
  ep,_=original_inputs(row,'cpu');labels=json.loads((OLD/'offline_labels.json').read_text());label=labels[row['job']['row']['candidate_id']];lab=load_motion_labels(label['labels'],ep.targets.frame_ids);delta=(lab.joints_world[:,0,1]-lab.joints_world[:,[15,16],1].mean(1)).numpy();assert np.median(delta)<0
  gtfile=Path(label['labels']).parent.parent/'full_labels'/Path(label['labels']).name;assert sha256_file(gtfile)==json.loads(gtfile.with_suffix('.json').read_text())['sha256']
  with np.load(gtfile,allow_pickle=False) as z:vertices={'GT':z['vertices_world']};faces=z['faces']
  for name in ['B0','M0','T2','O2_time_budget',candidate]:
   path=OUT/'body_predictions'/ident/(name+'.npz');assert sha256_file(path)==old['body_prediction_sha256'][name]
   with np.load(path,allow_pickle=False) as z:vertices[name]=z['vertices_world'];assert np.array_equal(z['faces'],faces)
  allverts=np.concatenate([v[::8,::20] for v in vertices.values()]).reshape(-1,3);center=np.median(allverts,0);extent=max(2.,float(np.quantile(abs(allverts-center),.995))*2.5);names=['B0','M0','O2_time_budget',candidate,'GT'];times=ep.targets.timestamps.numpy();fps=float(1/np.median(np.diff(times)));boundary={f for s in old['sheets'] if s['kind']=='world_boundary' for f in s['frame_ids']};movie=dest/'paired_world.mp4';writer=cv2.VideoWriter(str(movie),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1300,600));assert writer.isOpened();selected=[]
  for t in range(len(times)):
   pages=[]
   for axes,title in [((0,1),'front X/-Y up'),((2,1),'side Z/-Y up')]:
    panels=[]
    for name in names:
     verts=vertices[name][t]-center;cam=np.zeros_like(verts);cam[:,0]=verts[:,axes[0]]*20;cam[:,1]=verts[:,axes[1]]*20;cam[:,2]=20+verts[:,2 if axes[0]==0 else 0]*.001;K=np.array([[230/extent,0,130],[0,230/extent,160],[0,0,1.]])
     key='candidate' if name==candidate else name;im=raster(np.full((300,260,3),246,np.uint8),cam,faces,K,np.eye(4),COLORS[key]);cv2.putText(im,key+' '+title,(4,18),cv2.FONT_HERSHEY_SIMPLEX,.4,(10,10,10),1);panels.append(im)
    pages.append(np.concatenate(panels,1))
   page=np.concatenate(pages,0);writer.write(cv2.cvtColor(page,cv2.COLOR_RGB2BGR))
   if int(ep.targets.frame_ids[t]) in boundary:selected.append((t,page))
  writer.release();encoded=dest/'paired_world_encoded.mp4';subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-i',str(movie),'-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-preset','veryfast','-threads','2',str(encoded)],check=True);encoded.replace(movie);sheets=[]
  for i in range(0,len(selected),3):
   group=selected[i:i+3];path=dest/f'world_boundary_{i//3+1:02d}.jpg';cv2.imwrite(str(path),cv2.cvtColor(np.concatenate([im for _,im in group],0),cv2.COLOR_RGB2BGR));sheets.append({'path':str(path),'sha256':sha256_file(path),'kind':'world_boundary','frame_ids':[int(ep.targets.frame_ids[t]) for t,_ in group]})
  result=dict(old);result['sheets']=[s for s in old['sheets'] if s['kind']!='world_boundary']+sheets;result['videos']=[v for v in old['videos'] if Path(v['path']).name!='paired_world.mp4']+[{'path':str(movie),'sha256':sha256_file(movie),'frames':len(times),'fps':fps}];result.update(original_export_sha256=sha256_file(oldpath),renderer_module_sha256=sha256_file(Path(__file__)),world_axes='Dataset -Y upward, mapped toward screen top; common clip-wide center/scale; no asset coordinate change',GT_head_minus_ankle_Y_median=float(np.median(delta)),display_fix_only=True,actual_image_inspection=False,continuous_video_inspection=False);write(dest/'export.json',result);print('world orientation corrected',ident,flush=True)

def summarize():
 old=OUT/'visualization/export.json';source=json.loads(old.read_text());rows,_,_,_=chosen();source['cases']=[json.loads((OUT/'visualization_world_corrected_v2'/r['job']['id']/'export.json').read_text()) for r in rows];source.update(original_export_sha256=sha256_file(old),renderer_module_sha256=sha256_file(Path(__file__)),visual_version='world_orientation_v2',approved=False,actual_image_inspection=False,continuous_video_inspection=False,failed_v1_preserved=True);write(OUT/'visualization_world_corrected_v2/export.json',source)
