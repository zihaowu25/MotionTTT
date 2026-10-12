"""Matched actually erased RGB and motion projections; references are display-only."""
from pathlib import Path
import argparse,sys,json,math,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import cv2,numpy as np,torch,av
from visualize_training_pilot import encode,project,tile,VIEW
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.inference.output import load_prediction
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_formal_v1')
ACCEPT=ROOT/'assets/runs/formal_recovery_v1/acceptance/test';OUT=ROOT/'assets/runs/formal_recovery_v1/visual_review'
def main():
 torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
 rows={r['clip_id']:r for r in [json.loads(x) for x in (DATA/'manifests/clips.jsonl').read_text().splitlines()]};banks=json.loads((ROOT/'assets/preparation/formal_recovery_v1/episode_bank.json').read_text());faces=np.load(ROOT/'assets/topology/sparse_surface/faces.npy');cards=[]
 groups={}
 for b in banks:
  if b['split']=='test':groups.setdefault(rows[b['clip_id']]['source_rendering_batch'],[]).append(b)
 selected=[]
 for batch,items in sorted(groups.items()):
  items.sort(key=lambda b:hashlib.sha256(('20261004/'+b['task_id']).encode()).hexdigest());selected.append(items[0])
 (OUT/'visual_selection.json').write_text(json.dumps({'selection':'one SHA256-selected condition per test batch; no reconstruction score selection','task_ids':[b['task_id'] for b in selected]},indent=2))
 for bank in selected:
  row=rows[bank['clip_id']];obs=load_observation_bundle(row['observations']);gt=load_motion_labels(row['labels'],obs.frame_ids)
  controls=['frozen','meta_static','meta_ttt'];preds=[load_prediction(ACCEPT/c/bank['task_id']/'motion.npz') for c in controls];meshes=[p.mesh_world.numpy() for p in preds];roots=[p.root_world.numpy() for p in preds]
  with av.open(row['video']) as video:rgb=[x.to_ndarray(format='rgb24') for x in video.decode(video=0)]
  rectangles=bank['metadata']['pixel_plan']['deployment_rectangles'];frames=[]
  for i,image in enumerate(rgb):
   actual=image.copy();h,w=actual.shape[:2]
   for r in rectangles:
    if r['first_frame']<=i<r['stop_frame']:
     x0,y0,x1,y1=r['xyxy'];actual[int(y0*h):math.ceil(y1*h),int(x0*w):math.ceil(x1*w)]=0
   panels=[tile(actual,'Actual pixel-erased input')]
   for title,mesh,color in zip(['Frozen + reference','Fixed-root static + reference','Guarded relative TTT + reference'],meshes,[(251,146,60),(96,165,250),(244,114,182)]):
    panel=project(actual,gt.mesh_world[i].numpy(),obs.K[i].numpy(),obs.T_camera_from_world[i].numpy(),faces,(74,222,128));panel=project(panel,mesh[i],obs.K[i].numpy(),obs.T_camera_from_world[i].numpy(),faces,color);panels.append(tile(panel,title))
   frames.append(np.concatenate(panels,1))
  name=bank['task_id'];encode(OUT/(name+'.mp4'),frames)
  r=rectangles[0];indices=[max(0,r['first_frame']-1),r['first_frame'],(r['first_frame']+r['stop_frame'])//2,r['stop_frame']-1,min(len(rgb)-1,r['stop_frame'])]
  samples=[]
  for i in indices:
   path=OUT/f'{name}_f{i:03d}.jpg';cv2.imwrite(str(path),cv2.cvtColor(frames[i],cv2.COLOR_RGB2BGR));samples.append(path.name)
  colors=['#fb923c','#60a5fa','#f472b6','#4ade80'];allmesh=meshes+[gt.mesh_world.numpy()];allroot=roots+[gt.root_world.numpy()];pivot=np.mean(np.concatenate(allroot),axis=0)
  payload={'series':[{'mesh':m.astype(float).round(5).tolist(),'root':r.astype(float).round(5).tolist(),'color':c} for m,r,c in zip(allmesh,allroot,colors)],'pivot':pivot.tolist(),'extent':max(.5,max(float(np.max(np.abs(m-r[:,None]))) for m,r in zip(allmesh,allroot))),'globalExtent':max(.5,max(float(np.max(np.abs(m-pivot))) for m in allmesh)),'faces':faces.tolist()}
  html=VIEW.replace('__TITLE__',name).replace('__LAST__',str(len(rgb)-1)).replace('__VIDEO__',name+'.mp4').replace('__DATA__',json.dumps(payload,separators=(',',':'))).replace('元训练静态','固定轨迹静态').replace('元训练 TTT','相对结构 TTT').replace('其余列在原始图像上显示投影','其余列在同一遮挡图像上显示投影')
  (OUT/(name+'.html')).write_text(html);cards.append(f'<h2>{name}</h2><video controls muted src="{name}.mp4" style="width:100%"></video><p><a href="{name}.html">交互 3D</a></p>')
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Formal recovery paired review</title><body style="font:16px system-ui;max-width:1250px;margin:30px auto"><h1>局部像素遮挡验收</h1><p>各测试批次预先按来源选一个案例，固定 1 秒图像遮罩。绿色参考只用于评测和显示。真实自然可见性仍未逐点标注。</p>'+''.join(cards))
 print(json.dumps({'cases':len(cards),'gallery':str(OUT/'index.html')}))
if __name__=='__main__':main()
