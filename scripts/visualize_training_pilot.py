"""Export matched input/projection/3D previews for the small training pilot."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import av,cv2,numpy as np,torch
from fractions import Fraction
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels
from motionttt.inference.output import load_prediction

def encode(path,frames):
 with av.open(str(path),'w') as c:
  s=c.add_stream('libx264',rate=30);s.width=frames[0].shape[1];s.height=frames[0].shape[0];s.pix_fmt='yuv420p';s.options={'crf':'18','preset':'fast'}
  for i,img in enumerate(frames):
   f=av.VideoFrame.from_ndarray(img,format='rgb24');f.pts=i;f.time_base=Fraction(1,30)
   for packet in s.encode(f):c.mux(packet)
  for packet in s.encode():c.mux(packet)
def project(image,mesh,K,T,faces,color):
 out=image.copy();xyz=mesh@T[:3,:3].T+T[:3,3];p=xyz@K.T;uv=p[:,:2]/np.maximum(xyz[:,2:],1e-5);valid=(xyz[:,2]>1e-5)&(uv[:,0]>=0)&(uv[:,0]<image.shape[1])&(uv[:,1]>=0)&(uv[:,1]<image.shape[0])
 for face in faces:
  if valid[face].all():cv2.polylines(out,[np.rint(uv[face]).astype(np.int32)],True,color,1,cv2.LINE_AA)
 return out
def tile(image,title):
 out=np.zeros((480,300,3),np.uint8);scale=min(300/image.shape[1],440/image.shape[0]);im=cv2.resize(image,(round(image.shape[1]*scale),round(image.shape[0]*scale)));y=32+(440-im.shape[0])//2;x=(300-im.shape[1])//2;out[y:y+im.shape[0],x:x+im.shape[1]]=im;cv2.putText(out,title,(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA);return out
VIEW='''<!doctype html><meta charset="utf-8"><title>MotionTTT pilot</title><style>body{font:16px system-ui;background:#101827;color:#e5e7eb;padding:24px;max-width:1250px;margin:auto}canvas{width:100%;background:#080e18;border-radius:12px}video{width:100%}input[type=range]{width:70%}label{margin-right:12px}</style><h1>__TITLE__</h1><p>橙：冻结骨干；蓝：元训练静态；粉：元训练 TTT；绿：参考。第一相机坐标，单位米。拖动旋转，滚轮缩放。</p><canvas id="c" width="1200" height="600"></canvas><p><button id="play">播放/暂停</button><input id="s" type="range" min="0" max="__LAST__" value="0"><span id="time"></span></p><p><label><input id="center" type="checkbox" checked>各自根中心化</label><label><input id="gt" type="checkbox" checked>参考</label></p><video controls muted src="__VIDEO__"></video><p>视频第一列为实际部署输入；其余列在原始图像上显示投影，仅用于检查。自然可见性尚未人工逐点标注。3D 视图四舍五入至 0.00001 米，完整数值见 motion.npz。</p><script>const D=__DATA__,c=document.getElementById('c'),ctx=c.getContext('2d'),s=document.getElementById('s');let frame=0,yaw=.1,pitch=.1,zoom=1,play=false,last=null;function draw(){let centered=document.getElementById('center').checked,polys=[];D.series.forEach((m,k)=>{if(k===3&&!document.getElementById('gt').checked)return;let root=centered?m.root[frame]:D.pivot,points=m.mesh[frame].map(v=>{let x=v[0]-root[0],y=-(v[1]-root[1]),z=v[2]-root[2],a=Math.cos(yaw)*x+Math.sin(yaw)*z,b=-Math.sin(yaw)*x+Math.cos(yaw)*z;return[a,Math.cos(pitch)*y-Math.sin(pitch)*b,Math.sin(pitch)*y+Math.cos(pitch)*b]});D.faces.forEach(f=>polys.push({v:f.map(i=>points[i]),color:m.color,depth:f.reduce((a,i)=>a+points[i][2],0)/3}))});let scale=230/(centered?D.extent:D.globalExtent)*zoom;ctx.clearRect(0,0,c.width,c.height);polys.sort((a,b)=>b.depth-a.depth).forEach(p=>{ctx.beginPath();p.v.forEach((v,i)=>{let x=600+v[0]*scale,y=300-v[1]*scale;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.closePath();ctx.fillStyle=p.color+'35';ctx.fill();ctx.strokeStyle=p.color+'99';ctx.lineWidth=.45;ctx.stroke()});ctx.fillStyle='#e5e7eb';ctx.font='16px system-ui';ctx.fillText('frame '+frame+' / '+(D.series[0].mesh.length-1),20,25);s.value=frame;let video=document.querySelector('video');if(video.readyState>=1&&Math.abs(video.currentTime-frame/30)>.08)video.currentTime=frame/30;if(play&&video.paused)video.play().catch(()=>{});if(!play&&!video.paused)video.pause();document.getElementById('time').textContent=(frame/30).toFixed(2)+' s'}s.oninput=()=>{frame=+s.value;draw()};document.getElementById('play').onclick=()=>play=!play;['center','gt'].forEach(id=>document.getElementById(id).onchange=draw);c.onpointerdown=e=>{last=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointermove=e=>{if(last){yaw+=(e.clientX-last[0])*.008;pitch+=(e.clientY-last[1])*.008;last=[e.clientX,e.clientY];draw()}};c.onpointerup=()=>last=null;c.onwheel=e=>{e.preventDefault();zoom=Math.min(6,Math.max(.15,zoom*Math.exp(-e.deltaY*.001)));draw()};setInterval(()=>{if(play){frame=(frame+1)%D.series[0].mesh.length;draw()}},1000/30);draw()</script>'''
def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--acceptance-dir',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--faces',required=True);a=p.parse_args();torch.set_num_threads(2)
 rows=[json.loads(x) for x in Path(a.manifest).read_text().splitlines()];lookup={r['candidate_id']:r for r in rows};accept=Path(a.acceptance_dir);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);faces=np.load(a.faces);cards=[]
 for case in sorted((accept/'meta_ttt').glob('*_H1')):
  ident=case.name[:-3];row=lookup[ident];obs=load_observation_bundle(row['observations']);gt=load_motion_labels(row['labels'],obs.frame_ids)
  controls=['frozen','meta_static','meta_ttt'];preds=[load_prediction(accept/c/case.name/'motion.npz') for c in controls];meshes=[p.mesh_world.numpy() for p in preds];roots=[p.root_world.numpy() for p in preds];colors=['#fb923c','#60a5fa','#f472b6','#4ade80']
  with av.open(row['video']) as container:rgb=[f.to_ndarray(format='rgb24') for f in container.decode(video=0)]
  with np.load(case/'motion.npz') as data:missing=~data['observed_mask'].any(-1)
  frames=[]
  for i,image in enumerate(rgb):
   actual=np.zeros_like(image) if missing[i] else image
   panels=[tile(actual,'Actual input')]
   for title,mesh,color in zip(['Frozen + reference','Meta static + reference','Meta TTT + reference'],meshes,[(251,146,60),(96,165,250),(244,114,182)]):
    panel=project(image,gt.mesh_world[i].numpy(),obs.K[i].numpy(),obs.T_camera_from_world[i].numpy(),faces,(74,222,128));panel=project(panel,mesh[i],obs.K[i].numpy(),obs.T_camera_from_world[i].numpy(),faces,color);panels.append(tile(panel,title))
   frames.append(np.concatenate(panels,1))
  video=out/(case.name+'.mp4');encode(video,frames)
  samples=[0,len(frames)//2,len(frames)-1];gaps=np.flatnonzero(missing)
  if len(gaps):samples+=list(dict.fromkeys([max(0,int(gaps[0])-1),int(gaps[len(gaps)//2]),min(len(frames)-1,int(gaps[-1])+1)]))
  for i in samples:cv2.imwrite(str(out/f'{case.name}_f{i:03d}.jpg'),cv2.cvtColor(frames[i],cv2.COLOR_RGB2BGR))
  series=[{'mesh':m.astype(float).round(5).tolist(),'root':r.astype(float).round(5).tolist(),'color':c} for m,r,c in zip(meshes+[gt.mesh_world.numpy()],roots+[gt.root_world.numpy()],colors)];pivot=np.mean(np.concatenate(roots+[gt.root_world.numpy()]),axis=0)
  extent=max(float(np.max(np.abs(m-r[:,None]))) for m,r in zip(meshes+[gt.mesh_world.numpy()],roots+[gt.root_world.numpy()]));global_extent=max(float(np.max(np.abs(m-pivot))) for m in meshes+[gt.mesh_world.numpy()]);payload={'series':series,'pivot':pivot.tolist(),'extent':max(.5,extent),'globalExtent':max(.5,global_extent),'faces':faces.tolist()}
  viewer=VIEW.replace('__TITLE__',case.name).replace('__LAST__',str(len(rgb)-1)).replace('__VIDEO__',video.name).replace('__DATA__',json.dumps(payload,separators=(',',':'),allow_nan=False));(out/(case.name+'.html')).write_text(viewer)
  metrics=[json.loads((accept/c/case.name/'metrics.json').read_text())['metrics']['centered_mpjpe_mm'] for c in controls]
  cards.append(f'<article><h2>{case.name}</h2><p>Centered MPJPE: frozen {metrics[0]:.3f}, static {metrics[1]:.3f}, TTT {metrics[2]:.3f} mm</p><video controls muted src="{video.name}"></video><p><a href="{case.name}.html">交互 3D</a></p></article>')
 page='<!doctype html><meta charset="utf-8"><title>MotionTTT training pilot acceptance</title><style>body{font:16px system-ui;max-width:1250px;margin:30px auto;background:#edf2f7}article{padding:20px;background:white;margin:20px 0}video{width:100%}</style><h1>MotionTTT 小规模训练与推理验收</h1><p>独立来源验证，1 秒人工整帧缺失。当前只验证流程和配对差值；不代表局部自然遮挡改进或正式基准结果。</p>'+''.join(cards);(out/'index.html').write_text(page)
 print(json.dumps({'visualized_cases':len(cards),'gallery':str(out/'index.html')}),flush=True)
if __name__=='__main__':main()
