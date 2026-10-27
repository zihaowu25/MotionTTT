"""Index and concatenate sealed demo media; no model selection or inference."""
import csv,hashlib,json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'assets/runs/qualitative_formal_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(8388608),b''):h.update(x)
 return h.hexdigest()
def write(p,x):
 p=Path(p);q=p.with_suffix('.partial');q.write_text(json.dumps(x,indent=2));q.replace(p)
def metric(row,key):return row.get(key,row.get('PVE_Clear_Full_mm' if key=='PVE_C_Full_mm' else key))
def main():
 plan=read(RUN/'plan.json');accept={};allrows=[]
 for backbone in plan['backbones']:
  dest=Path(plan['server_output'])/backbone/plan['run'];rows=[];files={};comparisons=[];checks={}
  for case in plan['cases']:
   c=dest/case['name'];v=read(c/'video_manifest.json');assert v['complete'] and v['decoded_all_frames']
   for f,h in v['files'].items():assert sha(c/f)==h,(c,f);files[str((c/f).relative_to(dest))]=h
   m=read(c/'metrics.json');b=m['by_step']['00'];key='PVE_H_Full_mm' if case['dataset']=='bedlam' else 'MVE_mm'
   assert all(metric(m['by_step'][f'{k:02d}'],key) is not None for k in plan['steps'])
   mp4=[c/f for f in v['files'] if f.endswith('.mp4')];assert len(mp4)==6
   comp=next(p for p in mp4 if '__COMPARE_' in p.name);comparisons.append(comp)
   for k in plan['steps']:
    p=c/f'k{k:02d}.json';r=read(p);assert r.get('complete',r.get('status') in ['ready','complete']);prediction=c/f'k{k:02d}.npz'
    assert sha(prediction)==v['binding']['prediction_sha'][f'{k:02d}']
    f=next(p for p in mp4 if ('__k00_BASELINE__' if k==0 else f'__k{k:02d}_TTT__') in p.name)
    q=m['by_step'][f'{k:02d}'];value=metric(q,key);base=metric(b,key)
    rows.append(dict(backbone=backbone,scene=case['name'],step=k,metric=key,value_mm=value,gain_vs_baseline_mm=base-value,
      Hidden_Full_mm=metric(q,'PVE_H_Full_mm'),Clear_Full_mm=metric(q,'PVE_C_Full_mm'),All_Full_mm=metric(q,'PVE_All_Full_mm'),
      MVE_mm=q.get('MVE_mm'),MPJPE_mm=q.get('MPJPE_mm'),video=str(f.relative_to(dest)),comparison_video=str(comp.relative_to(dest)),
      status=r.get('status'),source_protocol=case['source']))
   for f in ['metrics.json','receipt.json','input.json','video_manifest.json']:
    files[str((c/f).relative_to(dest))]=sha(c/f)
   checks[case['name']]=dict(metric=key,steps=plan['steps'],videos=6,frames=v['binding']['frames'],fps=v['binding']['fps'],
      clipped_frames=v['clipped_frames'],prediction_sha=v['binding']['prediction_sha'],renderer_sha=v['binding']['renderer_sha'])
  index=dest/'00_results_and_video_index.csv'
  with index.open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  files[index.name]=sha(index);allrows.extend(rows)
  concat=RUN/f'{backbone}_overview_concat.txt'
  concat.write_text(''.join("file '"+str(p).replace("'","'\\''")+"'\n" for p in comparisons))
  overview=dest/f'00_{backbone.upper()}__ALL_4_SCENES__BASELINE_K03_K05_K10_K20.mp4';tmp=overview.with_suffix('.partial.mp4')
  subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-f','concat','-safe','0','-i',str(concat),'-c','copy','-movflags','+faststart',str(tmp)],check=True);tmp.replace(overview)
  probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,codec_name,width,height,duration','-of','json',str(overview)],text=True))['streams'][0]
  assert int(probe['nb_read_frames'])==480 and probe['codec_name']=='h264';subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(overview),'-f','null','-'],stdout=subprocess.DEVNULL,check=True)
  files[overview.name]=sha(overview)
  manifest=dict(complete=True,backbone=backbone,run=plan['run'],plan_sha=sha(RUN/'plan.json'),files=files,cases=checks,overview=overview.name,
    video_count=25,unique_prediction_count=20,overview_probe=probe,source_protocol='Observed case demonstrations; controlled raster-hidden PVE versus whole-body natural EMDB MVE are distinct domains',
    clip_mean_footer=True,labels_used_for_online_updates=False,weight_seed=11,all_declared_steps_retained=True,no_smoothing=True,
    no_prediction_or_weight_ensemble=True,step_20_is_extrapolated_update_budget=True,created=time.time())
  write(dest/'00_demo_manifest.json',manifest);accept[backbone]=dict(manifest_sha=sha(dest/'00_demo_manifest.json'),videos=25,files=len(files),total_bytes=sum((dest/f).stat().st_size for f in files),overview=str(overview))
 with (RUN/'all_results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
 write(RUN/'package_acceptance.json',dict(complete=True,backbones=accept,video_count=50,predictions=40,all_videos_fully_decoded=True,all_prediction_sha_verified=True,local_sync_complete=False,actual_visual_review_pending=True))
 print('TWO_PACKAGES_READY_50_VIDEOS',accept,flush=True)
if __name__=='__main__':main()
