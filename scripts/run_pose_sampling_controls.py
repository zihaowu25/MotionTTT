"""Frozen world-DDIM budget controls with unchanged cached 50-step camera input."""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.runtime import sha256_file

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','infer']);parser.add_argument('--run-id',required=True);parser.add_argument('--steps',type=int,choices=[100,200],required=True);parser.add_argument('--rank',type=int,default=0);parser.add_argument('--workers',type=int,default=8);parser.add_argument('--debug',action='store_true');x=parser.parse_args()
    if not 0<=x.rank<x.workers:raise ValueError('Invalid shard')
    os.environ['MOTIONTTT_POSE_RUN']=x.run_id
    if x.stage=='infer':
        import motionttt.data.clip_dataset as clips
        def forbidden(*args,**kwargs):raise RuntimeError('Body-label access forbidden during control inference')
        clips.load_motion_labels=forbidden
    from motionttt.pose_recovery.runtime import OUT,gate,write,adapter,rows
    from motionttt.ttt.inputs import load_inputs,save_prediction
    from motionttt.backbones.body_export import BodyExporter
    p=gate()
    if p['debug_only']!=x.debug:raise ValueError('Debug scope mismatch')
    name=f'world_steps_{x.steps}_v3';folder=OUT/'training'/name;checkpoint=folder/'final.pt'
    binding=dict(plan_sha256=sha256_file(OUT/'plan.json'),index_sha256=sha256_file(OUT/'episode_index.json'),control_script_sha256=sha256_file(Path(__file__)))
    cfg=dict(name=name,world_sampling_steps=x.steps,camera_sampling_steps=50,fast_weight_updates=0,training_mode='none',zero_noise=True,fp32=True,tf32=False,guidance='unchanged native deployment guidance',root_policy='same-input frozen 50-step B0')
    if x.stage=='plan':
        folder.mkdir(parents=True,exist_ok=True)
        if checkpoint.exists():raise FileExistsError('Control definition is immutable')
        torch.save(dict(binding=binding,config=cfg),checkpoint)
        write(folder/'receipt.json',dict(complete=True,checkpoint_sha256=sha256_file(checkpoint),binding=binding,config=cfg,optimizer_updates=0,presentations=0,requested_optimizer_updates=0,seconds=0.,debug_only=x.debug,control_definition_only=True,offline_training=False))
        print('sealed sampling control',name,flush=True);return
    receipt=json.loads((folder/'receipt.json').read_text())
    if not receipt['complete'] or receipt['binding']!=binding or receipt['config']!=cfg or receipt['checkpoint_sha256']!=sha256_file(checkpoint):raise ValueError('Control binding mismatch')
    a=adapter()
    if a.provider.steps!=50:raise ValueError('B0/cached camera must use 50 steps')
    exporter=BodyExporter(a.provider.upstream_root,ROOT/'assets')
    for row in rows(None,False)[x.rank::x.workers]:
        dest=OUT/'predictions'/name/row['job']['id'];dest.mkdir(parents=True,exist_ok=True);rp=dest/'receipt.json'
        common=dict(complete=True,labels_read=False,checkpoint_sha256=receipt['checkpoint_sha256'],bank_sha256=row.get('bank_sha256'),plan_sha256=binding['plan_sha256'],config=cfg,debug_only=x.debug,control_script_sha256=binding['control_script_sha256'],body_label_loader_disabled=True)
        if rp.exists():
            previous=json.loads(rp.read_text())
            if any(previous[k]!=common[k] for k in common):raise ValueError('Control resume binding mismatch')
            for variant,meta in previous['variants'].items():
                if sha256_file(dest/f'{variant}.npz')!=meta['sha256'] or sha256_file(dest/f'{variant}_body.npz')!=meta['body_sha256']:raise ValueError('Control prediction changed')
            continue
        if row['status']=='input_failure':write(rp,dict(common,input_unavailable=True,reason=row['reason'],variants={}));continue
        ep,cache=load_inputs(row)
        if ep.labels is not None:raise ValueError('Control rejects body labels')
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();begin=time.perf_counter()
        base,_=a.generate(cache['final'],a.initial_weight());torch.cuda.synchronize();baseline_seconds=time.perf_counter()-begin;baseline_peak=torch.cuda.max_memory_allocated()/2**30
        torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter();a.provider.steps=x.steps
        try:result,_=a.generate(cache['final'],a.initial_weight())
        finally:a.provider.steps=50
        torch.cuda.synchronize();seconds=time.perf_counter()-begin;control_peak=torch.cuda.max_memory_allocated()/2**30
        if not torch.isfinite(result.mesh_world).all():raise FloatingPointError('Nonfinite sampling control')
        if not torch.equal(result.root_world,base.root_world):raise ValueError('Control frozen root changed')
        variants={}
        for variant,pred,elapsed in [('B0',base,baseline_seconds),('O2',result,seconds)]:
            record=dict(status='complete',labels_read=False,world_sampling_steps=50 if variant=='B0' else x.steps,camera_sampling_steps=50,parameter_training=False,seconds=elapsed,peak_memory_gib=baseline_peak if variant=='B0' else control_peak,timing_scope='generation only; excludes frontend, reference generation and full-body conversion',paired_reference_generation_seconds=baseline_seconds,memory_scope='generation phase; cached frontend and B0 tensors retained')
            path=dest/f'{variant}.npz';save_prediction(path,pred,ep.targets,dict(record,method=variant,checkpoint_sha256=receipt['checkpoint_sha256']))
            body=exporter.convert(pred.mesh_world)
            if not all(torch.isfinite(v).all() for k,v in body.items() if k!='faces'):raise FloatingPointError('Nonfinite full-body conversion')
            np.savez_compressed(dest/f'{variant}_body.npz',**{k:v.cpu().numpy() for k,v in body.items()},root_world=pred.root_world.cpu().numpy(),frame_ids=ep.targets.frame_ids.cpu().numpy(),timestamps=ep.targets.timestamps.cpu().numpy())
            variants[variant]=dict(record,sha256=sha256_file(path),body_sha256=sha256_file(dest/f'{variant}_body.npz'),converter=exporter.provenance)
        write(rp,dict(common,input_unavailable=False,variants=variants))
        print('sampling control',name,row['job']['id'],seconds,flush=True)
    a.close()
if __name__=='__main__':main()
