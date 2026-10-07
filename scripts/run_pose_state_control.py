"""Extra x0-pose state optimization on deployment observations; no weight updates."""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.runtime import sha256_file

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','infer']);p.add_argument('--run-id',required=True);p.add_argument('--steps',type=int,choices=[3,10,25],required=True);p.add_argument('--lr',type=float,required=True);p.add_argument('--reference',required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--debug',action='store_true');x=p.parse_args()
    if not 0<=x.rank<x.workers or not np.isfinite(x.lr) or x.lr<=0:raise ValueError('Invalid control configuration')
    os.environ['MOTIONTTT_POSE_RUN']=x.run_id
    if x.stage=='infer':
        import motionttt.data.clip_dataset as clips
        def forbidden(*args,**kwargs):raise RuntimeError('Body labels forbidden in state control inference')
        clips.load_motion_labels=forbidden
    from motionttt.pose_recovery.runtime import OUT,gate,write,adapter,rows,digest
    from motionttt.ttt.inputs import load_inputs,save_prediction
    from motionttt.ttt.sampling import decode_fixed_root
    from motionttt.ttt.geometry import recovery_residual,InvalidObservationGeometry
    from motionttt.backbones.body_export import BodyExporter
    plan=gate()
    if plan['debug_only']!=x.debug:raise ValueError('Debug scope mismatch')
    reference=OUT/'training'/x.reference/'final.pt';rr=json.loads(reference.with_name('receipt.json').read_text())
    if not rr['complete'] or rr['checkpoint_sha256']!=sha256_file(reference):raise ValueError('Reference checkpoint is not sealed')
    cfg=dict(control='O1 extra x0 state optimization',steps=x.steps,lr=x.lr,objective='full2d on deployment reliable O only',optimized_variable='x0 pose channels, frozen last3 velocity channels',parameter_training=False,world_steps=50,camera_steps=50,native_guidance=True,zero_noise=True,fp32=True,tf32=False,final_step_only=True,regularizer=None,root_policy='same-input frozen B0')
    name=f'x0_state_k{x.steps}_{digest(cfg)[:10]}';folder=OUT/'training'/name;checkpoint=folder/'final.pt'
    binding=dict(plan_sha256=sha256_file(OUT/'plan.json'),index_sha256=sha256_file(OUT/'episode_index.json'),control_script_sha256=sha256_file(Path(__file__)),reference_checkpoint=x.reference,reference_sha256=rr['checkpoint_sha256'])
    if x.stage=='plan':
        folder.mkdir(parents=True,exist_ok=True)
        if checkpoint.exists():raise FileExistsError('State-control configuration already sealed')
        torch.save(dict(config=cfg,binding=binding),checkpoint)
        write(folder/'receipt.json',dict(complete=True,checkpoint_sha256=sha256_file(checkpoint),binding=binding,config=cfg,optimizer_updates=0,presentations=0,requested_optimizer_updates=0,seconds=0.,debug_only=x.debug,control_definition_only=True,offline_training=False))
        print('sealed state control',name,flush=True);return
    r=json.loads(checkpoint.with_name('receipt.json').read_text())
    if not r['complete'] or r['binding']!=binding or r['config']!=cfg or sha256_file(checkpoint)!=r['checkpoint_sha256']:raise ValueError('State-control resume binding mismatch')
    a=adapter()
    if a.provider.steps!=50:raise ValueError('B0 must retain 50 world/camera steps')
    exporter=BodyExporter(a.provider.upstream_root,ROOT/'assets')
    for row in rows(None,False)[x.rank::x.workers]:
        ident=row['job']['id'];dest=OUT/'predictions'/name/ident;dest.mkdir(parents=True,exist_ok=True);rp=dest/'receipt.json'
        common=dict(complete=True,labels_read=False,body_label_loader_disabled=True,checkpoint_sha256=r['checkpoint_sha256'],bank_sha256=row.get('bank_sha256'),plan_sha256=binding['plan_sha256'],config=cfg,debug_only=x.debug,control_script_sha256=binding['control_script_sha256'])
        if rp.exists():
            previous=json.loads(rp.read_text())
            if any(previous[k]!=common[k] for k in common):raise ValueError('State-control prediction binding mismatch')
            for variant,m in previous['variants'].items():
                if sha256_file(dest/f'{variant}.npz')!=m['sha256'] or sha256_file(dest/f'{variant}_body.npz')!=m['body_sha256']:raise ValueError('Corrupt state-control prediction')
            continue
        if row['status']=='input_failure':write(rp,dict(common,input_unavailable=True,reason=row['reason'],variants={}));continue
        ep,cache=load_inputs(row)
        if ep.labels is not None:raise ValueError('State control rejects labels')
        reference_folder=OUT/'predictions'/x.reference/ident;seal=json.loads((reference_folder/'receipt.json').read_text())
        ref=reference_folder/'B0.npz'
        if seal['labels_read'] or seal['bank_sha256']!=row['bank_sha256'] or sha256_file(ref)!=seal['variants']['B0']['sha256']:raise ValueError('B0 reference mismatch')
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        state=a.sample(cache['final']['batch'],a.initial_weight()).detach();base=decode_fixed_root(a,cache['final'],state)
        with np.load(ref,allow_pickle=False) as z:
            if not np.array_equal(z['frame_ids'],ep.targets.frame_ids.cpu().numpy()):raise ValueError('Reference frame mismatch')
            zero_error=float(np.abs(z['centered_mesh']-base.centered_mesh.detach().cpu().numpy()).max())
            if zero_error>=1e-5 or not np.array_equal(z['root_world'],base.root_world.detach().cpu().numpy()):raise ValueError('State zero-step differs from paired B0')
        torch.cuda.synchronize();generation_seconds=time.perf_counter()-start;begin=time.perf_counter();pose=state[...,:-3].clone().requires_grad_(True);velocity=state[...,-3:];trace=[];record=dict(status='complete',labels_read=False,parameter_training=False,final_step=x.steps,zero_step_max_error_m=zero_error)
        try:
            if not ep.O.any():raise InvalidObservationGeometry('No reliable deployment observations')
            for k in range(x.steps):
                prediction=decode_fixed_root(a,cache['final'],torch.cat([pose,velocity],-1))
                loss,details=recovery_residual(prediction,ep.targets,torch.zeros_like(ep.O),ep.O,'full2d')
                gradient=torch.autograd.grad(loss,pose)[0]
                if not torch.isfinite(gradient).all():raise InvalidObservationGeometry('Nonfinite state gradient')
                trace.append(dict(step=k+1,loss=float(loss.detach()),gradient_norm=float(gradient.detach().norm()),observations=details))
                pose=(pose-x.lr*gradient).detach().requires_grad_(True)
            result=decode_fixed_root(a,cache['final'],torch.cat([pose,velocity],-1))
            if not torch.isfinite(result.mesh_world).all():raise InvalidObservationGeometry('Nonfinite final state')
            if not torch.equal(result.root_world,base.root_world):raise ValueError('State control changed frozen root')
        except InvalidObservationGeometry as error:result=base;record.update(status='fallback',reason=str(error))
        torch.cuda.synchronize();record.update(trace=trace,update_seconds=time.perf_counter()-begin,generation_seconds=generation_seconds,seconds=time.perf_counter()-start,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,timing_scope='B0 generation plus state updates; excludes frontend and body conversion',state_delta_rms=float((pose.detach()-state[...,:-3]).square().mean().sqrt()))
        variants={}
        for variant,pred in [('B0',base),('O1',result)]:
            meta=dict(record,status='complete') if variant=='B0' else dict(record)
            path=dest/f'{variant}.npz';save_prediction(path,pred,ep.targets,dict(meta,method=variant))
            body=exporter.convert(pred.mesh_world)
            if not all(torch.isfinite(v).all() for k,v in body.items() if k!='faces'):raise FloatingPointError('Nonfinite converted state body')
            np.savez_compressed(dest/f'{variant}_body.npz',**{k:v.cpu().numpy() for k,v in body.items()},root_world=pred.root_world.detach().cpu().numpy(),frame_ids=ep.targets.frame_ids.cpu().numpy(),timestamps=ep.targets.timestamps.cpu().numpy())
            variants[variant]=dict(meta,sha256=sha256_file(path),body_sha256=sha256_file(dest/f'{variant}_body.npz'),converter=exporter.provenance)
        write(rp,dict(common,input_unavailable=False,variants=variants,reference_prediction_receipt_sha256=sha256_file(reference_folder/'receipt.json')))
        print('state control',name,ident,record['status'],flush=True)
    a.close()
if __name__=='__main__':main()
