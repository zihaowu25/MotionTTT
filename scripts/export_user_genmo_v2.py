"""Label-free user-video GENMO demo; physically remasked RGB supports.

The unknown camera uses the explicitly recorded shared diagnostic calibration.
A fresh W trajectory is reset for every declared chunk. No 3D reference exists.
"""
import argparse,gc,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import cv2
import numpy as np
import torch
from motionttt.experiments.gem import runtime as rt
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.experiments.gem.preparation import make_data,select_part
from motionttt.backbones.gem.conditioning import GEMFrontend,support_raster,joint_hits,PARTS
from motionttt.data.clip_dataset import load_observation_bundle
from motionttt.observations.raster_occlusion import save_mask
from motionttt.ttt.episodic import restrict_recovery_observations,AdaptationFailure
import gem_meta_formal as formal
import export_demo_genmo as base


def prepare(a,obs_path,folder):
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/'receipt.json'
    assoc_receipt=obs_path.with_name('observations_receipt.json')
    bind=dict(source_sha256=rt.sha(__file__),observation_sha256=rt.sha(obs_path),association_receipt_sha256=rt.sha(assoc_receipt),
              native_config=rt.config(),calibration='Shared unknown-camera diagnostic: focal=max(width,height), principal center, static camera identity',
              labels_read=False,association='dense legal evidence; RGB detector interior-box hints only where dense evidence is empty; not 2D supervision',support_policy='native GEM select_part then 2D-feasible limbs, durations original/0.5/0.25s; actual RGB black mask; fresh native conditions')
    if receipt.exists():
        r=base.read(receipt);assert r['binding']==bind and rt.sha(r['episode'])==r['episode_sha256']
        ep=torch.load(r['episode'],map_location='cpu',weights_only=True)
        return restrict_recovery_observations(ep),r
    begin=time.monotonic();obs=load_observation_bundle(obs_path)
    rgb=np.stack([cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB) for p in obs.rgb_paths])
    f=GEMFrontend(rt.config()['upstream_root'],ROOT/'assets')
    # Detector box hints are association-only, never recovery targets or anchors.
    # They cover initial frames where the independent dense evidence screen is empty.
    association=base.read(assoc_receipt)['target_selection_passes'][0]
    assert len(association['selected_boxes'])==len(rgb)
    box_hints=np.zeros((len(rgb),5,2),np.float32);box_allowed=np.zeros((len(rgb),5),bool)
    fractions=np.asarray([[.25,.25],[.75,.25],[.5,.5],[.25,.75],[.75,.75]],np.float32)
    for t,(box,detected) in enumerate(zip(association['selected_boxes'],association['detected'])):
        if box is None or not detected:continue
        box=np.asarray(box,np.float32)
        box_hints[t]=box[:2]+fractions*(box[2:]-box[:2])
        box_allowed[t]=not bool(obs.reliable_visible[t].any())
    hint_uv=np.concatenate([obs.uv.numpy(),box_hints],axis=1)
    hint_allowed=np.concatenate([obs.reliable_visible.numpy(),box_allowed],axis=1)
    evidence=f.extract(rgb,hint_uv,hint_allowed)
    empty=np.zeros(rgb.shape[:3],bool);data,O=make_data(evidence,obs,empty)
    uv=evidence['kp2d'][...,:2].numpy();size=obs.image_size.numpy()[:,None]
    O &= np.isfinite(uv).all(-1)&(uv>=0).all(-1)&(uv<size).all(-1)
    cal=dict(K=obs.K.cpu(),T_camera_from_world=obs.T_camera_from_world.cpu())
    seed=int(rt.digest([obs.clip_id,rt.sha(obs_path)])[:8],16)%(2**31-4000)
    final=a.prepare_role(data,cal,seed+3000);supports=[];support_info=[]
    part,duration,fps=select_part(O,obs.timestamps.numpy())
    part_order=[part]+sorted((x for x in PARTS if x!=part),key=lambda x:(-int(O[:,PARTS[x]].all(1).sum()),x))
    durations=list(dict.fromkeys([duration,.5,.25]));pair=None;rejected=[];fallback=None
    for seconds in durations:
        for candidate in part_order:
            try:
                pair=[support_raster(evidence['kp2d'].numpy(),O,
                    dict(bbx_xys=evidence['bbx_xys'],image_shape=rgb.shape[1:3]),seconds,fps,seed+1000+i*997,candidate) for i in range(2)]
                break
            except AdaptationFailure as exc:rejected.append(dict(part=candidate,seconds=seconds,reason=str(exc)))
        if pair is not None:break
    if pair is None:fallback='No 2D-feasible limb supports with six visible anchors'
    else:
        try:
            for i,(S,M,info) in enumerate(pair):
                masked=rgb.copy();masked[S]=0
                permitted=O&~joint_hits(uv,S)
                fresh=f.extract(masked,uv,permitted)
                fresh_data,visible=make_data(fresh,obs,S)
                anchors=O&visible&~joint_hits(uv,S)
                if (M.any(1)&~anchors.any(1)).any():raise AdaptationFailure('Fresh support has no reliable anchor')
                role=a.prepare_role(fresh_data,cal,seed+1000+i)
                mask_path=folder/f'support_{i}.npz';save_mask(mask_path,S)
                supports.append(dict(role=role,target_mask=torch.from_numpy(M),anchors=torch.from_numpy(anchors)))
                support_info.append(dict(**info,pixel_sha256=fresh['pixel_sha256'],mask_sha256=rt.sha(mask_path),
                    actual_rgb_remasked=True,conditions_reextracted=True))
        except AdaptationFailure as exc:supports=[];support_info=[];fallback=str(exc)
    ep=dict(contains_labels=False,final=final,supports=supports,target_uv=evidence['kp2d'][...,:2],
        target_confidence=evidence['kp2d'][...,2],reliable_visible=torch.from_numpy(O),
        image_size=obs.image_size.cpu(),frame_ids=obs.frame_ids.cpu(),timestamps=obs.timestamps.cpu(),fallback_reason=fallback)
    folder.mkdir(parents=True,exist_ok=True);path=folder/'episode.pt';tmp=path.with_suffix('.partial');torch.save(ep,tmp);tmp.replace(path)
    r=dict(status='fallback' if fallback else 'ready',fallback_reason=fallback,rejected_support_candidates=rejected,episode=str(path),episode_sha256=rt.sha(path),pixel_sha256=evidence['pixel_sha256'],
           support=support_info,binding=bind,seconds=time.monotonic()-begin,contains_labels=False)
    rt.write(receipt,r);del f;gc.collect();torch.cuda.empty_cache()
    return restrict_recovery_observations(ep),r


def main():
    p=argparse.ArgumentParser();p.add_argument('--observations',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();dest=Path(args.output).resolve();dest.mkdir(parents=True,exist_ok=True)
    rt.precision();a,cfg,cp=formal.load_for_evaluation(11);cfg=dict(cfg,inner_steps=20,final_step=20)
    assert a.visible_weight==1 and a.steps==50 and cfg['inner_lr']==.03 and cfg.get('inner_clip') is None
    frozen=formal.frozen_state(a)
    with forbid_labels():ep,rec=prepare(a,Path(args.observations),dest/'input_cache')
    obs=load_observation_bundle(args.observations);inp=dest/'input_cache/receipt.json'
    info=dict(rgb_paths=list(obs.rgb_paths),deployment_raster=None,deployment_mask_path=None,
        support_rasters=[str(dest/'input_cache'/f'support_{i}.npz') for i in range(2)],
        source=obs.clip_id,occlusion='user real video; original pixels retained; no deployment mask/visibility GT',
        input_receipt=str(inp),input_receipt_sha256=rt.sha(inp),known_camera=False,
        calibration_assumption=rec['binding']['calibration'],observation_path=str(Path(args.observations).resolve()))
    desc=dict(dataset='user',id=obs.clip_id,ground_truth_available=False)
    assert len(rec.get('support',[]))==2 or (not rec.get('support') and ep.get('fallback_reason'))
    bind=dict(version='user_demo_genmo_formal_v2',descriptor=desc,source_sha256=rt.sha(base.__file__),
        user_export_source_sha256=rt.sha(__file__),
        git_commit=subprocess.check_output(['git','-c',f'safe.directory={ROOT}','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        formal_source_hashes=formal.sources(),checkpoint=cp,online=cfg,steps=list(base.STEPS),
        input_receipt_sha256=info['input_receipt_sha256'],episode_sha256=rec['episode_sha256'],
        input_pixel_sha256=rec.get('pixel_sha256'),support=rec['support'],
        support_mask_sha256=[rt.sha(q) for q in info['support_rasters'] if Path(q).exists()],
        label_free_online=True,root_frozen=True,selection='all declared steps; no metric-based selection',
        precision='FP32; TF32 disabled; full 50-step DDIM',seed=11)
    if (dest/'binding.json').exists():assert base.read(dest/'binding.json')==bind
    else:rt.write(dest/'binding.json',bind)
    rt.write(dest/'input.json',dict(**info,frame_ids=ep['frame_ids'].tolist(),timestamps=ep['timestamps'].tolist(),
        image_size=ep['image_size'].tolist(),observation_view=ep.get('observation_view'),
        original_real_occlusion_retained=True,reextract_support_rgb_verified_by_input_receipt=True))
    weight=a.initial_weight();trace=[];step=0;failure=ep.get('fallback_reason');begin=time.monotonic()
    base_root=base.export_prediction(a,ep,None,0,dest,bind,None)
    if (dest/'resume.json').exists():
        r=base.read(dest/'resume.json');assert r['binding_sha256']==rt.digest(bind) and rt.sha(r['path'])==r['sha256']
        st=torch.load(r['path'],map_location='cpu',weights_only=False);assert st['binding']==bind
        weight=st['weight'].cuda().requires_grad_(True);trace=st['trace'];step=st['step'];failure=st['failure']
        if step in base.STEPS:base_root=base.export_prediction(a,ep,None if failure else weight,step,dest,bind,base_root,failure)
    else:base.save_weight(dest,0,weight,trace,bind,failure)
    while step<20:
        if failure is None:
            try:
                with forbid_labels():
                    loss,details=a.support_loss(ep,weight,cfg['loss_mode'])
                    if not torch.isfinite(loss):raise AdaptationFailure('Nonfinite support objective')
                    grad=torch.autograd.grad(loss,weight)[0];norm=grad.norm()
                    if not torch.isfinite(norm):raise AdaptationFailure('Nonfinite support gradient')
                    weight=(weight-cfg['inner_lr']*grad).detach().requires_grad_(True)
                    if not torch.isfinite(weight).all():raise AdaptationFailure('Nonfinite fast weights')
                    trace.append(dict(step=step+1,support_loss=float(loss.detach()),gradient_norm=float(norm),
                        weight_norm=float(weight.detach().norm()),support=details,labels_read_online=False))
                del loss,grad
            except (AdaptationFailure,torch.cuda.OutOfMemoryError) as exc:
                failure=str(exc);exc.__traceback__=None;gc.collect();torch.cuda.empty_cache()
                trace.append(dict(step=step+1,failure=failure,fallback='frozen k00'))
        step+=1;base.save_weight(dest,step,weight,trace,bind,failure)
        if step in base.STEPS:
            base_root=base.export_prediction(a,ep,None if failure else weight,step,dest,bind,base_root,failure)
        rt.write(dest/'status.json',dict(step=step,target=20,failure=failure,complete=False,seconds=time.monotonic()-begin))
        print('USER_GENMO_UPDATE',step,trace[-1],flush=True)
    formal.frozen_check(a,frozen)
    predictions={f'k{k:02d}':base.read(dest/f'k{k:02d}.json') for k in base.STEPS}
    rt.write(dest/'predictions_complete.json',dict(complete=True,binding_sha256=rt.digest(bind),predictions=predictions,
        online_labels_read=False,root_exact=True,frozen_unchanged=True,trace=trace,failure=failure))
    rt.write(dest/'receipt.json',dict(complete=True,backbone='GENMO GEM-SMPL',method='Meta formal seed11',
        binding_sha256=rt.digest(bind),input=info,predictions=predictions,trace=trace,failure=failure,
        gt=dict(status='unavailable',reason='User supplied video has no independent 3D annotation'),labels_read_online=False,
        seconds=time.monotonic()-begin))
    a.close();print('USER_GENMO_COMPLETE',dest,flush=True)

if __name__=='__main__':main()
