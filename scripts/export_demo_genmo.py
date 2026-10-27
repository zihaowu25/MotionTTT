"""Formal GENMO demo export: one label-free W trajectory, immutable step snapshots.

This exporter never selects an update count using 3D labels. Optional 3D reference
exports and metrics are performed after all requested predictions are sealed.
"""
import argparse, gc, hashlib, json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
from motionttt.experiments.gem import runtime as rt
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.episodic import AdaptationFailure
import gem_meta_formal as formal
STEPS=(0,3,5,10,20)


def read(path):return json.loads(Path(path).read_text())
def sha(path):return rt.sha(path)
def atomic_npz(path,**values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    os.replace(tmp,path)


def load_case(desc):
    """Only RGB observations, native conditions and already masked support caches."""
    if desc['dataset']=='bedlam':
        from motionttt.data.clip_dataset import load_observation_bundle
        row=next(r for r in rt.rows('development') if r['job']['id']==desc['id'])
        ep,rec=rt.load_episode(row);rp=rt.OUT/'inputs'/desc['id']/'receipt.json'
        obs=load_observation_bundle(row['job']['row']['observations'])
        info=dict(rgb_paths=[str(p) for p in obs.rgb_paths],deployment_raster=row['deployment_raster'],deployment_mask_path=row['deployment_raster'],
                  support_rasters=[str(rp.parent/f'support_{i}.npz') for i in range(2)],
                  source=row['job']['source_group'],occlusion='controlled RGB pixel mask',
                  input_receipt=str(rp),input_receipt_sha256=sha(rp))
        return ep,rec,info,row
    if desc['dataset']=='emdb':
        from motionttt.experiments.gem import external as ext
        ext.verify_input_review()
        job=next(j for j in ext.jobs(desc.get('track','known_chunks')) if j['id']==desc['id'])
        ep,rec=ext.load_input(job);obs,paths,_,_,_=ext.input_arrays(job)
        rp=ext.EXTERNAL/'inputs'/job['track']/job['id']/'receipt.json'
        info=dict(rgb_paths=[str(p) for p in paths],deployment_raster=None,deployment_mask_path=None,
                  support_rasters=[str(rp.parent/f'support_{i}.npz') for i in range(2)],
                  source=job['sequence'],occlusion='natural input; no visibility GT',
                  input_receipt=str(rp),input_receipt_sha256=sha(rp),known_camera=True)
        return ep,rec,info,job
    raise ValueError('dataset must be bedlam or emdb')


def bindings(desc,rec,info,cfg,cp):
    assert len(rec.get('support',[]))==2,'Demo requires the same two audited supports'
    return dict(version='demo_genmo_formal_v1',descriptor=desc,
        source_sha256=sha(__file__),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        formal_source_hashes=formal.sources(),checkpoint=cp,online=cfg,steps=list(STEPS),
        input_receipt_sha256=info['input_receipt_sha256'],episode_sha256=rec['episode_sha256'],
        input_pixel_sha256=rec.get('pixel_sha256'),support=rec['support'],
        support_mask_sha256=[sha(p) for p in info['support_rasters']],
        label_free_online=True,root_frozen=True,selection='all declared steps; no metric-based selection',
        precision='FP32; TF32 disabled; full 50-step DDIM',seed=11)


def save_weight(dest,step,w,trace,bind,failure):
    path=dest/'fast_weights'/f'W_step{step:02d}.pt';path.parent.mkdir(parents=True,exist_ok=True)
    value=dict(step=step,weight=w.detach().cpu(),trace=trace,binding=bind,failure=failure)
    tmp=path.with_suffix('.partial');torch.save(value,tmp);os.replace(tmp,path)
    rt.write(path.with_suffix('.json'),dict(complete=True,step=step,sha256=sha(path),binding_sha256=rt.digest(bind)))
    rt.write(dest/'resume.json',dict(path=str(path),sha256=sha(path),step=step,binding_sha256=rt.digest(bind)))


def export_prediction(a,ep,w,step,dest,bind,base_root,fallback=None):
    path=dest/f'k{step:02d}.npz';rp=path.with_suffix('.json')
    if rp.exists():
        r=read(rp);assert r['binding_sha256']==rt.digest(bind) and sha(path)==r['prediction_sha256']
        if base_root is None:
            with np.load(path,allow_pickle=False) as z:base_root=z['root_world'].copy()
        return base_root
    begin=time.monotonic()
    with forbid_labels(),torch.no_grad():p=a.reconstruct(ep['final'],w,full=True)
    if not all(torch.isfinite(x).all() for x in p['parameters'].values()) or not torch.isfinite(p['vertices_world']).all():
        raise AdaptationFailure('Nonfinite generated body')
    vals={k:p[k].detach().cpu().numpy() for k in ['vertices_world','root_world','joints_world']}
    vals.update(faces=np.asarray(a.faces),frame_ids=ep['frame_ids'].numpy(),timestamps=ep['timestamps'].numpy(),
        K=ep['final']['K'].numpy(),T_camera_from_world=ep['final']['T_camera_from_world'].numpy(),
        projected_uv=p['uv'].detach().cpu().numpy())
    for k,v in p['parameters'].items():vals['parameter_'+k]=v.detach().cpu().numpy()
    if base_root is None:base_root=vals['root_world'].copy()
    assert np.array_equal(base_root,vals['root_world']),'Frozen trajectory changed'
    atomic_npz(path,**vals)
    rt.write(rp,dict(complete=True,step=step,status='fallback' if fallback else 'ready',fallback_reason=fallback,
        binding_sha256=rt.digest(bind),prediction_sha256=sha(path),labels_read_online=False,root_exact=True,
        frames=len(vals['frame_ids']),vertices=int(vals['vertices_world'].shape[1]),seconds=time.monotonic()-begin))
    print('PREDICTION',step,sha(path),flush=True);del p;gc.collect();torch.cuda.empty_cache()
    return base_root


def offline_reference(desc,row,ep,dest):
    """Runs only after all five independent sealed output files exist."""
    assert all((dest/f'k{k:02d}.json').exists() for k in STEPS)
    if desc['dataset']=='bedlam':
        from motionttt.experiments.gem.offline import Geometry,Labels
        g=Geometry();label=Labels(g).load(row,ep,full=True)
        vals=dict(vertices_world=label['vertices'].cpu().numpy(),faces=label['faces'],
            root_world=label['root'].cpu().numpy(),sparse_world=label['sparse'].cpu().numpy(),
            sparse_valid=label['valid'].cpu().numpy(),sparse_hidden=label['hidden'].cpu().numpy(),
            full_hidden=label['full_hidden'].cpu().numpy(),frame_ids=ep['frame_ids'].numpy(),timestamps=ep['timestamps'].numpy())
        atomic_npz(dest/'gt.npz',**vals)
        result=dict(status='ready',topology='SMPL-X10475',sha256=sha(dest/'gt.npz'),
            label_sha256=label['label_sha256'],full_label_sha256=label['full_label_sha256'],labels_read_after_all_predictions=True)
        metrics={};framewise={}
        from gem_ttt_diagnosis import score
        for k in STEPS:
            with np.load(dest/f'k{k:02d}.npz',allow_pickle=False) as z:
                vx=torch.from_numpy(z['vertices_world']).cuda();root=torch.from_numpy(z['root_world']).cuda()
            sparse=g.sparse(vx);sr=g.root(sparse)
            e=torch.linalg.vector_norm((sparse-sr[:,None])-(label['sparse']-label['root'][:,None]),dim=-1)
            full_e=torch.linalg.vector_norm((vx-sr[:,None])-(label['vertices']-label['root'][:,None]),dim=-1)
            h=label['hidden']&label['valid'];c=~label['hidden']&label['valid']
            valid=label['valid'].any(1)[:,None].expand_as(full_e);fh=label['full_hidden']&valid;fc=(~label['full_hidden'])&valid
            metrics[f'{k:02d}']=dict(score(dict(vertices_world=vx),label,g,ep,row),PVE_H_595_mm=float(e[h].mean()*1000),PVE_C_595_mm=float(e[c].mean()*1000),
                PVE_All_595_mm=float(e[label['valid']].mean()*1000),PVE_H_Full_mm=float(full_e[fh].mean()*1000),
                PVE_C_Full_mm=float(full_e[fc].mean()*1000),PVE_All_Full_mm=float(full_e[valid].mean()*1000))
            framewise[f'{k:02d}']={}
            for key,m in [('PVE_H_Full_mm',fh),('PVE_C_Full_mm',fc),('PVE_All_Full_mm',valid)]:
                framewise[f'{k:02d}'][key]=[float(full_e[t][m[t]].mean()*1000) if m[t].any() else None for t in range(len(full_e))]
        rt.write(dest/'metrics.json',dict(kind='controlled occlusion root-centered error',by_step=metrics,framewise=framewise,
            labels_read_after_prediction=True,no_checkpoint_selection=True))
        return result
    from motionttt.experiments.gem import external as ext
    from motionttt.paths import rebase_dataset_references
    if row['track']!='known_chunks':return dict(status='unavailable',reason='GT export is limited to chunk protocol')
    folder=rt.DATA/'EMDB/prepared/evaluation_v1'/row['id']
    rec=rebase_dataset_references(read(folder/'offline_labels_receipt.json'));lp=Path(rec['labels']);assert sha(lp)==rec['labels_sha256']
    with np.load(lp,allow_pickle=False) as z:vals={k:z[k].copy() for k in z.files}
    assert np.array_equal(vals['source_frame_ids'],ep['frame_ids'].numpy())
    vals.update(frame_ids=vals.pop('source_frame_ids'),root_world=vals['joints_world'][:,0])
    atomic_npz(dest/'gt.npz',**vals)
    # Matched SMPL space for external metrics, never used by the update loop.
    import joblib
    mf=ROOT/'assets/body_models/conversion/smplx2smpl.pkl';mapping=np.asarray(joblib.load(mf)['matrix'],np.float32).squeeze()
    jf=Path(rt.config()['upstream_root'])/'gem/utils/body_model/smpl_neutral_J_regressor.pt'
    reg=torch.load(jf,map_location='cpu',weights_only=True).numpy();metrics={};framewise={}
    mapping_tensor=torch.from_numpy(mapping).cuda()
    from motionttt.experiments.gem.external_evaluation import metric_functions
    funcs,_=metric_functions()
    valid=vals['good_frames_mask'].astype(bool);owned=np.zeros(len(valid),bool);owned[vals['local_score_frames']]=True;valid&=owned
    for k in STEPS:
        with np.load(dest/f'k{k:02d}.npz',allow_pickle=False) as z:v=z['vertices_world']
        v=torch.einsum('vs,tsc->tvc',mapping_tensor,torch.from_numpy(v).cuda()).cpu().numpy();j=np.einsum('jv,tvc->tjc',reg,v,optimize=True)
        errors=funcs['compute_positional_errors'](j[valid],vals['joints_world'][valid],v[valid],vals['vertices_world'][valid])
        metrics[f'{k:02d}']={name:float(np.mean(errors[key])*1000) for name,key in [('MPJPE_mm','mpjpe_pf'),('PA_MPJPE_mm','mpjpe_pf_pa'),('MVE_mm','mve_pf'),('PA_MVE_mm','mve_pf_pa')]}
        framewise[f'{k:02d}']={}
        for name,key in [('MPJPE_mm','mpjpe_pf'),('PA_MPJPE_mm','mpjpe_pf_pa'),('MVE_mm','mve_pf'),('PA_MVE_mm','mve_pf_pa')]:
            values=np.full(len(valid),np.nan);values[valid]=errors[key]*1000
            framewise[f'{k:02d}'][name]=[float(x) if np.isfinite(x) else None for x in values]
    rt.write(dest/'metrics.json',dict(kind='known-camera chunk SMPL root-centered; natural occlusion-region GT unavailable',
        valid_frames=int(valid.sum()),by_step=metrics,framewise=framewise,labels_read_after_prediction=True,no_checkpoint_selection=True,
        mapping_sha256=sha(mf),joint_regressor_sha256=sha(jf)))
    return dict(status='ready',topology='SMPL6890',sha256=sha(dest/'gt.npz'),label_sha256=sha(lp),
        labels_read_after_all_predictions=True,natural_occlusion_visibility_available=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case-json',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--no-gt',action='store_true');args=parser.parse_args()
    desc=read(args.case_json);dest=Path(args.output).resolve();dest.mkdir(parents=True,exist_ok=True)
    rt.precision();a,cfg,cp=formal.load_for_evaluation(11);cfg=dict(cfg,inner_steps=20)
    cfg['final_step']=20
    assert a.visible_weight==1 and a.steps==50 and cfg['inner_lr']==.03 and cfg.get('inner_clip') is None
    frozen=formal.frozen_state(a)
    with forbid_labels():ep,rec,info,row=load_case(desc)
    assert ep is not None and ep['contains_labels'] is False and len(ep['supports'])==2
    bind=bindings(desc,rec,info,cfg,cp)
    if (dest/'binding.json').exists():assert read(dest/'binding.json')==bind,'Exact demo resume binding differs'
    else:rt.write(dest/'binding.json',bind)
    rt.write(dest/'input.json',dict(**info,frame_ids=ep['frame_ids'].tolist(),timestamps=ep['timestamps'].tolist(),
        image_size=ep['image_size'].tolist(),observation_view=ep.get('observation_view'),
        original_real_occlusion_retained=True,reextract_support_rgb_verified_by_input_receipt=True))
    weight=a.initial_weight();trace=[];step=0;failure=None;begin=time.monotonic()
    base_root=export_prediction(a,ep,None,0,dest,bind,None)
    if (dest/'resume.json').exists():
        r=read(dest/'resume.json');assert r['binding_sha256']==rt.digest(bind) and sha(r['path'])==r['sha256']
        state=torch.load(r['path'],map_location='cpu',weights_only=False);assert state['binding']==bind
        weight=state['weight'].cuda().requires_grad_(True);trace=state['trace'];step=state['step'];failure=state['failure']
        if step in STEPS:base_root=export_prediction(a,ep,None if failure else weight,step,dest,bind,base_root,failure)
    else:save_weight(dest,0,weight,trace,bind,None)
    while step<max(STEPS):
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
                trace.append(dict(step=step+1,failure=failure,fallback='frozen k00 from this step onward'))
        step+=1;save_weight(dest,step,weight,trace,bind,failure)
        if step in STEPS:
            try:base_root=export_prediction(a,ep,None if failure else weight,step,dest,bind,base_root,failure)
            except (AdaptationFailure,torch.cuda.OutOfMemoryError) as exc:
                failure=str(exc);exc.__traceback__=None;gc.collect();torch.cuda.empty_cache()
                save_weight(dest,step,weight,trace,bind,failure)
                base_root=export_prediction(a,ep,None,step,dest,bind,base_root,failure)
        rt.write(dest/'status.json',dict(step=step,target=20,failure=failure,complete=False,seconds=time.monotonic()-begin))
        print('UPDATE',step,trace[-1] if trace else failure,flush=True)
    formal.frozen_check(a,frozen)
    predictions={f'k{k:02d}':read(dest/f'k{k:02d}.json') for k in STEPS}
    rt.write(dest/'predictions_complete.json',dict(complete=True,binding_sha256=rt.digest(bind),predictions=predictions,
        online_labels_read=False,root_exact=True,frozen_unchanged=True,trace=trace,failure=failure))
    a.close();del a;gc.collect();torch.cuda.empty_cache()
    gt=dict(status='not_requested')
    if not args.no_gt:
        try:gt=offline_reference(desc,row,ep,dest)
        except Exception as exc:
            gt=dict(status='unavailable',reason=repr(exc),predictions_preserved=True)
    rt.write(dest/'receipt.json',dict(complete=True,backbone='GENMO GEM-SMPL',method='Meta formal seed11',
        binding_sha256=rt.digest(bind),input=info,predictions=predictions,trace=trace,failure=failure,
        gt=gt,labels_read_online=False,offline_labels_after_predictions=True,seconds=time.monotonic()-begin))
    print('DEMO_EXPORT_COMPLETE',dest,flush=True)

if __name__=='__main__':main()
