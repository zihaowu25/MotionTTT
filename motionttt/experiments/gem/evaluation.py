"""Independent post-prediction full-body and temporal evaluation."""
import json,sys,os
from pathlib import Path
import numpy as np
import torch
from .runtime import ROOT,OUT,config,rows,load_episode,precision,sha,write,verify_seal
from .offline import Geometry,Labels


def mean(value,mask):
    return float(value[mask].mean()) if bool(mask.any()) else None


def metrics(pred,gt,valid,hidden,times,boundary):
    error=pred-gt;distance=torch.linalg.vector_norm(error,dim=-1)*1000
    dt=(times[1:]-times[:-1]).to(pred.device)
    velocity=(error[1:]-error[:-1])/dt[:,None,None]
    vv=valid[1:]&valid[:-1];hv=hidden[1:]|hidden[:-1]
    acceleration=(velocity[1:]-velocity[:-1])/((dt[1:]+dt[:-1])*.5)[:,None,None]
    av=vv[1:]&vv[:-1]
    return dict(pve_h_mm=mean(distance,valid&hidden),pve_clear_mm=mean(distance,valid&~hidden),
        pve_all_mm=mean(distance,valid),velocity_mm_s=mean(velocity.norm(dim=-1)*1000,vv),
        hidden_velocity_mm_s=mean(velocity.norm(dim=-1)*1000,vv&hv),
        boundary_velocity_mm_s=mean(velocity.norm(dim=-1)*1000,vv&boundary[:,None]),
        acceleration_mm_s2=mean(acceleration.norm(dim=-1)*1000,av),
        boundary_acceleration_mm_s2=mean(acceleration.norm(dim=-1)*1000,av&(boundary[1:]|boundary[:-1])[:,None]),
        hidden_vertices=int((valid&hidden).sum()),valid_vertices=int(valid.sum()))


def body_model():
    cfg=config();os.chdir(cfg['upstream_root']);sys.path.insert(0,cfg['upstream_root'])
    from gem.utils.smplx_utils import make_smplx
    return make_smplx('supermotion').cuda().float().eval()


def decode_prediction(body,row,episode,name,debug=False):
    folder=OUT/('debug/predictions' if debug else 'predictions')/name/row['job']['id'];rp=folder/'receipt.json'
    receipt=json.loads(rp.read_text())
    if receipt['labels_read'] or not receipt['complete']:raise ValueError('Unsealed or label-bearing prediction')
    if receipt['status'] in ['input_failure','numerical_failure']:return None,receipt
    path=folder/'body.npz'
    if sha(path)!=receipt['prediction_sha256']:raise ValueError('Body prediction changed')
    with np.load(path,allow_pickle=False) as z:
        if not np.array_equal(z['frame_ids'],episode['frame_ids'].numpy()):raise ValueError('Prediction frame mismatch')
        p={k:torch.from_numpy(z[k].copy()).cuda() for k in ['betas','body_pose','global_orient','transl']}
        root=torch.from_numpy(z['root_world'].copy()).cuda()
        uv=torch.from_numpy(z['projected_uv'].copy()).cuda() if 'projected_uv' in z else None
    output=body(**p);vertices=output.vertices
    T=episode['final']['T_camera_from_world'].cuda()
    world=torch.einsum('tnc,tcd->tnd',vertices-T[:,None,:3,3],T[:,:3,:3])
    actual_root=torch.einsum('tnc,tcd->tnd',output.joints[:,0:1]-T[:,None,:3,3],T[:,:3,:3])[:,0]
    return dict(vertices_world=world,root_world=root,actual_root_world=actual_root,parameters=p,uv=uv),receipt


def model_name(model,steps):
    return model if model in ['g0','q100','q200'] or model.startswith('zero') or model.endswith('_pp') else f'{model}_k{steps}'


@torch.no_grad()
def evaluate(model='fixed',steps=3,rank=0,workers=1,limit=None,debug=False,ident=None):
    precision()
    if not debug:verify_seal()
    geometry=Geometry();labels=Labels(geometry);body=body_model()
    name=model_name(model,steps);selected=rows('development')
    if ident:selected=[r for r in selected if r['job']['id']==ident]
    if limit is not None:selected=selected[:limit]
    from motionttt.observations.raster_occlusion import load_mask
    for row in selected[rank::workers]:
        target=OUT/('debug/evaluation' if debug else 'evaluation')/name/f"{row['job']['id']}.json"
        if target.exists():continue
        episode,inp=load_episode(row)
        if episode is None:
            write(target,dict(id=row['job']['id'],source=row['job']['source_group'],status='input_failure',metrics=None));continue
        label=labels.load(row,episode,full=True)
        if not np.array_equal(body.faces,label['faces']):raise ValueError('SMPL-X face topology mismatch')
        prediction,receipt=decode_prediction(body,row,episode,name,debug=debug)
        if prediction is None:
            write(target,dict(id=row['job']['id'],source=row['job']['source_group'],status=receipt['status'],metrics=None));continue
        full=prediction['vertices_world'];sparse=geometry.sparse(full);root=geometry.root(sparse)
        if not torch.isfinite(full).all():
            write(target,dict(id=row['job']['id'],source=row['job']['source_group'],status='numerical_failure',
                reason='Nonfinite full body decoding',metrics=None));continue
        gt=label['sparse']-label['root'][:,None]
        mask=load_mask(row['deployment_raster']);active=mask.reshape(len(mask),-1).any(1)
        change=np.flatnonzero(active[1:]!=active[:-1]);boundary=np.zeros(len(active)-1,bool)
        for index in change:boundary[max(0,index-2):min(len(boundary),index+3)]=True
        boundary=torch.from_numpy(boundary).cuda();times=episode['timestamps']
        sparse_metrics=metrics(sparse-root[:,None],gt,label['valid'],label['hidden'],times,boundary)
        fullvalid=label['valid'].any(1)[:,None].expand(full.shape[:2])
        full_metrics=metrics(full-root[:,None],label['vertices']-label['root'][:,None],fullvalid,label['full_hidden'],times,boundary)
        predjoint=torch.einsum('jv,tvc->tjc',geometry.regressor,sparse-root[:,None])
        gtjoint=torch.einsum('jv,tvc->tjc',geometry.regressor,gt)
        transform=episode['final']['T_camera_from_world'].cuda()
        reference_root=torch.einsum('tnc,tcd->tnd',episode['final']['root_camera'].cuda()[:,None]-transform[:,None,:3,3],transform[:,:3,:3])[:,0]
        if not torch.equal(prediction['root_world'],reference_root):raise ValueError('Cached frozen root drifted')
        root_drift=float((prediction['actual_root_world']-reference_root).abs().max())
        root_scale=max(1.,float(prediction['parameters']['transl'].abs().max()),float(reference_root.abs().max()),float(transform[:,:3,3].abs().max()))
        root_bound=max(1e-5,64*torch.finfo(torch.float32).eps*root_scale)
        if root_drift>root_bound:raise ValueError('Full/lite pelvis discrepancy exceeds the FP32 roundoff bound')
        value={**{'surface_'+k:v for k,v in sparse_metrics.items()},**{'full_'+k:v for k,v in full_metrics.items()},
               'mpjpe_21_mm':float((predjoint-gtjoint).norm(dim=-1)[label['valid'].any(1)].mean()*1000),
               'root_drift_max_m':root_drift,'root_roundoff_bound_m':root_bound}
        value['obs_reprojection_px']=mean((prediction['uv']-episode['target_uv'].cuda()).norm(dim=-1),
            episode['reliable_visible'].cuda()) if prediction['uv'] is not None else None
        write(target,dict(id=row['job']['id'],source=row['job']['source_group'],policy=row['job']['policy'],
            part=row['job']['part'],status=receipt['status'],metrics=value,cost_seconds=receipt['seconds'],
            peak_gib=receipt['peak_gib'],prediction_receipt_sha256=sha(OUT/('debug/predictions' if debug else 'predictions')/name/row['job']['id']/'receipt.json'),
            label_sha256=label['label_sha256'],full_label_sha256=label['full_label_sha256'],
            protocol=dict(camera='known',native_ik=name.endswith('_pp'),native_pelvis='frozen',
                          evaluation_root='matched 595-surface root')))
        print('evaluated',name,row['job']['id'],flush=True)


def aggregate(records):
    usable=[r for r in records if r['metrics'] is not None]
    keys=sorted({k for r in usable for k,v in r['metrics'].items() if v is not None})
    bysource={}
    for row in usable:bysource.setdefault(row['source'],[]).append(row)
    values={key:float(np.mean([np.mean([r['metrics'][key] for r in group if r['metrics'].get(key) is not None])
        for group in bysource.values() if any(r['metrics'].get(key) is not None for r in group)])) for key in keys}
    return dict(total=len(records),usable=len(usable),sources=len(bysource),
        fallback=sum(r['status']=='fallback' for r in records),input_failure=sum(r['status']=='input_failure' for r in records),
        numerical_failure=sum(r['status']=='numerical_failure' for r in records),
        metrics=values,cost_seconds_mean=float(np.mean([r['cost_seconds'] for r in usable])) if usable else None,
        peak_gib=max((r['peak_gib'] for r in usable),default=None))


def paired(records,baseline):
    comparisons={};baseline={r['id']:r for r in baseline}
    for metric in ['full_pve_h_mm','full_pve_clear_mm','full_pve_all_mm','surface_pve_h_mm',
                   'full_boundary_velocity_mm_s','full_acceleration_mm_s2','mpjpe_21_mm']:
        source={};condition=[]
        for r in records:
            b=baseline[r['id']]
            if r['metrics'] is None or b['metrics'] is None:continue
            v=r['metrics'].get(metric);bv=b['metrics'].get(metric)
            if v is None or bv is None:continue
            improvement=bv-v;source.setdefault(r['source'],[]).append(improvement);condition.append(improvement)
        if not source:continue
        values=np.asarray([np.mean(source[s]) for s in sorted(source)])
        rng=np.random.default_rng(20261021)
        boot=values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
        null=(values[None]*rng.choice([-1.,1.],size=(10000,len(values)))).mean(1)
        p=(1+int((np.abs(null)>=abs(values.mean())).sum()))/10001
        comparisons[metric]=dict(improvement_mean=float(values.mean()),
            source_bootstrap95=[float(v) for v in np.percentile(boot,[2.5,97.5])],
            source_sign_flip_p_two_sided=p,source_win_rate=float((values>0).mean()),
            source_win_rate_above_0p001=float((values>.001).mean()),
            condition_win_rate_above_0p001=float((np.asarray(condition)>.001).mean()),
            condition_win_rate=float((np.asarray(condition)>0).mean()),
            condition_degradation_p95=float(np.percentile(-np.asarray(condition),95)),
            degradation_over5mm_rate=float((np.asarray(condition)<-5).mean()),sources=len(values),conditions=len(condition),
            signed_gain_quantiles={str(q):float(np.percentile(condition,q)) for q in [0,5,25,50,75,95,100]})
    return comparisons


def summarize():
    expected={r['job']['id'] for r in rows('development')};summaries={};details={}
    for folder in sorted((OUT/'evaluation').iterdir()):
        if not folder.is_dir():continue
        records=[json.loads(p.read_text()) for p in folder.glob('*.json')]
        if {r['id'] for r in records}!=expected:continue
        details[folder.name]=records;summaries[folder.name]=aggregate(records)
    for suffix in ['', '_pp']:
        meta_names=[f'meta{s}_k3'+suffix for s in [11,29,47]]
        if all(name in details for name in meta_names):
            lookup=[{r['id']:r for r in details[name]} for name in meta_names];averaged=[]
            for ident in sorted(expected):
                group=[records[ident] for records in lookup];item=dict(group[0])
                if all(r['metrics'] is not None for r in group):
                    item['metrics']={k:float(np.mean([r['metrics'][k] for r in group]))
                        if all(r['metrics'].get(k) is not None for r in group) else None for k in group[0]['metrics']}
                    item['cost_seconds']=float(np.mean([r['cost_seconds'] for r in group]));item['peak_gib']=max(r['peak_gib'] for r in group)
                    item['status']='fallback' if any(r['status']=='fallback' for r in group) else 'ready'
                else:item['metrics']=None
                averaged.append(item)
            details['meta_mean_k3'+suffix]=averaged;summaries['meta_mean_k3'+suffix]=aggregate(averaged)
            summaries['meta_mean_k3'+suffix]['seed_sd']={key:float(np.std([summaries[n]['metrics'][key] for n in meta_names],ddof=1))
                for key in summaries['meta_mean_k3'+suffix]['metrics']}
            summaries['meta_mean_k3'+suffix]['interpretation']='Mean of per-seed errors, not an ensemble prediction'
    comparisons={}
    for reference in ['g0','fixed_k3','q100','q200','g0_pp','fixed_k3_pp','q100_pp','q200_pp']:
        if reference in details:comparisons['paired_vs_'+reference]={name:paired(records,details[reference])
            for name,records in details.items() if name!=reference and name.endswith('_pp')==reference.endswith('_pp')}
    primary=[]
    for ref,method in [('g0','fixed_k3'),('fixed_k3','meta_mean_k3')]:
        item=comparisons.get('paired_vs_'+ref,{}).get(method,{}).get('full_pve_h_mm')
        if item:primary.append(dict(reference=ref,method=method,p=item['source_sign_flip_p_two_sided']))
    ordered=sorted(range(len(primary)),key=lambda i:primary[i]['p']);last=0.
    for order,index in enumerate(ordered):
        last=max(last,min(1.,primary[index]['p']*(len(primary)-order)));primary[index]['holm_adjusted_p']=last
    write(OUT/'summary.json',dict(complete_models=sorted(summaries),methods=summaries,**comparisons,
        primary_comparisons=primary,new_unseen_sources=False,official_benchmark=False,development_only=True,
        topology='full SMPL-X and matched external 595 barycentric surface',root_trajectory='frozen',
        known_camera=True,postprocessing='raw primary; paired native-IK secondary suffix _pp',seed_sd_definition='sample SD of three training-seed source-weighted means'))
    print(json.dumps(summaries,indent=2),flush=True)
