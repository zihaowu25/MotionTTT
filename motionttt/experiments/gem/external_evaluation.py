"""EMDB annotations are read here only after label-free predictions are sealed."""
import argparse,ast,json
from pathlib import Path
import joblib
import numpy as np
import torch
from .runtime import ROOT,OUT,OLD,DATA,config,sha,write,precision,verify_seal
from .external import EXTERNAL,jobs,read,load_input,input_arrays
from .evaluation import body_model


def metric_functions():
    file=OLD/'remaining_tables_20261010/helpers/emdb_official/evaluation_metrics.py'
    tree=ast.parse(file.read_text());needed={'align_by_pelvis','compute_similarity_transform','compute_positional_errors'}
    scope={'np':np}
    exec(compile(ast.Module(body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in needed],
                           type_ignores=[]),str(file),'exec'),scope)
    return scope,dict(path=str(file),sha256=sha(file))


@torch.no_grad()
def evaluate(model='fixed',rank=0,workers=1,track=None,limit=None):
    precision();verify_seal();body=body_model();selected=jobs(track)
    if limit is not None:selected=selected[:limit]
    mapfile=ROOT/'assets/body_models/conversion/smplx2smpl.pkl'
    mapping=torch.from_numpy(np.asarray(joblib.load(mapfile)['matrix'],np.float32).squeeze()).cuda()
    jf=Path(config()['upstream_root'])/'gem/utils/body_model/smpl_neutral_J_regressor.pt'
    reg=torch.load(jf,map_location='cuda',weights_only=True).float()
    assert mapping.shape==(6890,10475) and reg.shape==(24,6890)
    functions,metric_source=metric_functions()
    for job in selected[rank::workers]:
        target=EXTERNAL/'evaluation'/job['track']/model/(job['id']+'.json')
        if target.exists():continue
        folder=EXTERNAL/'predictions'/job['track']/model/job['id'];rp=folder/'receipt.json';receipt=read(rp)
        common=dict(id=job['id'],track=job['track'],sequence=job['sequence'],subject=job['sequence'].split('_')[0],
            model=model,prediction_receipt_sha256=sha(rp),metric_module_sha256=sha(__file__),
            status=receipt['status'],Occ_MPJPE_mm=None,Occ_reason='No official per-joint visibility annotation')
        if receipt['labels_read'] or not receipt['complete']:raise ValueError('Prediction is not sealed label-free inference')
        if receipt['status'] in ['input_failure','numerical_failure']:
            write(target,dict(**common,metrics=None));continue
        file=folder/'body.npz'
        if sha(file)!=receipt['prediction_sha256']:raise ValueError('External prediction changed')
        with np.load(file,allow_pickle=False) as z:prediction={k:z[k].copy() for k in z.files}
        frame_ids=prediction['frame_ids'];lookup={int(v):i for i,v in enumerate(frame_ids)}
        ep,_=load_input(job);rows=[];annotation_bindings=[];all_pj=[];all_gj=[];all_valid=[];all_owned=[];all_times=[]
        for chunk in job['chunks']:
            data=DATA/'EMDB/prepared/evaluation_v1'/chunk['id'];label_receipt=read(data/'offline_labels_receipt.json')
            label_file=Path(label_receipt['labels'])
            if sha(label_file)!=label_receipt['labels_sha256']:raise ValueError('External labels changed')
            annotation_bindings.append(dict(path=str(label_file),sha256=sha(label_file),receipt_sha256=sha(data/'offline_labels_receipt.json')))
            index=np.array([lookup[int(f)] for f in chunk['source_frames']])
            p={k:torch.from_numpy(prediction[k][index]).cuda() for k in ['betas','body_pose','global_orient','transl']}
            vx=body(**p).vertices;v=torch.einsum('vs,tsc->tvc',mapping,vx);j=torch.einsum('jv,tvc->tjc',reg,v)
            camera=read(data/'input_manifest.json')['camera']
            with np.load(camera,allow_pickle=False) as z:rawT=z['T_camera_from_world'].astype(np.float64)
            relative=rawT@np.linalg.inv(rawT[0]);relative[0]=np.eye(4)
            # Both pose and temporal errors use this chunk's first-camera world.
            # A shared constant frame transform is rotation/translation neutral
            # for the reported root-centered norms and derivative norms.
            R=torch.from_numpy(relative[:,:3,:3]).to(device='cuda',dtype=torch.float32)
            t=torch.from_numpy(relative[:,:3,3]).to(device='cuda',dtype=torch.float32)
            pv=torch.einsum('tnc,tcd->tnd',v-t[:,None],R).cpu().numpy()
            pj=torch.einsum('tnc,tcd->tnd',j-t[:,None],R).cpu().numpy()
            with np.load(label_file,allow_pickle=False) as z:
                gv=z['vertices_world'].copy();gj=z['joints_world'].copy();good=z['good_frames_mask'].astype(bool)
                ids=z['source_frame_ids'].copy();times=z['timestamps'].copy();owned=np.zeros(len(ids),bool);owned[z['local_score_frames']]=True
            if not np.array_equal(ids,np.array(chunk['source_frames'])):raise ValueError('External label frame identity differs')
            if not np.allclose(prediction['timestamps'][index]-prediction['timestamps'][index[0]],times-times[0],atol=1e-8,rtol=0):
                raise ValueError('External prediction/label timing differs')
            valid=good&owned
            if valid.any():
                values=functions['compute_positional_errors'](pj[valid],gj[valid],pv[valid],gv[valid])
                rows.extend([dict(frame=int(f),**{k:float(values[k][n]*1000) for k in ['mpjpe_pf','mpjpe_pf_pa','mve_pf','mve_pf_pa']})
                             for n,f in enumerate(ids[valid])])
            error=pj-gj;dt=np.diff(times)
            velocity=np.diff(error,axis=0)/dt[:,None,None]
            acceleration=np.diff(velocity,axis=0)/((dt[1:]+dt[:-1])/2)[:,None,None]
            am=good[:-2]&good[1:-1]&good[2:]&owned[1:-1]
            predv=np.diff(pj,axis=0)/dt[:,None,None]
            preda=np.diff(predv,axis=0)/((dt[1:]+dt[:-1])/2)[:,None,None]
            jerk=np.diff(preda,axis=0)/((times[3:]-times[:-3])/3)[:,None,None]
            jm=good[:-3]&good[1:-2]&good[2:-1]&good[3:]&owned[2:-1]
            common_gtj=np.einsum('jv,tvc->tjc',reg.cpu().numpy(),gv)
            all_pj.extend(np.linalg.norm(acceleration[am],axis=-1).mean(1).tolist())
            all_gj.extend(np.linalg.norm(jerk[jm],axis=-1).mean(1).tolist())
            all_valid.extend(np.linalg.norm(common_gtj-gj,axis=-1).mean(1)[valid].tolist())
        if len({x['frame'] for x in rows})!=len(rows):raise ValueError('External scored frames overlap')
        names=dict(MPJPE_mm='mpjpe_pf',PA_MPJPE_mm='mpjpe_pf_pa',MVE_mm='mve_pf',PA_MVE_mm='mve_pf_pa')
        metrics={k:float(np.mean([r[v] for r in rows])) if rows else None for k,v in names.items()}
        metrics.update(AccelError_mm_s2=float(np.mean(all_pj)*1000) if all_pj else None,
            Jerk_m_s3=float(np.mean(all_gj)) if all_gj else None,
            common_regressor_GT_joint_gap_mm=float(np.mean(all_valid)*1000) if all_valid else None)
        write(target,dict(**common,metrics=metrics,valid_frames=len(rows),frames=len(frame_ids),frame_metrics=rows,
            acceleration_frames=len(all_pj),jerk_frames=len(all_gj),labels=annotation_bindings,
            mapping_sha256=sha(mapfile),joint_regressor_sha256=sha(jf),official_metric_source=metric_source,
            readout='Mapped SMPL-X to SMPL; native GEM neutral SMPL joint regressor; native official GT joints',
            temporal_definition='Consecutive valid timestamps within original 120-frame annotation windows; no gap compression',
            whole_sequence_generation=job['track']=='known_full',official_end_to_end_benchmark=False,
            cost_seconds=receipt['seconds'],peak_gib=receipt['peak_gib']))
        print('external evaluated',model,job['track'],job['id'],flush=True)


def summarize():
    methods=['g0','fixed','meta11','meta29','meta47'];output={}
    for track in ['known_chunks','known_full']:
        expected={j['id'] for j in jobs(track)};records={};summaries={}
        for model in methods:
            rr=[read(p) for p in (EXTERNAL/'evaluation'/track/model).glob('*.json')]
            if {r['id'] for r in rr}!=expected:continue
            records[model]={r['id']:r for r in rr};valid=[r for r in rr if r['metrics'] is not None]
            keys=sorted({k for r in valid for k,v in r['metrics'].items() if v is not None})
            frame_count=sum(r['valid_frames'] for r in valid)
            metrics={}
            for k in keys:
                weight='acceleration_frames' if k=='AccelError_mm_s2' else 'jerk_frames' if k=='Jerk_m_s3' else 'valid_frames'
                usable=[r for r in valid if r['metrics'].get(k) is not None and r[weight]>0]
                metrics[k]=float(sum(r['metrics'][k]*r[weight] for r in usable)/sum(r[weight] for r in usable)) if usable else None
            summaries[model]=dict(metrics=metrics,total=len(rr),usable=len(valid),valid_frames=frame_count,
                fallback=sum(r['status']=='fallback' for r in rr),NA=len(rr)-len(valid))
        if all('meta'+str(s) in records for s in [11,29,47]):
            seed_records=[records['meta'+str(s)] for s in [11,29,47]];averaged={}
            for ident in sorted(expected):
                group=[r[ident] for r in seed_records];item=dict(group[0])
                item['metrics']={k:float(np.mean([r['metrics'][k] for r in group])) if all(r['metrics'].get(k) is not None for r in group) else None
                    for k in group[0]['metrics']} if all(r['metrics'] is not None for r in group) else None
                averaged[ident]=item
            records['meta_mean']=averaged
            keys=set.intersection(*(set(summaries['meta'+str(s)]['metrics']) for s in [11,29,47]))
            summaries['meta_mean']=dict(metrics={k:float(np.mean([summaries['meta'+str(s)]['metrics'][k] for s in [11,29,47]])) for k in keys},
                seed_sd={k:float(np.std([summaries['meta'+str(s)]['metrics'][k] for s in [11,29,47]],ddof=1)) for k in keys},
                interpretation='Mean of seed errors, not ensemble predictions',total=len(expected),
                usable=sum(r['metrics'] is not None for r in averaged.values()))
        comparisons={}
        if 'g0' in records:
            for model in records:
                if model=='g0':continue
                bysubject={};bysequence={};gains=[]
                for ident,r in records[model].items():
                    base=records['g0'][ident]
                    if r['metrics'] is None or base['metrics'] is None:continue
                    value=base['metrics']['MVE_mm']-r['metrics']['MVE_mm'];count=r['valid_frames']
                    bysubject.setdefault(r['subject'],[]).append((value,count));bysequence.setdefault(r['sequence'],[]).append((value,count));gains.append(value)
                if not bysubject:continue
                subject_values=np.array([np.average([v for v,n in values],weights=[n for v,n in values]) for _,values in sorted(bysubject.items())])
                sequence_values=np.array([np.average([v for v,n in values],weights=[n for v,n in values]) for _,values in sorted(bysequence.items())])
                rng=np.random.default_rng(20261021);boot=subject_values[rng.integers(len(subject_values),size=(10000,len(subject_values)))].mean(1)
                comparisons[model]=dict(subject_equal_MVE_gain_mm=float(subject_values.mean()),
                    subject_bootstrap95_mm=np.percentile(boot,[2.5,97.5]).tolist(),subjects=len(subject_values),
                    subject_win_rate_above_0p001=float((subject_values>.001).mean()),
                    sequence_win_rate_above_0p001=float((sequence_values>.001).mean()),
                    case_degradation_p95_mm=float(np.percentile(-np.array(gains),95)))
        output[track]=dict(methods=summaries,paired_vs_g0=comparisons,
            official_benchmark=False,natural_occlusion_metrics_available=False,known_camera=True,
            whole_sequence_generation=track=='known_full',trajectory_frozen=True)
    write(EXTERNAL/'summary.json',output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['evaluate','summarize']);p.add_argument('--model',default='fixed')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--track');p.add_argument('--limit',type=int)
    args=p.parse_args()
    if args.stage=='summarize':summarize()
    else:evaluate(args.model,args.rank,args.workers,args.track,args.limit)
