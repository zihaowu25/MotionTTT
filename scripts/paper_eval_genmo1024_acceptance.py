"""Independent position audit and paired, same-camera qualitative exports.

This post-seal program is allowed to read evaluation GT. It cannot run TTT.
Image approval is never generated automatically by this script.
"""
from __future__ import annotations
import argparse,concurrent.futures,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import paper_eval_genmo1024_evaluate as evaluation
import paper_eval_report as report
from motionttt.evaluation import paper_protocol as metrics
from motionttt.observations.raster_occlusion import load_mask
OUT=evaluation.OUT;PREVIOUS=evaluation.PREVIOUS
read=metrics.read;write=metrics.write;sha=metrics.sha
H='PVE_H_Full_mm';C='PVE_Clear_Full_mm';A='PVE_All_Full_mm'

def independent_values(case,path):
    """Re-derive roots, full validity, legal projection and reductions in float64."""
    labels=case['bindings']['labels'];gt=metrics.bound(labels['full']);sparse=metrics.bound(labels['sparse'])
    obs=metrics.bound(case['bindings']['observations']);vertices=np.asarray(gt['vertices_world'],np.float64)
    with np.load(path,allow_pickle=False) as z:
        pred=np.asarray(z['vertices_world'],np.float64);ids=z['frame_ids'].copy();times=z['timestamps'].copy()
    assert np.array_equal(ids,gt['frame_ids']) and np.array_equal(ids,obs['frame_ids'])
    assert np.allclose(times-times[0],obs['timestamps']-obs['timestamps'][0],rtol=0,atol=1e-8)
    n,v,_=vertices.shape
    if 'label_valid' in gt:
        valid=np.asarray(gt['label_valid'],bool)
        if valid.ndim==1:valid=np.repeat(valid[:,None],v,1)
        else:valid=valid.copy()
    elif 'frame_valid' in gt:valid=np.repeat(np.asarray(gt['frame_valid'],bool)[:,None],v,1)
    else:
        receipt=read(labels['full_receipt']['path']);assert receipt['original_labels_sha256']==labels['sparse']['sha256']
        lv=np.asarray(sparse['label_valid'],bool);fv=lv.all(axis=1)
        assert np.all(fv|~lv.any(axis=1))
        if 'root_valid' in sparse:fv &= np.asarray(sparse['root_valid'],bool)
        valid=np.repeat(fv[:,None],v,1)
    valid &= np.asarray(obs['frame_valid'],bool)[:,None]
    valid &= np.isfinite(vertices).all(axis=2)
    _,_,weights,_=metrics.body_geometry()
    gp=np.stack([(frame*weights[:,None]).sum(axis=0) for frame in vertices])
    pp=np.stack([(frame*weights[:,None]).sum(axis=0) for frame in pred])
    difference=(pred-pp[:,None])-(vertices-gp[:,None]);distance=np.sqrt((difference*difference).sum(axis=2))*1000
    assert np.isfinite(distance[valid]).all()
    mask_record=case['bindings']['deployment_mask'];assert sha(mask_record['path'])==mask_record['sha256']
    raster=load_mask(mask_record['path']);hit=np.zeros((n,v),bool);legal=np.zeros((n,v),bool)
    sizes=np.asarray(obs['image_size']);sizes=np.repeat(sizes[None],n,axis=0) if sizes.ndim==1 else sizes
    for t in range(n):
        camera=np.asarray(obs['T_camera_from_world'][t],np.float64);k=np.asarray(obs['K'][t],np.float64)
        q=vertices[t]@camera[:3,:3].T+camera[:3,3];projected=q@k.T
        with np.errstate(invalid='ignore',divide='ignore'):uv=projected[:,:2]/projected[:,2,None]
        ok=np.isfinite(uv).all(1)&np.isfinite(q).all(1)&(q[:,2]>.01)&(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<sizes[t,0])&(uv[:,1]<sizes[t,1])
        legal[t]=ok;xy=np.floor(uv[ok]).astype(np.int64);hit[t,ok]=raster[t,xy[:,1],xy[:,0]]
    domains={H:valid&hit,C:valid&legal&~hit,A:valid}
    return {key:float(distance[domain].sum()/np.count_nonzero(domain)) if domain.any() else None for key,domain in domains.items()}

def audit():
    p=evaluation.bound();assert read(OUT/'evaluation_complete.json')['complete'];selected=[];maximum=0.
    for cfg in evaluation.configurations():
        entries=[t for t in p['tasks'] if t['config']['id']==cfg['id']]
        chosen=sorted(entries,key=lambda t:sha(t['case_json']))[:2]
        for task in chosen:
            score=read(task['output'])
            if score['status']!='ready':
                selected.append(dict(task=task['id'],status=score['status'],retained_not_replaced=True));continue
            assert score['prediction_sha256']==sha(task['prediction'])
            side=read(Path(task['prediction']).with_suffix('.json'));assert side['labels_read_online'] is False and side['training_budget']==1024
            case=read(task['case_json']);values=independent_values(case,task['prediction'])
            delta={k:abs(values[k]-score['metrics'][k]) for k in (H,C,A) if values[k] is not None and score['metrics'][k] is not None}
            assert delta and max(delta.values())<1e-6,delta;maximum=max(maximum,max(delta.values()))
            old=(Path(task['prediction']).parent/'frozen_reference/k00.npz') if cfg['method']=='static' else (Path(task['prediction']).parent/'k00.npz')
            with np.load(task['prediction'],allow_pickle=False) as new,np.load(old,allow_pickle=False) as frozen:
                assert np.array_equal(new['root_world'],frozen['root_world'])
                assert np.array_equal(new['frame_ids'],frozen['frame_ids']) and np.array_equal(new['timestamps'],frozen['timestamps'])
            selected.append(dict(task=task['id'],case=case['name'],configuration=cfg['id'],status='checked',
                independent_values=values,absolute_differences_mm=delta,prediction_sha256=sha(task['prediction']),score_sha256=sha(task['output']),
                root_and_time_equal_to_frozen=True,frozen_reference=str(old),frozen_reference_sha256=sha(old)))
    write(OUT/'acceptance/independent_metric_audit.json',dict(complete=True,records=selected,max_abs_difference_mm=maximum,
        selection='Two SHA-selected declared cases per each of 12 new configuration/seed pairs, failures retained',
        independent_arithmetic='Frame-wise matrix projection, dense weighted pelvis, point-count reductions in float64',
        shared_inputs='Immutable GT, observations, raster and accepted topology weights only',source_sha256=sha(__file__),
        model_or_hyperparameter_selection=False,
        root_reference='Same-execution per-task W=0 (Static: frozen_reference), exact equality required',
        cross_execution_frozen_parity=dict(path=str(OUT/'preflight/cross_execution_frozen_parity.json'),sha256=sha(OUT/'preflight/cross_execution_frozen_parity.json'))))
    print('INDEPENDENT_POSITION_AUDIT',len(selected),maximum,flush=True)

def prepare_visual():
    p=evaluation.bound();assert read(OUT/'evaluation_complete.json')['complete']
    prior=read(PREVIOUS/'visual_audit/selection_plan.json')
    specs=[];cfgs=evaluation.configurations()
    first=[x for x in prior['preselected'] if x['backbone']=='genmo' and x['category']!='emdb']
    assert len(first)==4
    for item,variant in zip(first,('M00','M10','M01','Static')):
        cfg=next(c for c in cfgs if c['control_variant']==variant and c['train_seed']==11)
        specs.append(dict(case=item['case'],case_path=item['case_path'],case_sha256=item['case_sha256'],
            config=cfg,selection='Existing SHA-preselected case, assigned by fixed variant order'))
    rows=evaluation.records();lookup={t['config']['id']+'/'+t['case']:t for t in p['tasks']}
    frozen=report.frozen_rows(rows,dict(panel='observed_development',dataset='bedlam',backbone='genmo'))
    frozen={r['id']:r for r in frozen}
    for variant in evaluation.NEW_VARIANTS:
        for metric in (H,C):
            options=[]
            for r in rows:
                if r.get('analysis_variant')!=variant or r.get('status')!='ready':continue
                ref=frozen[r['id']]
                if not report.numeric(r['metrics'].get(metric)) or not report.numeric(ref['metrics'].get(metric)):continue
                task=lookup[r['configuration_id']+'/'+r['case']]
                options.append((r['metrics'][metric]-ref['metrics'][metric],sha(task['output']),task))
            harm,_,task=max(options,key=lambda x:(x[0],x[1]))
            specs.append(dict(case=task['case'],case_path=task['case_json'],case_sha256=task['case_sha256'],config=task['config'],
                selection='Posthoc worst '+metric+' relative to Frozen across all seeds; descriptive failure analysis',
                error_increase_mm=harm,score_sha256=sha(task['output'])))
    unique={}
    for s in specs:
        key=s['case']+'__'+s['config']['id']
        if key not in unique:unique[key]=dict(s,id=key)
        else:unique[key].setdefault('additional_selection_reasons',[]).append(s['selection'])
    target=OUT/'visual_audit/selection.json'
    result=dict(complete=True,specs=list(unique.values()),source_sha256=sha(__file__),
        existing_case_selection_sha256=sha(PREVIOUS/'visual_audit/selection_plan.json'),
        untouched_formal_and_emdb_visuals_reused_from_previous_acceptance=True,actual_image_inspection=False)
    if target.exists():assert read(target)==result
    else:write(target,result)
    print('VISUAL_CASES_SEALED',len(unique),flush=True)

def render(index):
    import paper_eval_visualize as renderer
    import paper_eval_visualize_video_v2 as video_renderer
    spec=read(OUT/'visual_audit/selection.json')['specs'][index];cfg=spec['config'];case=read(spec['case_path'])
    assert sha(spec['case_path'])==spec['case_sha256']
    context_checks={}
    def load_predictions(bone,case,candidate):
        reference='fixed_n2_visible_off' if cfg['visible_weight']==0 else 'fixed_n2_default'
        specs=[('Frozen',PREVIOUS,'fixed_n2_default',0),('Fixed (Vis. off)' if cfg['visible_weight']==0 else 'Fixed-Basis TTT',PREVIOUS,reference,3),
            (cfg['control_variant']+' seed '+str(cfg['train_seed']),OUT,cfg['id'],0 if cfg['method']=='static' else 3)]
        data={};proof={}
        for label,root,config,k in specs:
            folder=root/'predictions/genmo'/config/case['name'];path=folder/f'k{k:02d}.npz';side=read(path.with_suffix('.json'))
            score=root/'evaluation/genmo'/config/case['name']/f'k{k:02d}.json';sc=read(score)
            assert side['prediction_sha256']==sha(path)==sc['prediction_sha256'] and sc['status']=='ready'
            with np.load(path,allow_pickle=False) as z:data[label]={key:z[key].copy() for key in ['vertices_world','root_world','faces','K','T_camera_from_world','frame_ids','timestamps']}
            proof[label]=dict(prediction=str(path),prediction_sha256=sha(path),score=str(score),score_sha256=sha(score),status=side['status'],configuration_id=config,step=k)
        base=next(iter(data.values()))
        for d in data.values():
            for key in ['K','T_camera_from_world','frame_ids','timestamps']:assert np.array_equal(d[key],base[key]),key
        fixed=list(data.values())[1];candidate_data=list(data.values())[2]
        assert np.array_equal(fixed['root_world'],base['root_world'])
        candidate_folder=OUT/'predictions/genmo'/cfg['id']/case['name']
        frozen_reference=candidate_folder/('frozen_reference/k00.npz' if cfg['method']=='static' else 'k00.npz')
        with np.load(frozen_reference,allow_pickle=False) as z:
            assert np.array_equal(candidate_data['root_world'],z['root_world'])
            cross=float(np.abs(np.asarray(z['root_world'],np.float64)-np.asarray(base['root_world'],np.float64)).max())
        parity=read(OUT/'preflight/cross_execution_frozen_parity.json')
        assert parity['complete'] and parity['all_within_existing_zero_export_tolerance']
        assert cross<=parity['tolerance_m']
        context_checks.update(TTT_root_equal_to_same_execution_frozen=True,fixed_root_equal_to_its_frozen=True,
            candidate_frozen_reference=str(frozen_reference),candidate_frozen_sha256=sha(frozen_reference),
            cross_execution_max_root_abs_m=cross,cross_execution_tolerance_m=parity['tolerance_m'],
            parity_sha256=sha(OUT/'preflight/cross_execution_frozen_parity.json'),predictions_modified=False)
        return data,proof
    renderer.load_predictions=load_predictions;video_renderer.load_predictions=load_predictions
    renderer.OUT=OUT;video_renderer.OUT=OUT
    dest=OUT/'visualization'/spec['id']
    if 'source_rgb_video' in case['bindings']:
        value=video_renderer.render_case_video('genmo',case['name'],cfg['id'],dest,False,spec['case_path'])
    else:
        # Legacy renderer resolves its case under OUT/cases. Materialize exact
        # JSON bytes, not a data alias or rewritten historical record.
        q=OUT/'cases'/(case['name']+'.json');q.parent.mkdir(exist_ok=True)
        if not q.exists():q.write_bytes(Path(spec['case_path']).read_bytes())
        assert sha(q)==spec['case_sha256']
        value=renderer.render_case('genmo',case['name'],cfg['id'],dest,False)
    write(dest/'wrapper_receipt.json',dict(complete=True,source_sha256=sha(__file__),selection=spec,
        exporter=str(dest/'export.json'),export_sha256=sha(dest/'export.json'),
        actual_image_inspection=False,continuous_playback_observed=False,root_comparison=context_checks))
    print('VISUAL_EXPORT_COMPLETE',spec['id'],len(value['sheets']),flush=True)

def automatic():
    while not (OUT/'evaluation_complete.json').exists():
        for p in (OUT/'pipeline').glob('*/error.json'):raise RuntimeError('Upstream pipeline failed: '+str(p))
        time.sleep(30)
    audit();prepare_visual()
    import subprocess
    specs=read(OUT/'visual_audit/selection.json')['specs']
    def one(i):
        dest=OUT/'visualization'/specs[i]['id'];dest.mkdir(parents=True,exist_ok=True)
        with (dest/'worker.log').open('ab',buffering=0) as log:
            r=subprocess.run([sys.executable,str(Path(__file__).resolve()),'render','--index',str(i)],cwd=ROOT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},stdout=log,stderr=subprocess.STDOUT)
        write(dest/'exit.json',dict(exit_code=r.returncode,time=time.time()))
        if r.returncode:raise RuntimeError('Visual export failed: '+specs[i]['id'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(one,range(len(specs))))
    exports=[dict(id=s['id'],export=str(OUT/'visualization'/s['id']/'export.json'),
        export_sha256=sha(OUT/'visualization'/s['id']/'export.json')) for s in specs]
    write(OUT/'visual_audit/exports_ready.json',dict(complete=True,actual_image_inspection=False,exports=exports,
        next_stage='Root must actually inspect all boundary, ordered-frame and shared-3D sheets before review approval'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','prepare_visual','render','automatic']);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    if a.action=='render':render(a.index)
    else:globals()[a.action]()
