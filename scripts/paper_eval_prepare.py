"""Seal the paper evaluation panel; preparation never runs a motion model."""
import argparse, concurrent.futures, hashlib, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from ttt_horizon_panel import read,write,sha,bound_file,bedlam_inputs,emdb_inputs,DUO,GEM
OUT=ROOT/'assets/runs/paper_evaluation_20261029_v1'
SEEDS=(11,29,47)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def make_bedlam(args):
    index,row=args;ident=row['job']['id'];source=row['job']['row']
    case=dict(name=f'b{index:04d}_{row["job"]["part"]}',dataset='bedlam',panel='observed_development',id=ident,
        source_group=row['job']['source_group'],subject=source['person_group_id'],part=row['job']['part'],
        run_id=DUO.name,source_motion_id=source['source_motion_id'],recording_id=source['recording_id'])
    dr=next(r for r in DUO_ROWS if r['job']['id']==ident)
    gr=read(GEM/'inputs'/ident/'receipt.json')
    case['input_status']={'duomo':dr['status'],'genmo':gr['status']}
    try:case['bindings']=bedlam_inputs(row,dr)
    except (OSError,KeyError,ValueError) as e:
        lab=read(DUO/'offline_labels.json')[source['candidate_id']]
        full=Path(lab['labels']).parent.parent/'full_labels'/Path(lab['labels']).name
        case['bindings']=dict(observations=bound_file(source['observations']),deployment_mask=bound_file(row['deployment_raster']),
            labels=dict(sparse=bound_file(lab['labels']),full=bound_file(full),full_receipt=bound_file(full.with_suffix('.json'))))
        case['binding_preparation_failure']=f'{type(e).__name__}: {e}'
    return case

def make_emdb(args):
    index,job=args
    case=dict(name=f'e{index:04d}',dataset='emdb',panel='known_camera_chunks',track='known_chunks',
        id=job['id'],source_group=job['sequence'],subject=job['sequence'].split('_')[0],part='natural_unlabelled',
        input_receipt=str(ROOT/'assets/preparation/emdb_mirror_20261010/online_evaluation_v1'/job['id']/'receipt.json'))
    case['input_status']={}
    for bone,p in [('duomo',Path(case['input_receipt'])),('genmo',GEM/'external_emdb/inputs/known_chunks'/job['id']/'receipt.json')]:
        case['input_status'][bone]=read(p).get('status','unknown') if p.exists() else 'input_failure'
    try:case['bindings']=emdb_inputs(job)
    except (OSError,KeyError,ValueError,AssertionError) as e:
        from motionttt.experiments.gem import runtime as rt
        folder=rt.DATA/'EMDB/prepared/evaluation_v1'/job['id'];lr=read(folder/'offline_labels_receipt.json')
        bindings=dict(labels=dict(full=bound_file(lr['labels']),full_receipt=bound_file(folder/'offline_labels_receipt.json')),
            input_manifest=bound_file(job['manifest']))
        op=Path(case['input_receipt']).parent/'observations.npz'
        if op.exists():bindings['observations']=bound_file(op)
        case['bindings']=bindings;case['binding_preparation_failure']=f'{type(e).__name__}: {e}'
    return case

def prepare():
    from motionttt.experiments.gem import runtime as rt
    from motionttt.experiments.gem import external as ext
    global DUO_ROWS
    DUO_ROWS=read(DUO/'episode_index.json')
    development=sorted(rt.rows('development'),key=lambda r:r['job']['id'])
    external=sorted(ext.jobs('known_chunks'),key=lambda r:r['id'])
    assert len(development)==224 and len(external)==210
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        cases=list(pool.map(make_bedlam,enumerate(development,1)))+list(pool.map(make_emdb,enumerate(external,1)))
    protocol=dict(schema='paper_evaluation_20261029_v1',date='2026-10-29',training_seeds=list(SEEDS),basis_seed=20261005,
        main=dict(N=2,K=3,steps=50,duomo_policy='historical',genmo_visible_weight=1),
        curve_milestones=[0,1,3,5,6,10],support_counts=[1,2,4],support_budget=12,
        controls=dict(genmo_budget=128,duomo_budget=1024,genmo_modes=['M00','M10','M01','M11','static'],
            state_updates=10,state_lrs=[.0001,.001,.01,.1],calibration_conditions=24),extra_sampling_steps=100,
        bedlam_metric=dict(vertices=10475,depth_min_m=.01,positive_depth_strict=True,raster='floor',margin=0,
            inimage='0<=x<width and 0<=y<height',root='Full->595->lod6_joints[12], independently for pred and GT',
            hidden='valid projectable GT inside D',clear='valid projectable GT outside D',all='all finite valid GT including out-of-image',
            full_label_validity='bound full-body materialization plus frame validity; never sparse any(valid)'),
        emdb_metric=dict(track='known-camera120 custom chunks',vertices=6890,root='native SMPL hip midpoint',
            ownership='original input_manifest/offline_labels local_score_frames',natural_visibility_GT=False),
        statistics=dict(group_bootstrap=10000,seed=20261029,seed_sd_ddof=1,win_tolerance_mm=1e-6,ratio_min_loss=1e-8),
        no_test_selection=True,online_3D_labels=False,old_results_overwritten=False,
        panel_policies={'observed_development':'all224, not unseen test','sealed_v3':'all7 after actual image audit',
            'known_camera_chunks':'all210 including failure/NA','rich':'attempt official test thirdperson known-camera120 custom',
            'egobody':'attempt official test thirdperson known-camera120 custom'})
    plan=dict(protocol=protocol,case_count=len(cases),panels={'observed_development':224,'known_camera_chunks':210},
        cases=[],source_manifest_sha256={'duomo':sha(DUO/'episode_index.json'),'genmo':sha(GEM/'protocol/inputs.json')},
        checkpoints={'duomo':{},'genmo':{}},controls_pending=True)
    for bone in ['duomo','genmo']:
        for seed in SEEDS:
            path=(DUO/f'training/similarity_historical_seed{seed}_n1024/final.pt' if bone=='duomo' else ROOT/f'assets/runs/gem_meta_formal_v1/training/seed{seed}/final.pt')
            plan['checkpoints'][bone][str(seed)]=bound_file(path)
    for c in cases:
        p=OUT/'cases'/f'{c["name"]}.json'
        if p.exists():assert read(p)==c,'Sealed case changed: '+c['name']
        else:write(p,c)
        plan['cases'].append(dict(name=c['name'],id=c['id'],dataset=c['dataset'],panel=c['panel'],path=str(p),sha256=sha(p),input_status=c['input_status']))
    pp=OUT/'protocol.json'
    if pp.exists():assert read(pp)==protocol,'Protocol already sealed with different choices'
    else:write(pp,protocol)
    plan['protocol_sha256']=sha(pp)
    p=OUT/'plan.json'
    if p.exists():assert read(p)==plan,'Panel plan changed'
    else:write(p,plan)
    status=dict(stage='prepared',complete=False,plan_sha256=sha(p),case_counts=plan['panels'],
        input_status_counts={b:{s:sum(c['input_status'][b]==s for c in cases) for s in sorted({c['input_status'][b] for c in cases})} for b in ['duomo','genmo']})
    write(OUT/'preparation.json',status);print(json.dumps(status),flush=True)
if __name__=='__main__':prepare()
