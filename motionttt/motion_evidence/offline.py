"""After-seal annotation evaluation and train-only LR selection; never imported online."""
import json,collections
import numpy as np,torch
from .runtime import OUT,plan,inputs,variant,configs
from motionttt.expansion import common as legacy
from motionttt.expansion.common import OLD,BASIS_SEEDS,write,sha256_file,retained
from motionttt.expansion.evaluate import metric
from motionttt.expansion.selection import compare
from motionttt.data.clip_dataset import load_motion_labels
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask,points_in_raster
from pathlib import Path

def evaluate(split):
    p=plan();rows=p['train_diagnostic'] if split=='train' else p['geometry_cases']['development'] if split=='geometry' else p['development'];labels=json.loads((OLD/'offline_labels.json').read_text());records=[]
    for row in rows:
        ident=row['job']['id'];r={'id':ident,'source_group':row['job']['source_group'],'metrics':{},'offline_labels_after_prediction_seal':True}
        if retained(row):r['unavailable']=True;records.append(r);continue
        ep,_=legacy.original_inputs(row,'cpu');label=labels[row['job']['row']['candidate_id']];assert sha256_file(label['labels'])==label['labels_sha256'];lab=load_motion_labels(label['labels'],ep.targets.frame_ids)
        uv,_,legal=project_world(lab.mesh_world,ep.targets);valid=lab.label_valid&ep.targets.frame_valid[:,None];hidden=(points_in_raster(uv,load_mask(Path(row['bank']).parent/'deployment.npz'))&valid&legal).numpy();visible=(ep.O&valid).numpy()
        reference_names=['B0_train'] if split=='train' else ['B0','M0','M0_basis20261006','M0_basis20261007','O2_time_budget']
        for name in reference_names:
            d=legacy.result_path(row,name);rp=d/'receipt.json'
            if not rp.exists():continue
            rc=json.loads(rp.read_text());motion=d/'motion.npz';assert sha256_file(motion)==rc['prediction_sha256']
            with np.load(motion,allow_pickle=False) as z:m=metric(z['centered_mesh'],z['mesh_world'],z['root_world'],ep,lab,hidden,visible,row['metadata']['deployment'])
            m.update(status=rc['status'],seconds=rc.get('seconds',0));r['metrics']['B0' if name=='B0_train' else name]=m
        for rp in (OUT/'predictions'/ident).glob('*/receipt.json'):
            rc=json.loads(rp.read_text())
            if rc['configuration']['split']!=split:continue
            assert rc['complete'] and not rc['labels_read'] and rc['plan_sha256']==sha256_file(OUT/'plan.json')
            f=rp.parent/'motion.npz';assert sha256_file(f)==rc['prediction_sha256']
            with np.load(f,allow_pickle=False) as z:
                assert np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy())
                with np.load(legacy.result_path(row,'B0_train' if split=='train' else 'B0')/'motion.npz') as b:assert np.array_equal(z['root_world'],b['root_world'])
                m=metric(z['centered_mesh'],z['mesh_world'],z['root_world'],ep,lab,hidden,visible,row['metadata']['deployment'])
            m.update(status=rc['status'],seconds=rc['seconds'],configuration=rc['configuration']);r['metrics'][rp.parent.name]=m
        records.append(r)
    methods={}
    for name in sorted({name for r in records for name in r['metrics']}):
        groups=collections.defaultdict(list)
        for r in records:
            if name in r['metrics']:groups[r['source_group']].append(r['metrics'][name])
        fields=['hidden_pve_mm','visible_pve_mm','all_pve_mm','velocity_error_mm_s','boundary_velocity_error_mm_s','acceleration_error_mm_s2','seconds']
        methods[name]={'conditions':sum(map(len,groups.values())),'sources':len(groups),'fallbacks':sum(m['status']=='fallback' for ms in groups.values() for m in ms),'source_equal':{f:float(np.mean([np.mean([m[f] for m in ms if m[f] is not None]) for ms in groups.values() if any(m[f] is not None for m in ms)])) for f in fields}}
    write(OUT/'evaluation'/split/'records.json',records);write(OUT/'evaluation'/split/'summary.json',{'methods':methods,'formal_unseen_test':False,'split':split});return records,methods

def lock_rates():
    records,methods=evaluate('train');rates={};candidates={}
    for mode in ('uv','uv_pairs','delta'):
        values=[]
        for mult in (.3,1.,3.):
            names=[f'{mode}_sgd_b{s}_m{mult}_capsule' for s in BASIS_SEEDS]
            hidden=np.mean([methods[n]['source_equal']['hidden_pve_mm'] for n in names]);visible=np.mean([methods[n]['source_equal']['visible_pve_mm'] for n in names])-methods['B0']['source_equal']['visible_pve_mm'];values.append({'multiplier':mult,'hidden_pve_mm':float(hidden),'visible_increase_mm':float(visible)})
        feasible=[v for v in values if v['visible_increase_mm']<=.5];choice=min(feasible or values,key=lambda x:(x['hidden_pve_mm'],x['multiplier']));rates[mode]=choice['multiplier'];candidates[mode]=values
    write(OUT/'calibration/locked_rates.json',{'multipliers':rates,'train_only':True,'selection':'minimum train source-equal hidden PVE, visible increment <=0.5mm; if none feasible minimum PVE; ties lower LR','candidates':candidates,'plan_sha256':sha256_file(OUT/'plan.json')})

def summarize_development():
    records,methods=evaluate('development');paired={};locked=json.loads((OUT/'calibration/locked_rates.json').read_text())['multipliers'];promoted=[]
    for mode in ('uv','uv_pairs','delta'):
        for policy in ['sgd'] if mode=='uv' else ['sgd','clip']:
            names=[f'{mode}_{policy}_b{s}_m{locked[mode]}_capsule' for s in BASIS_SEEDS]
            c=compare(records,names,'M0');c['against_O2']=compare(records,names,'O2_time_budget')
            for f in ['velocity_error_mm_s','acceleration_error_mm_s2']:
                groups=collections.defaultdict(list)
                for r in records:
                    m=r['metrics']
                    if all(n in m for n in names):groups[r['source_group']].append(np.mean([m['M0'][f]-m[n][f] for n in names]))
                vals=np.array([np.mean(v) for v in groups.values()]);rng=np.random.default_rng(20261007);c[f+'_gain']=float(vals.mean());c[f+'_gain_ci95']=np.quantile(rng.choice(vals,(10000,len(vals))).mean(1),[.025,.975]).tolist()
            paired[f'{mode}_{policy}']=c
            if mode=='delta' and c['eligible']:promoted.append(f'{mode}_{policy}')
    delta=f'delta_sgd_b20261005_m{locked["delta"]}_capsule'
    for mode in ('zero_delta','shuffle_delta'):
        name=f'{mode}_sgd_b20261005_m{locked["delta"]}_capsule';paired[mode]=compare(records,[delta],name)
    write(OUT/'evaluation/development/paired.json',{'methods':paired,'promoted':promoted,'development_screening_only':True,'formal_training_started':False,'same_full50_gradient_chain':True,'rates_locked_before_development':True});print(json.dumps({'promoted':promoted,'paired':paired},indent=2))
