"""Evaluation v2: ignore separately sealed historical reference links in result scans."""
import json,collections
import numpy as np,torch
from motionttt.motion_evidence.runtime import OUT,plan,inputs,variant,configs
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
            if rc.get('plan_sha256')!=sha256_file(OUT/'plan.json') or rc.get('configuration',{}).get('split')!=split:continue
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

if __name__=='__main__':
    import time
    evaluate('geometry')
    path=OUT/'geometry_status.json';old=json.loads(path.read_text());write(OUT/'geometry_status_failed01.json',old);old.update(complete=True,stage='geometry_numeric_complete',evaluation_version=2,evaluation_source_sha256=sha256_file(Path(__file__)),original_evaluator_sha256=sha256_file(Path(__file__).parents[1]/'motionttt/motion_evidence/offline.py'),updated_unix=time.time());old.pop('error',None);write(path,old)
