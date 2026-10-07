"""Final result integrity audit; rejects missing or mismatched predictions."""
import json,collections
from pathlib import Path
import numpy as np
from motionttt.motion_evidence.runtime import OUT,plan,configs,variant
from motionttt.expansion.common import write,sha256_file,retained
from motionttt.expansion import common as legacy

def audit():
    p=plan();status=collections.Counter();bindings=[]
    for stage,rows in [('train',p['train_diagnostic']),('development',p['development']),('geometry',p['geometry_cases']['development'])]:
        for row in rows:
            for cfg in configs(stage):
                f=OUT/'predictions'/row['job']['id']/variant(cfg)/'receipt.json';r=json.loads(f.read_text());assert r['complete'] and not r['labels_read'] and r['plan_sha256']==sha256_file(OUT/'plan.json');assert r['configuration']['split']==stage
                status[stage+':'+r['status']]+=1;bindings.append({'receipt':str(f),'sha256':sha256_file(f)})
                if retained(row):assert r['status']=='unavailable' and r['prediction_sha256'] is None;continue
                motion=f.parent/'motion.npz';assert sha256_file(motion)==r['prediction_sha256'];base=legacy.result_path(row,'B0_train' if stage=='train' else 'B0')/'motion.npz'
                with np.load(motion,allow_pickle=False) as z,np.load(base,allow_pickle=False) as b:
                    for field in ('centered_mesh','mesh_world','root_world'):assert np.isfinite(z[field]).all()
                    assert np.array_equal(z['root_world'],b['root_world']) and np.array_equal(z['frame_ids'],b['frame_ids'])
    # Separate observed-only replacement; preserve quarantined historical controls.
    for row in p['development']:
        f=OUT/'predictions'/row['job']['id']/'shuffle_observed_v2_sgd_b20261005_m0.3_capsule'/'receipt.json'
        r=json.loads(f.read_text());assert r['complete'] and not r['labels_read'] and r['plan_sha256']==sha256_file(OUT/'plan.json')
        motion=f.parent/'motion.npz';assert sha256_file(motion)==r['prediction_sha256']
        with np.load(motion,allow_pickle=False) as z,np.load(legacy.result_path(row,'B0')/'motion.npz',allow_pickle=False) as b:
            assert np.isfinite(z['centered_mesh']).all() and np.isfinite(z['mesh_world']).all()
            assert np.array_equal(z['root_world'],b['root_world']) and np.array_equal(z['frame_ids'],b['frame_ids'])
        status['development_controls_v2:'+r['status']]+=1;bindings.append({'receipt':str(f),'sha256':sha256_file(f)})
    review=json.loads((OUT/'geometry_visual_review.json').read_text());assert review['actual_image_inspection'] and review['approved'] and review['plan_sha256']==sha256_file(OUT/'plan.json')
    for s in review['sheets']:assert sha256_file(s['path'])==s['sha256']
    write(OUT/'integrity_review.json',{'passed':True,'quarantined_original_shuffle_records':112,'scientific_conclusions_exclude_original_shuffle':True,'counts':dict(status),'prediction_receipts':bindings,'labels_used_online':False,'root_identity':True,'source_sha256':sha256_file(Path(__file__)),'plan_sha256':sha256_file(OUT/'plan.json'),'continuous_video_inspection_complete':False})
