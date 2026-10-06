"""Integrity audit and per-result deployment/support/source/weight binding index."""
import json,time
from pathlib import Path
import numpy as np
from .common import *

def verify():
    p=load_plan();rows={r['job']['id']:r for r in p['train_diagnostic']+p['development']};binding=json.loads((OUT/'backbone_binding.json').read_text())
    for v in binding['provider']['resources'].values():assert sha256_file(v['path'])==v['sha256']
    result=[];failures=[]
    for directory in sorted((OUT/'predictions').glob('*/*')):
        if not (directory/'receipt.json').exists():continue
        receipt=json.loads((directory/'receipt.json').read_text());row=rows[directory.parent.name]
        assert receipt['complete'] and not receipt['labels_read'] and receipt['plan_sha256']==sha256_file(OUT/'plan.json')
        assert digest(receipt['configuration'])==receipt['configuration_sha256']
        entry={'condition_id':directory.parent.name,'variant':directory.name,'status':receipt['status'],'receipt_sha256':sha256_file(directory/'receipt.json'),'configuration_sha256':receipt['configuration_sha256'],'deployment_bank_sha256':row.get('bank_sha256'),'deployment_cache_sha256':row.get('cache_sha256'),'core_source_plan_sha256':sha256_file(OUT/'plan.json'),'model_binding_sha256':sha256_file(OUT/'backbone_binding.json'),'support_receipt_sha256':receipt.get('support_receipt_sha256'),'prediction_sha256':receipt.get('prediction_sha256')}
        if receipt.get('prediction_sha256'):
            assert sha256_file(directory/'motion.npz')==receipt['prediction_sha256']
            with np.load(directory/'motion.npz',allow_pickle=False) as z:
                for name in ('centered_mesh','mesh_world','root_world'):assert np.isfinite(z[name]).all()
                reference=directory.parent/('B0_train' if row['job']['split']=='train' else 'B0')/'motion.npz'
                if reference.exists():
                    with np.load(reference,allow_pickle=False) as b:assert np.array_equal(z['root_world'],b['root_world']) and np.array_equal(z['frame_ids'],b['frame_ids'])
        else:
            assert receipt['status']=='unavailable' and row['status']=='input_failure'
        result.append(entry)
    for row in rows.values():
        if retained(row):continue
        assert sha256_file(row['bank'])==row['bank_sha256'] and sha256_file(row['cache'])==row['cache_sha256']
    write(OUT/'audit/result_bindings.json',{'observed_at_unix':time.time(),'records':result,'scope':'currently sealed predictions; completion determined by stage gates, not this audit','passes':True,'results':len(result),'root_and_frame_identity':True,'finite_values':True,'core_plan_sha256':sha256_file(OUT/'plan.json')})
    return len(result)
