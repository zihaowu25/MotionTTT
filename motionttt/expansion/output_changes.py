"""Append-only deployment-output telemetry from sealed predictions, without GT.
Each existing receipt already stores step-wise loss, gradient and weight norms.
Here output change is the declared final output versus fresh same-precision B0.
"""
import json,numpy as np
from .common import *

def worker(rank=0,workers=8):
    p=load_plan();rows=p['train_diagnostic']+p['development']
    for row in rows[rank::workers]:
        ident=row['job']['id'];directory=OUT/'predictions'/ident;refname='B0_train' if row in p['train_diagnostic'] else 'B0';ref=directory/refname/'motion.npz';receipts=sorted(directory.glob('*/receipt.json'))
        if retained(row) or not ref.exists():
            write(OUT/'output_telemetry'/ident/'unavailable.json',{'reason':row.get('reason','No baseline output'),'no_labels_loaded':True});continue
        rref=json.loads(ref.with_name('receipt.json').read_text());assert sha256_file(ref)==rref['prediction_sha256']
        with np.load(ref,allow_pickle=False) as z:base=z['centered_mesh'];root=z['root_world'];frames=z['frame_ids']
        ep,_=original_inputs(row,'cpu');valid=ep.targets.frame_valid.numpy();observed=ep.O.numpy()&valid[:,None];unobserved=(~ep.O.numpy())&valid[:,None]
        for receiptpath in receipts:
            receipt=json.loads(receiptpath.read_text());destination=OUT/'output_telemetry'/ident/(receiptpath.parent.name+'.json')
            if destination.exists():
                old=json.loads(destination.read_text());assert old['receipt_sha256']==sha256_file(receiptpath) and old['module_sha256']==sha256_file(Path(__file__));continue
            path=receiptpath.parent/'motion.npz'
            if not path.exists():write(destination,{'status':'unavailable','reason':receipt.get('reason'),'receipt_sha256':sha256_file(receiptpath),'module_sha256':sha256_file(Path(__file__)),'no_labels_loaded':True});continue
            assert receipt['complete'] and not receipt['labels_read'];assert sha256_file(path)==receipt['prediction_sha256']
            with np.load(path,allow_pickle=False) as z:
                assert np.array_equal(z['frame_ids'],frames);root_equal=np.array_equal(z['root_world'],root);delta=z['centered_mesh']-base
            assert root_equal
            rms=lambda mask:float(np.sqrt(np.mean(delta[mask]**2))*1000) if mask.any() else None
            norms=np.linalg.norm(delta,axis=-1)*1000
            write(destination,{'id':ident,'variant':receiptpath.parent.name,'status':receipt['status'],'receipt_sha256':sha256_file(receiptpath),'prediction_sha256':receipt['prediction_sha256'],'configuration_sha256':receipt.get('configuration_sha256',digest(receipt.get('configuration',{}))),'reference_prediction_sha256':rref['prediction_sha256'],'module_sha256':sha256_file(Path(__file__)),'plan_sha256':sha256_file(OUT/'plan.json'),'steps':receipt.get('trace',[]),'declared_final_output_change':{'coordinate_rms_all_mm':rms(np.broadcast_to(valid[:,None],observed.shape)),'coordinate_rms_observed_mm':rms(observed),'coordinate_rms_unobserved_proxy_mm':rms(unobserved),'all_point_mean_displacement_mm':float(norms[valid].mean()) if valid.any() else None,'all_point_max_displacement_mm':float(norms[valid].max()) if valid.any() else None},'root_exactly_unchanged':root_equal,'no_labels_loaded':True,'scope':'final full-50 generation output; unobserved proxy is not GT hidden domain; complete step-wise mesh changes are separately measured on preselected trace diagnostics'})
        print('output telemetry',ident,flush=True)

def summarize():
    files=list((OUT/'output_telemetry').glob('*/*.json'));write(OUT/'output_telemetry/manifest.json',{'files':[{'path':str(p),'sha256':sha256_file(p)} for p in files],'module_sha256':sha256_file(Path(__file__)),'labels_loaded':False,'binding':'sealed receipt, prediction, reference, configuration and plan','all_per_step_outputs_claimed':False});return len(files)
