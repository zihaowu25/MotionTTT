"""Paired native GEM static-joint/IK readout, after sealed label-free generation."""
import json,time
import numpy as np
import torch
from .runtime import OUT,config,rows,load_episode,precision,write,sha,verify_seal
from .inference import forbid_labels
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.backbones.base import tensor_tree
from motionttt.ttt.episodic import AdaptationFailure


def run(name,debug=False,ident=None):
    precision()
    if not debug:verify_seal()
    adapter=GEMAdapter(config());base=OUT/('debug/predictions' if debug else 'predictions')
    selected=rows('development')
    if ident:selected=[r for r in selected if r['job']['id']==ident]
    def native_readout(row,source,episode):
        receipt=json.loads((base/source/row['job']['id']/'receipt.json').read_text())
        file=base/source/row['job']['id']/'body.npz'
        if sha(file)!=receipt['prediction_sha256']:raise ValueError('Raw prediction changed')
        with np.load(file,allow_pickle=False) as z:
            raw={k:torch.from_numpy(z['raw_'+k].copy()).cuda() for k in ['pred_x','pred_cam','static_conf_logits']}
        original=adapter.network.forward
        adapter.network.forward=lambda *args,**kwargs:raw
        try:
            with torch.no_grad():
                outputs=adapter.model.pipeline.forward(tensor_tree(episode['final']['batch'],'cuda'),
                    train=False,postproc=True,static_cam=False,test_mode='test')
        finally:adapter.network.forward=original
        p={k:v[0] for k,v in outputs['pred_body_params_incam'].items()}
        rest=adapter.lite.get_skeleton(p['betas'])[:,0]
        p['transl']=episode['final']['root_camera'].cuda()-rest
        if not all(torch.isfinite(v).all() for v in p.values()):raise AdaptationFailure('Native IK produced nonfinite parameters')
        T=episode['final']['T_camera_from_world'].cuda()
        root=torch.einsum('tnc,tcd->tnd',episode['final']['root_camera'].cuda()[:,None]-T[:,None,:3,3],T[:,:3,:3])[:,0]
        return p,root
    with forbid_labels():
        for row in selected:
            ident=row['job']['id'];start=time.monotonic();ep,inp=load_episode(row)
            source=base/name/ident/'receipt.json';raw_receipt=json.loads(source.read_text())
            destination=base/(name+'_pp')/ident;receipt=destination/'receipt.json'
            binding=dict(raw_receipt_sha256=sha(source),native_ik=True,frozen_root=True,
                seal_sha256=None if debug else sha(OUT/'protocol/seal.json'))
            if receipt.exists():
                if json.loads(receipt.read_text())['binding']!=binding:raise ValueError('Native IK resume differs')
                continue
            common=dict(id=ident,source=row['job']['source_group'],job=row['job'],binding=binding,
                labels_read=False,complete=True,native_ik=True)
            if raw_receipt['status'] in ['input_failure','numerical_failure']:
                write(receipt,dict(**common,status=raw_receipt['status'],reason=raw_receipt.get('reason')));continue
            reason=None
            try:parameters,root=native_readout(row,name,ep)
            except AdaptationFailure as exc:
                reason=str(exc);parameters,root=native_readout(row,'g0',ep)
            values={k:v.detach().cpu().numpy() for k,v in parameters.items()}
            with torch.no_grad():
                _,joints=adapter.lite(**parameters)
                hom=torch.einsum('tij,tnj->tni',ep['final']['K'].cuda(),joints)
                values['projected_uv']=(hom[...,:2]/hom[...,2:]).cpu().numpy()
            values.update(root_world=root.cpu().numpy(),frame_ids=ep['frame_ids'].numpy(),timestamps=ep['timestamps'].numpy())
            destination.mkdir(parents=True,exist_ok=True);file=destination/'body.npz';tmp=file.with_suffix('.partial')
            with tmp.open('wb') as stream:np.savez_compressed(stream,**values)
            tmp.replace(file)
            write(receipt,dict(**common,status='fallback' if reason or raw_receipt['status']=='fallback' else 'ready',
                prediction_sha256=sha(file),fallback_reason=reason or raw_receipt.get('fallback_reason'),
                seconds=raw_receipt['seconds']+time.monotonic()-start,readout_seconds=time.monotonic()-start,
                peak_gib=max(raw_receipt['peak_gib'],torch.cuda.max_memory_allocated()/1024**3),root_exact=True))
            print('native IK',name,ident,flush=True)
    adapter.close()
