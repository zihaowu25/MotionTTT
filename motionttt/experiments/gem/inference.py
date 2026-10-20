"""Deployment-only inference; no import of the offline label module."""
import builtins,io,json,time,os
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from .runtime import OUT,config,rows,load_episode,precision,write,sha,verify_seal
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.ttt.episodic import adapt_episode,AdaptationFailure


@contextmanager
def forbid_labels():
    original_open,original_io=builtins.open,io.open
    def guard(delegate):
        def opened(path,*args,**kwargs):
            if isinstance(path,(str,os.PathLike)):
                text=str(path)
                if any(part in text for part in ['/labels/','/full_labels/']) or Path(text).name.startswith('offline_labels'):
                    raise PermissionError('Labels are prohibited in deployment inference')
            return delegate(path,*args,**kwargs)
        return opened
    builtins.open=guard(original_open);io.open=guard(original_io)
    try:yield
    finally:builtins.open,io.open=original_open,original_io


def basis_checkpoint(adapter,model):
    model=model.replace('other_','')
    if model.startswith('meta') or model.startswith('zero'):
        seed=int(model.replace('meta','').replace('zero',''))
        path=OUT/'training'/f'seed{seed}'/'final.pt'
        receipt=json.loads(path.with_suffix('.complete.json').read_text())
        if not receipt['final'] or receipt['effective_updates']!=1024 or sha(path)!=receipt['sha256']:
            raise ValueError('Final meta checkpoint is incomplete')
        state=torch.load(path,map_location='cpu',weights_only=False)
        adapter.basis=state['basis'].cuda()
        return receipt['sha256']
    return None


def infer(model='fixed',steps=3,rank=0,workers=1,limit=None,ident=None,debug=False):
    precision()
    if not debug:verify_seal()
    cfg=json.loads((OUT/'protocol/online.json').read_text())
    cfg['inner_steps']=steps
    if model=='direct':cfg['loss_mode']='full2d';cfg['inner_lr']=cfg['direct_inner_lr']
    acfg=config()
    if model in ['q100','q200']:acfg['sampling_steps']=int(model[1:])
    adapter=GEMAdapter(acfg);checkpoint=basis_checkpoint(adapter,model)
    name=model if model in ['g0','q100','q200'] or model.startswith('zero') else f'{model}_k{steps}'
    destination=OUT/('debug/predictions' if debug else 'predictions')/name
    selected=rows('development')
    if ident:selected=[r for r in rows() if r['job']['id']==ident]
    if limit is not None:selected=selected[:limit]
    binding=dict(config=cfg,model=model,checkpoint_sha256=checkpoint,
                 seal_sha256=None if debug else sha(OUT/'protocol/seal.json'),backbone=acfg)
    with forbid_labels():
        for row in selected[rank::workers]:
            folder=destination/row['job']['id'];receipt=folder/'receipt.json'
            if receipt.exists():
                if json.loads(receipt.read_text())['binding']!=binding:raise ValueError('Prediction resume binding mismatch')
                continue
            start=time.monotonic();episode,inp=load_episode(row);trace=[];failure=None
            common=dict(id=row['job']['id'],source=row['job']['source_group'],job=row['job'],
                        binding=binding,input_receipt_sha256=sha(OUT/'inputs'/row['job']['id']/'receipt.json'),labels_read=False)
            if episode is None:
                write(receipt,dict(**common,status='input_failure',reason=inp['reason'],complete=True));continue
            is_zero=model in ['g0','q100','q200'] or model.startswith('zero')
            torch.cuda.reset_peak_memory_stats()
            support_id=row['job']['id'];support_episode=episode
            if model.startswith('other_'):
                from .runtime import digest
                candidates=[r for r in rows('development') if r['job']['source_group']!=row['job']['source_group'] and
                    r['job']['row']['candidate_id']!=row['job']['row']['candidate_id']]
                candidates.sort(key=lambda r:(r['job']['part']!=row['job']['part'],digest([row['job']['id'],r['job']['id']])))
                support_episode=None
                for donor in candidates:
                    candidate,donor_receipt=load_episode(donor)
                    if candidate is not None and candidate['supports']:
                        support_episode=candidate;support_id=donor['job']['id'];break
                if support_episode is None:support_episode=dict(episode,supports=[],fallback_reason='No other-video support')
            common['support_id']=support_id
            common['support_input_receipt_sha256']=sha(OUT/'inputs'/support_id/'receipt.json')
            try:
                if is_zero:weight=adapter.initial_weight() if model.startswith('zero') else None
                else:weight,trace=adapt_episode(adapter,support_episode,cfg)
                with torch.no_grad():pred=adapter.reconstruct(episode['final'],weight)
                if not all(torch.isfinite(v).all() for v in pred['parameters'].values()):
                    raise AdaptationFailure('Nonfinite final body parameters')
            except AdaptationFailure as exc:
                failure=str(exc)
                with torch.no_grad():pred=adapter.reconstruct(episode['final'],None)
            if not all(torch.isfinite(v).all() for v in pred['parameters'].values()):
                write(receipt,dict(**common,status='numerical_failure',reason='Frozen fallback is nonfinite',complete=True,
                    seconds=time.monotonic()-start,trace=trace));continue
            role=episode['final'];transform=role['T_camera_from_world'].cuda()
            root=torch.einsum('tnc,tcd->tnd',role['root_camera'].cuda()[:,None]-transform[:,None,:3,3],transform[:,:3,:3])[:,0]
            if not torch.equal(pred['root_world'],root):
                raise AssertionError('Frozen translation was modified')
            arrays={key:value.detach().cpu().numpy() for key,value in pred['parameters'].items()}
            # Preserve the small native outputs so optional native IK can be
            # applied equally to all methods without resampling or loading GT.
            for key in ['pred_x','pred_cam','static_conf_logits']:
                if isinstance(pred['raw'].get(key),torch.Tensor):
                    arrays['raw_'+key]=pred['raw'][key].detach().cpu().numpy()
            arrays.update(root_world=pred['root_world'].cpu().numpy(),joints_world=pred['joints_world'].cpu().numpy(),
                          projected_uv=pred['uv'].cpu().numpy(),
                          frame_ids=episode['frame_ids'].numpy(),timestamps=episode['timestamps'].numpy())
            folder.mkdir(parents=True,exist_ok=True);path=folder/'body.npz';tmp=folder/'body.partial'
            with tmp.open('wb') as stream:np.savez_compressed(stream,**arrays)
            tmp.replace(path)
            write(receipt,dict(**common,status='fallback' if failure else 'ready',complete=True,
                fallback_reason=failure,prediction_sha256=sha(path),trace=trace,
                seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/1024**3,root_exact=True))
            print('inferred',name,row['job']['id'],'fallback' if failure else 'ready',flush=True)
    adapter.close()
