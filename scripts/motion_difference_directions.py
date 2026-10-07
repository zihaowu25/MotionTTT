"""Offline-only labels and full-chain direction audit, separate from inference."""
import json
from pathlib import Path
import numpy as np,torch
from motionttt.motion_evidence.runtime import OUT,plan,inputs,teacher
from motionttt.motion_evidence.losses import masks,LAG,target_output_rms
from motion_difference_controls_v2 import loss
from motionttt.expansion.common import adapter,OLD,write,sha256_file
from motionttt.data.clip_dataset import load_motion_labels
from motionttt.ttt.sampling import sample_support,decode_fixed_root
from motionttt.observations.raster_occlusion import load_mask,points_in_raster
from motionttt.losses.observation_recovery import project_world

def worker(rank,workers):
    p=plan();source=Path(__file__);phase=OUT/'offline_directions'/'phase.json'
    binding={'source_sha256':sha256_file(source),'control_source_sha256':sha256_file(source.with_name('motion_difference_controls_v2.py')),'plan_sha256':sha256_file(OUT/'plan.json'),'deployable':False,'GT_only_offline':True,'full_gradient_steps':50,'rows':[r['job']['id'] for r in p['offline_direction_cases']]}
    if phase.exists():assert json.loads(phase.read_text())==binding
    else:write(phase,binding)
    labels=json.loads((OLD/'offline_labels.json').read_text())
    for row in p['offline_direction_cases'][rank::workers]:
        destination=OUT/'offline_directions'/('case_'+row['job']['id']+'.json')
        if destination.exists():continue
        ep,cache=inputs(row);t,tsha=teacher(row);entry=labels[row['job']['row']['candidate_id']];assert sha256_file(entry['labels'])==entry['labels_sha256'];lab=load_motion_labels(entry['labels'],ep.targets.frame_ids.cpu()).to('cuda');gt=lab.mesh_world-lab.root_world[:,None]
        valid=lab.label_valid&ep.targets.frame_valid[:,None];uv,_,legal=project_world(lab.mesh_world,ep.targets);hidden=points_in_raster(uv,load_mask(Path(row['bank']).parent/'deployment.npz'))&valid&legal
        a=adapter();w=a.initial_weight();grads={};record={'id':row['job']['id'],'source_group':row['job']['source_group'],'deployable':False,'GT_only_offline':True,'same_full50_chain':True,'teacher_sha256':tsha,'labels_sha256':entry['labels_sha256'],'gradients':{},'teacher_error':[]}
        for mode in ('uv','uv_pairs','delta','zero_delta','shuffle_delta'):
            try:
                value,_=loss(a,cache,ep,w,t,mode);grads[mode]=torch.autograd.grad(value,w)[0].detach()
            except ValueError as e:record['gradients'][mode]={'unavailable':str(e)}
        cal=json.loads((OUT/'calibration/summary.json').read_text())['variants'];locked=json.loads((OUT/'calibration/locked_rates.json').read_text())['multipliers'];record['actual_single_step_output_rms_mm']={}
        for mode in ('uv','uv_pairs','delta','zero_delta','shuffle_delta'):
            if mode in grads:
                key=mode if mode in ('uv','uv_pairs','delta') else 'delta';lr=cal[key+'_b20261005']['calibrated_lr']
                record['actual_single_step_output_rms_mm'][mode]={'calibrated':target_output_rms(a,cache,ep,-lr*grads[mode]),'locked':target_output_rms(a,cache,ep,-lr*locked[key]*grads[mode])}
        for mode in ('delta','pose'):
            values=[]
            for i,support in enumerate(ep.support):
                orig,pairs,ends=masks(ep,support);cc=cache[f'support_{i}'];pred=decode_fixed_root(a,cc,sample_support(a,[cc],w)[0]);domain=(pairs&valid[:-LAG]&valid[LAG:]) if mode=='delta' else (ends&valid)
                residual=((pred.centered_mesh[LAG:]-pred.centered_mesh[:-LAG])-(gt[LAG:]-gt[:-LAG])) if mode=='delta' else (pred.centered_mesh-gt)
                if domain.any():values.append((torch.sqrt(residual.square().sum(-1)+1e-6)-.001)[domain].mean())
                if mode=='delta' and domain.any():
                    err=(t[LAG:]-t[:-LAG])-(gt[LAG:]-gt[:-LAG]);record['teacher_error'].append({'support':i,'pairs':int(domain.sum()),'delta_error_mm':float(err.norm(dim=-1)[domain].mean()*1000),'zero_motion_error_mm':float((gt[LAG:]-gt[:-LAG]).norm(dim=-1)[domain].mean()*1000)})
            if values:grads['accurate_support_'+mode]=torch.autograd.grad(torch.stack(values).mean(),w)[0].detach()
        pred=decode_fixed_root(a,cache['final'],sample_support(a,[cache['final']],w)[0]);pose=(torch.sqrt((pred.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[hidden].mean();grads['hidden_pose']=torch.autograd.grad(pose,w)[0].detach()
        pred=decode_fixed_root(a,cache['final'],sample_support(a,[cache['final']],w)[0]);dt=(ep.targets.timestamps[1:]-ep.targets.timestamps[:-1]).to(pred.centered_mesh.dtype);v=(pred.centered_mesh[1:]-pred.centered_mesh[:-1]-(gt[1:]-gt[:-1]))/dt[:,None,None];vm=valid[1:]&valid[:-1]&(hidden[1:]|hidden[:-1]);vloss=(torch.sqrt(v.square().sum(-1)+1e-6)-.001)[vm].mean();grads['hidden_velocity']=torch.autograd.grad(vloss,w)[0].detach()
        for name,g in grads.items():
            record['gradients'][name]={'norm':float(g.norm())}
            for ref in ('hidden_pose','hidden_velocity'):
                h=grads[ref];den=g.norm()*h.norm();record['gradients'][name]['cosine_'+ref]=float((g.flatten()@h.flatten())/den) if den>0 else None
        write(destination,record);a.close();print('directions',row['job']['id'],flush=True)

def summarize():
    files=list((OUT/'offline_directions').glob('case_*.json'));records=[json.loads(f.read_text()) for f in files];summary={'conditions':len(records),'sources':len(set(r['source_group'] for r in records)),'GT_only_offline':True,'full_gradient_steps':50,'modes':{}}
    for mode in ('uv','uv_pairs','delta','zero_delta','shuffle_delta','accurate_support_delta','accurate_support_pose'):
        item={}
        for ref in ('hidden_pose','hidden_velocity'):
            values=[r['gradients'][mode]['cosine_'+ref] for r in records if mode in r['gradients'] and r['gradients'][mode].get('cosine_'+ref) is not None]
            item[ref]={'n':len(values),'mean':float(np.mean(values)) if values else None,'median':float(np.median(values)) if values else None,'negative_count':sum(v<0 for v in values)}
        summary['modes'][mode]=item
    write(OUT/'offline_directions/summary.json',summary);print(json.dumps(summary,indent=2))
