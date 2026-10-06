"""Offline gradient-direction ceilings, explicitly non-deployable."""
from pathlib import Path
import json,time
import torch
from .common import *
from .update import run
from motionttt.ttt.geometry import recovery_loss,InvalidObservationGeometry
from motionttt.ttt.engine import final_training_prediction
from motionttt.data.clip_dataset import load_motion_labels
from motionttt.observations.raster_occlusion import load_mask,points_in_raster
from motionttt.losses.observation_recovery import project_world

def worker(rank,workers):
    plan=load_plan();groups={}
    for r in plan['development']:groups.setdefault((r['job']['source_group'],r['job']['part']),[]).append(r)
    rows=[min(v,key=lambda r:order(r['job']['id'])) for _,v in sorted(groups.items())][rank::workers]
    labels=json.loads((OLD/'offline_labels.json').read_text());cal=json.loads((OUT/'calibration/summary.json').read_text());locked=json.loads((OUT/'calibration/locked_learning_rates.json').read_text())
    for row in rows:
        path=OUT/'offline_diagnostics'/(row['job']['id']+'.json')
        if path.exists():continue
        record={'id':row['job']['id'],'source_group':row['job']['source_group'],'deployable':False,'GT_used_for_diagnostic_updates':True,'not_formal_TTT_score':True,'variants':{}}
        if retained(row):record['status']='unavailable';write(path,record);continue
        ep,cache=original_inputs(row);label=labels[row['job']['row']['candidate_id']];assert sha256_file(label['labels'])==label['labels_sha256'];lab=load_motion_labels(label['labels'],ep.targets.frame_ids.cpu()).to('cuda');gt=lab.mesh_world-lab.root_world[:,None];uv,_,legal=project_world(lab.mesh_world,ep.targets);hidden=points_in_raster(uv,load_mask(Path(row['bank']).parent/'deployment.npz'))&legal&lab.label_valid&ep.targets.frame_valid[:,None]
        for kind in ['original','nested96','rank192','distributed','middle','ffn']:
            a=adapter(kind);w=a.initial_weight();lr=cal['variants'][kind+'_b20261005']['calibrated_lr'];lr=lr*locked['multipliers'][kind] if lr is not None else BASE_LR
            try:
                if not hidden.any():raise InvalidObservationGeometry('Empty hidden GT domain')
                self_loss,_=recovery_loss(a,cache,ep,w,'similarity',2);gs=torch.autograd.grad(self_loss,w)[0].detach()
                pred=final_training_prediction(a,cache['final'],w);outer=torch.linalg.vector_norm(pred.centered_mesh-gt,dim=-1)[hidden].mean();gh=torch.autograd.grad(outer,w)[0].detach();den=gs.norm()*gh.norm();cos=float((gs.flatten()@gh.flatten())/den) if den>0 else None
                weight=w;trace=[]
                for step in range(3):
                    generated=final_training_prediction(a,cache['final'],weight);loss=torch.linalg.vector_norm(generated.centered_mesh-gt,dim=-1)[hidden].mean();gradient=torch.autograd.grad(loss,weight)[0]
                    # Match each diagnostic GT step to the corresponding legal self-gradient norm.
                    sf,_=recovery_loss(a,cache,ep,weight,'similarity',2);sg=torch.autograd.grad(sf,weight)[0]
                    gradient=gradient*(sg.detach().norm()/gradient.detach().norm().clamp_min(1e-12));weight=(weight-lr*gradient).detach().requires_grad_(True);trace.append(float(loss.detach())*1000)
                final,_=a.generate(cache['final'],weight);baseline,_=a.generate(cache['final'],w)
                error=lambda p:float(torch.linalg.vector_norm(p.centered_mesh-gt,dim=-1)[hidden].mean()*1000)
                record['variants'][kind]={'status':'complete','self_gradient_norm':float(gs.norm()),'3D_gradient_norm':float(gh.norm()),'cosine':cos,'GT_direction_gain_mm':error(baseline)-error(final),'baseline_hidden_pve_mm':error(baseline),'trace_mm':trace,'lr':lr}
            except InvalidObservationGeometry as exc:record['variants'][kind]={'status':'fallback','reason':str(exc)}
            a.close()
        write(path,record);print('offline directions',row['job']['id'],flush=True)
