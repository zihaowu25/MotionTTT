"""Offline GT direction diagnosis with the actual deployed step budgets fixed.
This is never imported by deployment inference and never feeds method selection.
"""
import json,time,torch,numpy as np
from .common import *
from motionttt.ttt.engine import final_training_prediction
from motionttt.data.clip_dataset import load_motion_labels
from motionttt.observations.raster_occlusion import load_mask,points_in_raster
from motionttt.losses.observation_recovery import project_world
DIAG=OUT/'strict_budget_diagnostics_v2'

def worker(rank=0,workers=4):
    p=load_plan();groups={}
    for row in p['development']:groups.setdefault((row['job']['source_group'],row['job']['part']),[]).append(row)
    rows=[min(v,key=lambda r:order(r['job']['id'])) for _,v in sorted(groups.items())][rank::workers];labels=json.loads((OLD/'offline_labels.json').read_text());rates=json.loads((OUT/'calibration/locked_learning_rates.json').read_text())['multipliers']
    for row in rows:
        path=DIAG/'cases'/(row['job']['id']+'.json')
        if path.exists():
            old=json.loads(path.read_text());migration=json.loads((DIAG/'migration.json').read_text());assert old['module_sha256'] in [sha256_file(Path(__file__)),migration['version1_module_sha256']];assert old['module_sha256']==sha256_file(Path(__file__)) or sha256_file(path)==migration['copied_case_sha256'][path.name];continue
        record={'id':row['job']['id'],'source_group':row['job']['source_group'],'deployable':False,'GT_used_for_diagnostic_updates':True,'not_mathematical_upper_bound':True,'module_sha256':sha256_file(Path(__file__)),'plan_sha256':sha256_file(OUT/'plan.json'),'variants':{}}
        if retained(row):record['status']='unavailable';write(path,record);continue
        ep,cache=original_inputs(row);item=labels[row['job']['row']['candidate_id']];assert sha256_file(item['labels'])==item['labels_sha256'];lab=load_motion_labels(item['labels'],ep.targets.frame_ids.cpu()).to('cuda');gt=lab.mesh_world-lab.root_world[:,None];uv,_,legal=project_world(lab.mesh_world,ep.targets);hidden=points_in_raster(uv,load_mask(Path(row['bank']).parent/'deployment.npz'))&legal&lab.label_valid&ep.targets.frame_valid[:,None];record['offline_label_sha256']=item['labels_sha256']
        if not hidden.any():record['status']='unavailable';record['reason']='Empty hidden GT domain';write(path,record);continue
        for kind,multiplier in rates.items():
            name=f'E2_{kind}_b20261005_lr{multiplier}';receiptpath=result_path(row,name)/'receipt.json';receipt=json.loads(receiptpath.read_text());trace=receipt.get('trace',[])
            if receipt['status']!='complete' or len(trace)!=3:
                record['variants'][kind]={'status':'unavailable','reason':'Actual self trajectory did not complete three steps','self_receipt_sha256':sha256_file(receiptpath)};continue
            budgets=[float(t['gradient_norm'])*float(t.get('gradient_scale',1)) for t in trace];lr=receipt['configuration']['lr'];a=adapter(kind);w=a.initial_weight();base,_=a.generate(cache['final'],w);weight=w;steps=[];failure=None
            error=lambda pred:float(torch.linalg.vector_norm(pred.centered_mesh-gt,dim=-1)[hidden].mean().detach()*1000)
            baseline=error(base)
            for step,budget in enumerate(budgets,1):
                pred=final_training_prediction(a,cache['final'],weight);loss=torch.linalg.vector_norm(pred.centered_mesh-gt,dim=-1)[hidden].mean();g=torch.autograd.grad(loss,weight)[0];norm=g.detach().norm()
                if not torch.isfinite(g).all() or not torch.isfinite(norm) or norm<=0:
                    failure={'reason':'Nonfinite or zero offline GT gradient','failed_step':step};break
                scaled=g*(budget/norm);weight=(weight-lr*scaled).detach().requires_grad_(True);detail={'step':step,'actual_self_gradient_budget':budget,'actual_GT_gradient_norm':float(scaled.detach().norm()),'step_weight_change_norm':float(lr*scaled.detach().norm()),'weight_norm':float(weight.detach().norm()),'replay_hidden_loss_before_step_mm':float(loss.detach())*1000}
                if step in (1,3):
                    output,_=a.generate(cache['final'],weight)
                    if not torch.isfinite(output.mesh_world).all():failure={'reason':'Nonfinite offline generated mesh','failed_step':step};break
                    assert torch.equal(output.root_world,base.root_world);detail['full_50_hidden_pve_mm']=error(output);detail['full_50_gain_vs_B0_mm']=baseline-detail['full_50_hidden_pve_mm'];detail['observed_output_rms_mm']=float(torch.sqrt((output.centered_mesh-base.centered_mesh)[ep.O].square().mean()).detach()*1000) if ep.O.any() else None
                steps.append(detail)
            if failure is not None:
                record['variants'][kind]={'status':'numerical_failure',**failure,'steps':steps,'lr':lr,'self_receipt_sha256':sha256_file(receiptpath),'not_counted_as_deployable_failure':True};a.close();continue
            with np.load(result_path(row,name)/'motion.npz',allow_pickle=False) as z:actual_self=float(np.linalg.norm(z['centered_mesh']-gt.detach().cpu().numpy(),axis=-1)[hidden.detach().cpu().numpy()].mean()*1000)
            record['variants'][kind]={'status':'complete','baseline_hidden_pve_mm':baseline,'strict_GT_direction_gain_mm':steps[-1]['full_50_gain_vs_B0_mm'],'actual_self_gain_mm':baseline-actual_self,'steps':steps,'lr':lr,'self_receipt_sha256':sha256_file(receiptpath),'self_prediction_sha256':receipt['prediction_sha256'],'norm_budget_definition':'actual deployed E2 self-gradient norm at each of its three recorded steps, fixed before GT update; no self loss evaluated on GT trajectory'};a.close()
        write(path,record);print('strict direction',record['id'],flush=True)

def summarize():
    records=[json.loads(p.read_text()) for p in (DIAG/'cases').glob('*.json')];summary={}
    for kind in json.loads((OUT/'calibration/locked_learning_rates.json').read_text())['multipliers']:
        groups={};values=[]
        for row in records:
            v=row['variants'].get(kind,{})
            if v.get('status')!='complete':continue
            groups.setdefault(row['source_group'],[]).append(v);values.append(v)
        if not values:continue
        equal=lambda key:float(np.mean([np.mean([v[key] for v in group]) for group in groups.values()]))
        gains=np.array([np.mean([v['strict_GT_direction_gain_mm']-v['actual_self_gain_mm'] for v in group]) for group in groups.values()]);rng=np.random.default_rng(20261007)
        summary[kind]={'conditions':len(values),'sources':len(groups),'numerical_failures':sum(r['variants'].get(kind,{}).get('status')=='numerical_failure' for r in records),'unavailable':sum(r['variants'].get(kind,{}).get('status')=='unavailable' for r in records),'strict_GT_gain_mm':equal('strict_GT_direction_gain_mm'),'actual_self_gain_mm':equal('actual_self_gain_mm'),'strict_minus_self_gain_mm':float(gains.mean()),'strict_minus_self_source_ci95_mm':np.quantile(rng.choice(gains,(10000,len(gains))).mean(1),[.025,.975]).tolist(),'maximum_gradient_norm_budget_relative_error':max(abs(s['actual_GT_gradient_norm']-s['actual_self_gradient_budget'])/max(s['actual_self_gradient_budget'],1e-12) for v in values for s in v['steps'])}
    write(DIAG/'summary.json',{'variants':summary,'records':len(records),'GT_used_for_diagnostic_updates':True,'deployable':False,'all_step_budgets_fixed_to_actual_self_trajectory':True,'primary_gates_changed':False,'not_mathematical_upper_bound':True,'module_sha256':sha256_file(Path(__file__)),'producer_module_sha256':sorted({r['module_sha256'] for r in records}),'migration_sha256':sha256_file(DIAG/'migration.json')});return summary
