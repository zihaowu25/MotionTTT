"""Label-free representative per-matrix gradients and every-step output changes."""
import json,dataclasses
import torch,numpy as np
from .common import *
from .cost_profile import cases
from .update import run,rms,support_rms
from motionttt.ttt.geometry import recovery_loss

def worker(rank=0,workers=8):
    cal=json.loads((OUT/'calibration/summary.json').read_text());rates=json.loads((OUT/'calibration/locked_learning_rates.json').read_text())['multipliers']
    configs=[{'variant':f'E2_{k}_b20261005_lr{rates[k]}','kind':k,'lr':cal['variants'][k+'_b20261005']['calibrated_lr']*rates[k],'support':'original'} for k in rates]
    configs.extend([{'variant':'M0','kind':'original','lr':BASE_LR,'support':'original'},{'variant':'E1_observed_v2_same_matched_near_s11','kind':'original','lr':BASE_LR,'support':'observed'}])
    for row in cases()[rank::workers]:
        if retained(row):continue
        for cfg in configs:
            path=OUT/'trace_diagnostics'/row['job']['id']/(cfg['variant']+'.json')
            if path.exists():continue
            ep,cache=original_inputs(row)
            if cfg['support']=='observed':
                fresh,cc,_=support_inputs(row,'same_matched_near',11,'observed_v2')
                if fresh is None:ep=dataclasses.replace(ep,support=[])
                else:ep,cache=fresh,cc
            a=adapter(cfg['kind']);matrix=[];original_grad=torch.autograd.grad
            def record_grad(outputs,inputs,*args,**kwargs):
                result=original_grad(outputs,inputs,*args,**kwargs)
                if isinstance(inputs,torch.Tensor) and tuple(inputs.shape)==(512,a.total_rank):
                    parts=[]
                    for spec in a.layer_specs:
                        offset=spec['offset'];n=spec['rank'];g=result[0][:,offset:offset+n]
                        entry={'layer':spec['layer'],'rank':n,'gradient_norm':float(g.detach().norm()),'step_parameter_delta_norm':float(g.detach().norm())*cfg['lr'],'previous_weight_norm':float(inputs[:,offset:offset+n].detach().norm())}
                        if spec['native_ffn']:
                            block=a.process.model.model.transformer_blocks[spec['layer']].feedforward.block[-1];delta=(-cfg['lr']*g.detach())@a.bases[0].T
                            entry['delta_relative_to_frozen_native_projection']=float(delta.norm()/block.weight.detach().norm())
                        parts.append(entry)
                    matrix.append(parts)
                return result
            torch.autograd.grad=record_grad
            try:outputs,weight,trace=run(a,cache,ep,lr=cfg['lr'],steps=3,save_steps=(0,1,2,3))
            finally:torch.autograd.grad=original_grad
            sealed=result_path(row,cfg['variant'])/'motion.npz'
            with np.load(sealed,allow_pickle=False) as z:assert np.max(np.abs(outputs[3].mesh_world.detach().cpu().numpy()-z['mesh_world']))<1e-5
            changes=[]
            for step,prediction in sorted(outputs.items()):
                changes.append({'step':step,'observed_rms_mm':rms(prediction,outputs[0],ep.O),'unobserved_proxy_rms_mm':rms(prediction,outputs[0],~ep.O) if (~ep.O).any() else None,'all_rms_mm':rms(prediction,outputs[0])})
            post_loss=None;post_support_rms=None
            if trace['status']=='complete':
                loss,_=recovery_loss(a,cache,ep,weight,'similarity',2);post_loss=float(loss.detach());post_support_rms=support_rms(a,cache,ep,weight)
            write(path,{'configuration':cfg,'id':row['job']['id'],'source_group':row['job']['source_group'],'labels_read':False,'trace':trace,'per_step_matrix_gradients':matrix,'per_step_outputs':changes,'final_support_loss':post_loss,'final_support_output_rms_mm':post_support_rms,'same_final_output_as_sealed':True,'gradient_relative_to_zero_initial_weight':None,'note':'Relative change from zero fast initialization is undefined; native FFN ratio uses frozen W_out Frobenius norm. Unobserved proxy is complement of O, not GT hidden domain. Support output RMS is replay-state recovery, not full sampling.','module_sha256':sha256_file(Path(__file__)),'plan_sha256':sha256_file(OUT/'plan.json')});a.close();print('traced',row['job']['id'],cfg['variant'],flush=True)
