"""Training-only fast-weight gradient diagnostics, explicitly non-deployable."""
import argparse,json,os,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.runtime import sha256_file

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','run']);parser.add_argument('--run-id',required=True);parser.add_argument('--checkpoint',type=Path);parser.add_argument('--rank',type=int,default=0);parser.add_argument('--workers',type=int,default=8);x=parser.parse_args()
    if not 0<=x.rank<x.workers:raise ValueError('Invalid shard')
    os.environ['MOTIONTTT_POSE_RUN']=x.run_id
    from motionttt.pose_recovery.runtime import OUT,gate,write,digest,adapter,rows
    p=gate();folder=OUT/'diagnostics/gradient_transfer_v2';selection_path=folder/'plan.json'
    if x.stage=='plan':
        if selection_path.exists():raise FileExistsError('Diagnostic selection is immutable')
        sources=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        for job in p['jobs']:
            if job['split']=='train' and job['policy']=='historical':sources[job['source_group']][job['row']['candidate_id']][job['part']].append(job['id'])
        ids=[]
        for source in sorted(sources,key=digest)[:12]:
            clips=sources[source]
            for clip in sorted(clips,key=digest)[:2]:
                for part in ['arm','leg']:
                    if clips[clip][part]:ids.append(min(clips[clip][part],key=digest))
        write(selection_path,{'plan_sha256':sha256_file(OUT/'plan.json'),'script_sha256':sha256_file(Path(__file__)),'condition_ids':ids,'selection':'first12 source SHA, first2 candidate SHA/source, first arm+leg condition SHA/video; retain failures','labels_read_for_selection':False,'deployable':False,'role':'training diagnostic, not a TTT benchmark score'});print('planned training diagnostics',len(ids));return
    selected=json.loads(selection_path.read_text());assert selected['plan_sha256']==sha256_file(OUT/'plan.json') and selected['script_sha256']==sha256_file(Path(__file__))
    if x.checkpoint is None:raise ValueError('Checkpoint required')
    c=x.checkpoint;receipt=json.loads(c.with_name('receipt.json').read_text());assert receipt['complete'] and receipt['checkpoint_sha256']==sha256_file(c)
    state=torch.load(c,map_location='cpu',weights_only=True);assert state['binding']['plan_sha256']==selected['plan_sha256'] and state['config']['training_mode']!='static'
    from motionttt.ttt.inputs import load_inputs
    from motionttt.ttt.geometry import recovery_loss,InvalidObservationGeometry
    from motionttt.ttt.engine import final_training_prediction
    from motionttt.pose_recovery.training import offline_target
    a=adapter();a.basis=state['basis'].cuda();cfg=state['config'];lookup={r['job']['id']:r for r in rows(None,True)}
    def loss3(cache,weight,gt,mask):
        pred=final_training_prediction(a,cache['final'],weight)
        return (torch.sqrt((pred.centered_mesh-gt).square().sum(-1)+1e-6)-.001)[mask].mean()
    def score(cache,weight,gt,mask):
        # Native guidance differentiates its clean state even for score-only sampling.
        with torch.enable_grad():pred=final_training_prediction(a,cache['final'],weight)
        return float(torch.linalg.vector_norm(pred.centered_mesh.detach()-gt,dim=-1)[mask].mean()*1000)
    for ident in selected['condition_ids'][x.rank::x.workers]:
        row=lookup[ident];dest=folder/c.parent.name/(ident+'.json');binding={'checkpoint_sha256':receipt['checkpoint_sha256'],'diagnostic_plan_sha256':sha256_file(selection_path),'bank_sha256':row.get('bank_sha256')}
        if dest.exists():assert json.loads(dest.read_text())['binding']==binding;continue
        record={'id':ident,'source_group':row['job']['source_group'],'binding':binding,'deployable':False,'online_body_label_access':True,'split':'train','status':'unavailable','direction_role':'hidden3D gradient diagnostic, not a mathematical upper bound','norm_matching':'each oracle step matches the observed-update step gradient norm'}
        if row['status']=='input_failure':write(dest,dict(record,reason=row['reason']));continue
        start=time.perf_counter();ep,cache=load_inputs(row);gt,mask=offline_target(row,ep)
        if not mask.any():write(dest,dict(record,reason='No valid hidden labels'));continue
        weight=a.initial_weight();baseline=score(cache,weight,gt,mask);trace=[]
        try:
            for k in range(cfg['inner_steps']):
                ls,details=recovery_loss(a,cache,ep,weight,cfg['loss_mode'],cfg['chunk_size']);gs=torch.autograd.grad(ls,weight)[0].detach()
                l3=loss3(cache,weight,gt,mask);g3=torch.autograd.grad(l3,weight)[0].detach();ns=float(gs.norm());n3=float(g3.norm())
                if not torch.isfinite(gs).all() or not torch.isfinite(g3).all():raise FloatingPointError('Nonfinite diagnostic gradient')
                cosine=float((gs*g3).sum()/(gs.norm()*g3.norm())) if ns>0 and n3>0 else None
                trace.append({'step':k+1,'support_loss':float(ls.detach()),'hidden3D_loss_m':float(l3.detach()),'self_gradient_norm':ns,'hidden_gradient_norm':n3,'gradient_cosine':cosine})
                del ls,l3;weight=(weight-cfg['inner_lr']*gs).detach().requires_grad_(True)
            self_score=score(cache,weight,gt,mask);oracle=a.initial_weight();oracle_trace=[]
            for k in range(cfg['inner_steps']):
                loss=loss3(cache,oracle,gt,mask);gradient=torch.autograd.grad(loss,oracle)[0].detach();norm=float(gradient.norm());scale=trace[k]['self_gradient_norm']/norm if norm>0 else 0.
                oracle_trace.append({'step':k+1,'hidden_gradient_norm':norm,'matched_self_gradient_norm':trace[k]['self_gradient_norm'],'scale':scale})
                del loss;oracle=(oracle-cfg['inner_lr']*scale*gradient).detach().requires_grad_(True)
            oracle_score=score(cache,oracle,gt,mask)
            record.update(status='complete',baseline_hidden_595_pve_mm=baseline,self_hidden_595_pve_mm=self_score,oracle_hidden_595_pve_mm=oracle_score,self_gain_mm=baseline-self_score,oracle_gain_mm=baseline-oracle_score,trace=trace,oracle_trace=oracle_trace,seconds=time.perf_counter()-start)
        except InvalidObservationGeometry as exc:record.update(status='no_support',reason=str(exc),baseline_hidden_595_pve_mm=baseline,trace=trace)
        write(dest,record);print('diagnosed',ident,record['status'],flush=True);del ep,cache,gt,mask,weight
    a.close()

if __name__=='__main__':main()
