"""Posthoc chain-rule attribution at W0; never changes deployed updates or reads evaluation GT."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np,torch
import gem_meta_relative as e
OUT=e.OUT/'diagnostics/alignment_paths';rt=e.rt
BASES=['fixed','relative_v1_relative11']
def prepare():
    p=e.bound();q=OUT/'plan.json'
    assert not q.exists()
    rt.write(q,dict(ids=p['diagnostic_train_ids'][:8],bases=BASES,parent_plan_sha=rt.sha(e.OUT/'plan.json'),
      source_sha=rt.sha(__file__),declared=time.time(),scope='Posthoc training-only mechanism audit; W0; not a candidate selection rule'))
def run(rank,workers):
    from motionttt.experiments.gem.offline import Geometry,Labels
    p=json.loads((OUT/'plan.json').read_text());assert p['source_sha']==rt.sha(__file__)
    e.bound();rt.precision();g=Geometry();labels=Labels(g);a=e.previous.old.Adapter(rt.config(),1.)
    bases={'fixed':a.basis.detach().clone(),'relative_v1_relative11':torch.load(e.checkpoint('relative_v1_relative11'),map_location='cpu',weights_only=False)['basis'].cuda()}
    lookup={r['job']['id']:r for r in rt.rows('train')}
    cosine=lambda x,y:float(torch.nn.functional.cosine_similarity(x.flatten(),y.flatten(),dim=0))
    for ident in p['ids'][rank::workers]:
        q=OUT/'records'/(ident+'.json')
        if q.exists():continue
        ep,inp=rt.load_episode(lookup[ident]);lab=labels.load(lookup[ident],ep,training=True);values={}
        for name,A in bases.items():
            a.basis=A;w=a.initial_weight();target_path=torch.zeros_like(w);align_path=torch.zeros_like(w);reference=torch.zeros_like(w)
            with e.forbid_labels():
                for s in ep['supports']:
                    pred=a.reconstruct(s['role'],w,differentiable=True);uv=pred['uv'];M=s['target_mask'].cuda();B=s['anchors'].cuda()
                    loss,_=e.aligned_recovery(uv,ep['target_uv'].cuda(),ep['target_confidence'].cuda(),B,M,ep['image_size'].cuda(),'similarity')
                    du=torch.autograd.grad(loss,uv,retain_graph=True)[0].detach()
                    target_path+=torch.autograd.grad(uv,w,grad_outputs=du*M[...,None],retain_graph=True)[0].detach()/len(ep['supports'])
                    align_path+=torch.autograd.grad(uv,w,grad_outputs=du*B[...,None],retain_graph=True)[0].detach()/len(ep['supports'])
                    reference+=torch.autograd.grad(loss,w)[0].detach()/len(ep['supports'])
                    assert not torch.any(du[~(M|B)])
                    del pred,uv,loss,du
            error=float((target_path+align_path-reference).norm()/reference.norm().clamp_min(1e-12));assert error<1e-4,error
            pred=a.reconstruct(ep['final'],w,full=True,differentiable=True);h,c,_=e.previous.old.region_errors(pred,lab,g)
            gh=torch.autograd.grad(h,w,retain_graph=True)[0].detach();gc=torch.autograd.grad(c,w)[0].detach()
            values[name]=dict(target_norm=float(target_path.norm()),alignment_norm=float(align_path.norm()),recover_norm=float(reference.norm()),
              alignment_to_target_norm=float(align_path.norm()/target_path.norm().clamp_min(1e-12)),cos_target_alignment=cosine(target_path,align_path),
              cos_target_hidden=cosine(target_path,gh),cos_alignment_hidden=cosine(align_path,gh),cos_recover_hidden=cosine(reference,gh),
              cos_target_clear=cosine(target_path,gc),cos_alignment_clear=cosine(align_path,gc),relative_chain_rule_error=error)
            del pred,h,c,gh,gc,w,reference,target_path,align_path
        rt.write(q,dict(id=ident,source=lookup[ident]['job']['source_group'],input_sha=inp['episode_sha256'],values=values,labels_offline_diagnostic_only=True))
    a.close()
def summarize():
    p=json.loads((OUT/'plan.json').read_text());rows=[json.loads((OUT/'records'/(i+'.json')).read_text()) for i in p['ids']]
    stats={}
    for n in BASES:
        stats[n]={k:float(np.median([r['values'][n][k] for r in rows])) for k in rows[0]['values'][n]}
        stats[n]['alignment_hidden_negative']=sum(r['values'][n]['cos_alignment_hidden']<0 for r in rows)
        stats[n]['target_hidden_negative']=sum(r['values'][n]['cos_target_hidden']<0 for r in rows)
    rt.write(OUT/'summary.json',dict(complete=True,conditions=len(rows),sources=len({r['source'] for r in rows}),medians=stats,plan_sha=rt.sha(OUT/'plan.json'),
      scope=p['scope'],caveat='Large alignment gradient alone is not evidence of a harmful shortcut; nuisance cancellation is expected'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','summarize']);p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    if a.action=='run':run(a.rank,a.workers)
    else:globals()[a.action]()
