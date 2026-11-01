"""Budget-aware inference and post-seal statistics for GENMO1024 controls."""
from __future__ import annotations
import argparse, collections, copy, fcntl, hashlib, json, os, shutil, socket, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import paper_eval_genmo1024 as controls
import paper_eval_worker as worker
import paper_eval_extensions as extension
import paper_eval_report as report
import paper_eval_tables as tables
import paper_eval_tables_v3 as table_loader
import ttt_horizon_common as io
from motionttt.evaluation import paper_protocol as metrics

OUT=controls.OUT;PREVIOUS=ROOT/'assets/runs/paper_evaluation_20261029_v1'
SEEDS=(11,29,47);NEW_VARIANTS=('M00','M10','M01','Static')
read=metrics.read;write=metrics.write;sha=metrics.sha

def configurations():
    rows=[]
    for variant in NEW_VARIANTS:
        static=variant=='Static';visible=0. if variant in ('M00','M01') else 1.
        for seed in SEEDS:
            rows.append(dict(id=f'{"static" if static else "meta"}1024_{variant}_s{seed}_n{0 if static else 2}',
                method='static' if static else 'meta',basis_type='fixed' if static else 'meta',train_seed=seed,
                N=0 if static else 2,milestones=[0] if static else [0,3],training_budget=1024,
                variant='default' if static else variant,control_variant=variant,visible_weight=visible,
                loss_mode='similarity',sampling_steps=50,reference_N=2,reference_K=3,
                reference_variant='visible_off' if visible==0 else 'default',extension_sha256=extension.extension_sha(),
                execution_source_sha256=sha(__file__)))
    return rows

def prepare():
    controls.bound();p=read(PREVIOUS/'plan.json')
    cases=[r for r in p['cases'] if r['dataset']=='bedlam' and r['panel']=='observed_development']
    assert len(cases)==224
    if not (OUT/'protocol.json').exists():shutil.copy2(PREVIOUS/'protocol.json',OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==sha(PREVIOUS/'protocol.json')
    tasks=[]
    for cfg in configurations():
        for case in cases:
            assert sha(case['path'])==case['sha256']
            f=OUT/'predictions/genmo'/cfg['id']/case['name'];step=0 if cfg['method']=='static' else 3
            tasks.append(dict(id=io.digest([cfg['id'],case['name']]),case=case['name'],case_json=case['path'],case_sha256=case['sha256'],
                config=cfg,step=step,online_receipt=str(f/'online_receipt.json'),prediction=str(f/f'k{step:02d}.npz'),
                output=str(OUT/'evaluation/genmo'/cfg['id']/case['name']/f'k{step:02d}.json')))
    original_manifest=PREVIOUS/'expected_all_records_v2.jsonl';reuse=[]
    for l in original_manifest.read_text().splitlines():
        r=json.loads(l);cfg=r.get('config',r)
        if r['backbone']!='genmo' or r.get('panel')!='observed_development':continue
        on=cfg['method']=='fixed' and cfg.get('variant')=='default' and cfg['N']==2 and r['step'] in (0,3)
        off=cfg['method']=='fixed' and cfg.get('variant')=='visible_off' and cfg['N']==2 and r['step']==3
        m11=cfg['method']=='meta' and cfg.get('variant')=='default' and cfg.get('training_budget')==1024 and cfg['N']==2 and r['step']==3
        if not(on or off or m11):continue
        q=Path(r['output']);assert q.exists(),q
        reuse.append(dict(task=r,score_path=str(q),score_sha256=sha(q),analysis_variant='M11' if m11 else None))
    assert len(reuse)==1344,len(reuse)
    (OUT/'reused_score_manifest.jsonl').write_text(''.join(json.dumps(e['task'])+'\n' for e in reuse))
    result=dict(version='genmo1024_evaluation_v1',source_sha256=sha(__file__),control_plan_sha256=sha(OUT/'plan.json'),
        previous_plan_sha256=sha(PREVIOUS/'plan.json'),previous_manifest_sha256=sha(original_manifest),
        evaluator_sha256=sha(metrics.__file__),worker_sha256=sha(worker.__file__),extension_sha256=extension.extension_sha(),
        cases=cases,tasks=tasks,reused_scores=reuse,declared_conditions=224,expected_new_scores=2688,
        label_boundary='GPU inference forbids labels; scoring is a separate post-seal CPU process',
        selection='All conditions and all seeds; no configuration or checkpoint selection by result')
    target=OUT/'evaluation_plan.json'
    if target.exists():assert read(target)==result
    else:write(target,result)
    for source in [Path(__file__),Path(controls.__file__)]:
        dest=OUT/'source_versions'/(sha(source)+'.py');dest.parent.mkdir(exist_ok=True)
        if not dest.exists():shutil.copy2(source,dest)
    print('EVALUATION_SEALED',len(tasks),len(reuse),flush=True)

def bound():
    p=read(OUT/'evaluation_plan.json')
    assert p['source_sha256']==sha(__file__) and p['control_plan_sha256']==sha(OUT/'plan.json')
    assert p['worker_sha256']==sha(worker.__file__) and p['extension_sha256']==extension.extension_sha()
    assert p['evaluator_sha256']==sha(metrics.__file__)
    return p

class Runtime(extension.ExtensionRuntime):
    def __init__(self):
        worker.OUT=OUT;extension.OUT=OUT
        super().__init__('genmo')
        self.sources['scripts/paper_eval_genmo1024_evaluate.py']=sha(__file__)
        self.sources['scripts/paper_eval_genmo1024.py']=sha(controls.__file__)
    def checkpoint(self,cfg):
        assert cfg['training_budget']==1024 and cfg['execution_source_sha256']==sha(__file__)
        variant=cfg['control_variant'];seed=cfg['train_seed'];p=controls.folder(variant,seed)/'final.pt'
        rec=read(p.with_suffix('.complete.json'));assert rec['complete'] and rec['updates']==1024 and rec['sha256']==sha(p)
        st=torch.load(p,map_location='cpu',weights_only=False)
        assert st['binding']==controls.binding(variant,seed) and st['updates']==st['cursor']==1024 and st['final']
        assert tuple(st['basis'].shape)==(1024,96) and torch.isfinite(st['basis']).all()
        self.static_weight=None
        if variant=='Static':
            assert torch.equal(st['basis'],self.a0.cpu()) and torch.isfinite(st['static']).all()
            self.a.basis=self.a0.detach();self.static_weight=st['static'].to(self.device).detach()
        else:self.a.basis=st['basis'].to(self.device).detach()
        return dict(path=str(p),sha256=sha(p),type='static' if variant=='Static' else 'meta',updates=1024,
            control_variant=variant,controls_plan_sha256=sha(OUT/'plan.json'))

def inference(rank):
    p=bound();assert read(OUT/'training_acceptance.json')['complete']
    tasks=sorted(p['tasks'],key=lambda t:(t['config']['id'],io.digest([rank,t['id']])))
    runtime=Runtime();proofs=OUT/'inference_workers';proofs.mkdir(exist_ok=True)
    count=0
    try:
        for task in tasks:
            receipt=Path(task['online_receipt']);receipt.parent.mkdir(parents=True,exist_ok=True)
            with (receipt.parent/'dispatch.lock').open('a') as handle:
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if receipt.exists():
                    rec=read(receipt);assert rec['complete'] and rec['labels_read_online'] is False
                    continue
                case=read(task['case_json']);case['_case_path']=task['case_json'];case['backbone']='genmo'
                cfg=task['config']
                result=extension.run_once(runtime,case,cfg) if cfg['method']=='static' else runtime.run(case,cfg)
                assert result['complete'] and result['labels_read_online'] is False
                if result.get('predictions'):
                    item=result['predictions'][str(task['step'])];assert sha(item['path'])==item['prediction_sha256']
                count+=1
                write(proofs/f'{rank}.json',dict(complete=False,rank=rank,host=socket.gethostname(),completed=count,last_task=task['id'],time=time.time()))
                print('GENMO1024_PREDICTION',cfg['id'],case['name'],result['status'],flush=True)
        write(proofs/f'{rank}.json',dict(complete=True,rank=rank,host=socket.gethostname(),completed=count,time=time.time()))
    finally:runtime.a.close()

def smoke():
    p=bound();assert read(OUT/'training_acceptance.json')['complete']
    eligible=[r for r in p['cases'] if r.get('input_status',{}).get('genmo')=='ready']
    selected=sorted(eligible,key=lambda r:io.digest(['genmo1024_smoke',r['name']]))[:2]
    runtime=Runtime();proof=[]
    try:
        configs=[c for c in configurations() if c['train_seed']==11 and c['control_variant'] in ('M00','M10','Static')]
        for item in selected:
            case=read(item['path']);case['_case_path']=item['path'];case['backbone']='genmo'
            for cfg in configs:
                wrong=dict(cfg,training_budget=128)
                try:runtime.checkpoint(wrong)
                except AssertionError:pass
                else:raise AssertionError('128 budget was not rejected')
                rec=extension.run_once(runtime,case,cfg,True) if cfg['method']=='static' else runtime.run(case,cfg,True)
                assert rec['complete'] and rec['labels_read_online'] is False
                proof.append(dict(case=case['name'],config=cfg['id'],status=rec['status'],root_exact=rec['root_exact']))
        write(OUT/'preflight/evaluation_smoke.json',dict(complete=True,records=proof,
            budget_mismatch_rejected=True,labels_forbidden_online=True,zero_root_and_native_K3_verified=True,
            microchunk1_strict_parity_not_claimed=True,source_sha256=sha(__file__)))
    finally:runtime.a.close()

def score(rank,workers):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    p=bound();remaining=list(p['tasks'][rank::workers]);errors=[];done=0
    while remaining:
        waiting=[];progress=0
        for task in remaining:
            out=Path(task['output']);online=Path(task['online_receipt']);pred=Path(task['prediction'])
            if out.exists():
                r=read(out);assert r['case_sha256']==task['case_sha256'] and r['evaluation_plan_sha256']==sha(OUT/'evaluation_plan.json')
                done+=1;continue
            if not online.exists():waiting.append(task);continue
            rec=read(online)
            if not rec.get('complete'):waiting.append(task);continue
            if rec['status']=='input_unavailable':
                case=read(task['case_json']);cfg=task['config']
                r=dict(schema_version=metrics.PROTOCOL['schema'],status='input_unavailable',metrics={},framewise={},
                    id=case['id'],case=case['name'],dataset='bedlam',panel=case['panel'],source_group=case['source_group'],
                    backbone='genmo',K=task['step'],step=task['step'],configuration_id=cfg['id'],failure=rec.get('failure'),
                    online_receipt_sha256=sha(online),labels_read_online=False,post_seal_evaluation_executed=False,
                    **{k:cfg[k] for k in ['method','basis_type','train_seed','N','variant','training_budget','sampling_steps','visible_weight']})
            else:
                try:r=metrics.score_file(task['case_json'],pred,out,'genmo',task['step'],task['config']['id'])
                except Exception as e:
                    r=metrics.failure_record(task['case_json'],pred,out,'genmo',task['step'],e,task['config']['id'])
                    errors.append(dict(task=task['id'],type=type(e).__name__,message=str(e)))
            r.update(case_sha256=task['case_sha256'],evaluation_plan_sha256=sha(OUT/'evaluation_plan.json'),
                online_receipt_sha256=sha(online),control_variant=task['config']['control_variant'])
            write(out,r);done+=1;progress+=1
        remaining=waiting
        write(OUT/'score_workers'/f'{rank}.json',dict(complete=not remaining,done=done,pending=len(remaining),errors=errors,time=time.time()))
        if remaining and not progress:time.sleep(10)
    if errors:raise RuntimeError(f'{len(errors)} explicit evaluation failures; no silent deletion')

def records():
    p=bound();rows=[]
    for task in p['tasks']:
        r=report.normalize(read(task['output']));r['_score_path']=task['output'];r['analysis_variant']=task['config']['control_variant'];rows.append(r)
    for entry in p['reused_scores']:assert sha(entry['score_path'])==entry['score_sha256']
    reused,_=table_loader.load_declared_records(OUT/'reused_score_manifest.jsonl',[PREVIOUS/'plan.json'])
    assert len(reused)==len(p['reused_scores'])
    for r,entry in zip(reused,p['reused_scores']):
        r['_score_path']=entry['score_path'];r['analysis_variant']=entry['analysis_variant'];rows.append(r)
    return rows

def aggregate():
    p=bound();rows=records();total=224
    assert len(rows)==4032,len(rows)
    fixed=tables.select(rows,method='fixed',variant='default',N=2,K=3)
    off=tables.select(rows,method='fixed',variant='visible_off',N=2,K=3)
    frozen=report.frozen_rows(rows,dict(panel='observed_development',dataset='bedlam',backbone='genmo'))
    assert len(fixed)==len(off)==len(frozen)==224
    groups={v:[r for r in rows if r.get('analysis_variant')==v] for v in (*NEW_VARIANTS,'M11')}
    outputs=[]
    for v in ('M00','M10','M01','M11','Static'):
        q=groups[v];assert len(q)==672
        reference=off if v in ('M00','M01') else fixed
        result=tables.row_summary(q,224,list(SEEDS),reference=reference,frozen=frozen,repeats=10000)
        assert result['status']=='Ready'
        result.update(backbone='genmo',variant=v,label=f'Static Residual (B=1024)' if v=='Static' else f'Meta {v} (B=1024)',
            training_budget=1024,matched_reference='G-Fixed-Off' if v in ('M00','M01') else 'G-Fixed-On')
        outputs.append(result)
    direct=[]
    for before,after in [('M00','M01'),('M10','M11'),('M00','M10'),('M01','M11')]:
        direct.append(dict(reference=before,candidate=after,training_budget=1024,
            paired={k:tables.pair_stats(groups[after],groups[before],k,10000) for k in (tables.H,tables.C,tables.A)}))
    dest=OUT/'report';dest.mkdir(exist_ok=True)
    result=dict(schema='genmo1024_matched_tables_v1',complete=True,rows=outputs,factorial_direct_comparisons=direct,
        evaluation_plan_sha256=sha(OUT/'evaluation_plan.json'),training_acceptance_sha256=sha(OUT/'training_acceptance.json'),
        source_sha256=sha(__file__),evaluator_sha256=sha(metrics.__file__),bootstrap_seed=report.BOOTSTRAP_SEED,bootstrap_repeats=10000,
        all_seeds=[11,29,47],no_selection_by_gain=True,new_score_records=2688,reused_records=1344)
    write(dest/'tables.json',result)
    (dest/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    report.write_csv(dest/'table_case_metrics.csv',report.raw_rows(rows))
    write(OUT/'evaluation_complete.json',dict(complete=True,time=time.time(),tables_sha256=sha(dest/'tables.json'),visual_review_pending=True))
    for r in outputs:print(r['label'],r['paired_reference'][tables.H]['mean'],r['paired_reference'][tables.H]['ci95'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['prepare','smoke','inference','score','aggregate']);a.add_argument('--rank',type=int,default=0);a.add_argument('--workers',type=int,default=8);args=a.parse_args()
    if args.action=='inference':inference(args.rank)
    elif args.action=='score':score(args.rank,args.workers)
    else:globals()[args.action]()
