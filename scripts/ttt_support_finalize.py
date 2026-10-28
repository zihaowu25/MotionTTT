"""CPU final audit/reporting for the sealed support-count diagnostic.

This file is not an execution source. It never changes sealed summary/runtime
outputs or writes automatic visual approval. Only existing Markdown is updated.
"""
import argparse, ast, hashlib, json, math, os, sys, tempfile, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from ttt_horizon_common import read,write,sha,digest
RUN=ROOT/'assets/runs/ttt_support_count_v1'
MAIN={'bedlam':'PVE_H_Full_mm','emdb':'MVE_mm'}
LABEL={'bedlam':'PVE-H (Full)','emdb':'MVE'}
COUNTS=(1,2,4,8)
SECTION='## 10. 支持数量与等支持计算预算诊断（2026-10-28）'
MANUAL_START='<!-- support-count-manual-conclusions -->'
MANUAL_END='<!-- /support-count-manual-conclusions -->'
def milestones(n):return sorted({0,3,10,24//n})
def finite(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def fmt(v,digits=3):return 'NA' if not finite(v) else f'{v:.{digits}f}'
def pct(v):return 'NA' if not finite(v) else f'{100*v:.1f}%'
def ci(v):return 'NA' if not isinstance(v,(list,tuple)) or len(v)!=2 or not all(finite(x) for x in v) else '['+fmt(v[0])+', '+fmt(v[1])+']'
def mode_label(r):return 'Fixed K' if r['mode']=='fixed_K' else '24 views'
def compare(r,key,metric):return r.get(key,{}).get(metric,{})
def grouping(r):return (r['mode'],r['K'] if r['mode']=='fixed_K' else None)
def actual_prefix(trace,k):return sum(bool(t.get('successful_update',t.get('optimizer_updated',False))) for t in trace if int(t['step'])<=k)
def require(condition,*message):
    if not condition:raise AssertionError(' '.join(str(x) for x in message))
def geometry(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].copy() for k in ['root_world','frame_ids','timestamps','faces','K','T_camera_from_world']}
def metric_cell(rows,row,key):
    value=row['metrics'].get(key);values=[r['metrics'].get(key) for r in rows if grouping(r)==grouping(row)]
    valid=[v for v in values if finite(v)];cell=fmt(value)
    return '**'+cell+'**' if finite(value) and valid and value==min(valid) else cell
def _atomic_text(path,text):
    temp=path.with_name(path.name+'.'+str(os.getpid())+'.partial');temp.write_text(text);temp.replace(path)
def replace_owned_block(text,start,end,block):
    if start in text:
        a=text.index(start);b=text.find(end,a)
        # Older follow-up was appended at EOF without an end marker.
        if b>=0:b+=len(end)
        else:
            later=[text.find(h,a+len(start)) for h in ['\n## ','\n### ']]
            b=min([v for v in later if v>=0],default=len(text))
        return text[:a].rstrip()+'\n\n'+block.strip()+'\n'+text[b:].lstrip('\n')
    return text.rstrip()+'\n\n'+block.strip()+'\n'
def retained_manual(text):
    if MANUAL_START in text and MANUAL_END in text:
        a=text.index(MANUAL_START)+len(MANUAL_START);b=text.index(MANUAL_END,a)
        return text[a:b].strip()
    return '本轮数值与视觉综合解释由实际验收后补充。'


AUTHORIZED_GPUS={
    '0':'GPU-45ccfd92-0ed2-769b-0c26-0aaaa5027a51',
    '1':'GPU-d154c98b-8cc7-c5a0-84ec-8dd739abbdc8',
    '2':'GPU-02bbe6e3-a140-e597-a715-c9d8cc96c6b4',
    '3':'GPU-f7da9b45-c12d-30b7-8e43-b757cad78051'}
def _gpu_map(protocol):
    result={str(k):v for k,v in protocol['gpu_uuids'].items()}
    require(result and all(k in AUTHORIZED_GPUS and v==AUTHORIZED_GPUS[k] for k,v in result.items()),'Unauthorized physical GPU/UUID map')
    return result
def _bound_json(run,entry):
    path=Path(entry['path']);path=path if path.is_absolute() else run/path
    require(path.is_file() and sha(path)==entry['sha256'],'Bound protocol/migration receipt SHA differs',path)
    return path,read(path)
def worker_algorithm_equivalence(old_path,new_path,old_uuids,new_uuids):
    """Normalize only the GPU UUID set and its constant error-message string."""
    def normalized(path,expected):
        tree=ast.parse(Path(path).read_text());assignments=assertions=0
        for node in ast.walk(tree):
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='permitted':
                require(isinstance(node.value,ast.Set) and all(isinstance(x,ast.Constant) and isinstance(x.value,str) for x in node.value.elts),'GPU whitelist is not a literal set',path)
                require({x.value for x in node.value.elts}==set(expected),'GPU whitelist differs from protocol UUIDs',path)
                node.value=ast.Constant(value='__RESOURCE_GPU_UUID_PERMISSION__');assignments+=1
            if isinstance(node,ast.Assert) and any(isinstance(x,ast.Name) and x.id=='permitted' for x in ast.walk(node.test)):
                require(isinstance(node.msg,ast.Constant) and isinstance(node.msg.value,str),'GPU assertion message is not constant',path)
                node.msg=ast.Constant(value='__RESOURCE_GPU_ASSERT_MESSAGE__');assertions+=1
        require(assignments==assertions==1,'Expected exactly one GPU assignment/assertion',path)
        return ast.dump(tree,include_attributes=False)
    a=normalized(old_path,old_uuids);b=normalized(new_path,new_uuids)
    require(a==b,'Worker changed beyond GPU permissions/error message')
    return dict(passed=True,old_path=str(old_path),new_path=str(new_path),old_sha256=sha(old_path),new_sha256=sha(new_path),
        normalized_AST_sha256=hashlib.sha256(a.encode()).hexdigest(),assert_condition_and_algorithm_unchanged=True,
        only_normalized=['permitted literal UUID set','corresponding assertion constant message'])
def protocol_lineage(run,protocol):
    """Current source is strict; old source is accepted only by exact output allowlist."""
    context=dict(current=protocol,current_sha256=sha(run/'protocol.json'),current_gpus=_gpu_map(protocol),
        old=None,old_sha256=None,legacy={},migration=None,algorithm_equivalence=None,archived_sources=[])
    predecessor=protocol.get('predecessor_protocol')
    if not predecessor:
        require(not protocol.get('legacy_completed'),'Legacy allowlist requires a sealed predecessor')
        return context
    old_path,old=_bound_json(run,predecessor)
    migration_path,migration=_bound_json(run,protocol['migration_receipt'])
    require(migration.get('passed',migration.get('complete',True)) is True,'Resource migration has not passed')
    for key in ['design_sha256','panel_sha256','input_review_sha256','prepared_receipts','weights','preflight']:
        require(old[key]==protocol[key],'Resource migration changed method/data binding',key)
    old_gpus=_gpu_map(old)
    require(set(old_gpus)=={'2','3'} and set(context['current_gpus'])=={'0','1','2','3'},'Unexpected resource migration scope')
    old_sources=old['source_files'];new_sources=protocol['source_files']
    require(set(old_sources)==set(new_sources),'Resource migration changed source inventory')
    changed={f for f in old_sources if old_sources[f]!=new_sources[f]}
    require(changed=={'scripts/run_ttt_support_count.py','scripts/ttt_support_infer.py'},'Unexpected changed execution source set',changed)
    archived=[]
    for f,h in old_sources.items():
        path=run/'resource_extension/source_v1'/Path(f).name
        require(sha(path)==h,'Archived v1 source differs',path)
        require(sha(ROOT/f)==new_sources[f],'Current source differs from v2 protocol',f)
        archived.append(dict(path=str(path),sha256=h))
    proof=worker_algorithm_equivalence(run/'resource_extension/source_v1/ttt_support_infer.py',ROOT/'scripts/ttt_support_infer.py',old_gpus.values(),context['current_gpus'].values())
    legacy=protocol.get('legacy_completed')
    require(isinstance(legacy,dict) and legacy,'Resource migration has no completed-directory allowlist')
    standalone=run/'resource_extension/legacy_completed.json'
    if standalone.exists():require(read(standalone)==legacy,'Embedded and archived legacy allowlists differ')
    context.update(old=old,old_sha256=predecessor['sha256'],old_gpus=old_gpus,legacy=legacy,
        migration=dict(path=str(migration_path),sha256=sha(migration_path)),
        predecessor=dict(path=str(old_path),sha256=sha(old_path)),algorithm_equivalence=proof,archived_sources=archived)
    return context
def execution_version(run,context,folder,backbone,case,count,binding,execution):
    name=backbone+'/'+case+f'/n{count:02d}';legacy=context['legacy'].get(name)
    if legacy is not None:
        chosen=context['old'];protocol_sha=context['old_sha256'];label='legacy_completed_gpu23'
        for field,filename in [('binding_sha256','binding.json'),('online_receipt_sha256','online_receipt.json'),
            ('execution_sha256','execution.json'),('trace_sha256','trace.json'),('latest_sha256','latest.json')]:
            require(sha(folder/filename)==legacy[field],'Grandfathered completed directory changed',name,filename)
        require(set(legacy['milestones'])=={str(k) for k in milestones(count)},'Legacy milestone set differs',name)
        for k in milestones(count):
            entry=legacy['milestones'][str(k)];stem=f'k{k:02d}'
            for path,key in [(folder/(stem+'.npz'),'prediction_sha256'),(folder/(stem+'.json'),'receipt_sha256'),
                (run/'evaluation'/backbone/case/f'n{count:02d}'/(stem+'.json'),'metric_sha256')]:
                require(sha(path)==entry[key],'Grandfathered prediction/evaluation changed',name,k,path)
    else:
        chosen=context['current'];protocol_sha=context['current_sha256'];label='current'
    gpus=_gpu_map(chosen);gpu=str(execution['physical_gpu'])
    require(gpu in gpus and execution['gpu_uuid']==gpus[gpu],'Execution GPU is outside its source-version authorization',name)
    require(execution['protocol_sha256']==protocol_sha,'Execution protocol lineage differs',name)
    for f in ['scripts/ttt_support_infer.py','scripts/ttt_horizon_common.py']:
        require(binding['source_files'][f]==chosen['source_files'][f],'Wrong execution source for directory lineage',name,f)
    return chosen,dict(version=label,execution_protocol_sha256=protocol_sha,worker_sha256=binding['source_files']['scripts/ttt_support_infer.py'],
        physical_gpu=int(gpu),gpu_uuid=gpus[gpu],grandfathered=legacy is not None)

def audit(run):
    from run_ttt_support_count import verify_protocol
    run=Path(run).resolve();require(run==RUN,'Unexpected run')
    protocol=verify_protocol();lineage=protocol_lineage(run,protocol);summary=read(run/'summary.json');panel=read(run/'panel.json')
    expected=2*len(panel['cases'])*sum(len(milestones(n)) for n in COUNTS)
    require(summary['complete'] and summary['artifact_count']==summary['expected_artifact_count']==expected==720,'Summary artifacts incomplete')
    require(summary['prediction_files_rehashed'],'Final summary requires --verify-prediction-files')
    require(summary['panel_sha256']==sha(run/'panel.json') and summary['design_sha256']==sha(run/'design.json'),'Summary identity differs')
    records=[];baseline_comparisons=[];weight_seals=[];basis_by_backbone={};legacy_seen=set();execution_versions=[]
    for b in ['duomo','genmo']:
        preflight=read(run/'preflight'/b/'verification.json');require(preflight['passed'],'Preflight failed',b)
        basis=set()
        for c in panel['cases']:
            name=c['name'];case_sha=sha(run/'cases'/(name+'.json'))
            prepared_path=run/'prepared'/b/name/'receipt.json';prep=read(prepared_path)
            require(prep['complete'] and prep['original_first2_bitwise_verified'] and prep['final_input_bitwise_verified'],'Prepared identity failed',b,name)
            require(sha(prepared_path)==protocol['prepared_receipts'][b+'/'+name],'Prepared receipt changed',b,name)
            baseline_path=run/'predictions'/b/name/'n02/k00.npz';base_sha=sha(baseline_path);base=geometry(baseline_path)
            historical=ROOT/'assets/runs/ttt_horizon_v1/predictions'/b/name
            require(base_sha==sha(historical/'k00.npz'),'K0 no longer equals historical frozen prediction',b,name)
            for n in COUNTS:
                folder=run/'predictions'/b/name/f'n{n:02d}'
                rec=read(folder/'online_receipt.json');execution=read(folder/'execution.json');binding=read(folder/'binding.json')
                trace_state=read(folder/'trace.json');trace=trace_state['rows'];maximum=max(milestones(n))
                require(rec['complete'] and rec['target_k']==rec['step']==maximum,'Incomplete online cursor',folder)
                require(not rec['labels_read_online'] and rec['extra']['GT_arrays_loaded'] is False,'Online label boundary',folder)
                require(all(rec['extra'][k] for k in ['basis_frozen','backbone_frozen','root_frozen']),'Frozen state failed',folder)
                require(execution['complete'] and not execution.get('online_returncode',0),'Execution failed',folder)
                execution_protocol,version=execution_version(run,lineage,folder,b,name,n,binding,execution)
                execution_versions.append(dict(backbone=b,case=name,N=n,**version))
                if version['grandfathered']:legacy_seen.add(b+'/'+name+f'/n{n:02d}')
                require(binding['backbone']==b and binding['case']['id']==c['id'],'Wrong binding identity',folder)
                require(binding['checkpoint'].get('sha256',binding['checkpoint'].get('sha'))==protocol['weights'][b]['sha256'],'Wrong formal checkpoint',folder)
                require(binding['inputs']['prepared_sha256']==sha(prepared_path),'Prepared SHA differs from online binding',folder)
                for f in ['scripts/ttt_support_infer.py','scripts/ttt_horizon_common.py']:
                    require(binding['source_files'][f]==execution_protocol['source_files'][f],'Worker source differs from its execution protocol',folder,f)
                require(binding['online']['requested_supports']==n and binding['online']['support_count']==n,'Wrong requested N',folder)
                available=rec['extra']['available_supports'];selected=rec['extra']['selected_support_indices']
                require(selected==(list(range(n)) if available>=n else []),'Wrong support prefix',folder)
                require(rec['actual_updates']==trace_state['actual_updates']==actual_prefix(trace,maximum),'Actual updates differ from trace',folder)
                require(trace_state['cursor']==maximum and trace_state['failure']==rec['failure'],'Final failure/cursor differs',folder)
                basis.add(rec['extra']['basis_sha256'])
                # Every recovery file is retained and SHA-bound; no GPU/GT/weight decode.
                for step in range(maximum+1):
                    p=folder/'fast_weights'/f'W_step{step:04d}.pt';seal=read(p.with_suffix('.json'))
                    require(seal['complete'] and seal['rng_saved'] and seal['step']==step,'Missing recovery seal',p)
                    require(seal['sha256']==sha(p) and seal['binding_sha256']==digest(binding),'Recovery SHA differs',p)
                    require(seal['actual_updates']==actual_prefix(trace,step),'Recovery actual-update count differs',p)
                latest=read(folder/'latest.json');last=folder/latest['path']
                require(last.is_relative_to(folder) and last==folder/'fast_weights'/f'W_step{maximum:04d}.pt','Recovery pointer escapes/changes final step',folder)
                require(latest['step']==maximum and latest['sha256']==sha(last) and latest['binding_sha256']==digest(binding),'Invalid final recovery pointer',folder)
                weight_seals.append(dict(backbone=b,case=name,N=n,recovery_files=maximum+1,final_state_sha256=latest['sha256'],actual_updates=rec['actual_updates']))
                for k in milestones(n):
                    p=folder/f'k{k:02d}.npz';side=p.with_suffix('.json');r=read(side)
                    metric_path=run/'evaluation'/b/name/f'n{n:02d}'/f'k{k:02d}.json';m=read(metric_path)
                    require(r['complete'] and r['root_exact'] and not r['labels_read_online'],'Invalid snapshot seal',p)
                    require(sha(p)==r['prediction_sha256']==m['prediction_sha256'],'Prediction/evaluation SHA differs',p)
                    require(m['prediction_receipt_sha256']==sha(side) and m['case_sha256']==case_sha,'Metric input SHA differs',metric_path)
                    require(m['evaluator_sha256']==execution_protocol['source_files']['scripts/ttt_horizon_evaluate.py'],'Evaluator version differs',metric_path)
                    require(m['labels_read_only_in_this_post_seal_process'] and not m['fast_weights_read'],'Postseal label boundary',metric_path)
                    require(m['status']=='ready' and m['prediction_status']==r['status'],'Metric status differs',metric_path)
                    require(m['case']==name and m['backbone']==b and m['step']==k,'Metric identity differs',metric_path)
                    require(r['actual_updates']==actual_prefix(trace,k) and 0<=r['actual_updates']<=k,'Snapshot actual updates differ',p)
                    g=geometry(p);same={key:np.array_equal(g[key],base[key]) for key in base}
                    require(all(same.values()),'Frozen root/camera/frame/topology changed',p,same)
                    if k==0:require(r['status']=='ready' and r['actual_updates']==0 and sha(p)==base_sha,'Invalid W0',p)
                    elif available<n:
                        require(r['status']=='unavailable' and r['metric_eligible'] is False and r['failure'] and sha(p)==base_sha,'Unavailable input is not explicit frozen/NA',p)
                    elif r['status']=='fallback':
                        require(r['failure'] and sha(p)==base_sha,'Numerical fallback is not exact frozen baseline',p)
                    else:require(r['status']=='ready' and r['actual_updates']==k and not r['failure'],'Ready output is not successful K updates',p)
                    records.append(dict(backbone=b,case=name,N=n,K=k,execution_version=version,status=r['status'],metric_eligible=r.get('metric_eligible',True),
                        actual_updates=r['actual_updates'],failure=r['failure'],frozen_geometry_exact=same,
                        prediction_sha256=r['prediction_sha256'],metric_sha256=sha(metric_path),sidecar_sha256=sha(side)))
            old=historical/'k10.npz';new=run/'predictions'/b/name/'n02/k10.npz';exact=sha(old)==sha(new);diff={}
            if not exact:
                with np.load(old,allow_pickle=False) as a,np.load(new,allow_pickle=False) as z:
                    diff={field:float(np.max(np.abs(a[field]-z[field]))) for field in ['vertices_world','root_world','frame_ids','timestamps']}
                require(diff['vertices_world']<=1e-5 and all(diff[f]==0 for f in ['root_world','frame_ids','timestamps']),'N2 historical K10 mismatch',b,name,diff)
            baseline_comparisons.append(dict(backbone=b,case=name,N2_K10_NPZ_exact=exact,differences=diff))
        require(len(basis)==1,'Shared A differs across videos/counts',b);basis_by_backbone[b]=next(iter(basis))
    require(legacy_seen==set(lineage['legacy']),'Final audit did not visit exactly the completed legacy whitelist')
    migration_evidence={k:v for k,v in lineage.items() if k not in ['current','old','legacy','current_gpus','old_gpus']}
    migration_evidence.update(legacy_directory_count=len(legacy_seen),current_directory_count=sum(not v['grandfathered'] for v in execution_versions),
        parallelism='Independent per-folder processes, up to two per physical GPU; separate W/RNG, no DDP or gradient sharing',
        execution_phases=[dict(version=kind,directories=sum(v['version']==kind for v in execution_versions),
            physical_gpus=sorted({v['physical_gpu'] for v in execution_versions if v['version']==kind}))
            for kind in sorted({v['version'] for v in execution_versions})])
    result=dict(complete=True,passed=True,issues=[],artifact_count=len(records),expected_artifacts=expected,
        records=records,recovery_seals=weight_seals,execution_versions=execution_versions,resource_migration=migration_evidence,basis_sha256=basis_by_backbone,N2_historical_comparisons=baseline_comparisons,
        source_sha256=sha(__file__),protocol_sha256=sha(run/'protocol.json'),summary_sha256=sha(run/'summary.json'),
        arrays_actually_checked=['root_world','frame_ids','timestamps','faces','K','T_camera_from_world'],
        prediction_files_actually_rehashed=True,all_recovery_files_rehashed=True,GT_arrays_loaded=False,
        GT_used_only_postseal=True,allowed_physical_gpus=sorted(int(g) for g in lineage['current_gpus']),
        cost_scope='Two execution-resource phases (legacy GPU2-3 and current GPU0-3), with independent same-GPU processes, not DDP. Costs are mixed scheduled/shared-GPU measurements, not dedicated-card latency or method speedup. Trace adaptation is cumulative; worker initialization/end-to-end/VRAM cover its final invocation only. Session VRAM is not independently measured per K or merged across resumed invocations.',
        updated=time.time())
    write(run/'final_numerical_audit.json',result);print('NUMERICAL_AUDIT_PASSED',len(records),flush=True);return result

def visual_gate(run):
    """Require actual approval of every current exported sheet and plot."""
    evidence={}
    for kind,key in [('visualization','sheets'),('plots','plots')]:
        folder=run/kind;review_path=folder/'review.json';review=read(review_path)
        require(review.get('complete') and review.get('approved') and (review.get('actual_image_inspection') is True or review.get('actual') is True),'Actual visual approval missing',review_path)
        manifests=review.get('exports')
        if manifests:
            manifest_paths=[]
            for item in manifests:
                p=Path(item['path']);p=p if p.is_absolute() else run/p
                require(sha(p)==item['sha256'],'Reviewed export manifest changed',p);manifest_paths.append(p)
        elif kind=='plots':manifest_paths=[folder/'export.json']
        elif (folder/'export_both.json').exists():manifest_paths=[folder/'export_both.json']
        else:manifest_paths=[folder/'export_duomo.json',folder/'export_genmo.json']
        expected={}
        for p in manifest_paths:
            export=read(p);require(export['complete'],'Incomplete visual export',p)
            for item in export[key]:
                media=str(Path(item['path']).resolve())
                require(media not in expected or expected[media]==item['sha256'],'Conflicting export manifests',media)
                expected[media]=item['sha256']
        inspected=review.get(key,review.get('images',[]));actual={}
        for item in inspected:
            p=Path(item['path']);p=p if p.is_absolute() else run/p;p=p.resolve()
            require(p.is_relative_to(folder.resolve()),'Reviewed media is outside current run folder',p)
            require(item.get('actual_image_inspection') is True,'Media lacks actual inspection',p)
            require(sha(p)==item['sha256'],'Reviewed media SHA changed',p)
            actual[str(p)]=item['sha256']
        require(expected and actual==expected,'Review must cover every exported media SHA',kind)
        evidence[kind]=dict(path=str(review_path),sha256=sha(review_path),media_count=len(actual),
            exports=[dict(path=str(p),sha256=sha(p)) for p in manifest_paths],approved=True,actual=True)
    return evidence

def plots(run):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=read(run/'summary.json');require(s['complete'],'Summary incomplete');out=run/'plots';out.mkdir(exist_ok=True);images=[]
    styles=[('fixed_K',3,'K=3','o-'),('fixed_K',10,'K=10','s-'),('equal_support_calls_24',None,'24 support-equivalent views','^-')]
    for kind in ['accuracy','tail','coverage','common_gain','operational_fallback']:
        fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
        for row,b in enumerate(['duomo','genmo']):
            for col,ds in enumerate(['bedlam','emdb']):
                ax=axes[row,col];d=s['models'][b]['domains'][ds];key=MAIN[ds]
                for mode,k,label,style in styles:
                    rows=sorted([r for r in d['rows'] if r['mode']==mode and (k is None or r['K']==k)],key=lambda r:r['N'])
                    ys=[];lo=[];hi=[]
                    for r in rows:
                        stat=r['common_eligible_sensitivity'].get('comparison',{}).get(key,{})
                        if kind=='accuracy':y=r['metrics'].get(key)
                        elif kind=='tail':
                            y=compare(r,'paired_vs_k0',key).get('severe_degradation_gt5mm_group_weighted',{}).get('rate')
                            y=100*y if finite(y) else None
                        elif kind=='coverage':y=r['costs']['unique_target_count']['case_mean']
                        elif kind=='common_gain':y=stat.get('gain_mm')
                        else:y=r['operational_frozen_fallback_secondary']['metrics'].get(key)
                        ys.append(y if finite(y) else np.nan)
                        interval=stat.get('gain_ci95')
                        lo.append(interval[0] if kind=='common_gain' and interval else np.nan)
                        hi.append(interval[1] if kind=='common_gain' and interval else np.nan)
                    line=ax.plot([r['N'] for r in rows],ys,style,label=label)[0]
                    if kind=='common_gain':ax.fill_between([r['N'] for r in rows],lo,hi,color=line.get_color(),alpha=.12)
                if kind=='common_gain':ax.axhline(0,color='black',lw=.8);ax.text(.02,.02,'Pair-specific complete groups; different N subsets differ.',transform=ax.transAxes,fontsize=7)
                ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8],[1,2,4,8]);ax.set_xlabel('Number of support views N');ax.grid(alpha=.2)
                ax.set_title(b.upper()+' / '+ds.upper())
                ylabel={'accuracy':LABEL[ds]+' (mm), fixed panel; NA gaps retained',
                    'tail':'Group-weighted conditions >5 mm worse than K0 (%)',
                    'coverage':'Actual unique recovery targets / requested condition',
                    'common_gain':'Paired gain vs N2 (mm), complete-group sensitivity',
                    'operational_fallback':LABEL[ds]+' (mm), verified frozen-fallback policy'}[kind]
                ax.set_ylabel(ylabel,fontsize=9)
                if row==0 and col==0:ax.legend(fontsize=8)
        path=out/('support_'+kind+'.png');fig.savefig(path,dpi=180);plt.close(fig)
        images.append(dict(path=str(path),sha256=sha(path),kind=kind,actual_image_inspection=False))
    write(out/'export.json',dict(complete=True,actual_image_inspection=False,source_sha256=sha(__file__),summary_sha256=sha(run/'summary.json'),plots=images))

def render_domain(b,ds,d):
    key=MAIN[ds];rows=d['rows'];lines=['',f'### 10.{1+2*["duomo","genmo"].index(b)+["bedlam","emdb"].index(ds)}. {b.upper()} / {ds.upper()}','',
        '**固定全体主分析**：分母保持全部'+str(d['case_count'])+'条件、'+str(d['group_count'])+'个'+('来源' if ds=='bedlam' else '受试者')+'；任一不可用条件使对应总体精度/配对量为NA，不删除失败样本。','',
        '| Setting | N | K | '+LABEL[ds]+' ↓ | Gain vs. K0 ↑ [95% CI] | Gain vs. N2 ↑ [95% CI] | Group Win Rate vs. N2 ↑ | >5 mm Degradation vs. K0 ↓ | Eligible | Successful | Unavailable / Fallback |',
        '|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        ref=compare(r,'paired_vs_n2',key);zero=compare(r,'paired_vs_k0',key);a=r['availability']
        lines.append('| '+mode_label(r)+' | '+str(r['N'])+' | '+str(r['K'])+' | '+metric_cell(rows,r,key)+' | '+fmt(zero.get('gain_mm'))+' '+ci(zero.get('gain_ci95'))+' | '+fmt(ref.get('gain_mm'))+' '+ci(ref.get('gain_ci95'))+' | '+pct(ref.get('group_win_rate'))+' | '+pct(zero.get('severe_degradation_gt5mm_group_weighted',{}).get('rate'))+' | '+str(a['defined_metric_cases'])+'/'+str(r['case_count'])+' | '+str(a['successful_cases'])+'/'+str(r['case_count'])+' | '+str(len(a['unavailable_cases']))+' / '+str(len(a['numeric_fallback_cases']))+' |')
    lines+=['','Gain为参照误差减当前误差；正值为改善。固定K参照N2同K，等视图预算参照N2/K12。误差按来源/受试者等权，CI为10,000次配对组bootstrap的未校正探索性95%区间；改善阈值>0.001mm。Eligible包括有有限冻结回退分数的数值失败，Successful只计实际完成对应K次更新的ready输出；二者不能混淆。粗体仅表示同K/等预算且固定全体可定义单元中的最低误差。','',
        '**共同可评完整组敏感性**：仅保留本行候选与N2参照都ready且整组完整的来源/受试者；下面每个N的子集可能不同；不同子集间不能横向排名，也不能称作完整面板成绩。','',
        '| Setting | N | K | Common Cases | Common Groups | Gain vs. N2 ↑ [95% CI] | Group Win Rate vs. N2 ↑ | >5 mm Degradation vs. N2 ↓ |',
        '|---|---:|---:|---:|---:|---|---:|---:|']
    for r in rows:
        sub=r['common_eligible_sensitivity'];stat=sub.get('comparison',{}).get(key,{})
        lines.append('| '+mode_label(r)+' | '+str(r['N'])+' | '+str(r['K'])+' | '+str(sub['case_count'])+'/'+str(r['case_count'])+' | '+str(sub['group_count'])+'/'+str(r['group_count'])+' | '+fmt(stat.get('gain_mm'))+' '+ci(stat.get('gain_ci95'))+' | '+pct(stat.get('group_win_rate'))+' | '+pct(stat.get('severe_degradation_gt5mm_group_weighted',{}).get('rate'))+' |')
    lines+=['','**冻结回退运行策略（次要分析）**：仅对NPZ SHA与K0完全相同的不可用输出补入冻结误差，保留全体分母。这衡量“可用则适应、否则回退”的策略，不代表不可用N支持适应成功。','',
        '| Setting | N | K | '+LABEL[ds]+' ↓ | Gain vs. N2 ↑ [95% CI] | Replaced Unavailable Cases |',
        '|---|---:|---:|---:|---|---:|']
    for r in rows:
        policy=r['operational_frozen_fallback_secondary'];stat=policy.get('paired_vs_n2',{}).get(key,{})
        lines.append('| '+mode_label(r)+' | '+str(r['N'])+' | '+str(r['K'])+' | '+fmt(policy['metrics'].get(key))+' | '+fmt(stat.get('gain_mm'))+' '+ci(stat.get('gain_ci95'))+' | '+str(len(policy['replacement_cases']))+' |')
    aux=[('PVE_Clear_Full_mm','PVE-Clear (Full) ↓'),('PVE_All_Full_mm','PVE-All (Full) ↓')] if ds=='bedlam' else [('MPJPE_mm','MPJPE ↓'),('PA_MPJPE_mm','PA-MPJPE ↓'),('PA_MVE_mm','PA-MVE ↓')]
    aux += [('VelocityError_mm_s','Velocity Error (mm/s) ↓'),('AccelError_mm_s2','Acceleration Error (mm/s²) ↓'),('Jerk_m_s3','Jerk (m/s³) ↓')]
    lines+=['','**全体辅助指标**（位置误差mm；其余单位如表头）：','',
        '| Setting | N | K | '+' | '.join(label for _,label in aux)+' |',
        '|---|---:|---:|'+'---:|'*len(aux)]
    for r in rows:lines.append('| '+mode_label(r)+' | '+str(r['N'])+' | '+str(r['K'])+' | '+' | '.join(metric_cell(rows,r,k) for k,_ in aux)+' |')
    lines+=['','**实际更新与计算**（普通条件均值；不是来源等权精度；共享GPU延迟不是专用卡benchmark）：','',
        '| Setting | N | K | Actual Updates | Autograd Calls | Forward Views | Backward-equivalent Views | Adaptation (s) | Final Generation (s) | Worker Session Peak VRAM (GiB) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        costs=r['costs'];keys=['actual_updates','actual_autograd_calls','actual_support_forward_views','actual_support_equivalent_backward_views','prefix_adaptation_seconds','snapshot_generation_seconds','worker_peak_memory_gib']
        lines.append('| '+mode_label(r)+' | '+str(r['N'])+' | '+str(r['K'])+' | '+' | '.join(fmt(costs[k]['case_mean']) for k in keys)+' |')
    lines+=['','| Setting | N | K | Unique Targets | Summed Targets | Final Support Loss | Gradient Norm | W Norm | W RMS | Cache Load (s) | Initialization (s) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        costs=r['costs'];keys=['unique_target_count','summed_target_count','final_support_loss','final_aggregate_gradient_norm','final_weight_norm','final_weight_rms','worker_cached_input_load_seconds','worker_initialization_seconds']
        lines.append('| '+mode_label(r)+' | '+str(r['N'])+' | '+str(r['K'])+' | '+' | '.join(fmt(costs[k]['case_mean']) for k in keys)+' |')
    return lines

def render_shared_preparation(run):
    import csv
    path=run/'preparation_coverage.csv'
    rows=list(csv.DictReader(path.open()));seen=set();groups={}
    for r in rows:
        key=(r['backbone'],r['case'])
        if key in seen:continue
        seen.add(key);v=r.get('shared_bank_total_seconds')
        try:v=float(v)
        except (ValueError,TypeError):v=None
        groups.setdefault(r['backbone'],[]).append(v if finite(v) else None)
    lines=['','**共享8-support准备成本**：每骨干/案例只记一次，不乘N/K；原支持0/1复用，额外支持2–7实际重遮RGB与原生前端处理。','',
        '| Backbone | Prepared Cases | Defined Costs | Shared Max-8 Preparation / Case (s) | Total Shared Preparation (s) |',
        '|---|---:|---:|---:|---:|']
    for b,values in sorted(groups.items()):
        defined=[v for v in values if finite(v)];all_defined=len(defined)==len(values)
        lines.append('| '+b.upper()+' | '+str(len(values))+' | '+str(len(defined))+'/'+str(len(values))+' | '+fmt(sum(defined)/len(defined) if all_defined and defined else None)+' | '+fmt(sum(defined) if all_defined else None)+' |')
    return lines

def gradient_lines(run):
    path=run/'gradient_step1_diagnostic.json'
    if not path.exists():return ['','首步梯度方向诊断：NA（尚未导出；不从支持loss推断梯度方向）。']
    g=read(path);require(g['labels_loaded'] is False and g['GPU_used'] is False,'Gradient diagnostic boundary')
    lines=['','**首步更新方向诊断**：用封存W0/W1与固定SGD学习率重建g0，不读GT；相对N2的方向/范数不等同三维正确性。均值仅在完整且可定义的来源/受试者组上计算，缺失仍列分母。','',
        '| Backbone | Domain | N | Norm Ratio vs. N2 | Cosine vs. N2 | Defined Groups (Norm / Cosine) |',
        '|---|---|---:|---:|---:|---|']
    for b in ['duomo','genmo']:
        for ds in ['bedlam','emdb']:
            for n in COUNTS:
                stat=g['groups'][b][ds][str(n)];nr=stat['norm_ratio_vs_n2'];cs=stat['cosine_vs_n2']
                lines.append('| '+b.upper()+' | '+ds.upper()+' | '+str(n)+' | '+fmt(nr['defined_group_mean'])+' | '+fmt(cs['defined_group_mean'])+' | '+str(nr['group_count'])+'/'+str(nr['expected_groups'])+' / '+str(cs['group_count'])+'/'+str(cs['expected_groups'])+' |')
    return lines

def append_reports(run):
    summary=read(run/'summary.json');audit_result=read(run/'final_numerical_audit.json')
    require(summary['complete'] and audit_result['complete'] and audit_result['passed'],'Numerical audit incomplete')
    require(audit_result['summary_sha256']==sha(run/'summary.json') and audit_result['protocol_sha256']==sha(run/'protocol.json'),'Audit is stale')
    reviews=visual_gate(run)  # Never required by --audit/--plots, only actual append.
    path=ROOT/'skills/081_20261027_ttt_update_horizon_diagnosis.md'
    followups=[ROOT/'skills/validation/064_20261010_1024_training_closed_loop_results.md',ROOT/'skills/validation/080_20261025_gem_meta_outer_constraint_budget_results.md']
    require(all(p.exists() for p in [path,*followups]),'Only existing Markdown may be edited')
    old=path.read_text();manual=retained_manual(old)
    lines=[SECTION,'',
        '本节为独立运行assets/runs/ttt_support_count_v1，复用同一24条已观察诊断面板与seed11/final1024；固定A和原骨干，不进行Meta重训。原支持0/1与部署输入张量不变；额外支持真实重遮RGB并重提条件，按嵌套前缀比较N=1/2/4/8。N1固定取原support0，无效果筛选。','',
        'N×K=24仅匹配支持生成/反传的等价视图数量，不匹配autograd调用数或端到端耗时。每块均值一次反传，在同一W累积，全部N支持完成后一次SGD。原A按N2/K3训练，更多支持及其他K均属推理更新分布外推。']
    for b in ['duomo','genmo']:
        for ds in ['bedlam','emdb']:lines+=render_domain(b,ds,summary['models'][b]['domains'][ds])
    lines+=render_shared_preparation(run)+gradient_lines(run)
    resource=audit_result.get('resource_migration',{})
    resource_note=('资源由GPU2–3扩展至GPU0–3。'+str(resource.get('legacy_directory_count',0))+'个旧完成目录按旧protocol及逐文件SHA白名单验收，其余目录按当前protocol；旧/新worker AST除GPU UUID权限及对应常量报错文字外完全一致。权重、输入、面板和损失/更新配置未变；已有结果未重跑，GPU资源与共享执行只影响实测调度成本。同GPU最多两个独立进程，W/RNG/梯度互不共享，非DDP；混合阶段成本不能作为专用卡时延或方法速度优势。'
        if resource.get('predecessor') else '所有目录按同一封存执行版本验收。')
    lines+=['','### 10.5 验收、图表与解释边界','',resource_note,'',
        f'封存/状态一致性验收通过：{audit_result["artifact_count"]}份预测/评测，所有恢复文件SHA已复核；在线二维更新与离线三维评分分进程，实际逐NPZ核对根轨迹、相机、帧号/时间和拓扑。NA是支持资格或指标定义边界，不会被视为成功。',
        '', '详见[数值验收](../assets/runs/ttt_support_count_v1/final_numerical_audit.json)、[完整指标](../assets/runs/ttt_support_count_v1/summary.json)、[案例表](../assets/runs/ttt_support_count_v1/case_metrics.csv)、[覆盖统计](../assets/runs/ttt_support_count_v1/preparation_coverage.csv)、[实际定性审核](../assets/runs/ttt_support_count_v1/visualization/review.json)、[实际曲线审核](../assets/runs/ttt_support_count_v1/plots/review.json)。',
        '', '共同可评子集依每个N-vs-N2配对而变，不能比较不同子集的绝对优劣。已验证冻结回退策略是完整部署策略，不能包装为不可用N支持的适应收益。数值fallback仍单列，不因冻结指标有限而称成功。',
        '', 'BEDLAM Hidden/Clear是既有人工部署遮罩投影内/外GT顶点集合；Clear不等同渲染器判断的物理可见区域，在线Visible约束来自可靠二维观测，也不等同三维Clear。两个骨干沿用各自历史深度/根定义，只在骨干内部比较支持数量。',
        '', 'EMDB是已知相机120帧分块全身评价，无自然隐藏区域GT。成本是缓存复用、共享GPU下的实测；峰值显存是最终worker会话的实测峰值；未中断时该会话覆盖整条N轨迹，若恢复则未跨会话合并，各K也并非独立测量。初始化/末次端到端同属最终会话，不能当作恢复后全轨迹成本。末步支持loss对应更新前W(K−1)，不是另测L(WK)；无更新/未测项保持NA。',
        '', '本轮是已观察面板上的机制诊断，不是独立benchmark；N同时改变覆盖、支持相关性、目标数量及梯度，不能仅以支持拟合改善推断三维迁移。DuoMo转换器的人体模型官方身份未核验，冻结骨干预训练来源重叠未全面审计。']
    plot_export=read(run/'plots/export.json')
    for item in plot_export['plots']:
        rel=Path(item['path']).relative_to(ROOT)
        lines+=['',f'![{item.get("kind","Support-count diagnostic")}](../{rel})']
    lines+=['',MANUAL_START,manual,MANUAL_END,'']
    # Replace only this owned section; preserve later headings and manual analysis.
    if '\n'+SECTION in old:
        a=old.index('\n'+SECTION);following=old.find('\n## ',a+2)
        main_text=old[:a].rstrip()+'\n\n'+'\n'.join(lines)+(old[following:] if following>=0 else '')
    else:main_text=old.rstrip()+'\n\n'+'\n'.join(lines)
    updates={path:main_text}
    for p in followups:
        start='### Support-count follow-up (2026-10-28)';end='<!-- /support-count-follow-up-20261028 -->'
        block=start+'\n\n固定现有seed11/final1024，已完成N=1/2/4/8、K=3/10及N×K=24配对诊断，未重训。完整主分析、不同配对的共同完整组敏感性、验证冻结回退策略、实际成本和视觉审核统一见[081报告第10节](../081_20261027_ttt_update_horizon_diagnosis.md)。不可用N保持NA，不视为成功；原正式训练及历史结果不变。\n\n'+end
        updates[p]=replace_owned_block(p.read_text(),start,end,block)
    for p,text in updates.items():_atomic_text(p,text)
    write(run/'report_append_receipt.json',dict(complete=True,reporting_source_sha256=sha(__file__),
        summary_sha256=sha(run/'summary.json'),numerical_audit_sha256=sha(run/'final_numerical_audit.json'),
        actual_visual_reviews=reviews,reports=[dict(path=str(p),sha256=sha(p)) for p in updates],updated=time.time()))
    print('APPENDED_EXISTING_REPORTS',path,flush=True)

def self_test(run):
    import copy
    # Synthetic objects only; never writes a Markdown file or visual approval.
    row=dict(mode='fixed_K',N=8,K=3,case_count=2,group_count=2,metrics={MAIN['bedlam']:None},
        paired_vs_n2={},paired_vs_k0={},availability=dict(defined_metric_cases=0,successful_cases=0,unavailable_cases=['a','b'],numeric_fallback_cases=[]),
        common_eligible_sensitivity=dict(case_count=0,group_count=0,comparison={}),
        operational_frozen_fallback_secondary=dict(metrics={MAIN['bedlam']:10.},paired_vs_n2={},replacement_cases=['a','b']),
        costs={k:dict(case_mean=None) for k in ['actual_updates','actual_autograd_calls','actual_support_forward_views','actual_support_equivalent_backward_views','prefix_adaptation_seconds','snapshot_generation_seconds','worker_peak_memory_gib','unique_target_count','summed_target_count','final_support_loss','final_aggregate_gradient_norm','final_weight_norm','final_weight_rms','worker_cached_input_load_seconds','worker_initialization_seconds']})
    d=dict(rows=[row],case_count=2,group_count=2);text='\n'.join(render_domain('duomo','bedlam',d))
    require('NA' in text and '0/2' in text and '10.000' in text and '| nan' not in text,'NA/common schema')
    require(fmt(None)=='NA' and fmt(float('nan'))=='NA' and ci([None,1])=='NA','Safe formatting')
    common=copy.deepcopy(row);common['N']=4
    common['common_eligible_sensitivity']=dict(case_count=1,group_count=1,comparison={MAIN['bedlam']:dict(gain_mm=1.2,gain_ci95=[.2,2.2],group_win_rate=1.,severe_degradation_gt5mm_group_weighted=dict(rate=0.))})
    with_common='\n'.join(render_domain('duomo','bedlam',dict(rows=[row,common],case_count=2,group_count=2)))
    require('1.200 [0.200, 2.200]' in with_common and '1/2' in with_common,'Nonempty common subset must remain visible while primary is NA')
    emdb=copy.deepcopy(row);emdb['metrics']={MAIN['emdb']:None};emdb['operational_frozen_fallback_secondary']['metrics']={MAIN['emdb']:10.}
    require('MVE' in '\n'.join(render_domain('genmo','emdb',dict(rows=[emdb],case_count=2,group_count=2))),'EMDB schema')
    old='intro\n'+MANUAL_START+'\nKEEP HUMAN NOTES\n'+MANUAL_END+'\n'
    require(retained_manual(old)=='KEEP HUMAN NOTES','Manual notes must survive')
    legacy='before\n### Support-count follow-up (2026-10-28)\nold\n### Later analysis\nKEEP LATER'
    replaced=replace_owned_block(legacy,'### Support-count follow-up (2026-10-28)','END','NEW')
    require('KEEP LATER' in replaced and 'old' not in replaced,'Legacy owned-block replacement must keep later analysis')
    with tempfile.TemporaryDirectory() as temp:
        base=Path(temp)
        try:visual_gate(base)
        except FileNotFoundError:pass
        else:raise AssertionError('Missing visual reviews must block append')
        for folder,key,export_name in [('visualization','sheets','export_both.json'),('plots','plots','export.json')]:
            f=base/folder;f.mkdir();image=f/'fake.png';image.write_bytes(b'SYNTHETIC SCHEMA TEST ONLY')
            item=dict(path=str(image),sha256=sha(image),actual_image_inspection=True)
            write(f/export_name,dict(complete=True,**{key:[item]}))
            write(f/'review.json',dict(complete=True,approved=True,actual_image_inspection=True,**{key:[item]}))
        require(visual_gate(base)['plots']['media_count']==1,'Valid synthetic gate schema')
        (base/'plots/fake.png').write_bytes(b'changed')
        try:visual_gate(base)
        except AssertionError:pass
        else:raise AssertionError('Changed image SHA must block append')

    with tempfile.TemporaryDirectory() as temp:
        base=Path(temp);a=base/'old.py';b=base/'new.py'
        a.write_text("permitted={'old'}\nassert device in permitted,'old message'\nrate=.03\n")
        b.write_text("permitted={'old','new'}\nassert device in permitted,'new message'\nrate=.03\n")
        require(worker_algorithm_equivalence(a,b,['old'],['old','new'])['passed'],'Resource-only AST comparison')
        b.write_text(b.read_text().replace('rate=.03','rate=.04'))
        try:worker_algorithm_equivalence(a,b,['old'],['old','new'])
        except AssertionError:pass
        else:raise AssertionError('An algorithm change must not be normalized')
        oldproto=dict(gpu_uuids={str(g):AUTHORIZED_GPUS[str(g)] for g in [2,3]},
            source_files={'scripts/ttt_support_infer.py':'old-worker','scripts/ttt_horizon_common.py':'common'})
        newproto=dict(gpu_uuids=dict(AUTHORIZED_GPUS),
            source_files={'scripts/ttt_support_infer.py':'new-worker','scripts/ttt_horizon_common.py':'common'})
        folder=base/'predictions/duomo/a/n08';folder.mkdir(parents=True)
        binding=dict(source_files=oldproto['source_files'])
        execution=dict(complete=True,physical_gpu=2,gpu_uuid=AUTHORIZED_GPUS['2'],protocol_sha256='old-protocol')
        for name,data in [('binding.json',binding),('online_receipt.json',{'complete':True}),('execution.json',execution),('trace.json',{}),('latest.json',{})]:write(folder/name,data)
        legacy={}
        for key,name in [('binding_sha256','binding.json'),('online_receipt_sha256','online_receipt.json'),
            ('execution_sha256','execution.json'),('trace_sha256','trace.json'),('latest_sha256','latest.json')]:legacy[key]=sha(folder/name)
        legacy['milestones']={}
        for k in milestones(8):
            pred=folder/f'k{k:02d}.npz';pred.write_bytes(('SYNTHETIC ONLY '+str(k)).encode())
            side=pred.with_suffix('.json');write(side,{})
            metric=base/'evaluation/duomo/a/n08'/f'k{k:02d}.json';write(metric,{})
            legacy['milestones'][str(k)]=dict(prediction_sha256=sha(pred),receipt_sha256=sha(side),metric_sha256=sha(metric))
        context=dict(current=newproto,current_sha256='new-protocol',old=oldproto,old_sha256='old-protocol',legacy={'duomo/a/n08':legacy})
        require(execution_version(base,context,folder,'duomo','a',8,binding,execution)[1]['grandfathered'],'Exact legacy directory accepted')
        disallowed=dict(context,legacy={})
        try:execution_version(base,disallowed,folder,'duomo','a',8,binding,dict(execution,protocol_sha256='new-protocol'))
        except AssertionError:pass
        else:raise AssertionError('Old source must not be allowed outside completed whitelist')
        (folder/'trace.json').write_text('changed bytes')
        try:execution_version(base,context,folder,'duomo','a',8,binding,execution)
        except AssertionError:pass
        else:raise AssertionError('Changed legacy artifact must be rejected')

    result=dict(complete=True,passed=True,source_sha256=sha(__file__),CPU_only=True,synthetic_only=True,
        tests=['NA-primary-and-zero-common-safe','nonempty-common-visible-with-NA-primary','EMDB-schema','operational-policy-distinct','NA-CI-safe','manual-conclusions-retained','legacy-later-sections-retained','missing-visual-gate-blocks','all-exported-media-covered','changed-media-SHA-blocks','resource-only-AST-equivalence','algorithm-change-rejected','legacy-completed-exact-accepted','legacy-source-without-whitelist-rejected','changed-legacy-artifact-rejected'],
        Markdown_written=False,actual_visual_approval_written=False)
    write(Path(run)/'preflight/finalize_schema_tests.json',result);print('FINALIZE_SCHEMA_TESTS_PASSED');return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=RUN)
    p.add_argument('--audit',action='store_true');p.add_argument('--plots',action='store_true')
    p.add_argument('--append-reports',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test(a.run)
    if a.audit:audit(a.run)
    if a.plots:plots(a.run)
    if a.append_reports:append_reports(a.run)
if __name__=='__main__':main()
