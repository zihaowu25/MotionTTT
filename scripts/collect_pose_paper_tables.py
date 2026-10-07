"""Evidence-bound development tables; never fills unmeasured held-out scores."""
import argparse,json,os,sys,csv,re
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.runtime import sha256_file
NAMES={'full_hidden_pve_mm':'PVE-H (Full, mm)','full_raster_clear_pve_mm':'PVE-Clear (Full, mm)','full_all_pve_mm':'PVE-All (Full, mm)','hidden_595_pve_mm':'PVE-H (595, mm)','visible_595_pve_mm':'PVE-V (595, mm)','all_595_pve_mm':'PVE-All (595, mm)','lod21_centered_mpjpe_mm':'MPJPE (Aux-21, mm)','velocity_error_mm_s':'Vel. Err. (595, mm/s)','boundary_velocity_error_mm_s':'Boundary Vel. Err. (595, mm/s)','acceleration_error_mm_s2':'Accel. Err. (595, mm/s²)','full_velocity_error_mm_s':'Vel. Err. (Full, mm/s)','full_boundary_velocity_error_mm_s':'Boundary Vel. Err. (Full, mm/s)','full_acceleration_error_mm_s2':'Accel. Err. (Full, mm/s²)','lod21_velocity_error_mm_s':'Vel. Err. (Aux-21, mm/s)','root_error_mm':'Root Err. (mm)'}

def source_values(records,variant,field):
    groups=defaultdict(list)
    for r in records:
        m=r['metrics'].get(variant,{})
        if m.get(field) is not None:groups[r['source_group']].append(float(m[field]))
    return {k:float(np.mean(v)) for k,v in groups.items()}

def paired(records,variant,reference_records,reference_variant,field,seed=20261007):
    base={r['id']:r for r in reference_records};groups=defaultdict(list)
    for r in records:
        other=base.get(r['id']);a=r['metrics'].get(variant,{})
        b=other['metrics'].get(reference_variant,{}) if other else {}
        if a.get(field) is not None and b.get(field) is not None:
            assert r['source_group']==other['source_group'];groups[r['source_group']].append(float(b[field]-a[field]))
    v={k:float(np.mean(x)) for k,x in groups.items()};a=np.array([v[k] for k in sorted(v)])
    if not len(a):return {'gain_mm':None,'CI95':None,'sources':0,'source_win_rate':None,'by_source':{}}
    rng=np.random.default_rng(seed);boot=a[rng.integers(len(a),size=(10000,len(a)))].mean(1)
    return {'gain_mm':float(a.mean()),'CI95':np.quantile(boot,[.025,.975]).tolist(),'sources':len(a),'source_win_rate':float((a>0).mean()),'by_source':v,'statistical_role':'development descriptive, not unseen confirmatory'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--reference',default='fixed_similarity');p.add_argument('--debug',action='store_true');x=p.parse_args();os.environ['MOTIONTTT_POSE_RUN']=x.run_id
    from motionttt.pose_recovery.runtime import OUT,gate,write,rows
    plan=gate();assert plan['debug_only']==x.debug;expected={r['job']['id'] for r in rows(None,False)};runs={};bindings={};training={}
    for f in sorted((OUT/'evaluation').glob('*.json')):
        data=json.loads(f.read_text())
        if 'records' not in data:continue
        checkpoint=OUT/'training'/f.stem/'final.pt';receipt=json.loads(checkpoint.with_name('receipt.json').read_text());assert receipt['complete'] and data['checkpoint_sha256']==sha256_file(checkpoint)==receipt['checkpoint_sha256'];assert data['debug_only']==x.debug
        assert {r['id'] for r in data['records']}==expected and len(data['records'])==len(expected)
        for r in data['records']:
            source=OUT/'predictions'/f.stem/r['id']/'receipt.json';assert sha256_file(source)==r['prediction_receipt_sha256'];s=json.loads(source.read_text());assert s['labels_read'] is False and s['plan_sha256']==sha256_file(OUT/'plan.json')
        runs[f.stem]=data['records'];bindings[f.stem]={'evaluation_sha256':sha256_file(f),'checkpoint_sha256':data['checkpoint_sha256']};training[f.stem]={k:receipt.get(k) for k in ['optimizer_updates','presentations','requested_optimizer_updates','seconds','peak_memory_gib','resumed_this_invocation']}
    output=[];source_tables={};fixed=runs.get(x.reference)
    for name,records in runs.items():
        for policy in ['all','historical','varied']:
            rr=[r for r in records if policy=='all' or r['policy']==policy]
            for variant in sorted({v for r in rr for v in r['metrics']}):
                values={};details={}
                for field,title in NAMES.items():
                    v=source_values(rr,variant,field);values[title]=float(np.mean(list(v.values()))) if v else None;details[field]=v
                measured=[r['metrics'][variant] for r in rr if variant in r['metrics']];hidden=[m['full_hidden_pve_mm'] for m in measured if m.get('full_hidden_pve_mm') is not None]
                comparisons={'vs_B0':paired(rr,variant,rr,'B0','full_hidden_pve_mm')}
                if fixed is not None:comparisons['vs_'+('M0' if x.reference=='fixed_similarity' else x.reference)]=paired(rr,variant,fixed,'TTT','full_hidden_pve_mm')
                item={'Method':name,'Variant':variant,'Input Track':policy,'Sources':len(details['full_hidden_pve_mm']),'Total Conditions':len(rr),'Scorable Conditions':len(hidden),'Input Failures':sum(r['input_unavailable'] for r in rr),'Fallbacks':sum(m['status']=='fallback' for m in measured) if variant!='B0' else 0,'NA Hidden Conditions':len(rr)-len(hidden),'PVE-H P95 (Full, mm)':float(np.quantile(hidden,.95)) if hidden else None,**values}
                for baseline,comp in comparisons.items():
                    item['ΔPVE-H '+baseline+' (Full, mm)']=comp['gain_mm'];item['CI95 '+baseline]=comp['CI95'];item['Source Win Rate '+baseline]=comp['source_win_rate']
                key=name+'/'+variant+'/'+policy;source_tables[key]={'metrics':details,'comparisons':comparisons};output.append(item)
    seed_groups=defaultdict(list)
    for row in output:
        match=re.fullmatch(r'(.+)_seed(11|29|47)_n(\d+)',row['Method'])
        if match:seed_groups[(match[1],match[3],row['Variant'],row['Input Track'])].append(row)
    aggregate=[]
    for (name,budget,variant,policy),items in seed_groups.items():
        if len(items)!=3:continue
        row={'Method':name,'Train Updates':int(budget),'Variant':variant,'Input Track':policy,'Seeds':3}
        for field,title in NAMES.items():
            arrays=[source_tables[r['Method']+'/'+variant+'/'+policy]['metrics'][field] for r in items];common=set.intersection(*[set(a) for a in arrays]);sv=np.array([np.mean([a[s] for a in arrays]) for s in sorted(common)])
            row[title]=float(sv.mean()) if len(sv) else None;means=[r[title] for r in items if r[title] is not None];row[title+' Seed SD']=float(np.std(means,ddof=1)) if len(means)==3 else None
        aggregate.append(row)
    report={'plan_sha256':sha256_file(OUT/'plan.json'),'collector_sha256':sha256_file(Path(__file__)),'bindings':bindings,'rows':output,'three_seed_aggregates':aggregate,'source_tables':source_tables,'training_receipts':training,'debug_only':x.debug,'reference_checkpoint':x.reference,'track':'development selection only','new_unseen_test_completed':False,'actual_visual_review_completed':False,'formal_paper_acceptance_complete':False,'CSV_NA_rule':'unmeasured field is TBD; undefined metric is NA'}
    write(OUT/'summary/paper_development_tables.json',report)
    if output:
        fields=list(dict.fromkeys(k for r in output for k in r));csvfile=OUT/'summary/paper_development_tables.csv'
        with csvfile.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for r in output:w.writerow({k:('NA' if v is None else json.dumps(v) if isinstance(v,list) else v) for k,v in r.items()})
    print('validated development table rows',len(output),'three-seed groups',len(aggregate),'unseen test not completed',flush=True)

if __name__=='__main__':main()
