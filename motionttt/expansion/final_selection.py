"""Predeclared post-E3 engineering gates; development is selection, not new test."""
import json
from .common import *
from .selection import compare
from .stability import lock,name,configuration

def summarize():
    p=lock();records=json.loads((OUT/'evaluation/development/all/records.json').read_text());candidates={}
    for candidate in p['candidates']:
        settings=[('sgd',n,None) for n in (1,3,5)]+[('clip',3,None),('bound',3,None)]+[('sgd',3,t) for t in p['trend_supports']]
        for policy,steps,trend in settings:
            cfgs=[configuration(candidate,bs,ss,policy,steps,trend) for ss,bs in p['three_seed_pairs']]
            names=[name(c) for c in cfgs];key=f"{candidate['name']}_{trend or 'default'}_{policy}_{steps}"
            result=compare(records,names)
            result.update(configurations=cfgs,against_O2=compare(records,names,'O2_time_budget'))
            active=[]
            for variant in names:
                receipts=list((OUT/'predictions').glob('*/'+variant+'/receipt.json'))
                count=0
                for path in receipts:
                    receipt=json.loads(path.read_text());trace=receipt.get('trace',[])
                    norm=receipt.get('final_weight_norm',trace[-1].get('weight_norm',0) if trace else 0)
                    count+=int(receipt['status']=='complete' and norm>0)
                active.append(count)
            result['conditions_with_actual_nonzero_fast_weight_by_seed']=active
            result.setdefault('rules',{})['nonzero_TTT_update_in_each_seed']=all(count>0 for count in active)
            result['eligible']=result.get('eligible',False) and all(result['rules'].values())
            candidates[key]=result
    qualified=[(k,v) for k,v in candidates.items() if v['eligible']]
    qualified.sort(key=lambda item:(-item[1]['gain_mm'],item[0]))
    profile=OUT/'cost_profile/summary.json';profiles=json.loads(profile.read_text()) if profile.exists() else None
    for key,item in candidates.items():
        item['isolated_median_seconds']=profiles['methods'].get(item['methods'][0],{}).get('median_seconds') if profiles else None
        item['shared_trajectory_seconds_not_deployment_latency']=item.pop('seconds',None)
    if len(qualified)>1 and qualified[0][1]['gain_mm']-qualified[1][1]['gain_mm']<.25:
        if any(v['isolated_median_seconds'] is None for _,v in qualified[:2]):raise RuntimeError('Close candidates require actual isolated cost before tie break')
        qualified[:2]=sorted(qualified[:2],key=lambda item:(item[1]['isolated_median_seconds'],item[0]))
    result={'stage':'post_E3_development_selection','plan_sha256':sha256_file(OUT/'plan.json'),'E3_plan_sha256':sha256_file(OUT/'E3/plan.json'),'candidates':candidates,'promoted':[k for k,_ in qualified[:2]],'training_required':bool(qualified),'new_source_evaluation_required':bool(qualified),'development_used_for_selection':True,'old_sealed_not_used':True,'formal_new_source_results_exist':False,'completion':False,'no_candidate_policy':'stop expansion training and deliver complete mechanism/stability/visual negative report'}
    write(OUT/'E3/final_selection.json',result);return result
