"""Coverage v2: original N1/N2 availability is independent of new N4 preparation."""
from pathlib import Path
import collections,json,sys,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np,torch
import paper_eval_support_coverage as old
from motionttt.experiments.gem.inference import forbid_labels
prep=old.prep;RUN=old.RUN

def summarize(rows):
 summary={}
 for bone in ['duomo','genmo']:
  summary[bone]={}
  for n in [1,2,4]:
   x=[r for r in rows if r['backbone']==bone and r['N']==n];usable=[r for r in x if r['constructible']];valid=[r for r in usable if r['used_overlap_fraction'] is not None]
   summary[bone][str(n)]=dict(expected=224,constructible=len(usable),constructible_rate=len(usable)/224,no_support_or_input_failures=224-len(usable),mean_used_unique_targets_all224=float(np.mean([r['used_targets'] for r in x])),mean_used_target_occurrences_all224=float(np.mean([r['used_target_occurrences'] for r in x])),mean_overlap_fraction_constructible=float(np.mean([r['used_overlap_fraction'] for r in valid])) if valid else None)
 return summary

def main():
 torch.set_num_threads(1);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]);tests=old.self_test()
 case_list=RUN/'data/supports/bedlam224_cases.json';items=prep.read(case_list)['cases'];assert len(items)==224
 index_path=ROOT/'assets/runs/occluded_pose_ttt_v3/formal_paper_20261009_v2/episode_index.json';index=prep.read(index_path);lookup={r['job']['id']:r for r in index};assert len(lookup)==len(index)
 for bone in ['duomo','genmo']:
  receipts=list((RUN/'data/supports/prepared'/bone).glob('*/receipt.json'));assert len(receipts)==224 and all(prep.read(p).get('complete') for p in receipts)
 rows=[];unavailable_prefixes=[]
 with forbid_labels():
  for bone in ['duomo','genmo']:
   for item in items:
    case=prep.read(item['path']);rp=RUN/'data/supports/prepared'/bone/case['name']/'receipt.json';r=prep.read(rp)
    original=case['bindings'].get(bone,{})
    provenance=dict(case_binding_present=bool(original),case=old.ref(Path(item['path'])))
    if bone=='duomo':
     native=index and lookup[case['id']];provenance.update(native_original_index=old.ref(index_path),native_original_id=case['id'],native_status=native['status'])
     resolved={}
     if native['status']!='input_failure' and 'bank' in native:
      resolved={key:dict(path=native[key],sha256=native[key+'_sha256']) for key in ['bank','cache']}
      if 'bank' in original:assert original['bank']==resolved['bank']
     original=resolved;provenance['resolved_original_refs']=resolved
    elif case['input_status'].get(bone)!='input_failure' and not original:
     raise ValueError('Available native GENMO input lacks bound original episode: '+case['name'])
    after={k:dict(path=r[k],sha256=r[k+'_sha256']) for k in ['bank','episode'] if k in r}
    om,oa,oh,O0=old.load_native(original,bone);masks,anchors,hashes,O=old.load_native(after,bone)
    if len(masks)!=r['available_supports']:raise ValueError('N4 receipt support availability differs')
    prefix_checked=bool(hashes) or not oh
    if hashes and hashes[:len(oh)]!=oh:raise ValueError('Available N4 prefix differs from original native inputs')
    if oh and not hashes:unavailable_prefixes.append(dict(case=case['name'],backbone=bone,N4_status=r['status'],original_supports=len(om),reason='N4 input unavailable; original N1/N2 remain independently valid'))
    for mm,aa,oo in [(om,oa,O0),(masks,anchors,O)]:
     if oo is not None:
      for m,a in zip(mm,aa):
       if m.shape!=oo.shape or a.shape!=oo.shape or np.any(m&~oo) or np.any(a&~oo) or np.any(m&a):raise ValueError('Native target/anchor legality differs')
    base=dict(case=case['name'],id=case['id'],backbone=bone,source_group=case.get('source_group'),case_descriptor=old.ref(Path(item['path'])),N4_receipt=old.ref(rp),N4_status=r['status'],original_support_count=len(om),original_input_provenance=provenance,original_prefix_hashes=oh,N4_original_prefix_hashes=hashes[:len(oh)],N4_prefix_bitwise_verified=True if prefix_checked else None,N4_prefix_verification_unavailable=not prefix_checked,topology_points=595 if bone=='duomo' else 17,target_index_definition='unique(frame_id,point_or_joint_index)',labels_read=False)
    for n in [1,2,4]:
     selected=(om,oa,O0) if n<=2 else (masks,anchors,O)
     rows.append(dict(base,coverage_input='original_native_N2' if n<=2 else 'new_N4_preparation',**old.prefix_stats(*selected,n)))
 checks=[r for r in rows if r['case']=='b0216_leg' and r['backbone']=='duomo'];assert len(checks)==3
 assert all(r['constructible'] and r['actual_available_supports']==2 for r in checks if r['N']<=2)
 assert all(not r['constructible'] and r['N4_status']=='input_failure' and r['used_targets']==0 for r in checks if r['N']==4)
 tests.update(original_N1_N2_independent_of_N4_failure=True,actual_b0216_native_N2_preserved=True,all_available_N4_prefixes_exact=True)
 previous=RUN/'data/supports/coverage_statistics.json';archive=RUN/'data/supports/coverage_statistics_v1.json'
 if not archive.exists():shutil.copy2(previous,archive)
 assert prep.sha(previous)==prep.sha(archive)
 result=dict(schema='paper_support_evidence_coverage_v2',complete=True,expected=1344,actual=len(rows),source_script=old.ref(Path(__file__)),previous_source_script=old.ref(Path(old.__file__)),case_list=old.ref(case_list),labels_read=False,all_available_N4_prefixes_verified=True,N4_unavailable_original_prefixes=unavailable_prefixes,
  migration=dict(previous_statistics=old.ref(archive),reason='Original native N1/N2 cannot inherit new N4 preparation failures. Resolve DuoMo original N2 using the same authoritative episode index as the production Runtime, preserving all sealed descriptors, N4 receipts, predictions and metric scores.',no_numerical_inputs_changed=True,no_predictions_changed=True,no_N4_failure_reclassification=True),
  definitions=dict(unique='Distinct(frame,point or joint) target index.',summed='Each target observation once per support task.',overlap='(sum-union)/sum; NA for empty target sets.',used='N1/N2 use their original native input availability; N4 uses the new N4 receipt independently. Used counts zero when the requested support set is unavailable.',interpretation='Coverage proxy, not semantic information or FLOPs. DuoMo595 and GENMO17 must be summarized separately.'),self_tests=tests,summary=summarize(rows),rows=rows)
 out=RUN/'data/supports/coverage_statistics_v2.json';assert not out.exists();prep.write(out,result);print(json.dumps(result['summary'],indent=2));print('V2_OUTPUT',str(out),prep.sha(out))
if __name__=='__main__':main()
