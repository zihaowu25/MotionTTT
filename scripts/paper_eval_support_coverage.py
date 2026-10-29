"""Label-free support-evidence coverage for nested N=1/2/4 paper comparisons."""
from pathlib import Path
import argparse,collections,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import paper_eval_support_prepare as prep
from motionttt.data.episode_bank import load_episode_bank,task_state
from motionttt.experiments.gem.inference import forbid_labels
from motionttt.ttt.episodic import restrict_recovery_observations
RUN=prep.RUN
def ref(p):return dict(path=str(p),sha256=prep.sha(p))
def load_native(binding,bone):
 if bone=='genmo':
  if 'episode' not in binding:return [],[],[],None
  p=binding['episode']['path'];assert prep.sha(p)==binding['episode']['sha256']
  raw=torch.load(p,map_location='cpu',weights_only=True);assert raw['contains_labels'] is False
  e=restrict_recovery_observations(raw)
  return [s['target_mask'].numpy() for s in e['supports']],[s['anchors'].numpy() for s in e['supports']],[
   prep.legacy.object_sha(s) for s in raw['supports']],e['reliable_visible'].numpy()
 if 'bank' not in binding:return [],[],[],None
 p=binding['bank']['path'];assert prep.sha(p)==binding['bank']['sha256']
 e,_=load_episode_bank(p,'cpu');assert e.labels is None
 return [s.target_mask.numpy() for s in e.support],[s.task.context.allowed.numpy() for s in e.support],[
  prep.legacy.object_sha(task_state(s.task))+prep.legacy.object_sha(s.target_mask) for s in e.support],e.O.numpy()
def prefix_stats(masks,anchors,O,N):
 available=len(masks);selected=min(N,available);prefix=masks[:selected]
 if prefix:
  assert all(x.dtype==bool and x.shape==prefix[0].shape for x in prefix)
  union=np.logical_or.reduce(prefix);unique=int(union.sum());total=sum(int(x.sum()) for x in prefix)
  ashape=prefix[0].shape
 else:
  unique=total=0;ashape=None
 constructible=available>=N
 return dict(N=N,actual_available_supports=available,constructed_prefix_supports=selected,
     constructible=constructible,support_target_counts=[int(x.sum()) for x in prefix],
     support_anchor_counts=[int(x.sum()) for x in anchors[:selected]],
     target_sum_count=total,target_union_unique_count=unique,
     overlap_fraction=(total-unique)/total if total else None,
     used_targets=unique if constructible else 0,used_target_occurrences=total if constructible else 0,
     used_overlap_fraction=(total-unique)/total if constructible and total else None,
     reliable_observation_universe_count=int(O.sum()) if O is not None else None,
     used_target_universe_fraction=unique/int(O.sum()) if constructible and O is not None and O.sum() else None,
     target_index_shape=list(ashape) if ashape else None,
     support_statistics=[dict(index=i,targets=int(m.sum()),anchors=int(a.sum()),target_frames=int(m.any(1).sum()),
         target_anchor_self_overlap=int((m&a).sum()),
         minimum_anchors_on_target_frames=int(a[m.any(1)].sum(1).min()) if m.any() else 0)
         for i,(m,a) in enumerate(zip(prefix,anchors[:selected]))],
     NA_reason='No constructed supervised target occurrences' if not total else None,
     no_support_fallback=not constructible)
def self_test():
 a=np.array([[1,0],[0,1]],bool);b=np.array([[1,0],[1,0]],bool)
 x=prefix_stats([a,b],[~a,~b],np.ones_like(a),2)
 assert x['target_sum_count']==4 and x['target_union_unique_count']==3 and x['overlap_fraction']==.25 and x['used_targets']==3
 x=prefix_stats([a,b],[~a,~b],np.ones_like(a),4)
 assert not x['constructible'] and x['used_targets']==0 and x['used_target_occurrences']==0 and x['used_overlap_fraction'] is None
 x=prefix_stats([],[],None,1);assert x['overlap_fraction'] is None and x['used_targets']==0
 return dict(overlap_and_union_known_case=True,unavailable_N4_uses_zero_targets=True,empty_domain_NA=True)
def main(args):
 tests=self_test()
 if args.self_test_only:
  print(json.dumps(tests));return
 torch.set_num_threads(1);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
 case_list=RUN/'data/supports/bedlam224_cases.json';items=prep.read(case_list)['cases'];assert len(items)==224
 for bone in ['duomo','genmo']:
  receipts=list((RUN/'data/supports/prepared'/bone).glob('*/receipt.json'))
  if len(receipts)!=224 or any(not prep.read(p).get('complete') for p in receipts):raise ValueError('Every224 support-preparation state must be closed before coverage statistics')
 rows=[]
 with forbid_labels():
  for bone in ['duomo','genmo']:
   for item in items:
    case=prep.read(item['path']);rp=RUN/'data/supports/prepared'/bone/case['name']/'receipt.json';r=prep.read(rp)
    original=case['bindings'].get(bone,{})
    after={k:dict(path=r[k],sha256=r[k+'_sha256']) for k in ['bank','episode'] if k in r}
    om,oa,oh,O0=load_native(original,bone);masks,anchors,hashes,O=load_native(after,bone)
    if hashes[:len(oh)]!=oh:raise ValueError('Original native support prefix changed')
    if len(masks)!=r['available_supports']:raise ValueError('Receipt support availability differs')
    if O is not None:
     for m,a in zip(masks,anchors):
      if m.shape!=O.shape or a.shape!=O.shape or np.any(m&~O) or np.any(a&~O) or np.any(m&a):raise ValueError('Target/anchor legality differs from online view')
    base=dict(case=case['name'],id=case['id'],backbone=bone,source_group=case.get('source_group'),
       case_descriptor=ref(Path(item['path'])),N4_receipt=ref(rp),N4_status=r['status'],
       original_support_count=len(om),original_prefix_hashes=oh,N4_original_prefix_hashes=hashes[:len(oh)],
       original_prefix_bitwise_verified=True,topology_points=595 if bone=='duomo' else 17,
       target_index_definition='unique(frame_id,point_or_joint_index)',labels_read=False)
    for n in [1,2,4]:rows.append(dict(base,**prefix_stats(masks,anchors,O,n)))
 summary={}
 for bone in ['duomo','genmo']:
  summary[bone]={}
  for n in [1,2,4]:
   x=[r for r in rows if r['backbone']==bone and r['N']==n];usable=[r for r in x if r['constructible']]
   valid=[r for r in usable if r['used_overlap_fraction'] is not None]
   summary[bone][str(n)]=dict(expected=224,constructible=len(usable),constructible_rate=len(usable)/224,
     no_support_or_input_failures=224-len(usable),
     mean_used_unique_targets_all224=float(np.mean([r['used_targets'] for r in x])),
     mean_used_target_occurrences_all224=float(np.mean([r['used_target_occurrences'] for r in x])),
     mean_overlap_fraction_constructible=float(np.mean([r['used_overlap_fraction'] for r in valid])) if valid else None)
 result=dict(schema='paper_support_evidence_coverage_v1',complete=True,expected=1344,actual=len(rows),
    source_script=ref(Path(__file__)),case_list=ref(case_list),labels_read=False,original_prefixes_all_verified=True,
    definitions=dict(unique='A distinct original deployment observation indexed by(frame,point or joint).',
      summed='The same observation counts once for every support task supervising it.',
      overlap='(sum_count-union_unique_count)/sum_count; NA when sum_count=0.',
      used='Eligible for the requested support design; zero when requestedN cannot be constructed, including retained actual input failures. This is not a count of successful gradient updates.',
      interpretation='Coverage proxy only; repeated observations can have different image contexts. Counts are not independent semantic information or FLOPs.',
      backbone_comparison='DuoMo595 surface correspondences and GENMO17 COCO joints must be summarized separately.'),
    self_tests=tests,summary=summary,rows=rows)
 out=RUN/'data/supports/coverage_statistics.json';prep.write(out,result);print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test-only',action='store_true');main(p.parse_args())
