"""Read-only historical exposure and formal-Meta source exclusion for the prospectively locked new seven."""
from pathlib import Path
import collections,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import paper_eval_tracked_bridge as b
from motionttt.data.manifests import GROUP_KEYS
OUT=b.OUT
def digest_rows(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def add_known(known,row):
 for k in GROUP_KEYS:
  if row.get(k):known[k].add(str(row[k]))
 if row.get('motion_sha256'):known['motion_sha256'].add(row['motion_sha256'])
 if row.get('source_motion_id'):known['AMASS_actor_prefix'].add('/'.join(row['source_motion_id'].split('/')[:2]))
def main():
 plan=b.read(OUT/'qualification_plan.json');selection=b.read(OUT/'seven_source_selection.json')
 known={k:set() for k in [*GROUP_KEYS,'motion_sha256','AMASS_actor_prefix']};evidence=[];allrows=[];aliases={};training=[]
 for ref in plan['historical_manifests']:
  path=Path(ref['path']);assert b.sha(path)==ref['sha256']
  rows=[b.read_json_line if False else json.loads(x) for x in path.read_text().splitlines() if x.strip()]
  from motionttt.paths import rebase_dataset_references
  rows=[rebase_dataset_references(x) for x in rows]
  for row in rows:add_known(known,row)
  allrows+=rows;evidence.append(dict(**b.ref(path),kind='historical_prepared_clip_registry',rows=len(rows)))
 A=ROOT/'assets/runs/occluded_pose_ttt_v3/formal_paper_20261009_v2';indexpath=A/'episode_index.json';index=b.read(indexpath)
 for entry in index:
  job=entry['job'];row=job['row'];aliases[job['id']]=row;add_known(known,row)
 evidence.append(dict(**b.ref(indexpath),kind='historical_DuoMo_all_training_and_observed_development_episode_index',conditions=len(index),unique_source_rows=len({x['job']['row']['candidate_id'] for x in index})))
 # Previously observed source-disjoint seven-source panel is also excluded.
 hp=ROOT/'assets/paper_evaluation/sealed_v3/preparation_plan.json';historic=b.read(hp)
 for entry in historic['jobs']:
  row=entry['row'];add_known(known,row);aliases[entry['id']]=row
 evidence.append(dict(**b.ref(hp),kind='previously_observed_seven_source_panel',conditions=len(historic['jobs'])))
 formal=b.read(ROOT/'assets/runs/paper_evaluation_20261029_v1/plan.json');observed=[]
 for entry in formal['cases']:
  case=b.read(entry['path'])
  if case['dataset']=='bedlam':observed.append(case['id']);add_known(known,case)
 evidence.append(dict(**b.ref(ROOT/'assets/runs/paper_evaluation_20261029_v1/plan.json'),kind='current_observed_development_224',bedlam_conditions=len(observed),IDs_sha256=digest_rows(sorted(observed))))
 for policy in ['similarity_historical','similarity_varied']:
  for seed in [11,29,47]:
   path=A/'training'/f'{policy}_seed{seed}_n1024/receipt.json'
   if not path.exists():continue
   d=b.read(path);attempted=[x['condition_id'] for x in d['trace'] if x.get('condition_id')]
   accepted=[x['condition_id'] for x in d['trace'] if x.get('condition_id') and x.get('optimizer_updated')]
   assert len(accepted)==1024 and all(x in aliases for x in attempted)
   rows=[aliases[x] for x in attempted]
   for row in rows:add_known(known,row)
   training.append(dict(backbone='duomo',policy=policy,seed=seed,receipt=b.ref(path),effective_updates=d['optimizer_updates'],
       accepted_updates=len(accepted),attempted_presentations=len(attempted),accepted_ids_sha256=digest_rows(accepted),
       attempted_ids_sha256=digest_rows(attempted),accepted_unique_conditions=len(set(accepted)),source_group_count=len({x['source_group'] for x in rows}),
       accepted_condition_ids=sorted(set(accepted))))
 G=ROOT/'assets/runs/gem_meta_formal_v1';gp=b.read(G/'plan.json');eligible=gp['eligible_ids'];development=gp['development_panel']
 assert all(x in aliases for x in eligible+development)
 for identity in eligible+development:add_known(known,aliases[identity])
 evidence.append(dict(**b.ref(G/'plan.json'),kind='GENMO_formal_training_eligible_and_model_selection_monitor_panel',eligible=len(eligible),monitor=len(development),all_ids_resolved_to_historical_DuoMo_source_rows=True,eligible_ids_sha256=digest_rows(sorted(eligible)),monitor_ids_sha256=digest_rows(sorted(development))))
 for seed in [11,29,47]:
  path=G/'training'/f'seed{seed}'/'events.jsonl';events=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
  accepted={}
  for event in events:
   if 'id' in event and 'loss_m' in event and 1<=int(event.get('updates',0))<=1024:
    update=int(event['updates'])
    if update in accepted:assert accepted[update]==event['id']
    accepted[update]=event['id']
  assert set(accepted)==set(range(1,1025))
  ids=[accepted[i] for i in range(1,1025)];assert all(x in aliases and x in eligible for x in ids)
  for identity in ids:add_known(known,aliases[identity])
  training.append(dict(backbone='genmo',policy='formal_balanced',seed=seed,events=b.ref(path),checkpoint_receipt=b.ref(G/'training'/f'seed{seed}'/'final.complete.json'),
     accepted_updates=1024,accepted_ids_sha256=digest_rows(ids),accepted_unique_conditions=len(set(ids)),accepted_condition_ids=sorted(set(ids))))
 result=[]
 for row in selection['rows']:
  flat={k:row.get(k) for k in GROUP_KEYS};flat.update(motion_sha256=row['motion_sha256'],AMASS_actor_prefix='/'.join(row['source_motion_id'].split('/')[:2]))
  overlaps={k:[str(v)] if str(v) in known[k] else [] for k,v in flat.items()}
  assert not any(overlaps.values()),(row['identity'],overlaps)
  # Direct identifier exclusion across actual attempted/accepted current-Meta episodes.
  identifiers=[row['identity'].replace('/','_'),row['candidate']['source']['sequence'],row['candidate']['body']]
  trace_hits=[dict(backbone=t['backbone'],seed=t['seed'],policy=t['policy'],id=x) for t in training for x in t['accepted_condition_ids'] if identifiers[0] in x or (identifiers[1] in x and identifiers[2] in x)]
  assert not trace_hits
  result.append(dict(case='c%03d'%row['ordinal'],identity=row['identity'],source_group=row['source_group'],source_keys=flat,
      source_video=row['candidate']['source']['video'],source_video_sha256=row['candidate']['source']['video_sha256'],
      historical_overlap_by_relation=overlaps,actual_meta_trace_identity_matches=trace_hits,qualified=True))
 assert len(result)==7 and len({x['source_group'] for x in result})==7
 target=OUT/'historical_training_selection_exclusion_audit.json'
 value=dict(schema='prospective_seven_source_exposure_exclusion_audit_v1',complete=True,qualified=True,created_unix=time.time(),
     source_script=b.ref(__file__),qualification_plan=b.ref(OUT/'qualification_plan.json'),prospective_selection=b.ref(OUT/'seven_source_selection.json'),
     scientific_protocol=b.ref(OUT/'formal/protocol.json'),formal_jobs=b.ref(OUT/'formal/jobs.json'),expected_cases=b.ref(OUT/'formal/expected_cases.json'),
     historical_registry_evidence=evidence,actual_formal_Meta_training_evidence=training,
     historical_key_counts={k:len(v) for k,v in known.items()},sources=result,qualified_sources=7,expected_conditions=84,
     overlap_count=0,method_selection_or_formal_Meta_training_overlap_found=False,
     qualification_did_not_read_TTT_quality=True,source_target_selection_locked_before_newsource_3D_quality_scoring=True,
     official_GT_used_only_for_source_identity_camera_time_audit=True,source_disjointness_does_not_prove_backbone_pretraining_disjointness=True,
     backbone_pretraining_overlap_verified=False,previous_observed_seven_source_panel_separate=True,
     note='Raw RGB/official-body qualification may have been screened historically without a reconstruction outcome. This audit excludes actual prepared/Meta/model-selection source identities and related motions/actors/recordings/cameras, not all human visual exposure to a raw candidate.')
 b.write(target,value);print('NEW_SEVEN_EXPOSURE_EXCLUSION_VERIFIED',b.sha(target),len(training),len(evidence))
if __name__=='__main__':main()

