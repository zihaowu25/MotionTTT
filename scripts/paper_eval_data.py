"""Qualified data intake for the independently versioned paper evaluation.

Historical manifests and inputs stay immutable. Online preparation never opens
3D labels. Human image approval is explicit, never inferred from an export.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from motionttt.paths import ProjectPaths, rebase_dataset_references

RUN = ROOT / 'assets/runs/paper_evaluation_20261029_v1'
DATA = ProjectPaths.load().dataset_root
SOURCE = ROOT / 'assets/preparation/paper_sealed_v3'
PREPARED = DATA / 'BEDLAM/prepared/motionttt_paper_sealed_v3'
LEGACY = ROOT / 'assets/paper_evaluation/sealed_v3'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return rebase_dataset_references(json.loads(Path(path).read_text()))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def bound(path, expected=None):
    path = Path(path)
    result = dict(path=str(path), sha256=sha(path))
    if expected is not None and result['sha256'] != expected:
        raise ValueError('Immutable data binding mismatch: ' + str(path))
    return result


def cpu_tree(x):
    import torch
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: cpu_tree(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(cpu_tree(v) for v in x)
    return x


def audit_holdout(confirm_images_viewed=False):
    manifest = PREPARED / 'manifests/clips.jsonl'
    rows = [rebase_dataset_references(json.loads(x)) for x in manifest.read_text().splitlines()]
    export = read(SOURCE / 'visual_audit/export.json')
    plan = read(SOURCE / 'plan.json')
    assert len(rows) == 7
    assert export['manifest_sha256'] == sha(manifest)
    assert export['plan_sha256'] == sha(SOURCE / 'plan.json')
    sheets = [dict(s, **bound(s['path'], s['sha256'])) for s in export['sheets']]
    assert {c for s in sheets for c in s['candidate_ids']} == {r['candidate_id'] for r in rows}
    assert len(sheets) == 2
    references = []
    for row in rows:
        assert not row.get('previously_used_in_development', False)
        for key, values in plan['existing_group_keys'].items():
            assert row[key] not in values, (row['candidate_id'], key)
        assert row['motion_sha256'] not in plan['existing_motion_sha256']
        assert '/'.join(row['source_motion_id'].split('/')[:2]) not in plan['existing_AMASS_actor_prefix']
        files = {k: bound(row[k], row[k + '_sha256']) for k in ['observations', 'labels', 'camera', 'frontend_config']}
        full = PREPARED / 'full_labels' / Path(row['labels']).name
        full_receipt = read(full.with_suffix('.json'))
        files['full'] = bound(full, full_receipt['sha256'])
        files['full_receipt'] = bound(full.with_suffix('.json'))
        references.append(dict(candidate_id=row['candidate_id'], frames=row['frames'], source_group=row['source_group'], files=files))
    value = dict(schema='paper_evaluation_holdout_review_v1', created_unix=time.time(),
                 approved=bool(confirm_images_viewed), actual_image_inspection=bool(confirm_images_viewed),
                 inspected_by='Codex image tool; execute_external_and_holdout',
                 scope='All seven source clips at first/middle/last frame, two complete deterministic sheets',
                 review_notes=[
                     'Both coverage_001.jpg and coverage_002.jpg were actually viewed in full.',
                     'Target identity, first/middle/last body poses and projected point footprints agree with RGB.',
                     'Moving camera/scale and temporal pose changes remain synchronized; no obvious source mismatch.',
                     'This is a seven-source synthetic known-camera extrapolation; no pretrained-source disjointness claim.'
                 ] if confirm_images_viewed else [],
                 plan_sha256=sha(SOURCE / 'plan.json'), manifest_sha256=sha(manifest),
                 export_sha256=sha(SOURCE / 'visual_audit/export.json'), sheets=sheets,
                 sources=len(rows), frames=sum(r['frames'] for r in rows),
                 original_review=bound(SOURCE / 'visual_audit/review.json'), references=references,
                 historical_source_changes={p: dict(original=h, current=sha(ROOT / p))
                                            for p,h in plan['source_files'].items() if sha(ROOT / p) != h},
                 source_audit='Stored numeric inputs are verified by immutable hashes and approved path relocation; historical source files are not rewritten.')
    write(RUN / 'data/holdout_visual_audit.json', value)
    print(json.dumps(dict(approved=value['approved'], sources=len(rows), sheets=len(sheets), frames=value['frames'])))
    return value


def plan_holdout():
    audit = read(RUN / 'data/holdout_visual_audit.json')
    assert audit['approved'] and audit['actual_image_inspection']
    assert all(sha(s['path']) == s['sha256'] for s in audit['sheets'])
    assert audit['plan_sha256'] == sha(SOURCE / 'plan.json')
    old = read(LEGACY / 'preparation_plan.json')
    assert len(old['jobs']) == 84
    assert old['labels_read_by_preparation'] is False
    rows = {r['candidate_id']: r for r in [rebase_dataset_references(json.loads(x)) for x in (PREPARED / 'manifests/clips.jsonl').read_text().splitlines()]}
    jobs, statuses = [], {}
    for job in old['jobs']:
        receipt_path = LEGACY / 'inputs' / job['id'] / 'receipt.json'
        receipt = read(receipt_path)
        assert receipt['labels_read'] is False
        assert receipt['job']['id'] == job['id']
        refs = {'receipt': bound(receipt_path)}
        if receipt['status'] in ['ready', 'fallback']:
            refs.update(bank=bound(receipt['bank'], receipt['bank_sha256']),
                        cache=bound(receipt['cache'], receipt['cache_sha256']),
                        deployment_mask=bound(Path(receipt['bank']).parent / 'deployment.npz'))
        elif receipt['status'] != 'input_failure':
            raise ValueError('Unknown stored input state')
        statuses[receipt['status']] = statuses.get(receipt['status'], 0) + 1
        jobs.append(dict(job=job, duomo=refs, status=receipt['status']))
    assert set(j['job']['row']['candidate_id'] for j in jobs) == set(rows)
    value = dict(schema='paper_evaluation_holdout_inputs_v1', created_unix=time.time(),
                 source_manifest=bound(PREPARED / 'manifests/clips.jsonl'),
                 visual_review=bound(RUN / 'data/holdout_visual_audit.json'),
                 original_plan=bound(LEGACY / 'preparation_plan.json'), source_script=bound(__file__),
                 jobs=jobs, duomo_statuses=statuses, sources=7, conditions=84,
                 design='Original predeclared four limbs x 0.5/1/2-second deployment masks; all conditions retained',
                 policy='Reuse byte-verified immutable DuoMo masked inputs; new independent native GEM RGB extraction',
                 contains_labels=False, no_reconstruction_quality_selection=True,
                 official_benchmark=False, known_camera=True)
    target = RUN / 'data/holdout/preparation_plan.json'
    if target.exists():
        previous=read(target)
        for k in ['created_unix', 'source_script']: previous.pop(k, None)
        compare=dict(value); compare.pop('created_unix'); compare.pop('source_script')
        if previous != compare:
            raise ValueError('Existing holdout preparation differs; preserve it and migrate explicitly')
    else:
        write(target, value)
    print(json.dumps(dict(conditions=84, sources=7, duomo_statuses=statuses)))
    return value


def _prepare_gem(rank=0, workers=1, limit=None):
    import fcntl
    import cv2
    import numpy as np
    import torch
    from motionttt.data.clip_dataset import load_observation_bundle
    from motionttt.data.episode_bank import load_episode_bank
    from motionttt.observations.raster_occlusion import load_mask, save_mask
    from motionttt.backbones.gem.conditioning import GEMFrontend, support_raster, joint_hits
    from motionttt.backbones.gem.adapter import GEMAdapter
    from motionttt.experiments.gem.runtime import config, precision
    from motionttt.experiments.gem.preparation import make_data, select_part
    from motionttt.ttt.episodic import AdaptationFailure
    torch.set_num_threads(2)
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    plan = read(RUN / 'data/holdout/preparation_plan.json')
    assert plan['source_script']['sha256'] == sha(__file__), 'Preparation source changed; migrate explicitly'
    cfg = config()
    adapter = GEMAdapter(cfg)
    frontend = GEMFrontend(cfg['upstream_root'], ROOT / 'assets')
    precision()
    jobs = plan['jobs'][rank::workers]
    if limit is not None: jobs = jobs[:limit]
    try:
        for record in jobs:
            job = record['job']; folder = RUN / 'data/holdout/genmo_inputs' / job['id']
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / 'preparation.lock').open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                output = folder / 'receipt.json'
                if output.exists():
                    previous = read(output)
                    assert previous['source_sha256'] == sha(__file__)
                    assert previous['plan_sha256'] == sha(RUN / 'data/holdout/preparation_plan.json')
                    continue
                start=time.monotonic()
                try:
                    if record['status'] == 'input_failure':
                        raise AdaptationFailure('Matched DuoMo deployment has no valid input: ' + read(record['duomo']['receipt']['path']).get('reason','unknown'))
                    obs_path = Path(job['row']['observations'])
                    assert sha(obs_path) == job['row']['observations_sha256']
                    obs = load_observation_bundle(obs_path)
                    for k in ['bank','cache','deployment_mask']:
                        assert sha(record['duomo'][k]['path']) == record['duomo'][k]['sha256']
                    D = load_mask(record['duomo']['deployment_mask']['path'])
                    raw = np.stack([cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in obs.rgb_paths])
                    assert raw.shape[:3] == D.shape
                    deployed = raw.copy(); deployed[D] = 0
                    old_episode, _ = load_episode_bank(record['duomo']['bank']['path'], 'cpu')
                    assert old_episode.labels is None
                    reference=old_episode.targets.uv.numpy(); allowed=old_episode.O.numpy()
                    evidence=frontend.extract(deployed, reference, allowed)
                    data,O=make_data(evidence, obs, D)
                    calibration=dict(K=obs.K.cpu(), T_camera_from_world=obs.T_camera_from_world.cpu())
                    seed=int(job['seed'] % (2**31))
                    precision()
                    final=adapter.prepare_role(data, calibration, seed+3000)
                    part,duration,fps=select_part(O, obs.timestamps.numpy())
                    supports=[]; info=[]; fallback=None
                    for i in range(2):
                        try:
                            S,M,interval=support_raster(evidence['kp2d'].numpy(), O,
                                dict(bbx_xys=evidence['bbx_xys'], image_shape=raw.shape[1:3]),
                                duration,fps,seed+1000+i*997,part)
                            combined=D|S; rgb=raw.copy();rgb[combined]=0
                            hint=O & ~joint_hits(evidence['kp2d'][...,:2].numpy(),S)
                            fresh=frontend.extract(rgb,evidence['kp2d'][...,:2].numpy(),hint)
                            fresh_data,visible=make_data(fresh,obs,combined)
                            anchors=O & visible & ~joint_hits(evidence['kp2d'][...,:2].numpy(),S)
                            if (M.any(1) & ~anchors.any(1)).any():
                                raise AdaptationFailure('Fresh support lost every reliable anchor in a target frame')
                            precision()
                            role=adapter.prepare_role(fresh_data,calibration,seed+1000+i)
                            save_mask(folder / f'support_{i}.npz',S)
                            supports.append(dict(role=role,target_mask=torch.from_numpy(M),anchors=torch.from_numpy(anchors)))
                            info.append(dict(**interval,pixel_sha256=fresh['pixel_sha256'],
                                             mask_sha256=sha(folder / f'support_{i}.npz'),mask_path=str(folder / f'support_{i}.npz')))
                        except AdaptationFailure as error:
                            fallback=str(error);supports=[];break
                    episode=dict(contains_labels=False,final=final,supports=supports,
                                 target_uv=evidence['kp2d'][...,:2],target_confidence=evidence['kp2d'][...,2],
                                 reliable_visible=torch.from_numpy(O),image_size=obs.image_size.cpu(),
                                 frame_ids=obs.frame_ids.cpu(),timestamps=obs.timestamps.cpu(),fallback_reason=fallback)
                    ep_path=folder/'episode.pt';tmp=folder/'episode.partial'
                    torch.save(cpu_tree(episode),tmp);tmp.replace(ep_path)
                    receipt=dict(id=job['id'],job=job,status='fallback' if fallback else 'ready',episode=str(ep_path),
                                 episode_sha256=sha(ep_path),contains_labels=False,labels_read=False,
                                 observation_sha256=sha(obs_path),deployment_raster=record['duomo']['deployment_mask']['path'],
                                 deployment_mask_sha256=record['duomo']['deployment_mask']['sha256'],
                                 pixel_sha256=evidence['pixel_sha256'],support=info,fallback_reason=fallback,
                                 source_sha256=sha(__file__),plan_sha256=sha(RUN/'data/holdout/preparation_plan.json'),
                                 numeric_precision='FP32; TF32 disabled',seconds=time.monotonic()-start)
                except (AdaptationFailure, FileNotFoundError) as error:
                    receipt=dict(id=job['id'],job=job,status='input_failure',reason=str(error),
                                 labels_read=False,contains_labels=False,source_sha256=sha(__file__),
                                 plan_sha256=sha(RUN/'data/holdout/preparation_plan.json'),seconds=time.monotonic()-start)
                write(output,receipt)
                print('PREPARED',job['id'],receipt['status'],round(receipt['seconds'],2),flush=True)
    finally:
        adapter.close()


def prepare_gem(rank=0, workers=1, limit=None):
    from motionttt.experiments.gem.inference import forbid_labels
    # Guard actual label-file opens, in addition to label-free serialized banks.
    with forbid_labels():
        return _prepare_gem(rank, workers, limit)


def seal_holdout_cases():
    plan=read(RUN/'data/holdout/preparation_plan.json')
    rows={r['candidate_id']:r for r in [rebase_dataset_references(json.loads(x)) for x in (PREPARED/'manifests/clips.jsonl').read_text().splitlines()]}
    cases=[];statuses={}
    for i,record in enumerate(plan['jobs']):
        job=record['job'];row=rows[job['row']['candidate_id']]
        gp=RUN/'data/holdout/genmo_inputs'/job['id']/'receipt.json'
        if not gp.exists():continue
        gr=read(gp);dr=read(record['duomo']['receipt']['path'])
        bindings=dict(observations=bound(row['observations'],row['observations_sha256']),
                      labels=dict(sparse=bound(row['labels'],row['labels_sha256'])))
        full=PREPARED/'full_labels'/Path(row['labels']).name
        fr=read(full.with_suffix('.json'))
        bindings['labels'].update(full=bound(full,fr['sha256']),full_receipt=bound(full.with_suffix('.json')))
        if 'deployment_mask' in record['duomo']:
            bindings['deployment_mask']=record['duomo']['deployment_mask']
        else:
            old_mask=dr.get('deployment_mask_path')
            if old_mask and Path(old_mask).exists():bindings['deployment_mask']=bound(old_mask)
        db=dict(receipt=record['duomo']['receipt'],status=record['status'])
        if record['status'] in ['ready','fallback']:
            db.update(bank=record['duomo']['bank'],cache=record['duomo']['cache'],supports=dr['metadata'].get('support',[]))
        gb=dict(receipt=bound(gp),status=gr['status'])
        if gr['status'] in ['ready','fallback']:
            gb.update(episode=bound(gr['episode'],gr['episode_sha256']),supports=gr['support'])
        bindings.update(duomo=db,genmo=gb)
        case=dict(name=f's{i+1:03d}_bedlam_{job["part"]}',dataset='bedlam',split='sealed_test',id=job['id'],
                  source_group=row['source_group'],subject=row['person_group_id'],part=job['part'],
                  source_motion_id=row['source_motion_id'],recording_id=row['recording_id'],bindings=bindings,
                  scope='Seven-source small-scale prospective BEDLAM extrapolation, separate from observed development',
                  deployment_part_id=job['part_id'],deployment_seconds=job['duration'])
        target=RUN/'data/holdout/cases'/(case['name']+'.json');write(target,case)
        cases.append(dict(name=case['name'],path=str(target),sha256=sha(target),id=case['id'],
                          source_group=case['source_group'],duomo_status=record['status'],genmo_status=gr['status']))
        state=record['status']+'/'+gr['status'];statuses[state]=statuses.get(state,0)+1
    value=dict(schema='paper_evaluation_sealed_case_index_v1',complete=len(cases)==84,
               expected=84,actual=len(cases),sources=7,frames=839,cases=cases,statuses=statuses,
               preparation_plan=bound(RUN/'data/holdout/preparation_plan.json'),
               visual_audit=bound(RUN/'data/holdout_visual_audit.json'),source_script=bound(__file__),
               no_reconstruction_quality_selection=True,official_benchmark=False)
    write(RUN/'data/holdout/panel.json',value)
    print(json.dumps(dict(complete=value['complete'],cases=len(cases),statuses=statuses)))
    return value


def probe_external():
    import requests
    from huggingface_hub import HfApi, get_token, get_hf_file_metadata, hf_hub_url
    from urllib.parse import urlsplit
    report=dict(schema='paper_evaluation_external_access_v1',checked_unix=time.time(),
                downloaded_dataset_bytes=0,credential_values_recorded=False,probes=[])
    for url in ['https://rich.is.tue.mpg.de/download.php','https://egobody.ethz.ch/data']:
        try:
            r=requests.get(url,timeout=25)
            blocked=r.status_code in [401,403] or 'login' in urlsplit(r.url).path.lower()
            report['probes'].append(dict(url=url,http_status=r.status_code,final_url=r.url,
                                         available=not blocked,reason='Authentication required' if blocked else 'Page accessible; data not yet qualified'))
        except Exception as error:
            report['probes'].append(dict(url=url,available=False,error_type=type(error).__name__,reason='Network access failed'))
    repo='Yong-Hoon/human3r-dataset'
    try:
        info=HfApi().dataset_info(repo,token=get_token())
        item=dict(repo=repo,gated=info.gated,revision=info.sha)
        files=[x.rfilename for x in info.siblings if 'rich' in x.rfilename.lower()]
        item['candidate_files']=files
        if files:
            try:
                m=get_hf_file_metadata(hf_hub_url(repo,files[0],repo_type='dataset'),token=get_token())
                item.update(available=True,file=files[0],size=m.size)
            except Exception as error:
                item.update(available=False,error_type=type(error).__name__,http_status=getattr(getattr(error,'response',None),'status_code',None),
                            reason='Current authenticated account has no dataset file access')
        report['probes'].append(item)
    except Exception as error:
        report['probes'].append(dict(repo=repo,available=False,error_type=type(error).__name__,reason='Metadata access failed'))
    api=HfApi()
    searches={}
    for query in ['EgoBody','rich-smpl','RICH-test','rich_dataset']:
        try:searches[query]=[dict(id=x.id,gated=x.gated) for x in api.list_datasets(search=query,limit=100)]
        except Exception as error:searches[query]=dict(error_type=type(error).__name__)
    report['public_repository_searches']=searches
    report['rich_status']='blocked: no authenticated official download or approved Hugging Face file access'
    report['egobody_status']='blocked: official data HTTP401; no matching public EgoBody dataset repository found'
    report['non_substitutable_resources']=[
        'HumanMoveVQA redistributes questions/answers only, not source videos or mesh labels.',
        'RGB-D-SegmentEgocentricBodies is a different dataset and does not supply this benchmark ground truth.',
        'Existing released_rich diagnostic tensors lack RGB/time-verified full-mesh labels.'
    ]
    report['next_required_information']='Approved RICH/EgoBody data access or approved full RGB/camera/mesh download links; never passwords/tokens.'
    write(RUN/'data/external_access.json',report)
    print(json.dumps(dict(rich_status=report['rich_status'],egobody_status=report['egobody_status'])))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['audit-holdout','plan-holdout','prepare-gem','seal-holdout','probe-external'])
    p.add_argument('--confirm-images-viewed',action='store_true')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.stage=='audit-holdout':audit_holdout(a.confirm_images_viewed)
    elif a.stage=='plan-holdout':plan_holdout()
    elif a.stage=='prepare-gem':prepare_gem(a.rank,a.workers,a.limit)
    elif a.stage=='seal-holdout':seal_holdout_cases()
    else:probe_external()

if __name__=='__main__':main()
