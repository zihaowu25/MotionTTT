"""Export a deterministic visual audit, then release explicitly reviewed data.

The release requires a separate review record bound to all preview hashes. It
does not infer visual acceptance from numeric projection or frontend scores.
"""
from pathlib import Path
import argparse, collections, hashlib, json, sys, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from motionttt.data.manifests import read_jsonl,write_jsonl,sha256_file,verify_disjoint_sources
from motionttt.data.clip_dataset import load_observation_bundle,load_motion_labels,ClipDataset
ASSET=ROOT/'assets/preparation/formal_v1'
DATA=Path('/kling_test/gen4/wuzihao08/datasets/MotionTTT/BEDLAM/prepared/motionttt_formal_v1')

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)

def audit_samples(rows):
    """Cover every retained batch/split, including minimum projection coverage."""
    groups=collections.defaultdict(list)
    for row in rows:
        batch=row['sequence'].split('__')[0]
        groups[(batch,row['split'])].append(row)
    samples=[]
    for (batch,split),group in sorted(groups.items()):
        ordered=sorted(group,key=lambda r:hashlib.sha256(r['candidate_id'].encode()).hexdigest())
        risk=min(group,key=lambda r:(r['sample_inside_fraction'],r['candidate_id']))
        chosen={r['candidate_id']:r for r in [risk]+ordered[:2]}
        for row in chosen.values():
            preview=Path(row['projection_preview'])
            if sha256_file(preview)!=row['projection_preview_sha256']:
                raise ValueError('Projection preview changed')
            samples.append({'candidate_id':row['candidate_id'],'batch':batch,'split':split,
                'preview':str(preview),'preview_sha256':row['projection_preview_sha256'],
                'frame_ids':[0,row['frames']//2,row['frames']-1],
                'risk_sample':row['candidate_id']==risk['candidate_id']})
    return samples

def export():
    import cv2,numpy as np
    rows=json.loads((ASSET/'selection.json').read_text())
    samples=audit_samples(rows);sheets=[]
    # Four clips per sheet retain each source's three 240x400 projection views.
    for index in range(0,len(samples),4):
        group=samples[index:index+4];canvas=np.full((len(group)*444,720,3),24,np.uint8)
        for k,row in enumerate(group):
            image=cv2.imread(row['preview'])
            if image is None or image.shape[:2]!=(400,720):raise ValueError('Invalid preview dimensions')
            y=k*444
            cv2.putText(canvas,f"{index+k}: {row['split']} {row['batch']}",(5,y+15),0,.35,(255,255,255),1)
            cv2.putText(canvas,row['candidate_id'],(5,y+34),0,.30,(255,255,255),1)
            canvas[y+44:y+444]=image
        target=ASSET/'visual_audit'/f'sheet_{index//4:03d}.jpg'
        target.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(target),canvas):raise RuntimeError('Preview write failed')
        sheets.append({'path':str(target),'sha256':sha256_file(target),'sample_indices':list(range(index,index+len(group)))})
    report={'selection_sha256':sha256_file(ASSET/'selection.json'),'samples':samples,'sheets':sheets,
        'review_scope':'three frames in deterministic representatives and minimum-coverage cases for every retained batch/split',
        'all_clips_manually_reviewed':False,'approved':False}
    save(ASSET/'visual_audit/plan.json',report)
    print(json.dumps({'samples':len(samples),'sheets':len(sheets)}))

def release(review_path):
    selection_path=ASSET/'selection.json';plan_path=ASSET/'visual_audit/plan.json'
    plan=json.loads(plan_path.read_text());review=json.loads(Path(review_path).read_text())
    if review.get('approved') is not True or review.get('review_kind')!='inspected_projection_contact_sheets':
        raise ValueError('Explicit visual acceptance is required')
    if review.get('plan_sha256')!=sha256_file(plan_path) or plan['selection_sha256']!=sha256_file(selection_path):
        raise ValueError('Visual review refers to a different selection')
    if review.get('reviewed_sheets')!=[s['sha256'] for s in plan['sheets']]:
        raise ValueError('Not all audit sheets were reviewed')
    expected=json.loads(selection_path.read_text())
    if plan['samples']!=audit_samples(expected):raise ValueError('Visual audit coverage changed')
    for sheet in plan['sheets']:
        if sha256_file(sheet['path'])!=sheet['sha256']:raise ValueError('Visual sheet changed')
    manifest=DATA/'manifests/clips.jsonl';ready_path=DATA/'manifests/readiness.json'
    rows=read_jsonl(manifest);ready=json.loads(ready_path.read_text())
    if ready.get('training_ready') is True:
        if ready.get('visual_review_sha256')!=sha256_file(review_path):raise ValueError('Published visual review changed')
        print('Already released with identical review');return
    if not ready.get('file_integrity_passed') or ready.get('failures') or ready.get('missing_observations'):
        raise ValueError('File integrity gate has not passed')
    if ready['prepared_manifest_sha256']!=sha256_file(manifest):raise ValueError('Prepared manifest changed')
    if len(rows)!=len(expected) or {r['clip_id'] for r in rows}!={r['clip_id'] for r in expected}:
        raise ValueError('Prepared clips do not match frozen selection')
    verify_disjoint_sources(rows)
    if not all(any(r['split']==s for r in rows) for s in ['train','validation','test']):raise ValueError('Empty split')
    for row in rows:
        for key in ['video','camera','labels','observations','frontend_config']:
            if sha256_file(row[key])!=row[key+'_sha256']:raise ValueError('Prepared asset changed: '+key)
        obs=load_observation_bundle(row['observations']);load_motion_labels(row['labels'],obs.frame_ids)
        if (obs.clip_id,obs.person_id,obs.source_group)!=(row['clip_id'],row['person_id'],row['source_group']):
            raise ValueError('Observation identity changed')
        if row['labels_loaded_by_frontend'] or len(obs.frame_ids)!=row['frames']:
            raise ValueError('Invalid observation contract')
        row.update(training_ready=True,readiness_level='reviewed_project_research_formal_v1',
            manual_visual_review_scope=plan['review_scope'],visual_review_sha256=sha256_file(review_path))
    # Preserve the pre-release manifest, then publish the ready marker last.
    backup=manifest.with_name('clips_before_visual_release.jsonl')
    if not backup.exists():backup.write_bytes(manifest.read_bytes())
    write_jsonl(manifest,rows,overwrite=True)
    dataset=ClipDataset(manifest,load_labels=True)
    if len(dataset)!=len(rows):raise ValueError('Dataset release contract failed')
    ready.update(training_ready=True,manual_visual_acceptance_completed=True,
        manual_visual_review_scope=plan['review_scope'],all_clips_manually_reviewed=False,
        visual_review_sha256=sha256_file(review_path),visual_plan_sha256=sha256_file(plan_path),
        source_disjoint_verified=True,prepared_manifest_sha256=sha256_file(manifest),released_at=time.time())
    save(ready_path,ready);print(json.dumps(ready,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--release-review')
    args=parser.parse_args()
    if args.release_review:release(args.release_review)
    else:export()
