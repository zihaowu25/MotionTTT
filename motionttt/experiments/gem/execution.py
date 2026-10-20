"""CLI stage dispatch with explicit engineering and human image gates."""
import json
from .runtime import OUT,config,write,sha,source_binding,verify_seal,rows


def seal():
    import subprocess
    from pathlib import Path
    from .runtime import ROOT
    acceptance=json.loads((OUT/'debug/acceptance.json').read_text())
    if not acceptance['passed']:raise ValueError('Engineering acceptance missing')
    meta=json.loads((OUT/'debug/meta_recompute_acceptance.json').read_text())
    if not meta['passed'] or meta['actual_inner_steps']!=3:raise ValueError('Exact three-step meta check missing')
    distributed=json.loads((OUT/'debug/distributed_meta_acceptance.json').read_text())
    if not distributed['passed']:raise ValueError('Support-parallel meta gradient mismatch')
    for name in ['resume_acceptance.json','label_guard_acceptance.json','meta_math_acceptance.json',
                 'paired_readout_acceptance.json','in_frame_view_acceptance.json','in_frame_observation_audit.json',
                 'external_smoke_acceptance_v3.json']:
        if not json.loads((OUT/'debug'/name).read_text())['passed']:raise ValueError(f'Debug gate missing: {name}')
    from .external import binding as external_binding
    external=json.loads((OUT/'debug/external_smoke_acceptance_v3.json').read_text())
    for key in ['module_sha256','companion_sha256','backbone','supervision_view_sha256','recovery_objective_sha256']:
        if external['binding'][key]!=external_binding()[key]:raise ValueError('External episode check source is stale')
    if external['verifier_sha256']!=sha(ROOT/'scripts/verify_gem_external_episode.py'):
        raise ValueError('External verifier changed')
    if sha(config()['checkpoint'])!=config()['checkpoint_sha256']:raise ValueError('Released backbone weight SHA differs')
    upstream=config()['upstream_root']
    git=['git','-c',f'safe.directory={upstream}','-C',upstream]
    if subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()!=config()['upstream_commit']:
        raise ValueError('Upstream source revision changed')
    subprocess.run(git+['diff','--exit-code','HEAD','--'],check=True,stdout=subprocess.DEVNULL)
    asset_file=ROOT/'assets/checkpoints/gem/support_assets_binding_v1.json'
    asset_record=json.loads(asset_file.read_text());assets={}
    for item in asset_record['assets']:
        if sha(item['path'])!=item['sha256']:raise ValueError('Shared GEM body asset changed')
        assets[item['path']]=item['sha256']
    frontend_root=ROOT/'assets/checkpoints/external/baselines/gvhmr'
    for name in ['yolo/yolov8x.pt','vitpose/vitpose-h-multi-coco.pth','hmr2/epoch=10-step=25000.ckpt']:
        path=frontend_root/name;assets[str(path)]=sha(path)
    write(OUT/'protocol/assets.json',dict(files=assets,body_identity_officially_verified=False,
        shared_binding_sha256=sha(asset_file),upstream_tracked_source_clean=True))
    review=json.loads((OUT/'input_audit/review.json').read_text())
    if not review['approved'] or review['plan_sha256']!=sha(OUT/'plan.json'):
        raise ValueError('Actual input image review is missing')
    for path,expected in review['sheets'].items():
        if sha(path)!=expected:raise ValueError('Reviewed image changed')
    expected={x['job']['id'] for x in rows()}
    actual={p.parent.name for p in (OUT/'inputs').glob('*/receipt.json')}
    if expected!=actual:raise ValueError('Input coverage incomplete')
    from .preparation import preparation_binding
    inputs={}
    for p in (OUT/'inputs').glob('*/receipt.json'):
        r=json.loads(p.read_text())
        if r['preparation_binding']!=preparation_binding():raise ValueError('Preparation binding changed')
        inputs[p.parent.name]=dict(receipt_sha256=sha(p),status=r['status'],episode_sha256=r.get('episode_sha256'))
    write(OUT/'protocol/inputs.json',inputs)
    result=dict(source_files=source_binding(),plan_sha256=sha(OUT/'plan.json'),
        online_sha256=sha(OUT/'protocol/online.json'),
        inputs_manifest_sha256=sha(OUT/'protocol/inputs.json'),
        training_precision_sha256=sha(OUT/'protocol/training_precision.json'),
        input_review_sha256=sha(OUT/'input_audit/review.json'),engineering_sha256=sha(OUT/'debug/acceptance.json'),
        exact_meta_sha256=sha(OUT/'debug/meta_recompute_acceptance.json'),
        distributed_meta_sha256=sha(OUT/'debug/distributed_meta_acceptance.json'))
    result['assets_manifest_sha256']=sha(OUT/'protocol/assets.json')
    result['offline_labels_index_sha256']=sha(OUT/'offline_labels.json')
    path=OUT/'protocol/seal.json'
    if path.exists() and json.loads(path.read_text())!=result:raise ValueError('Existing seal differs')
    write(path,result)


def dispatch(args):
    if args.stage=='seal':seal()
    elif args.stage=='calibrate':
        from .calibration import run
        run(args.rank,args.workers)
    elif args.stage=='train':
        from .training import train
        train(args.seed,args.updates,distributed_meta=args.distributed_meta)
    elif args.stage=='infer':
        from .inference import infer
        infer(args.model,args.steps,args.rank,args.workers,args.limit,args.id)
    elif args.stage=='evaluate':
        from .evaluation import evaluate
        evaluate(args.model,args.steps,args.rank,args.workers,args.limit)
    elif args.stage=='summarize':
        from .evaluation import summarize
        summarize()
    elif args.stage=='visualize':
        from .visual import render
        render(args.model,args.rank,args.workers)
