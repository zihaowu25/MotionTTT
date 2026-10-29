"""Declare an additive fresh-source panel and execute its finite inference queue."""
import argparse,fcntl,json,os,subprocess,sys,time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from ttt_horizon_panel import read,write,sha
OUT=ROOT/'assets/runs/paper_evaluation_20261029_v1'
FORMAL=OUT/'data/new_source_repair/formal'

def identities(rows):
    return [(x['backbone'],x.get('config_id',x.get('configuration_id')),Path(x['case_json']).stem,int(x['step'])) for x in rows]

def register():
    plan=read(FORMAL/'expected_cases.json')
    assert plan['complete'] and len(plan['cases'])==84 and plan['sources']==7
    rows=[]
    for bone in ['duomo','genmo']:
        for case in plan['cases']:
            assert case['panel']=='prospective_new_sources'
            for seed in [None,11,29,47,'sampling100']:
                sampling=seed=='sampling100'
                tag='extra_sampling100' if sampling else 'fixed_n2_default' if seed is None else f'meta_s{seed}_n2_default'
                cfg=dict(id=tag,N=2,method='extra_sampling' if sampling else 'fixed' if seed is None else 'meta',
                         basis_type='meta' if seed in [11,29,47] else 'fixed',train_seed=seed if seed in [11,29,47] else None,
                         milestones=[0] if sampling else [0,3],variant='default',loss_mode='similarity',
                         training_budget=1024 if seed in [11,29,47] else 0,sampling_steps=100 if sampling else 50,
                         visible_weight=0. if bone=='duomo' else 1.)
                dest=OUT/'predictions'/bone/tag/case['name']
                for k in cfg['milestones']:
                    rows.append(dict(backbone=bone,case=case['name'],case_json=case['path'],config=cfg,config_id=tag,
                        prediction=str(dest/f'k{k:02d}.npz'),output=str(OUT/'evaluation'/bone/tag/case['name']/f'k{k:02d}.json'),
                        online_receipt=str(dest/'online_receipt.json'),step=k,panel=case['panel'],stage='fresh_sampling' if sampling else 'fresh_main',
                        case_input_binding_status='finalized_by_sealed_case_before_inference'))
    assert len(rows)==1512 and len(set(identities(rows)))==1512
    manifest=OUT/'expected_newsource_records.jsonl'
    body=''.join(json.dumps(x,sort_keys=True)+'\n' for x in rows)
    if manifest.exists():assert manifest.read_text()==body
    else:manifest.write_text(body)
    original=OUT/'expected_all_records.jsonl'
    assert sha(original)=='ab82d9784e240d23c54fa171795861f64fa2e4391cb23aa2b4919ca1e88bf900'
    old=[json.loads(x) for x in original.read_text().splitlines() if x.strip()]
    union=old+rows
    assert len(union)==37296 and len(set(identities(union)))==37296
    path=OUT/'expected_all_records_v2.jsonl'
    text=original.read_text()+body
    if path.exists():assert path.read_text()==text
    else:path.write_text(text)
    amendment=dict(schema='paper_additive_expected_manifest_v2',complete=True,created_unix=time.time(),
        original=dict(path=str(original),sha256=sha(original),states=len(old)),
        addition=dict(path=str(manifest),sha256=sha(manifest),states=len(rows),panel='prospective_new_sources'),
        union=dict(path=str(path),sha256=sha(path),states=len(union)),
        predeclared_case_metadata=dict(path=str(FORMAL/'expected_cases.json'),sha256=sha(FORMAL/'expected_cases.json')),
        protocol=dict(path=str(FORMAL/'protocol.json'),sha256=sha(FORMAL/'protocol.json')),
        jobs=dict(path=str(FORMAL/'jobs.json'),sha256=sha(FORMAL/'jobs.json')),
        old_manifest_and_predictions_unchanged=True,source_sha256=sha(__file__),
        freshness='Outcome-unobserved method evaluation with independent source-association audit; pretrained-backbone overlap unverified',
        no_GT_quality_selection=True,no_predictions_implied_by_declaration=True)
    auditpath=OUT/'scope_amendment_v2.json'
    if not auditpath.exists():write(auditpath,amendment)
    else:
        prev=read(auditpath)
        for key in ['original','addition','union','predeclared_case_metadata','protocol','jobs']:
            assert prev[key]==amendment[key],key
        original_source=OUT/'source_versions'/(prev['source_sha256']+'.py')
        assert original_source.exists() and sha(original_source)==prev['source_sha256']
    print(json.dumps(amendment,sort_keys=True))

def queue(bone,gpu,wait_aux):
    assert 0<=gpu<8
    uuid={int(x.split(',')[0]):x.split(',')[1].strip() for x in subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True).splitlines()}[gpu]
    dest=OUT/'execution'/f'fresh_{bone}_gpu{gpu}';dest.mkdir(parents=True,exist_ok=True)
    sourcefiles=['scripts/paper_eval_worker.py','scripts/paper_eval_panel_worker.py',str(Path(__file__).relative_to(ROOT))]
    binding=dict(backbone=bone,gpu_uuid=uuid,wait_aux=wait_aux,sources={p:sha(ROOT/p) for p in sourcefiles},
        expected_manifest_sha256=sha(OUT/'expected_newsource_records.jsonl'),
        expected_cases_sha256=sha(FORMAL/'expected_cases.json'),production_acceptance_sha256=sha(FORMAL/'preflight/production_native_acceptance.json'))
    with (dest/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (dest/'binding.json').exists():assert read(dest/'binding.json')==binding
        else:write(dest/'binding.json',binding)
        while wait_aux:
            dep=OUT/'execution'/f'aux_{bone}_gpu{gpu}'/'status.json'
            if dep.exists() and read(dep).get('complete'):break
            write(dest/'status.json',dict(complete=False,stage='waiting_authorized_light_slot',dependency=str(dep),updated=time.time()))
            time.sleep(30)
        panel=FORMAL/'panel.json'
        while not(panel.exists() and read(panel).get('complete') and read(panel).get('actual')==84):
            write(dest/'status.json',dict(complete=False,stage='waiting_sealed_inputs',dependency=str(panel),updated=time.time()))
            time.sleep(30)
        sealed=read(panel);expected={x['name']:x for x in read(FORMAL/'expected_cases.json')['cases']}
        assert len(sealed['cases'])==84
        for row in sealed['cases']:
            assert row['name'] in expected and row['path']==expected[row['name']]['path']
            assert sha(row['path'])==row['sha256']
        gate=read(FORMAL/'preflight/production_native_acceptance.json')
        assert sha(FORMAL/'preflight/production_native_acceptance.json')==binding['production_acceptance_sha256']
        assert gate['complete'] is True and gate['production_evaluation_protocol_ready'] is True
        native=gate['native_backbone_gates'][bone]
        assert native['production_native_chunk2_passed'] is True
        assert native['actual_updates']==3 and native['root_and_frozen_exact'] is True and native['labels_read_online'] is False
        for item in ['gradient','native','online_receipt']:
            assert sha(native[item]['path'])==native[item]['sha256']
        assert gate['all_gradient_tests_passed'] is False, 'Retain the explicit strict microchunk failure'
        for item in ['duomo_input_visual','genmo_input_visual']:
            visual=gate[item]
            assert sha(visual['path'])==visual['sha256']
            review=read(visual['path'])
            assert review.get('actual_image_inspection') is True

        for stage in ['main','sampling']:
            done=dest/(stage+'.exit.json')
            if done.exists():assert read(done)['exit_code']==0;continue
            assert all(sha(ROOT/p)==h for p,h in binding['sources'].items())
            cmd=[sys.executable,str(ROOT/'scripts/paper_eval_panel_worker.py'),'--backbone',bone,'--plan',str(panel),
                 '--stage',stage,'--queue','--rank',str(gpu)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
            with (dest/(stage+'.log')).open('a') as log:
                begin=time.time();child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                write(dest/'status.json',dict(complete=False,stage=stage,pid=child.pid,supervisor_pid=os.getpid(),started=begin,gpu_uuid=uuid,panel_sha256=sha(panel)))
                code=child.wait()
            write(done,dict(exit_code=code,command=cmd,started=begin,ended=time.time(),binding=binding,panel_sha256=sha(panel)))
            if code:raise SystemExit(code)
        write(dest/'status.json',dict(complete=True,ended=time.time(),binding=binding,panel_sha256=sha(panel)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--backbone',choices=['duomo','genmo'])
    p.add_argument('--gpu',type=int);p.add_argument('--wait-aux',action='store_true');a=p.parse_args()
    if a.register:register()
    else:
        assert a.backbone is not None and a.gpu is not None
        queue(a.backbone,a.gpu,a.wait_aux)
if __name__=='__main__':main()

