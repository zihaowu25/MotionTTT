"""Post-seal CPU scoring until the finite evaluation target is closed."""
import concurrent.futures,fcntl,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from ttt_horizon_panel import read,write,sha
from motionttt.evaluation.paper_protocol import score_file
OUT=ROOT/'assets/runs/paper_evaluation_20261029_v1'
def score_one(item):
    receipt,case_path,k,spec=item
    bone=spec['backbone'];cfg=receipt['config'];case=read(case_path)
    pred=Path(spec['prediction']);dest=Path(spec['output'])
    if dest.exists():return None
    if not pred.exists():
        write(dest,dict(schema='paper_metrics_v1',status=receipt['status'],prediction_status=receipt['status'],failure=receipt.get('failure'),
            metrics={},case=case['name'],id=case['id'],dataset=case['dataset'],panel=case['panel'],source_group=case['source_group'],subject=case['subject'],
            backbone=bone,method=cfg['method'],basis_type=cfg['basis_type'],variant=cfg.get('variant','default'),train_seed=cfg.get('train_seed'),
            N=cfg['N'],K=k,step=k,training_budget=cfg.get('training_budget',0),sampling_steps=cfg.get('sampling_steps',50),configuration_id=cfg['id'],
            labels_read_only_in_this_post_seal_process=True,coverage_failure_retained=True))
    else:score_file(case_path,pred,dest,bone,k,cfg['id'])
    return str(dest)
def main():
    dest=OUT/'evaluation';dest.mkdir(parents=True,exist_ok=True)
    with (dest/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            while True:
                items=[];specs=[]
                case_map={x['name']:x['path'] for x in read(OUT/'plan.json')['cases']}
                for panel in (OUT/'data/holdout/panel.json',):
                    if panel.exists():
                        for x in read(panel)['cases']:case_map[x['name']]=x['path']
                for rp in sorted((OUT/'predictions').glob('*/*/*/online_receipt.json')):
                    r=read(rp)
                    if not r.get('complete'):continue
                    bone=rp.parts[-4];cfg=r['config'];name=rp.parent.name
                    if name not in case_map:continue
                    for k in cfg['milestones']:
                        output=dest/bone/cfg['id']/name/f'k{k:02d}.json'
                        spec=dict(case_json=case_map[name],prediction=str(rp.parent/f'k{k:02d}.npz'),output=str(output),backbone=bone,step=k,config=cfg,online_receipt=str(rp))
                        specs.append(spec)
                        if not output.exists():items.append((r,case_map[name],k,spec))
                temporary=OUT/'evaluation_records.jsonl.partial';temporary.write_text(''.join(json.dumps(s,sort_keys=True)+'\n' for s in specs));temporary.replace(OUT/'evaluation_records.jsonl')
                errors=[];completed=0
                for item,future in zip(items,[pool.submit(score_one,x) for x in items]):
                    try:completed+=bool(future.result())
                    except Exception as e:
                        record=dict(prediction=item[3]['prediction'],error=repr(e),traceback=traceback.format_exc())
                        errors.append(record);write(dest/'errors'/f'{item[3]["backbone"]}_{Path(item[1]).stem}_{item[2]}.json',record)
                write(dest/'status.json',dict(expected_from_closed_tasks=len(specs),scored=sum(Path(s['output']).exists() for s in specs),newly_scored=completed,errors=errors,updated=time.time(),complete=False))
                print('PAPER_SCORE',len(specs),completed,len(errors),flush=True)
                if (OUT/'inference_all_complete.json').exists():
                    assert not errors
                    write(dest/'complete.json',dict(complete=True,expected=len(specs),all_scored=all(Path(s['output']).exists() for s in specs),ended=time.time()));return
                time.sleep(45)
if __name__=='__main__':main()
