"""Post-seal all-record provenance/root checks for the GENMO 1024 controls."""
from __future__ import annotations
import hashlib,json,sys,time,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
import torch
import paper_eval_genmo1024_evaluate as evaluation
import ttt_support_infer as support
from motionttt.evaluation import paper_protocol as metrics
OUT=evaluation.OUT;PREVIOUS=evaluation.PREVIOUS
read=metrics.read;write=metrics.write
cache={};bytes_hashed=0
def sha(path):
    global bytes_hashed
    p=Path(path);st=p.stat();key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
    if key not in cache:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
        cache[key]=h.hexdigest();bytes_hashed+=st.st_size
    return cache[key]
def run():
    plan=evaluation.bound();assert read(OUT/'evaluation_complete.json')['complete']
    assert read(OUT/'training_acceptance.json')['complete']
    assert read(OUT/'preflight/evaluation_smoke.json')['complete']
    source=sha(__file__);plan_sha=sha(OUT/'evaluation_plan.json')
    expected={};verified=[];counts=collections.Counter();root_frames=0
    for cfg in evaluation.configurations():
        cp=evaluation.controls.folder(cfg['control_variant'],cfg['train_seed'])/'final.pt'
        record=read(cp.with_suffix('.complete.json'))
        assert record['sha256']==sha(cp) and record['updates']==1024 and record['final']
        state=torch.load(cp,map_location='cpu',weights_only=False)
        assert state['binding']==evaluation.controls.binding(cfg['control_variant'],cfg['train_seed'])
        expected[cfg['id']]=(str(cp),sha(cp),support.tree_sha(state['basis']))
    for i,task in enumerate(plan['tasks']):
        cfg=task['config'];online=Path(task['online_receipt']);score_path=Path(task['output']);prediction=Path(task['prediction'])
        score=read(score_path);rec=read(online);binding=read(online.parent/'binding.json')
        assert rec['complete'] and rec['labels_read_online'] is False
        assert score['case_sha256']==sha(task['case_json'])==task['case_sha256']
        assert score['evaluation_plan_sha256']==plan_sha and score['online_receipt_sha256']==sha(online)
        assert binding['case_sha256']==task['case_sha256'] and binding['online_labels_allowed'] is False
        for key,value in cfg.items():assert rec['config'][key]==binding['config'][key]==value,(task['id'],key)
        cp,cp_sha,basis=expected[cfg['id']]
        assert binding['checkpoint']['path']==cp and binding['checkpoint']['sha256']==cp_sha
        assert binding['checkpoint']['updates']==1024 and binding['basis_sha256']==basis
        assert rec.get('binding_sha256',support.io.digest(rec.get('binding',{})))==support.io.digest(binding)
        for path,checksum in binding['source_files'].items():assert sha(ROOT/path)==checksum,path
        counts[score['status']]+=1
        proof=dict(task=task['id'],configuration=cfg['id'],case=task['case'],status=score['status'],
            score_sha256=sha(score_path),online_sha256=sha(online),binding_sha256=sha(online.parent/'binding.json'))
        if score['status']=='input_unavailable':
            assert rec['status']=='input_unavailable' and not rec['predictions'] and not score['metrics']
            assert not prediction.exists() and not prediction.with_suffix('.json').exists()
        else:
            assert score['status']=='ready'
            side=read(prediction.with_suffix('.json'))
            digest=sha(prediction)
            assert digest==side['prediction_sha256']==score['prediction_sha256']==rec['predictions'][str(task['step'])]['prediction_sha256']
            assert score['prediction_receipt_sha256']==sha(prediction.with_suffix('.json'))
            assert side['binding_sha256']==support.io.digest(binding) and side['labels_read_online'] is False
            assert side['training_budget']==1024 and side['sampling_steps']==50 and side['root_exact']
            assert rec['frozen_unchanged'] and rec['root_exact']
            assert side['status'] in ('ready','fallback')
            if cfg['method']=='static':
                assert side['actual_updates']==0 and side['published_weight_state'] in ('static',0)
            else:
                assert side['K']==3 and 0<=side['actual_updates']<=3
                assert side['published_weight_state']==(0 if side['status']=='fallback' else 3)
                if side['status']=='ready':assert side['actual_updates']==3
            frozen=prediction.parent/('frozen_reference/k00.npz' if cfg['method']=='static' else 'k00.npz')
            with np.load(prediction,allow_pickle=False) as z,np.load(frozen,allow_pickle=False) as old:
                for key in ('root_world','frame_ids','timestamps'):assert np.array_equal(z[key],old[key]),(task['id'],key)
                root_frames+=len(z['frame_ids'])
            counts['fallback']+=side['status']=='fallback'
            proof.update(prediction_sha256=digest,prediction_receipt_sha256=sha(prediction.with_suffix('.json')),
                frozen_root_frame_clock_exact=True,frozen_reference=str(frozen),frozen_reference_sha256=sha(frozen),prediction_status=side['status'])
        verified.append(proof)
        if (i+1)%128==0:
            write(OUT/'acceptance/provenance_progress.json',dict(complete=False,checked=i+1,total=len(plan['tasks']),bytes_hashed=bytes_hashed,time=time.time()))
            print('PROVENANCE_PROGRESS',i+1,len(plan['tasks']),flush=True)
    frozen_checks=[];largest_zero_difference=0.;largest_zero_root_difference=0.
    for item in plan['cases']:
        case=item['name'];new=OUT/'frozen/genmo'/case/'k00.npz'
        old=PREVIOUS/'predictions/genmo/fixed_n2_default'/case/'k00.npz'
        if not new.exists():
            relevant=[t for t in plan['tasks'] if t['case']==case]
            assert all(read(t['output'])['status']=='input_unavailable' for t in relevant)
            frozen_checks.append(dict(case=case,status='input_unavailable',retained_not_replaced=True));continue
        seal=read(new.with_suffix('.json'));assert seal['prediction_sha256']==sha(new)
        with np.load(new,allow_pickle=False) as fresh,np.load(old,allow_pickle=False) as prior:
            for key in ('frame_ids','timestamps','K','T_camera_from_world'):assert np.array_equal(fresh[key],prior[key]),(case,key)
            root_difference=float(np.abs(np.asarray(fresh['root_world'],np.float64)-np.asarray(prior['root_world'],np.float64)).max())
            assert root_difference<=1e-5,(case,'cross-execution root',root_difference)
            largest_zero_root_difference=max(largest_zero_root_difference,root_difference)
            a=np.asarray(fresh['vertices_world'],np.float64);b=np.asarray(prior['vertices_world'],np.float64)
            assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            maximum=float(np.abs(a-b).max());mean_mm=float(np.linalg.norm(a-b,axis=-1).mean()*1000)
            assert maximum<=1e-5,(case,maximum)
            largest_zero_difference=max(largest_zero_difference,maximum)
            frozen_checks.append(dict(case=case,status='checked',new_sha256=sha(new),reused_sha256=sha(old),
                vertices_element_equal=bool(np.array_equal(a,b)),cross_execution_max_root_abs_m=root_difference,max_abs_difference_m=maximum,mean_vertex_difference_mm=mean_mm))
    reused_counts=collections.Counter()
    for item in plan['reused_scores']:
        p=Path(item['score_path']);assert sha(p)==item['score_sha256']
        score=read(p);reused_counts[score['status']]+=1
        if score['status']=='ready':
            prediction=(PREVIOUS/'predictions'/p.relative_to(PREVIOUS/'evaluation')).with_suffix('.npz')
            side=read(prediction.with_suffix('.json'))
            assert sha(prediction)==side['prediction_sha256']==score['prediction_sha256']
            assert score['prediction_receipt_sha256']==sha(prediction.with_suffix('.json'))
            assert side['labels_read_online'] is False
        else:
            assert score['status']=='input_unavailable' and not score['metrics']
    assert len(verified)==2688 and sum(reused_counts.values())==1344
    result=dict(complete=True,new_records=len(verified),reused_records=1344,new_status=dict(counts),reused_status=dict(reused_counts),
        all_new_prediction_roots_and_frame_clocks_exact_to_frozen=True,root_frames_checked=root_frames,
        checkpoint_budget_basis_source_case_and_prediction_binding_verified=True,online_label_gate_evidence=str(OUT/'preflight/evaluation_smoke.json'),
        source_sha256=source,evaluation_plan_sha256=plan_sha,training_acceptance_sha256=sha(OUT/'training_acceptance.json'),
        records=verified,frozen_reuse_checks=frozen_checks,max_zero_vs_reused_vertices_abs_m=largest_zero_difference,max_zero_vs_reused_root_abs_m=largest_zero_root_difference,exact_root_reference='Same-execution per-task W=0; cross-execution tolerance unchanged at 1e-5 m',unique_hashed_files=len(cache),bytes_hashed=bytes_hashed,time=time.time(),
        scope='Provenance and root/time audit; independent position arithmetic and actual image review are separate')
    write(OUT/'acceptance/all_record_provenance.json',result)
    print('ALL_RECORD_PROVENANCE_ACCEPTED',len(verified),dict(counts),dict(reused_counts),flush=True)
if __name__=='__main__':run()
