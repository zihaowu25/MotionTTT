"""Independent offline temporal-region metrics; preserves sealed main evaluation."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.runtime import sha256_file

def region_metrics(pred,gt,valid,hidden,times,boundary):
    dt=np.diff(times)
    if not np.isfinite(dt).all() or not (dt>0).all():raise ValueError('Invalid timestamps')
    error=pred-gt
    velocity=np.diff(error,axis=0)/dt[:,None,None]
    vv=valid[1:] & valid[:-1]
    hh=hidden[1:] | hidden[:-1]
    av=vv[1:] & vv[:-1]
    acceleration=np.diff(velocity,axis=0)/((dt[1:]+dt[:-1])*.5)[:,None,None]
    ab=boundary[1:] | boundary[:-1]
    ah=hidden[2:] | hidden[1:-1] | hidden[:-2]
    def mean(value,mask):return float(value[mask].mean()*1000) if mask.any() else None
    return dict(hidden_adjacent_velocity_error_mm_s=mean(np.linalg.norm(velocity,axis=-1),vv & hh),
                boundary_acceleration_error_mm_s2=mean(np.linalg.norm(acceleration,axis=-1),av & ab[:,None]),
                hidden_adjacent_acceleration_error_mm_s2=mean(np.linalg.norm(acceleration,axis=-1),av & ah),
                hidden_adjacent_velocity_samples=int((vv & hh).sum()),
                boundary_acceleration_samples=int((av & ab[:,None]).sum()),
                hidden_adjacent_acceleration_samples=int((av & ah).sum()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--debug',action='store_true');x=p.parse_args()
    os.environ['MOTIONTTT_POSE_RUN']=x.run_id
    from motionttt.pose_recovery.runtime import OUT,gate,rows,write
    from motionttt.ttt.inputs import load_inputs
    from motionttt.data.clip_dataset import load_motion_labels
    from motionttt.losses.observation_recovery import project_world
    from motionttt.observations.raster_occlusion import load_mask,points_in_raster
    torch.set_num_threads(2);plan=gate()
    if plan['debug_only']!=x.debug:raise ValueError('Debug/formal scope mismatch')
    checkpoint=Path(x.checkpoint).resolve();name=checkpoint.parent.name
    evaluation=OUT/'evaluation'/f'{name}.json';base=json.loads(evaluation.read_text());labels=json.loads((OUT/'offline_labels.json').read_text())
    if base['checkpoint_sha256']!=sha256_file(checkpoint):raise ValueError('Checkpoint mismatch')
    expected={r['id']:r for r in base['records']};results=[];bindings={}
    for row in rows(None,False):
        ident=row['job']['id'];main_record=expected[ident];dest=OUT/'predictions'/name/ident;rp=dest/'receipt.json'
        if sha256_file(rp)!=main_record['prediction_receipt_sha256']:raise ValueError('Prediction seal changed')
        receipt=json.loads(rp.read_text())
        if receipt['labels_read'] or not receipt['complete']:raise ValueError('Prediction not label-free/sealed')
        record=dict(id=ident,source_group=row['job']['source_group'],policy=row['job']['policy'],part=row['job']['part'],input_unavailable=receipt['input_unavailable'],metrics={})
        if receipt['input_unavailable']:results.append(record);continue
        ep,_=load_inputs(row,'cpu');label=labels[row['job']['row']['candidate_id']]
        if label['split']=='train' or sha256_file(label['labels'])!=label['labels_sha256']:raise ValueError('Evaluation label mismatch')
        lab=load_motion_labels(label['labels'],ep.targets.frame_ids);mask=load_mask(Path(row['bank']).parent/'deployment.npz')
        uv,_,legal=project_world(lab.mesh_world,ep.targets)
        valid=(lab.label_valid & ep.targets.frame_valid[:,None]).numpy();hidden=(points_in_raster(uv,mask) & legal).numpy() & valid
        gt=(lab.mesh_world-lab.root_world[:,None]).numpy();times=ep.targets.timestamps.numpy();boundary=np.zeros(len(times)-1,bool)
        metadata=row['metadata']['deployment']
        for edge in (metadata['first_frame']-1,metadata['stop_frame']-1):
            if 0<=edge<len(boundary):boundary[max(0,edge-1):min(len(boundary),edge+2)]=True
        full_file=Path(label['labels']).parent.parent/'full_labels'/Path(label['labels']).name
        if sha256_file(full_file)!=json.loads(full_file.with_suffix('.json').read_text())['sha256']:raise ValueError('Full label SHA mismatch')
        with np.load(full_file,allow_pickle=False) as z:
            if not np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy()):raise ValueError('Full GT frame mismatch')
            world=z['vertices_world'];full_gt=world-lab.root_world.numpy()[:,None]
        uv,_,legal=project_world(torch.as_tensor(world),ep.targets)
        fv=np.broadcast_to((ep.targets.frame_valid & lab.label_valid.any(1)).numpy()[:,None],full_gt.shape[:2])
        fh=(points_in_raster(uv,mask) & legal).numpy() & fv
        for variant,meta in receipt['variants'].items():
            sparse=dest/f'{variant}.npz';body=dest/f'{variant}_body.npz'
            if sha256_file(sparse)!=meta['sha256'] or sha256_file(body)!=meta['body_sha256']:raise ValueError('Prediction SHA mismatch')
            with np.load(sparse,allow_pickle=False) as z:
                if not np.array_equal(z['timestamps'],times) or not np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy()):raise ValueError('Prediction time mismatch')
                centered=z['centered_mesh'];root=z['root_world']
            with np.load(body,allow_pickle=False) as z:
                if not np.array_equal(z['root_world'],root) or not np.array_equal(z['frame_ids'],ep.targets.frame_ids.numpy()):raise ValueError('Body alignment mismatch')
                full=z['vertices_world']-root[:,None]
            record['metrics'][variant]={**region_metrics(centered,gt,valid,hidden,times,boundary),**{'full_'+k:v for k,v in region_metrics(full,full_gt,fv,fh,times,boundary).items()}}
        bindings[ident]={'prediction_receipt_sha256':sha256_file(rp),'labels_sha256':label['labels_sha256'],'full_labels_sha256':sha256_file(full_file)};results.append(record)
    if {r['id'] for r in results}!=set(expected):raise ValueError('Condition coverage mismatch')
    output=dict(plan_sha256=sha256_file(OUT/'plan.json'),evaluation_sha256=sha256_file(evaluation),checkpoint_sha256=sha256_file(checkpoint),script_sha256=sha256_file(Path(__file__)),bindings=bindings,records=results,debug_only=x.debug,labels_loaded_after_prediction_seal=True,official_benchmark=False,new_unseen_sources=False,boundary_rule='Acceleration triple is boundary-adjacent if either constituent edge is in the predeclared six-edge neighborhood',hidden_rule='At least one endpoint/triple frame is raster-hidden and projected legally; all frames must have valid labels')
    write(OUT/'evaluation_temporal_regions'/f'{name}.json',output)
    print('temporal regions evaluated',name,len(results),flush=True)
if __name__=='__main__':main()
