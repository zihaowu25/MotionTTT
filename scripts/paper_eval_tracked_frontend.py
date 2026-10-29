"""Explicit RGB-track conditioning protocol for a new paper evaluation panel.

This module never constructs the historical single-person plugin. It reuses its
frozen component loader and pose/dense forward methods, while owning target
association, RGB tracking and the new protocol fingerprint. GT cannot enter the
association interface. All tracks are regenerated from the current masked RGB.
"""
import copy, hashlib, json, math, tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from motionttt.backbones import external_rgb_extractor as component
from motionttt.observations.extraction import ExtractedEvidence

PROTOCOL = 'rgb_tracked_target_v1'

class AssociationFailure(ValueError):
    pass

def array_sha(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()

def checked_association(value, count):
    """Closed RGB-only schema. Disabled UV is zeroed before forwarding/hashing."""
    required={'uv','allowed','target_identity','source_kind','source_receipt'}
    if set(value) not in (required,required|{'frame_ids'}):
        raise ValueError('Association accepts only legal RGB UV/allowed, target identity and a bound RGB receipt')
    if value['source_kind'] not in ('rgb_dense_observations','rgb_box_points_association_only'):
        raise ValueError('Association source must be a declared RGB-only observation')
    receipt=value['source_receipt']
    if not isinstance(receipt,dict) or set(receipt)!={'path','sha256'} or not isinstance(receipt['sha256'],str) or len(receipt['sha256'])!=64:
        raise ValueError('Association must bind a source RGB receipt path and SHA256')
    path=Path(receipt['path'])
    if not path.is_file() or component._sha(path)!=receipt['sha256']:
        raise ValueError('RGB association source receipt changed or is unavailable')
    if not isinstance(value['target_identity'],str) or not value['target_identity']:
        raise ValueError('Association requires an explicit fixed target identity')
    uv=np.asarray(value['uv'],dtype=np.float32);allowed=np.asarray(value['allowed'])
    ids=np.asarray(value.get('frame_ids',np.arange(count)))
    if uv.ndim!=3 or uv.shape[0]!=count or uv.shape[2]!=2 or allowed.shape!=uv.shape[:2] or allowed.dtype!=np.bool_:
        raise ValueError('Association requires finite permitted UV[T,P,2] and bool allowed[T,P]')
    if ids.shape!=(count,) or not np.array_equal(ids,np.arange(count)):
        raise ValueError('Association frame ids must exactly match current RGB timeline')
    if not np.isfinite(uv[allowed]).all():raise ValueError('Permitted association contains nonfinite coordinates')
    # Hidden/disabled coordinates are never forwarded, even as non-scored hints.
    return np.where(allowed[...,None],uv,0).astype(np.float32),allowed.copy()

def box_hints(boxes, observed, source_receipt, target_identity):
    """Detector box interiors associate a person; never targets or anchors."""
    boxes=np.asarray(boxes,np.float32);observed=np.asarray(observed,bool)
    if boxes.ndim!=2 or boxes.shape[1]!=4 or observed.shape!=boxes.shape[:1]:
        raise ValueError('RGB box receipt has invalid shape')
    fractions=np.asarray([[.25,.25],[.75,.25],[.5,.5],[.25,.75],[.75,.75]],np.float32)
    uv=boxes[:,None,:2]+fractions[None]*(boxes[:,None,2:]-boxes[:,None,:2])
    allowed=np.broadcast_to(observed[:,None],uv.shape[:2]).copy()
    return dict(uv=np.where(allowed[...,None],uv,0),allowed=allowed,frame_ids=np.arange(len(boxes)),
        target_identity=target_identity,source_kind='rgb_box_points_association_only',source_receipt=source_receipt)

def association_from_selection(selection_path):
    """Load only verified RGB tracker numbers, never the identity-review GT."""
    path=Path(selection_path);selection=json.loads(path.read_text())
    if selection.get('schema')!='rgb_target_track_selection_v1' or not selection.get('complete'):
        raise ValueError('RGB target selection is not complete')
    for key in ['labels_in_numeric_fields','GT_boxes_in_numeric_fields','GT_UV_in_numeric_fields']:
        if selection.get(key) is not False:raise ValueError('Selection does not certify RGB-only numeric fields: '+key)
    tracking=selection['tracking'];source=Path(tracking['path'])
    if component._sha(source)!=tracking['sha256']:raise ValueError('RGB track source changed')
    raw=json.loads(source.read_text())
    if raw.get('labels_loaded') is not False or raw.get('GT_boxes_loaded') is not False or raw.get('GT_UV_loaded') is not False:
        raise ValueError('Detector tracks are not label-free')
    rows=raw['rows'];n=len(rows);tid=int(selection['target_track_id'])
    if selection['frame_ids']!=list(range(n)) or len(selection['boxes_xyxy'])!=n or len(selection['observed'])!=n or len(selection['confidence'])!=n:
        raise ValueError('Selected RGB frame correspondence changed')
    boxes=np.zeros((n,4),np.float32);observed=np.asarray(selection['observed'],bool)
    for frame,row in enumerate(rows):
        matches=[d for d in row['detections'] if d['track_id'] is not None and int(d['track_id'])==tid]
        if observed[frame]:
            if len(matches)!=1 or selection['boxes_xyxy'][frame] is None:raise ValueError('Selected box has no real RGB detection')
            if not np.array_equal(np.asarray(selection['boxes_xyxy'][frame],np.float32),np.asarray(matches[0]['xyxy'],np.float32)):
                raise ValueError('Selected box differs from raw RGB detector output')
            if float(selection['confidence'][frame])!=float(matches[0]['confidence']):raise ValueError('Selected confidence differs')
            boxes[frame]=np.asarray(matches[0]['xyxy'],np.float32)
        elif selection['boxes_xyxy'][frame] is not None:
            raise ValueError('Missing detection may not contain an invented selected box')
    return box_hints(boxes,observed,dict(path=str(path.resolve()),sha256=component._sha(path)),selection['target_identity'])

def select_track(rows, uv, allowed, *, min_frames=2, min_overlap=.3, ambiguity_margin=.05):
    """Select one whole RGB track from legal evidence, never largest-person fallback.

    Track score is mean per-frame fraction of permitted points inside its box.
    Frames without that track count zero. Distance only breaks a nonambiguous
    tie; a close runner-up is rejected before any pose evidence is extracted.
    """
    uv = np.asarray(uv, np.float32); allowed = np.asarray(allowed, bool)
    if uv.ndim != 3 or uv.shape[2] != 2 or allowed.shape != uv.shape[:2] or len(rows) != len(uv):
        raise ValueError('Track/association timelines differ')
    if not np.isfinite(uv[allowed]).all(): raise ValueError('Nonfinite permitted association')
    if not 0 < min_overlap <= 1 or not 0 <= ambiguity_margin < 1 or min_frames < 1:
        raise ValueError('Invalid declared association thresholds')
    informative = allowed.sum(1) >= 2
    if informative.sum() < min_frames: raise AssociationFailure('Too few reliable RGB association frames')
    candidates = {}
    for frame, row in enumerate(rows):
        if row['frame_id'] != frame: raise ValueError('Tracker frame order differs')
        seen = set()
        for det in row['detections']:
            if set(det) != {'track_id','xyxy','confidence'}: raise ValueError('Unexpected detector fields')
            if det['track_id'] is None: continue  # Untracked detection never provides an identity observation.
            tid = int(det['track_id']); box = np.asarray(det['xyxy'],np.float32); conf = float(det['confidence'])
            if tid in seen: raise ValueError('Duplicate track id in one frame')
            seen.add(tid)
            if box.shape != (4,) or not np.isfinite(box).all() or not np.isfinite(conf) or not 0 <= conf <= 1 or (box[2:] <= box[:2]).any():
                raise ValueError('Invalid RGB detector box or score')
            rec = candidates.setdefault(tid, {'boxes':{}, 'overlap':{}, 'distance':{}})
            rec['boxes'][frame] = box
            if informative[frame]:
                hints=uv[frame,allowed[frame]]
                inside=((hints>=box[:2])&(hints<=box[2:])).all(1)
                rec['overlap'][frame]=float(inside.mean())
                rec['distance'][frame]=float(np.linalg.norm(np.median(hints,axis=0)-(box[:2]+box[2:])/2)/max(np.linalg.norm(box[2:]-box[:2]),1.))
    scores=[]
    for tid,rec in candidates.items():
        matched=sum(v>=min_overlap for v in rec['overlap'].values())
        score=sum(rec['overlap'].values())/int(informative.sum())
        distance=float(np.mean(list(rec['distance'].values()))) if rec['distance'] else math.inf
        scores.append(dict(track_id=tid,score=score,matching_frames=matched,distance=distance,detected_frames=len(rec['boxes'])))
    scores.sort(key=lambda s:(-s['score'],s['distance'],s['track_id']))
    if not scores or scores[0]['score'] < min_overlap or scores[0]['matching_frames'] < min_frames:
        raise AssociationFailure('No RGB track agrees with permitted target evidence')
    if len(scores)>1 and scores[0]['score']-scores[1]['score'] < ambiguity_margin:
        raise AssociationFailure('Multiple RGB tracks agree; target identity is ambiguous')
    winner=scores[0]; rec=candidates[winner['track_id']]
    raw=np.full((len(rows),4),np.nan,np.float32); observed=np.zeros(len(rows),bool)
    for frame,box in rec['boxes'].items(): raw[frame]=box; observed[frame]=True
    # Proposal boxes can be interpolated, but observed remains real detections only.
    indexes=np.flatnonzero(observed); boxes=raw.copy()
    for dim in range(4):boxes[:,dim]=np.interp(np.arange(len(rows)),indexes,raw[indexes,dim])
    # Same centered five-frame averaging twice as native DuoMo Tracker.
    for _ in range(2):
        boxes=np.stack([boxes[max(0,t-2):min(len(boxes),t+3)].mean(0) for t in range(len(boxes))]).astype(np.float32)
    return torch.from_numpy(boxes),torch.from_numpy(observed),dict(protocol=PROTOCOL,selected_track_id=winner['track_id'],
        selection='global RGB-track overlap with remaining legal observations; no largest-person fallback',candidates=scores,
        raw_selected_boxes=[raw[t].tolist() if observed[t] else None for t in range(len(rows))],observed=observed.tolist(),
        allowed_sha256=array_sha(allowed),permitted_uv_sha256=array_sha(np.where(allowed[...,None],uv,0)))

class TrackedRGBPlugin:
    """New target-tracked frontend, using the original verified frozen components."""
    def __init__(self, config):
        self.config=dict(config)
        if self.config.get('person_protocol') != PROTOCOL:
            raise ValueError('The tracked frontend requires its explicit new protocol')
        self.root=Path(config['upstream_root']).resolve();self.resources=component._resources(config)
        report=component.preflight(config,require_camera=False)
        if not report['ready']:raise component.RGBPreflightError(report)
        if config.get('device','cuda')!='cuda':raise ValueError('Frozen PHMR requires CUDA')
        if config.get('phmr_mode','feature_only')!='feature_only':raise ValueError('Tracked paper frontend uses verified feature-only PHMR')
        self.models=None;self._configuration_provenance=None;self._resource_identity=None;self.selection_passes=[]
        for field,default in [('confidence_scale',100.),('consistency_max_px',20.),('brightness_factor',.9),('dense_threshold_raw',10.)]:
            if not math.isfinite(config.get(field,default)) or config.get(field,default)<=0:raise ValueError('Invalid '+field)
    # Reuse only the frozen component loader/forward routines, not the old plugin
    # constructor, single-person selector or its input/identity contract.
    _load_models=component.UpstreamRGBPlugin._load_models
    _pose_dense=component.UpstreamRGBPlugin._pose_dense
    def configuration_fingerprint(self):
        value=component.UpstreamRGBPlugin.configuration_fingerprint(self)
        value['component_adapter_source_sha256']=value.pop('adapter_source_sha256')
        value['adapter_kind']='paper_evaluation_rgb_tracked_target'
        value['adapter_source_sha256']=component._sha(__file__)
        value['person_protocol']=PROTOCOL
        value['target_association']={'source':'permitted RGB observations only','min_frames':self.config.get('association_min_frames',2),
            'min_overlap':self.config.get('association_min_overlap',.3),'ambiguity_margin':self.config.get('association_ambiguity_margin',.05),
            'largest_person_fallback':False,'track_reset_every_masked_and_consistency_pass':True,
            'box_hint_is_supervision':False,'GT_accepted':False}
        value['model_protocol'].update(yolo_detection_conf=self.config.get('track_confidence',.15),tracker=self.config.get('tracker','bytetrack.yaml'))
        return value
    fingerprint=configuration_fingerprint
    def _track(self, frames, uv, allowed, phase):
        directory=Path(self.config['temp_root']).resolve();directory.mkdir(parents=True,exist_ok=True)
        h,w=frames[0].shape[:2]
        with tempfile.TemporaryDirectory(prefix='fresh-rgb-track-',dir=directory) as tmp:
            path=Path(tmp)/'masked.avi';writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'FFV1'),30.,(w,h))
            if not writer.isOpened():raise RuntimeError('Lossless FFV1 writer unavailable')
            try:
                for frame in frames:writer.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
            finally:writer.release()
            tracker=self.models['tracker_class'](str(self.resources['yolo']));component._freeze(tracker.yolo.model)
            rows=[]
            for t,result in enumerate(tracker.yolo.track(str(path),conf=self.config.get('track_confidence',.15),classes=[0],persist=True,
                    verbose=False,stream=True,tracker=self.config.get('tracker','bytetrack.yaml'))):
                det=[];boxes=result.boxes
                if boxes is not None and boxes.id is not None:
                    for tid,box,confidence,cls in zip(boxes.id.cpu().tolist(),boxes.xyxy.cpu().tolist(),boxes.conf.cpu().tolist(),boxes.cls.cpu().tolist()):
                        if int(cls)==0:det.append(dict(track_id=int(tid),xyxy=box,confidence=float(confidence)))
                rows.append(dict(frame_id=t,detections=det))
        if len(rows)!=len(frames):raise RuntimeError('Tracker changed current RGB frame count')
        boxes,observed,receipt=select_track(rows,uv,allowed,min_frames=self.config.get('association_min_frames',2),
            min_overlap=self.config.get('association_min_overlap',.3),ambiguity_margin=self.config.get('association_ambiguity_margin',.05))
        raw=torch.tensor([b if b is not None else [float('nan')]*4 for b in receipt['raw_selected_boxes']],dtype=torch.float32)
        observed &= component._box_iou(boxes,raw)>=float(self.config.get('minimum_detection_box_iou',.5))
        receipt.update(phase=phase,pixel_sha256=array_sha(np.stack(frames)),raw_tracks_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
            selected_boxes=boxes.tolist(),detected=observed.tolist(),GT_loaded=False)
        self.selection_passes.append(receipt)
        return boxes,observed

    @torch.no_grad()
    def extract(self, masked_rgb, calibration, association):
        if not isinstance(masked_rgb,torch.Tensor) or masked_rgb.dtype!=torch.uint8 or masked_rgb.ndim!=4 or masked_rgb.shape[-1]!=3:
            raise ValueError('Tracked frontend requires uint8 masked RGB[T,H,W,3]')
        expected={'K','image_size','frame_ids','frame_valid','allowed_mask'}
        if set(calibration) not in (expected,expected|{'seed'}):raise ValueError('Only fixed calibration/frame metadata/allowed mask accepted')
        t,h,w,_=masked_rgb.shape;uv,allowed=checked_association(association,t)
        if calibration['K'].shape!=(t,3,3) or calibration['allowed_mask'].shape!=(t,595):raise ValueError('Camera or topology differs')
        if not torch.equal(calibration['frame_ids'].cpu(),torch.arange(t)):raise ValueError('RGB and camera frame order differs')
        frames=[np.ascontiguousarray(f) for f in masked_rgb.cpu().numpy()]
        eligible=torch.tensor([bool(f.any()) for f in frames])&calibration['frame_valid'].cpu()&calibration['allowed_mask'].cpu().any(-1)
        if not eligible.any():raise AssociationFailure('No eligible real RGB frame')
        self._load_models();self.selection_passes=[]
        boxes,detected=self._track(frames,uv,allowed,'masked_original')
        valid=detected&(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1]);indices=torch.nonzero(valid&eligible).flatten()
        if not len(indices):raise AssociationFailure('No selected track detection can provide observations')
        selected=[frames[int(i)] for i in indices];selected_boxes=boxes[indices];selected_uv=uv[indices.numpy()];selected_allowed=allowed[indices.numpy()]
        sparse,dense=self._pose_dense(selected,selected_boxes)
        perturbed=[np.clip(f.astype(np.float32)*float(self.config.get('brightness_factor',.9)),0,255).astype(np.uint8) for f in selected]
        second,detected2=self._track(perturbed,selected_uv,selected_allowed,'photometric_consistency')
        good=detected2&(second[:,2]>second[:,0])&(second[:,3]>second[:,1]);check=torch.zeros((len(selected),595),dtype=torch.bool);ii=torch.nonzero(good).flatten()
        if len(ii):
            sparse2,dense2=self._pose_dense([perturbed[int(i)] for i in ii],second[ii]);distance=torch.linalg.vector_norm(dense[ii,:,:2]-dense2[:,:,:2],dim=-1)
            check[ii]=torch.isfinite(distance)&(distance<=float(self.config.get('consistency_max_px',20.)))
            check[ii]&=((sparse2[:,:,-1]>=float(self.config.get('min_sparse_confidence',.5))).sum(-1)>=int(self.config.get('min_sparse_count',7)))[:,None]
            check[ii]&=torch.isfinite(dense2[:,:,-1])&(dense2[:,:,-1]>float(self.config.get('dense_threshold_raw',10.)))
        if self.config.get('geometry_consistency',False):
            shift=max(1,round(w*float(self.config.get('geometry_shift_fraction',.03))));translated=[]
            for frame in selected:
                moved=np.zeros_like(frame);moved[:,shift:]=frame[:,:-shift];translated.append(moved)
            moved_uv=selected_uv+np.asarray([shift,0],np.float32)
            moved_boxes,moved_detected=self._track(translated,moved_uv,selected_allowed,'translation_consistency')
            good=moved_detected&(moved_boxes[:,2]>moved_boxes[:,0])&(moved_boxes[:,3]>moved_boxes[:,1]);jj=torch.nonzero(good).flatten();equivariant=torch.zeros_like(check)
            if len(jj):
                ms,md=self._pose_dense([translated[int(i)] for i in jj],moved_boxes[jj]);back=md[:,:,:2]-torch.tensor([shift,0.])
                distance=torch.linalg.vector_norm(back-dense[jj,:,:2],dim=-1);diagonal=torch.linalg.vector_norm(selected_boxes[jj,2:]-selected_boxes[jj,:2],dim=-1)
                threshold=(diagonal*float(self.config.get('geometry_consistency_max_fraction',.015))).clamp_min(2.)
                equivariant[jj]=torch.isfinite(distance)&(distance<=threshold[:,None])&((ms[:,:,-1]>=float(self.config.get('min_sparse_confidence',.5))).sum(-1)>=int(self.config.get('min_sparse_count',7)))[:,None]
                equivariant[jj]&=(md[:,:,-1]>float(self.config.get('dense_threshold_raw',10.)))&(dense[jj,:,0]<w-shift)
            check &= equivariant
        image=self.models['image'];dataset=image.get_inference_dataset(selected,selected_boxes,calibration['K'][indices].cpu());features=[]
        loader=DataLoader(dataset,batch_size=int(self.config.get('feature_batch_size',4)),shuffle=False,num_workers=0,collate_fn=lambda items:items)
        for batch in loader:
            with torch.amp.autocast('cuda'):features.append(image(batch).float().cpu())
        features=torch.cat(features).reshape(len(indices),-1)
        if dense.shape!=(len(indices),595,3) or features.shape[1]%1024:raise RuntimeError('Frozen topology or feature layout changed')
        if not torch.isfinite(dense).all() or not torch.isfinite(features).all():raise FloatingPointError('Nonfinite frozen RGB output')
        raw=dense[:,:,-1]
        if (raw<0).any():raise ValueError('Dense confidence cannot be negative')
        confidence=(raw/(raw+float(self.config.get('confidence_scale',100.)))).clamp_max(1-torch.finfo(raw.dtype).eps);dense_uv=dense[:,:,:2]
        inside=(dense_uv[:,:,0]>=0)&(dense_uv[:,:,0]<w)&(dense_uv[:,:,1]>=0)&(dense_uv[:,:,1]<h)
        sparse_ok=(sparse[:,:,-1]>=float(self.config.get('min_sparse_confidence',.5))).sum(-1)>=int(self.config.get('min_sparse_count',7))
        reliable=inside&check&sparse_ok[:,None]&(raw>float(self.config.get('dense_threshold_raw',10.)))
        result_uv=torch.zeros(t,595,2);result_conf=torch.zeros(t,595);result_reliable=torch.zeros(t,595,dtype=torch.bool);result_features=torch.zeros(t,features.shape[-1])
        result_uv[indices]=dense_uv;result_conf[indices]=confidence;result_reliable[indices]=reliable;result_features[indices]=features
        # In addition to the extractor's own mask projection, never retain a
        # known-forbidden 595 correspondence as trusted observation evidence.
        result_reliable &= calibration['allowed_mask'].cpu()
        for receipt in self.selection_passes:
            receipt.update(target_identity=association['target_identity'],association_source_kind=association['source_kind'],association_source_receipt=association['source_receipt'])
        return ExtractedEvidence(result_uv,result_conf,result_features,result_reliable,'RGB_track_selected_frozen_dense_consistency_v1_diagnostic')
    def for_association(self, association):
        """Task-local two-argument callable for existing masked-extractor plumbing."""
        owner=self
        class Task:
            def __call__(self,pixels,calibration):return owner.extract(pixels,calibration,association)
            def configuration_fingerprint(self):
                uv,allowed=checked_association(association,len(association['uv']))
                return dict(owner.configuration_fingerprint(),association=dict(target_identity=association['target_identity'],source_kind=association['source_kind'],source_receipt=association['source_receipt'],
                    allowed_sha256=array_sha(allowed),permitted_uv_sha256=array_sha(np.where(allowed[...,None],uv,0))))
            fingerprint=configuration_fingerprint
        return Task()
