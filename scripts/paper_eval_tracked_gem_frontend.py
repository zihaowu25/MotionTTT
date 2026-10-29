"""Explicit tracked RGB conditions for a new GENMO evaluation-input protocol.

Only person association changes. The bbox-to-keypoints/HMR2 tail is copied
verbatim from the frozen native GEM frontend and checked structurally below.
Neither native GEM sources nor existing input banks are modified.
"""
import ast, hashlib, inspect, json
from pathlib import Path

from motionttt.backbones.external_rgb_extractor import _sha

import cv2
import numpy as np
import torch
from paper_eval_tracked_frontend import TrackedRGBPlugin, checked_association, array_sha

PROTOCOL='gem_rgb_tracked_target_v1'

def _native_tail(self,rgb,boxes,misses):
        from gem.utils.geo_transform import get_bbx_xys_from_xyxy
        from gem.utils.net_utils import moving_average_smooth
        from gem.network.hmr2.utils.preproc import crop_and_resize, IMAGE_MEAN, IMAGE_STD
        bbx = get_bbx_xys_from_xyxy(torch.tensor(np.asarray(boxes), dtype=torch.float32), base_enlarge=1.2)
        bbx = moving_average_smooth(bbx, window_size=5, dim=0)
        kp = self.pose.extract(rgb, bbx, batch_size=self.batch_size)
        crops = []
        for frame, box in zip(rgb, bbx):
            downsample = float(box[2])/256./2.
            if downsample > 1.1:
                frame = cv2.GaussianBlur(frame, (5, 5), (downsample-1)/2)
            crop, _ = crop_and_resize(frame, box[:2].numpy(), float(box[2]), 256, enlarge_ratio=1.)
            crops.append(crop)
        crops = torch.from_numpy(np.stack(crops))
        crops = ((crops/255.-IMAGE_MEAN)/IMAGE_STD).permute(0, 3, 1, 2)
        features = []
        for start in range(0, len(crops), self.batch_size):
            feature = self.image.model({'img': crops[start:start+self.batch_size].cuda()})
            features.append(feature.cpu())
        return dict(kp2d=kp, bbx_xys=bbx, f_imgseq=torch.cat(features),
                    detection_missed_frames=misses, pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())

def native_tail_audit():
    import motionttt.backbones.gem.conditioning as native
    original=ast.parse(inspect.getsource(native.GEMFrontend)).body[0]
    original=next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name=='extract')
    index=next(i for i,n in enumerate(original.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='bbx' for t in n.targets))
    copied=ast.parse(inspect.getsource(_native_tail)).body[0].body[3:]
    left=[ast.dump(n,include_attributes=False) for n in original.body[index:]]
    right=[ast.dump(n,include_attributes=False) for n in copied]
    if left!=right:raise ValueError('Frozen native GEM conditioning tail changed')
    return dict(exact_native_tail_AST=True,native_source_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest())

class TrackedGEMFrontend:
    # This is the new shared RGB-track implementation, not either backbone's
    # old primary-person selector. It is reset independently for each RGB role.
    _track=TrackedRGBPlugin._track
    def __init__(self,upstream_root,asset_root,temp_root,**options):
        from motionttt.backbones.gem.conditioning import GEMFrontend
        from ultralytics import YOLO
        root,assets=Path(upstream_root).resolve(),Path(asset_root).resolve()
        self.config=dict(temp_root=str(Path(temp_root).resolve()),track_confidence=.15,tracker='bytetrack.yaml',
            association_min_frames=2,association_min_overlap=.3,association_ambiguity_margin=.05,minimum_detection_box_iou=.5)
        self.config.update(options)
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('Expose exactly one CUDA GPU for native GEM extraction')
        if not Path(self.config['temp_root']).is_relative_to(assets):raise ValueError('Tracking temporaries must be classified under assets')
        self.native_audit=native_tail_audit();self.native=GEMFrontend(root,assets)
        self.pose,self.image,self.batch_size=self.native.pose,self.native.image,self.native.batch_size
        for model in [self.pose.model,self.image.model]:
            model.eval()
            for p in model.parameters():p.requires_grad_(False)
        checkpoints=assets/'checkpoints/external/baselines/gvhmr'
        self.resources=dict(yolo=checkpoints/'yolo/yolov8x.pt',vitpose=checkpoints/'vitpose/vitpose-h-multi-coco.pth',
            hmr2=checkpoints/'hmr2/epoch=10-step=25000.ckpt')
        class Holder:
            def __init__(self,path):self.yolo=YOLO(path)
        self.models=dict(tracker_class=Holder);self.selection_passes=[];self._resources_binding=None
    def configuration_fingerprint(self):
        if self._resources_binding is None:
            self._resources_binding={k:dict(path=str(p),sha256=_sha(p),bytes=p.stat().st_size,
                identity=[p.stat().st_dev,p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns]) for k,p in self.resources.items()}
        for key,record in self._resources_binding.items():
            p=self.resources[key]
            if record['identity']!=[p.stat().st_dev,p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns]:raise ValueError('Frozen GEM frontend checkpoint changed')
        return dict(protocol=PROTOCOL,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            shared_tracked_source_sha256=hashlib.sha256(Path(inspect.getfile(TrackedRGBPlugin)).read_bytes()).hexdigest(),
            native_tail=self.native_audit,resources=self._resources_binding,options=self.config,
            target_association='fresh per-role whole RGB track matched to permitted observations',
            recovery_targets='fresh native pose only; box interior points association-only',
            missing_detection='proposal conditioning allowed; keypoint confidence exactly zero',GT_accepted=False)
    fingerprint=configuration_fingerprint
    @torch.no_grad()
    def extract(self,rgb,association):
        rgb=np.asarray(rgb)
        if rgb.dtype!=np.uint8 or rgb.ndim!=4 or rgb.shape[-1]!=3:raise ValueError('GEM tracked frontend requires uint8 actual masked RGB')
        uv,allowed=checked_association(association,len(rgb));self.selection_passes=[]
        frames=[np.ascontiguousarray(f) for f in rgb]
        boxes,observed=self._track(frames,uv,allowed,'masked_original')
        misses=torch.nonzero(~observed).flatten().tolist()
        result=_native_tail(self,rgb,boxes.numpy(),misses)
        kp=result['kp2d'].clone()
        if kp.shape!=(len(rgb),17,3) or not torch.isfinite(kp).all() or not torch.isfinite(result['f_imgseq']).all():
            raise ValueError('Native GEM frontend returned an invalid pose or feature')
        kp[~observed,:,2]=0;result['kp2d']=kp
        receipt=self.selection_passes[-1]
        receipt.update(protocol=PROTOCOL,target_identity=association['target_identity'],association_source_kind=association['source_kind'],
            association_source_receipt=association['source_receipt'],native_tail=self.native_audit,
            missing_keypoint_confidence_zero=True,box_points_are_recovery_targets=False,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        result['tracking_receipt']=receipt
        return result
