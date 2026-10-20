"""Fresh native GEM visual conditions from physically masked RGB only."""
from pathlib import Path
import hashlib
import sys
import cv2
import numpy as np
import torch
from motionttt.ttt.episodic import AdaptationFailure


class GEMFrontend:
    def __init__(self, upstream_root, asset_root):
        root, assets = Path(upstream_root), Path(asset_root)
        sys.path.insert(0, str(root/'scripts/demo'))
        from demo_utils import CocoPoseExtractor
        from gem.utils.hmr2_extractor import HMR2FeatureExtractor
        from ultralytics import YOLO
        checkpoints = assets/'checkpoints/external/baselines/gvhmr'
        self.detector = YOLO(str(checkpoints/'yolo/yolov8x.pt'))
        CocoPoseExtractor.CKPT_PATH = str(checkpoints/'vitpose/vitpose-h-multi-coco.pth')
        self.pose = CocoPoseExtractor('cuda')
        self.image = HMR2FeatureExtractor(str(checkpoints/'hmr2/epoch=10-step=25000.ckpt'))
        self.batch_size = 8

    @torch.no_grad()
    def extract(self, rgb, reference_uv, reference_allowed):
        from gem.utils.geo_transform import get_bbx_xys_from_xyxy
        from gem.utils.net_utils import moving_average_smooth
        from gem.network.hmr2.utils.preproc import crop_and_resize, IMAGE_MEAN, IMAGE_STD
        boxes, misses = [], []
        for start in range(0, len(rgb), self.batch_size):
            images = [f[..., ::-1].copy() for f in rgb[start:start+self.batch_size]]
            detections = self.detector.predict(images, classes=[0], verbose=False, device=0, conf=.15)
            for offset, result in enumerate(detections):
                frame = start+offset
                candidates = result.boxes.xyxy.detach().cpu().numpy()
                hints = reference_uv[frame][reference_allowed[frame]]
                if not len(candidates):
                    if not boxes:
                        raise AdaptationFailure('No detected target in initial masked frame')
                    boxes.append(boxes[-1].copy()); misses.append(frame)
                    continue
                if len(hints):
                    inside = ((hints[None, :, 0] >= candidates[:, None, 0]) &
                              (hints[None, :, 0] <= candidates[:, None, 2]) &
                              (hints[None, :, 1] >= candidates[:, None, 1]) &
                              (hints[None, :, 1] <= candidates[:, None, 3])).mean(1)
                    centers = (candidates[:, :2]+candidates[:, 2:])/2
                    distance = np.linalg.norm(centers-np.median(hints, axis=0), axis=1)
                    choice = int(np.lexsort((distance, -inside))[0])
                    if inside[choice] < .3:
                        raise AdaptationFailure('Masked detection does not match permitted target evidence')
                elif boxes:
                    choice = int(np.linalg.norm(candidates-boxes[-1], axis=1).argmin())
                else:
                    raise AdaptationFailure('No permitted target association evidence')
                boxes.append(candidates[choice])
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


def joint_hits(uv, raster, margin=2):
    mask = np.asarray(raster, dtype=np.uint8)
    if margin:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*margin+1, 2*margin+1))
        mask = np.stack([cv2.dilate(frame, kernel) for frame in mask])
    coords = np.floor(np.nan_to_num(np.asarray(uv), nan=-1)).astype(int)
    T,H,W = mask.shape
    inside = (coords[..., 0] >= 0) & (coords[..., 0] < W) & (coords[..., 1] >= 0) & (coords[..., 1] < H)
    return inside & (mask[np.arange(T)[:, None], coords[..., 1].clip(0,H-1), coords[..., 0].clip(0,W-1)] > 0)


PARTS = {'left_arm': [5,7,9], 'right_arm': [6,8,10], 'left_leg': [11,13,15], 'right_leg': [12,14,16]}


def support_raster(kp, reliable, boxes, duration, fps, seed, selected_part):
    """Capsules use only legal deployed 2D estimates; no GT or hidden joint values."""
    joints = PARTS[selected_part]
    length = max(1, min(len(kp), round(duration*fps)))
    rng = np.random.default_rng(seed)
    H,W = boxes['image_shape']
    for start in rng.permutation(max(1,len(kp)-length+1)):
        raster = np.zeros((len(kp), H, W), np.uint8)
        valid_frames = 0
        for t in range(start,start+length):
            points = kp[t,joints,:2][reliable[t,joints]]
            if len(points) < 2:
                continue
            radius = max(6, round(float(boxes['bbx_xys'][t,2])*.045))
            points = np.rint(points).astype(int)
            for p in points:
                cv2.circle(raster[t],tuple(p),radius,1,-1)
            for a,b in zip(points[:-1], points[1:]):
                cv2.line(raster[t],tuple(a),tuple(b),1,2*radius)
            valid_frames += 1
        M = reliable & joint_hits(kp[...,:2],raster,margin=0)
        anchors = reliable & ~joint_hits(kp[...,:2],raster,margin=2)
        if valid_frames >= .8*length and M.sum() >= 6 and not (M.any(1) & (anchors.sum(1)<6)).any():
            return raster.astype(bool), M, dict(first_frame=int(start),stop_frame=int(start+length),
                    selected_part=selected_part,seconds=length/fps,target_count=int(M.sum()))
    raise AdaptationFailure('No reliable limb support interval with six visible anchors')
