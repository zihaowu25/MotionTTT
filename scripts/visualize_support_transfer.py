"""Inspect matched deployment outputs; validation extremes are explicitly labeled."""
from pathlib import Path
import json
import sys
import av
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
import diagnose_recovery_updates as d
from visualize_recovery_diagnostics import panel, encode
from motionttt.data.clip_dataset import load_observation_bundle


def main():
    out = d.OUT/'controlled'
    plan = json.loads((out/'plan.json').read_text())
    grouped = {}
    for job in plan['jobs']:
        grouped.setdefault(job['condition_id'], {})[job['support_mode']] = job
    ranked = []
    for ident, jobs in grouped.items():
        a = json.loads((out/'cases'/jobs['part_duration_matched']['task_id']/'diagnostics.json').read_text())
        b = json.loads((out/'cases'/jobs['part_mismatch_duration_matched']['task_id']/'diagnostics.json').read_text())
        pa = a['variants']['self_lr10']['trace'][-1]['metrics']['erased_pve_mm']
        pb = b['variants']['self_lr10']['trace'][-1]['metrics']['erased_pve_mm']
        ranked.append((pb-pa, ident, jobs, a, b))
    ranked.sort(key=lambda x: (x[0], x[1]))
    chosen = ranked[:2]+ranked[-2:]
    dest = out/'output_review'; dest.mkdir(exist_ok=True)
    reviews = []; cards = []
    for no, (effect, ident, jobs, a, b) in enumerate(chosen, 1):
        job = jobs['part_duration_matched']; row = job['row']
        obs = load_observation_bundle(row['observations'])
        folder = out/'cases'/job['task_id']
        with np.load(folder/'static.npz') as static:
            gt = static['gt_centered_mesh']; base = static['centered_mesh']
        with np.load(folder/'self_lr10.npz') as data:
            matched = data['centered_mesh']
        with np.load(out/'cases'/jobs['part_mismatch_duration_matched']['task_id']/'self_lr10.npz') as data:
            mismatch = data['centered_mesh']
        rot = obs.T_camera_from_world[0, :3, :3].numpy()
        gt = gt@rot.T
        meshes = [m@rot.T for m in [base, matched, mismatch]]
        extent = max(.5, float(np.max(np.abs(gt[:, :, :2]))),
                     *(float(np.max(np.abs(m[:, :, :2]))) for m in meshes))
        pp = job['metadata']['pixel_plan']; rects = pp['deployment_rectangles']; iv = pp['deployment_interval']
        pves = [a['base_metrics']['erased_pve_mm'], a['variants']['self_lr10']['trace'][-1]['metrics']['erased_pve_mm'],
                b['variants']['self_lr10']['trace'][-1]['metrics']['erased_pve_mm']]
        frames = []
        with av.open(row['video']) as container:
            for t, frame in enumerate(container.decode(video=0)):
                image = frame.to_ndarray(format='rgb24'); h, w = image.shape[:2]
                for rr in rects:
                    if rr['first_frame'] <= t < rr['stop_frame']:
                        x0, y0, x1, y1 = rr['xyxy']
                        image[int(y0*h):int(np.ceil(y1*h)), int(x0*w):int(np.ceil(x1*w))] = 0
                canvas = np.full((320, 400, 3), 248, np.uint8)
                scale = min(400/w, 225/h); im = cv2.resize(image, (round(w*scale), round(h*scale)))
                y = 55+(225-im.shape[0])//2; x = (400-im.shape[1])//2
                canvas[y:y+im.shape[0], x:x+im.shape[1]] = im
                cv2.putText(canvas, 'Masked RGB (prepared crop)', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (20,20,20), 1)
                cv2.putText(canvas, f'case {no} / frame {t}', (8,40), cv2.FONT_HERSHEY_SIMPLEX, .45, (20,20,20),1)
                columns = [canvas]
                for title, mesh, color, pve in zip(['Static vs GT', 'Part+time x10 vs GT', 'Other part x10 vs GT'],
                                                  meshes, [(50,120,200),(190,60,170),(200,120,20)], pves):
                    columns.append(panel(mesh[t], gt[t], extent, title, f'Erased PVE: {pve:.2f} mm', color))
                frames.append(np.concatenate(columns, 1))
        video = dest/f'case_{no:02d}.mp4'; encode(video, frames)
        first, stop = iv['first_frame'], iv['stop_frame']
        times = sorted({0,len(frames)//3,2*len(frames)//3,len(frames)-1,max(0,first-1),first,
                        (first+stop)//2,stop-1,min(len(frames)-1,stop)})
        with av.open(str(video)) as container:
            decoded = [f.to_ndarray(format='rgb24') for f in container.decode(video=0)]
        assert len(decoded) == len(frames) == len(gt)
        path = dest/f'case_{no:02d}_sheet.jpg'
        cv2.imwrite(str(path), cv2.cvtColor(np.concatenate([decoded[t] for t in times],0), cv2.COLOR_RGB2BGR))
        reviews.append({'case':no,'condition_id':ident,'selection':'Two worst and two best paired part-match effects at lr10; diagnostic extremes, not representative',
                        'part_match_effect_mm':effect,'pve_mm':pves,'decoded_frames':times,
                        'sheet':str(path),'video':str(video),'sheet_sha256':d.sha256_file(path),'video_sha256':d.sha256_file(video)})
        cards.append(f'<h2>Case {no}: {ident}</h2><video controls muted src="{video.name}"></video><a href="{path.name}">Boundary frames</a>')
    (dest/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:30px}video{width:100%}</style><h1>Support transfer diagnostics</h1><p>Fixed final-step predictions; same masked input, other-part support uses identical duration. Green: GT. Root-centered, first camera orientation. Selected validation extremes, not test results.</p>'+''.join(cards))
    d.write(dest/'export.json',{'cases':reviews,'review_status':'exported_not_yet_visually_reviewed'})
    print({'exported':len(reviews)})


if __name__ == '__main__':
    main()
