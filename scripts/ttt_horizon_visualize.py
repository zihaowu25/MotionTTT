"""CPU-only final RGB-overlay contacts for the sealed TTT horizon diagnostic.

Exports media and an unapproved index; actual visual review is a separate step.
No GPU, model forward, fast-weight loading, alignment, or mesh edit is used.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from render_motion_overlay import Perspective, compose
from render_motion_demo import fit, font

DEFAULT_RUN = ROOT / 'assets/runs/ttt_horizon_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def hash_id(case):
    return hashlib.sha256(('ttt_horizon_visual_v1/' + case['id']).encode()).hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and np.isfinite(value)


def select_cases(panel, summary, backbone):
    model = summary['models'][backbone]
    if not model['complete'] or model['last_common_k'] < 100:
        raise ValueError(f'{backbone}: full fixed-panel endpoint is not complete')
    selected, reasons = [], {}
    for dataset, number in [('bedlam', 4), ('emdb', 2)]:
        groups = set()
        for case in sorted((c for c in panel['cases'] if c['dataset'] == dataset), key=lambda c:(hash_id(c), c['id'])):
            group = case['source_group'] if dataset == 'bedlam' else case['subject']
            if group in groups:
                continue
            selected.append(case); reasons[case['name']] = ['predeclared_input_SHA_representative']
            groups.add(group)
            if len(groups) == number:
                break
        assert len(groups) == number
    return selected, reasons


def load_metric(run, backbone, case, k):
    file = run / 'evaluation' / backbone / case['name'] / f'k{k:02d}.json'
    record = read(file)
    if record.get('status') != 'ready' or record.get('case') != case['name'] or record.get('step') != k:
        raise ValueError('Metric identity or status differs: ' + str(file))
    return record, dict(path=str(file), sha256=sha(file))


def add_worst(run, panel, summary, backbone, selected, reasons):
    endpoint = summary['models'][backbone]['last_common_k']
    candidates = []
    for case in panel['cases']:
        baseline, _ = load_metric(run, backbone, case, 0)
        final, _ = load_metric(run, backbone, case, endpoint)
        key = 'PVE_H_Full_mm' if case['dataset'] == 'bedlam' else 'MVE_mm'
        a, b = baseline['metrics'].get(key), final['metrics'].get(key)
        if finite(a) and finite(b):
            candidates.append((float(b-a), hash_id(case), case, key))
    candidates.sort(key=lambda x:(-x[0], x[1]))
    assert len(candidates) >= 2
    records = []
    for change, _, case, key in candidates[:2]:
        reason = 'worst_endpoint_degradation' if change > 0 else 'least_improved_endpoint_case'
        if case['name'] not in reasons:
            selected.append(case); reasons[case['name']] = []
        reasons[case['name']].append(reason)
        records.append(dict(case=case['name'], main_metric=key, endpoint_minus_k0_mm=change, reason=reason))
    return records


def selected_k(model):
    endpoint = model['last_common_k']
    values = {0, 10, 100, endpoint}
    first = {}
    for trigger in model.get('triggers', []):
        domain = trigger['domain']
        if domain not in first or trigger['confirmed_k'] < first[domain]['confirmed_k']:
            first[domain] = trigger
    for trigger in first.values():
        values.update([trigger['first_flag_k'], trigger['confirmed_k']])
    return sorted(values), list(first.values())


def case_rgb(case, frames):
    from motionttt.data.clip_dataset import load_observation_bundle
    from motionttt.observations.raster_occlusion import load_mask
    from motionttt.paths import rebase_dataset_references
    obs = load_observation_bundle(case['bindings']['observations']['path'])
    paths = case['bindings'].get('rgb_paths', [str(p) for p in obs.rgb_paths])
    mask = load_mask(case['bindings']['deployment_mask']['path']) if case['dataset'] == 'bedlam' else None
    if case['dataset'] == 'emdb':
        manifest = rebase_dataset_references(read(case['bindings']['input_manifest']['path']))
        source_ids = manifest['source_frame_ids']
    else:
        source_ids = obs.frame_ids.tolist()
    images, files = {}, []
    for frame in frames:
        path = Path(paths[frame]); raw = cv2.imread(str(path))
        if raw is None:
            raise FileNotFoundError(path)
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        if mask is not None:
            if raw.shape[:2] != mask[frame].shape:
                raise ValueError('Deployment raster dimensions differ')
            raw[mask[frame]] = 0
        images[frame] = raw
        files.append(dict(local_frame=frame, native_frame_id=int(obs.frame_ids[frame]),
                          source_frame_id=int(source_ids[frame]), path=str(path), sha256=sha(path),
                          deployment_rgb_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
    return images, files


def predictions(run, backbone, case, steps, frames):
    data, evidence = {}, {}
    baseline = None
    for k in steps:
        folder = run / 'predictions' / backbone / case['name']
        file = folder / f'k{k:02d}.npz'; receipt_path = file.with_suffix('.json')
        receipt = read(receipt_path)
        if not receipt.get('complete') or receipt.get('step') != k or sha(file) != receipt['prediction_sha256']:
            raise ValueError('Prediction seal differs: ' + str(file))
        metric, metric_ref = load_metric(run, backbone, case, k)
        if metric['prediction_sha256'] != receipt['prediction_sha256']:
            raise ValueError('Metric is not paired with this prediction')
        with np.load(file, allow_pickle=False) as z:
            full_vertices = z['vertices_world']
            if not np.isfinite(full_vertices).all():
                raise ValueError('Nonfinite geometry')
            value = {name:z[name].copy() for name in ['faces','K','T_camera_from_world','root_world','frame_ids','timestamps']}
            value['vertices_world'] = full_vertices[frames].copy()
        if baseline is None:
            baseline = value
        else:
            for name in ['faces','K','T_camera_from_world','root_world','frame_ids','timestamps']:
                if not np.array_equal(value[name], baseline[name]):
                    raise ValueError('Native frozen geometry changed at K' + str(k) + ': ' + name)
        data[k] = value
        evidence[str(k)] = dict(prediction=dict(path=str(file), sha256=receipt['prediction_sha256']),
                               receipt=dict(path=str(receipt_path), sha256=sha(receipt_path)),
                               metric=metric_ref, metrics=metric['metrics'],
                               status=receipt.get('status'), failure=receipt.get('failure'),
                               native_frame_ids=[int(value['frame_ids'][f]) for f in frames])
    return data, evidence


def title(image, xy, text, size=18, color='#142b43'):
    ImageDraw.Draw(image).text(xy, text, font=font(size), fill=color)


def contact(renderer, backbone, case, frames, raw, sources, data, evidence, steps, confirms, dest, alpha, max_edge):
    cw, ch, header, footer = 420, 470, 116, 130
    image = Image.new('RGB', ((len(steps)+1)*cw, len(frames)*ch+header+footer), '#f7f9fc')
    title(image, (18,12), f'{backbone.upper()} | {case["name"]} | {case["id"]}', 22)
    title(image, (18,45), 'Exact native camera / frozen root / white mesh on deployment RGB. No fitting, recentering, smoothing or pose edits.', 17)
    title(image, (18,72), 'X-ray diagnostic: natural scene occluders have no depth mask. Footer metrics are clip means; images use the same source frames.', 17)
    confirmed_steps = {t['confirmed_k'] for t in confirms}
    mask_stats = {}
    for row, frame in enumerate(frames):
        source = raw[frame]; h,w = source.shape[:2]
        scale = min(1., max_edge/max(w,h)); iw,ih = max(2,round(w*scale)),max(2,round(h*scale))
        resized = cv2.resize(source, (iw,ih), interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
        y = header+row*ch
        title(image,(10,y+4),f'RAW RGB | local {frame} / source {sources[row]["source_frame_id"]}',17)
        image.paste(fit(resized,(cw,ch-96),bg=(247,249,252)),(0,y+38))
        for col,k in enumerate(steps,1):
            prediction = data[k]; T = prediction['T_camera_from_world'][frame]
            K = np.diag([iw/w,ih/h,1.]) @ prediction['K'][frame]
            world = prediction['vertices_world'][row]
            camera = world @ T[:3,:3].T + T[:3,3]
            mesh, mask = renderer.render(camera,prediction['faces'],K,iw,ih)
            overlay = compose(resized,mesh,mask,alpha)
            x = col*cw
            label = 'Frozen K0' if k==0 else f'Meta + TTT K{k}'
            if k in confirmed_steps:label+=' | confirmed flag'
            title(image,(x+10,y+4),label,17,'#c53a3a' if k in confirmed_steps else '#986119')
            image.paste(fit(overlay,(cw,ch-96),bg=(247,249,252)),(x,y+38))
            metric = evidence[str(k)]['metrics']; key='PVE_H_Full_mm' if case['dataset']=='bedlam' else 'MVE_mm'
            value = metric.get(key); line = key+'='+ (f'{value:.2f} mm' if finite(value) else 'NA')
            if evidence[str(k)]['status'] != 'ready':line += ' | FALLBACK'
            title(image,(x+10,y+ch-50),line,16)
            if case['dataset']=='bedlam':
                clear,whole=metric.get('PVE_Clear_Full_mm'),metric.get('PVE_All_Full_mm')
                second='Clear='+ (f'{clear:.2f}' if finite(clear) else 'NA')+' | All='+ (f'{whole:.2f} mm' if finite(whole) else 'NA')
            else:
                joints=metric.get('MPJPE_mm');second='MPJPE='+ (f'{joints:.2f} mm' if finite(joints) else 'NA')+' | Whole body'
            title(image,(x+10,y+ch-27),second,16)
            mask_stats.setdefault(str(k),[]).append(dict(local_frame=frame,pixels=int((mask>0).sum()),
                                                       boundary_touch=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())))
    y=header+len(frames)*ch
    title(image,(15,y+7),'BEDLAM: controlled deployment pixel masking; Hidden/Clear are GT-projection evaluation regions. EMDB: whole-body MVE; natural visibility GT unavailable.',16)
    title(image,(15,y+36),'K0 / K10 / K100 / endpoint plus the first confirmed rule before/after pair are shown. Repeated K values are displayed once.',16)
    title(image,(15,y+65),'More online updates reuse the same supports. A mesh change or a lower support loss alone is not proof of 3D improvement.',16)
    title(image,(15,y+94),'Selection: SHA representatives plus declared worst endpoint changes; these are diagnostic cases, not independently selected test results.',16)
    dest.parent.mkdir(parents=True,exist_ok=True); image.save(dest,quality=95)
    return dict(path=str(dest),sha256=sha(dest),width=image.width,height=image.height,
                local_frames=frames,source_frames=[s['source_frame_id'] for s in sources],steps=steps,mask_stats=mask_stats)


def export(run, output, backbones, alpha=.68, max_edge=1000):
    run=Path(run).resolve();output=Path(output).resolve();panel=read(run/'panel.json');summary=read(run/'summary.json')
    # The already reviewed input contact frames deliberately fix the output frames.
    input_export_path=run/'visual_audit/export.json';input_export=read(input_export_path)
    frames_by_case={s['case']:s['local_frames'] for s in input_export['sheets']}
    renderer=Perspective();cases_by_model={};selection={};evidence_index={};jobs=[]
    for backbone in backbones:
        chosen,reasons=select_cases(panel,summary,backbone)
        worst=add_worst(run,panel,summary,backbone,chosen,reasons)
        steps,confirms=selected_k(summary['models'][backbone])
        cases_by_model[backbone]=[c['name'] for c in chosen]
        selection[backbone]=dict(endpoint=summary['models'][backbone]['last_common_k'],steps=steps,
                                 representative_hash_prefix='ttt_horizon_visual_v1/',reasons=reasons,
                                 worst_cases=worst,first_confirmed_by_domain=confirms)
        for case in chosen:
            frames=frames_by_case[case['name']]
            data,evidence=predictions(run,backbone,case,steps,frames)
            raw,sources=case_rgb(case,frames)
            name=backbone+'__'+case['name']+'__'+'_'.join(f'K{k:03d}' for k in steps)+'__RGB_OVERLAY.jpg'
            dest=output/backbone/name
            jobs.append((backbone,case,frames,raw,sources,data,evidence,steps,confirms,dest))
            evidence_index[backbone+'/'+case['name']]=dict(case=case,RGB_sources=sources,predictions=evidence)
    binding=dict(panel_sha256=sha(run/'panel.json'),input_contact_export_sha256=sha(input_export_path),
                 exporter_sha256=sha(__file__),overlay_renderer_sha256=sha(ROOT/'scripts/render_motion_overlay.py'),
                 raster_source_sha256=sha(ROOT/'scripts/motion_overlay_raster.cpp'),raster_library_sha256=sha(renderer.lib),
                 selection=selection,backbones=backbones,alpha=alpha,max_image_edge=max_edge,
                 projection='native prediction K and T; exact same root/camera per backbone across K',
                 GPU_used=False,pose_edits=False,scene_depth_occlusion=False,evidence=evidence_index)
    index_path=output/'export.json'
    if index_path.exists():
        old=read(index_path)
        if old['binding']!=binding:raise ValueError('Existing visual export binding differs; select a new output directory')
        if all(sha(s['path'])==s['sha256'] for s in old['sheets']):return old
        raise ValueError('Previously exported visual media changed')
    sheets=[]
    for backbone,case,frames,raw,sources,data,evidence,steps,confirms,dest in jobs:
        sheet=contact(renderer,backbone,case,frames,raw,sources,data,evidence,steps,confirms,dest,alpha,max_edge)
        sheet.update(backbone=backbone,case=case['name'],selection_reasons=selection[backbone]['reasons'][case['name']])
        sheets.append(sheet);print('CONTACT',backbone,case['name'],str(dest),flush=True)
    value=dict(schema_version='ttt_horizon_final_visual_export_v1',render_complete=True,approved=False,
               actual_image_inspection=False,review_pending=True,binding=binding,sheets=sheets,
               review_schema=dict(file=str(run/'visual_review_final.json'),
                   required_for_report_approval=['approved=true','actual_image_inspection=true'],
                   recommended_binding_fields=['export_sha256','sheets:[path,sha256,actual_image_inspection,notes]',
                                               'reviewer','selection_and_failure_notes'],
                   note='This exporter never writes an approved review. Actual image inspection must be performed separately.'))
    write(index_path,value)
    text=io.StringIO();writer=csv.DictWriter(text,fieldnames=['backbone','case','path','sha256','steps','source_frames','selection_reasons']);writer.writeheader()
    for s in sheets:writer.writerow({k:json.dumps(s[k]) if isinstance(s[k],list) else s[k] for k in writer.fieldnames})
    (output/'index.csv').write_text(text.getvalue())
    print(json.dumps(dict(export=str(index_path),export_sha256=sha(index_path),sheets=len(sheets),approved=False)))
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--backbone',choices=['both','duomo','genmo'],default='both')
    parser.add_argument('--alpha',type=float,default=.68)
    parser.add_argument('--max-image-edge',type=int,default=1000)
    args=parser.parse_args()
    if not 0<args.alpha<=1:raise ValueError('alpha must be in (0,1]')
    output=args.output or args.run/'visualization_final_v1'
    export(args.run,output,['duomo','genmo'] if args.backbone=='both' else [args.backbone],args.alpha,args.max_image_edge)


if __name__=='__main__':main()
