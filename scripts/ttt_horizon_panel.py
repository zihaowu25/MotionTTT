"""Seal an input-only paired long-update panel and export unapproved GT contacts.

This preparation entry point is CPU-only. GT is used for geometry review, never
for selection. The online horizon workers consume only the case/input bindings.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
OUT = ROOT / 'assets/runs/ttt_horizon_v1'
DUO = ROOT / 'assets/runs/occluded_pose_ttt_v3/formal_paper_20261009_v2'
GEM = ROOT / 'assets/runs/gem_ttt_v1'
DATA = ROOT.parent / 'datasets/MotionTTT'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    from motionttt.paths import rebase_dataset_references
    return rebase_dataset_references(json.loads(Path(path).read_text()))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def bound_file(path, expected=None):
    path = Path(path).resolve()
    value = sha(path)
    if expected is not None and value != expected:
        raise ValueError('Input checksum differs: ' + str(path))
    return dict(path=str(path), sha256=value)


def bedlam_inputs(row, duo_row):
    ident = row['job']['id']
    gp = GEM / 'inputs' / ident / 'receipt.json'
    dp = Path(duo_row['bank']).parent / 'receipt.json'
    gr = read(gp)
    source = row['job']['row']
    label = read(DUO / 'offline_labels.json')[source['candidate_id']]
    full = Path(label['labels']).parent.parent / 'full_labels' / Path(label['labels']).name
    full_receipt = read(full.with_suffix('.json'))
    return dict(
        duomo=dict(receipt=bound_file(dp), bank=bound_file(duo_row['bank'], duo_row['bank_sha256']),
                   cache=bound_file(duo_row['cache'], duo_row['cache_sha256']),
                   supports=duo_row['metadata']['supports']),
        genmo=dict(receipt=bound_file(gp), episode=bound_file(gr['episode'], gr['episode_sha256']),
                   supports=gr['support']),
        observations=bound_file(source['observations'], source['observations_sha256']),
        deployment_mask=bound_file(row['deployment_raster']),
        labels=dict(sparse=bound_file(label['labels'], label['labels_sha256']),
                    full=bound_file(full, full_receipt['sha256']),
                    full_receipt=bound_file(full.with_suffix('.json'))))


def emdb_inputs(job):
    ident = job['id']
    dp = ROOT / 'assets/preparation/emdb_mirror_20261010/online_evaluation_v1' / ident
    gp = GEM / 'external_emdb/inputs/known_chunks' / ident
    dr, gr = read(dp / 'receipt.json'), read(gp / 'receipt.json')
    review = read(dp / 'visual_audit/review.json')
    if not review.get('approved') or not review.get('actual_image_inspection'):
        raise ValueError('Existing EMDB input review is not approved')
    if sha(dp / 'visual_audit/export.json') != review['export_sha256']:
        raise ValueError('EMDB review export checksum differs')
    for sheet in review['sheets']:
        bound_file(sheet['path'], sheet['sha256'])
    folder = DATA / 'EMDB/prepared/evaluation_v1' / ident
    lr = read(folder / 'offline_labels_receipt.json')
    manifest = read(job['manifest'])
    source_rgb = sorted(Path(job['chunks'][0]['source_rgb_directory']).glob('*.jpg'))
    rgb_paths = [str(source_rgb[i]) for i in job['chunks'][0]['source_frames']]
    if not all(Path(p).is_file() for p in rgb_paths):
        raise ValueError('Canonical EMDB source JPEG is missing')
    return dict(
        duomo=dict(receipt=bound_file(dp / 'receipt.json'), bank=bound_file(dr['bank'], dr['bank_sha256']),
                   cache=bound_file(dr['cache'], dr['cache_sha256']), supports=dr['metadata']['supports'],
                   previous_visual_review=bound_file(dp / 'visual_audit/review.json')),
        genmo=dict(receipt=bound_file(gp / 'receipt.json'), episode=bound_file(gr['episode'], gr['episode_sha256']),
                   supports=gr['support']),
        observations=bound_file(dp / 'observations.npz', dr['observations_sha256']),
        camera=bound_file(manifest['camera'], manifest['camera_sha256']),
        rgb_paths=rgb_paths,
        input_manifest=bound_file(job['manifest'], job['manifest_sha256']),
        labels=dict(full=bound_file(lr['labels'], lr['labels_sha256']),
                    full_receipt=bound_file(folder / 'offline_labels_receipt.json')))


def build_panel(output=OUT):
    from motionttt.experiments.gem import runtime as rt
    from motionttt.experiments.gem import external as ext
    duo_rows = {r['job']['id']: r for r in read(DUO / 'episode_index.json')}
    eligible = []
    for row in rt.rows('development'):
        ident = row['job']['id']
        gr = read(GEM / 'inputs' / ident / 'receipt.json')
        if duo_rows[ident]['status'] == gr['status'] == 'ready' and len(gr.get('support', [])) == 2:
            eligible.append(row)
    historical = [r for r in eligible if r['job']['policy'] == 'historical']
    demo = read(ROOT / 'assets/runs/qualitative_formal_v1/plan.json')['cases']
    selected = [next(r for r in historical if r['job']['id'] == c['id'])
                for c in demo if c['dataset'] == 'bedlam']
    assert len(selected) == 2 and {r['job']['part'] for r in selected} == {'arm', 'leg'}
    used = {r['job']['source_group'] for r in selected}
    for index in range(14):
        part = 'arm' if index % 2 == 0 else 'leg'
        groups = {r['job']['source_group'] for r in historical
                  if r['job']['part'] == part and r['job']['source_group'] not in used}
        source = min(groups, key=lambda x: (digest('long_k_v1/source/' + x), x))
        row = min((r for r in historical if r['job']['part'] == part and r['job']['source_group'] == source),
                  key=lambda r: (digest('long_k_v1/case/' + r['job']['id']), r['job']['id']))
        selected.append(row)
        used.add(source)
    cases = []
    for index, row in enumerate(selected):
        ident = row['job']['id']
        source = row['job']['row']
        cases.append(dict(name=f'b{index+1:02d}_bedlam_{row["job"]["part"]}', dataset='bedlam', id=ident,
                          source_group=row['job']['source_group'], subject=source['person_group_id'],
                          part=row['job']['part'], run_id=DUO.name,
                          source_motion_id=source['source_motion_id'], recording_id=source['recording_id'],
                          bindings=bedlam_inputs(row, duo_rows[ident])))
    eligible_external = []
    for job in ext.jobs('known_chunks'):
        dp = ROOT / 'assets/preparation/emdb_mirror_20261010/online_evaluation_v1' / job['id']
        gp = GEM / 'external_emdb/inputs/known_chunks' / job['id']
        if not (dp / 'receipt.json').exists() or not (gp / 'receipt.json').exists():
            continue
        dr, gr = read(dp / 'receipt.json'), read(gp / 'receipt.json')
        if dr['status'] == gr['status'] == 'ready' and len(gr.get('support', [])) == 2:
            review = read(dp / 'visual_audit/review.json')
            if review.get('approved') and review.get('actual_image_inspection') and job['chunks'][0]['length'] == 120:
                eligible_external.append(job)
    subjects = sorted({j['sequence'].split('_')[0] for j in eligible_external})
    assert len(subjects) == 8
    for index, subject in enumerate(subjects):
        job = min((j for j in eligible_external if j['sequence'].split('_')[0] == subject),
                  key=lambda j: (digest('long_k_v1/emdb/' + j['id']), j['id']))
        cases.append(dict(name=f'e{index+1:02d}_emdb_{subject}', dataset='emdb', track='known_chunks',
                          id=job['id'], source_group=job['sequence'], subject=subject, part='natural_unlabelled',
                          input_receipt=str(ROOT / 'assets/preparation/emdb_mirror_20261010/online_evaluation_v1' / job['id'] / 'receipt.json'),
                          bindings=emdb_inputs(job)))
    value = dict(schema_version='ttt_horizon_panel_v1', cases=cases,
                 selection='Input availability and source/id SHA only; no prediction quality filtering',
                 bedlam=dict(conditions=16, sources=len(used), arm=8, leg=8, support_policy='historical',
                             retained_demo_source_shared=True, eligible_common=len(eligible)),
                 emdb=dict(conditions=8, subjects=subjects, eligible_common=len(eligible_external), known_camera=True,
                           official_end_to_end_benchmark=False, natural_hidden_region_GT_available=False),
                 selection_hash_prefixes=['long_k_v1/source/', 'long_k_v1/case/', 'long_k_v1/emdb/'],
                 input_policy='Same source RGB and deployment mask; each backbone retains its native audited support caches',
                 sources=dict(panel_script=bound_file(__file__), duo_episode_index=bound_file(DUO / 'episode_index.json'),
                              gem_manifest=bound_file(GEM / 'protocol/inputs.json')),
                 review_required=True, review_approval_automatic=False)
    path = output / 'panel.json'
    if path.exists() and read(path) != value:
        raise ValueError('Sealed panel differs; do not overwrite')
    write(path, value)
    for case in cases:
        write(output / 'cases' / (case['name'] + '.json'), case)
    return value


def projection(points, K, T):
    import numpy as np
    camera = np.einsum('tij,tnj->tni', T[:, :3, :3], points) + T[:, None, :3, 3]
    hom = np.einsum('tij,tnj->tni', K, camera)
    good = np.isfinite(hom).all(-1) & (camera[..., 2] > 1e-5)
    uv = hom[..., :2] / np.where(good[..., None], hom[..., 2:], 1)
    return uv, good


def export_contacts(panel, output=OUT, dataset_filter=None):
    import numpy as np
    from PIL import Image, ImageDraw
    from motionttt.data.clip_dataset import load_observation_bundle
    from motionttt.observations.raster_occlusion import load_mask
    export_path = output / 'visual_audit/export.json'
    previous = {entry['case']: entry for entry in read(export_path)['sheets']} if dataset_filter and export_path.exists() else {}
    sheets = []
    for case in panel['cases']:
        if dataset_filter and case['dataset'] != dataset_filter:
            sheets.append(previous[case['name']])
            continue
        obs = load_observation_bundle(case['bindings']['observations']['path'])
        K, T = obs.K.numpy(), obs.T_camera_from_world.numpy()
        with np.load(case['bindings']['labels']['full']['path'], allow_pickle=False) as z:
            points = z['vertices_world'][:, ::15] if case['dataset'] == 'bedlam' else z['joints_world'].copy()
        if case['dataset'] == 'bedlam':
            mask = load_mask(case['bindings']['deployment_mask']['path'])
            active = np.where(mask.any((1, 2)))[0]
            frames = [max(0, int(active[0])-1), int(active[len(active)//2]), int(active[-1]), min(len(mask)-1, int(active[-1])+1)]
        else:
            mask = None
            with np.load(case['bindings']['camera']['path'], allow_pickle=False) as z:
                K = z['K'].copy(); T = z['T_camera_from_world'].copy()
            T = T @ np.linalg.inv(T[0]); T[0] = np.eye(4)
            frames = [0, 40, 80, 119]
        source_ids = (np.asarray(read(case['bindings']['input_manifest']['path'])['source_frame_ids'])
                      if case['dataset'] == 'emdb' else obs.frame_ids.numpy())
        uv, legal = projection(points, K, T)
        cell_w, cell_h = 400, 340
        image = Image.new('RGB', (4*cell_w, 2*cell_h+74), 'white')
        draw = ImageDraw.Draw(image)
        draw.text((10, 8), case['name'] + ' | ' + case['id'], fill='black')
        draw.text((10, 25), 'TOP: deployment RGB; BOTTOM: same RGB + independently labelled 3D GT projection. NOT a prediction.', fill='black')
        draw.text((10, 42), 'Input/camera/time/person correspondence review only; approval is not automatic.', fill='black')
        for column, frame in enumerate(frames):
            path = Path(case['bindings'].get('rgb_paths', obs.rgb_paths)[frame])
            raw = np.array(Image.open(path).convert('RGB'))
            if mask is not None:
                raw[mask[frame]] = 0
            photo = Image.fromarray(raw)
            scale = min(cell_w/photo.width, (cell_h-24)/photo.height)
            size = (round(photo.width*scale), round(photo.height*scale))
            photo = photo.resize(size)
            ox = column*cell_w + (cell_w-size[0])//2
            for row in range(2):
                oy = 74 + row*cell_h + 24
                image.paste(photo, (ox, oy))
                draw.text((column*cell_w+8, oy-20), f'local={frame}; source={int(source_ids[frame])}', fill='black')
                if row:
                    for p, valid in zip(uv[frame], legal[frame]):
                        if valid and 0 <= p[0] < raw.shape[1] and 0 <= p[1] < raw.shape[0]:
                            x, y = ox+p[0]*scale, oy+p[1]*scale
                            draw.ellipse((x-1.4, y-1.4, x+1.4, y+1.4), fill=(0, 240, 100))
        path = output / 'visual_audit' / (case['name'] + '.jpg')
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, quality=94)
        sheets.append(dict(**bound_file(path), case=case['name'], local_frames=frames,
                           native_frame_ids=[int(obs.frame_ids[f]) for f in frames],
                           source_frame_ids=[int(source_ids[f]) for f in frames],
                           frame_identity_definition=('local indexes within the selected 120-frame window; native_frame_ids are DuoMo cache-local IDs; source_frame_ids are original sequence-global JPEG indices'
                                                      if case['dataset'] == 'emdb' else 'local indexes and native frame IDs within the accepted BEDLAM clip'),
                           label_sha256=case['bindings']['labels']['full']['sha256']))
    write(export_path, dict(panel_sha256=sha(output / 'panel.json'), exporter_sha256=sha(__file__),
          sheets=sheets, actual_image_inspection=False, approved=False,
          note='A human/visual-tool reviewer must inspect every sheet before release.'))
    return sheets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--contacts-only', action='store_true')
    parser.add_argument('--contacts-dataset', choices=['bedlam', 'emdb'])
    args = parser.parse_args()
    panel = read(args.output / 'panel.json') if args.contacts_only else build_panel(args.output)
    sheets = export_contacts(panel, args.output, args.contacts_dataset)
    print(json.dumps(dict(panel=str(args.output / 'panel.json'), cases=len(panel['cases']), sheets=len(sheets), approved=False)))


if __name__ == '__main__':
    main()
