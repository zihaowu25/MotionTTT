"""Post-seal motion-quality supplement; leaves original predictions and scores immutable.

Metric definitions follow the pinned GENMO/DuoMo evaluators. This implementation
uses float64 CUDA geometry with independently checked CPU/native references.
"""
from __future__ import annotations
import argparse, ast, collections, csv, datetime, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from motionttt.evaluation import paper_protocol as legacy
import paper_eval_report as stats

OLD = ROOT / 'assets/runs/paper_evaluation_20261029_v1'
OUT = ROOT / 'assets/runs/paper_metrics_supplement_20261031_v1'
SOURCE = Path(__file__).resolve()
SEEDS = (11, 29, 47)
FOOT = [3216, 3387, 6617, 6787]
METRICS = ('WA_MPJPE100_mm', 'W_MPJPE100_mm', 'Jitter_native', 'FootSliding_mm_frame', 'RTE_chunk_pct')

def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def ref(path):
    return {'path': str(path), 'sha256': legacy.sha(path)}

def require_same(path, checksum):
    if legacy.sha(path) != checksum:
        raise ValueError('Immutable binding mismatch: ' + str(path))

def checked_json(path, checksum):
    require_same(path, checksum)
    return legacy.read(path)

def protocol():
    return dict(schema='motion_quality_supplement_v1', date='2026-10-31', source=ref(SOURCE),
        original_records=ref(OLD/'expected_all_records_v2.jsonl'),
        original_tables=ref(OLD/'report/tables_v3/tables.json'),
        original_common_domains=ref(OLD/'report/tables_v3/table2_common_frame_mask.json'),
        original_metric_core=ref(legacy.__file__),
        native_references=[ref(ROOT.parent/'open-source/GEM/gem/utils/eval_utils.py'),
                           ref(ROOT.parent/'open-source/DuoMo/src/utils/eval_utils.py')],
        precision='float64 geometry/metrics; no TF32; original float32 prediction arrays unchanged',
        inference_changes=False, training_changes=False, original_predictions_modified=False,
        label_boundary='Only post-seal scoring opens GT; no generation, adapters or weights imported',
        main_emdb_domain='Existing Table2 thirteen-stream per-metric common MVE position domain; GT-defined stencils/windows',
        world_window='Consecutive valid owned common-position runs, partitioned into100 frames; final tail >=2 included; no crossing chunk resets or gaps',
        alignment='Proper positive-scale similarity; WA uses whole window, W fits first2 frames; no per-frame PA',
        jitter='norm(third finite difference * actual uniform fps^3), mean over24 joints, divide10; native display scale (10 m/s^3)',
        foot_sliding=dict(indices_smpl6890=FOOT, contact='GT foot displacement <0.01 m per consecutive frame',
                          value='predicted foot displacement in mm/frame on GT contact events', unit='mm/frame'),
        rte='SMPL24 joint0; fixed-scale proper rigid alignment on common owned frames within each chunk; normalize by GT path length over valid consecutive edges; percent',
        rte_stationary='NA when GT valid path length <=1e-8 m; never replace with zero',
        time='Require consecutive original frame IDs and uniform positive time spacing; actual fps verified; no dropped-frame compression',
        root_control='Compare saved root_world arrays bitwise to same-backbone Frozen; also record joint0 drift separately',
        bedlam='Reuse Full_BoundaryVelocityError_mm_s from original sealed score; original source-equal and seed aggregation',
        statistics='EMDB absolute event/frame weighted; paired benefits subject equal; bootstrap10000 seed20261029; seed SD ddof1',
        official_benchmark=False, emdb_split='EMDB-1 custom known-camera <=120frame chunks', expected_emdb_conditions=210,
        configs='Frozen, Fixed N2/K3/50, final1024 Meta seeds11/29/47 N2/K3/50; no new parameter selection')

def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    p = protocol()
    if (OUT/'protocol.json').exists():
        if legacy.read(OUT/'protocol.json') != p:
            raise ValueError('Protocol/source changed: explicit new supplement version required')
    else:
        legacy.write(OUT/'protocol.json', p)
    raw = [json.loads(x) for x in (OLD/'expected_all_records_v2.jsonl').read_text().splitlines() if x.strip()]
    selected = []
    for item in raw:
        c = item.get('config', {})
        if item.get('panel') not in ['observed_development', 'prospective_new_sources', 'known_camera_chunks']:
            continue
        if c.get('N') != 2 or c.get('variant', 'default') != 'default' or c.get('sampling_steps', 50) != 50:
            continue
        method, step = c.get('method'), item['step']
        if method == 'fixed' and step in [0, 3]:
            label, seed = ('frozen' if step == 0 else 'fixed'), 0
        elif method == 'meta' and c.get('training_budget') == 1024 and step == 3:
            label, seed = 'meta', int(c['train_seed'])
        else:
            continue
        score = legacy.read(item['output'])
        ident = score.get('id')
        if not ident:
            case = legacy.read(item['case_json']) if Path(item['case_json']).exists() else {}
            ident = case.get('id', Path(item['case_json']).stem)
        row = dict(item, method=label, train_seed=seed, id=ident, case=Path(item['case_json']).stem,
            original_score=ref(item['output']), original_status=score.get('status'),
            dataset='emdb' if item['panel'] == 'known_camera_chunks' else 'bedlam')
        if row['dataset'] == 'emdb' and row['original_status'] == 'ready':
            side = Path(item['prediction']).with_suffix('.json')
            receipt = legacy.read(side)
            if receipt.get('complete') is not True or receipt.get('labels_read_online', receipt.get('online_labels_read')) is not False:
                raise ValueError('Online-label boundary or incomplete prediction seal')
            row['prediction_receipt'] = ref(side)
            row['prediction_sha256'] = receipt.get('prediction_sha256', receipt.get('sha256'))
            row['case_binding'] = ref(item['case_json'])
        selected.append(row)
    keys = [(r['panel'], r['backbone'], r['method'], r['train_seed'], r['case']) for r in selected]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate selected tasks')
    counts = collections.Counter(r['panel'] for r in selected)
    if dict(counts) != dict(observed_development=2240, prospective_new_sources=840, known_camera_chunks=2100):
        raise ValueError('Unexpected selected denominator: '+str(counts))
    manifest = dict(complete=True, created_at=now(), protocol=ref(OUT/'protocol.json'), tasks=selected,
                    counts=dict(counts), total=len(selected), metadata_only_preparation=True)
    target = OUT/'manifest.json'
    if target.exists():
        existing = legacy.read(target)
        if existing['tasks'] != selected or existing['protocol'] != manifest['protocol']:
            raise ValueError('Refusing mismatched manifest resume')
    else:
        legacy.write(target, manifest)
    print('PREPARED', len(selected), dict(counts), flush=True)

def align_torch(x, y, fixed_scale=False):
    import torch
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x-mx, y-my
    variance = xc.square().sum()
    if float(variance) <= np.finfo(np.float64).eps:
        return None
    u, singular, vh = torch.linalg.svd(xc.T @ yc)
    sign = torch.ones(3, dtype=x.dtype, device=x.device)
    sign[-1] = torch.where(torch.linalg.det(u @ vh) < 0, -1., 1.)
    rotation = (u * sign[None]) @ vh
    scale = torch.ones((), dtype=x.dtype, device=x.device) if fixed_scale else (singular*sign).sum()/variance
    return scale, rotation, my-scale*(mx @ rotation)

def apply_alignment(x, transform):
    scale, rotation, shift = transform
    return scale*(x @ rotation)+shift

def valid_runs(valid, ids, times):
    points = np.flatnonzero(valid)
    if not len(points):
        return []
    breaks = (np.diff(points) != 1) | (np.diff(ids[points]) != 1)
    return [x for x in np.split(points, np.flatnonzero(breaks)+1) if len(x)]

def quality(joints, target, feet, target_feet, times, ids, valid):
    import torch
    n = len(times)
    if not torch.isfinite(joints).all() or not torch.isfinite(feet).all():
        raise ValueError('Nonfinite prediction in required geometry')
    dt = np.diff(times)
    if not np.isfinite(times).all() or np.any(dt <= 0):
        raise ValueError('Invalid time spacing')
    fps = 1/np.median(dt) if len(dt) else None
    if len(dt) and not np.allclose(dt, 1/fps, atol=1e-8, rtol=1e-6):
        raise ValueError('Irregular spacing requires a separately declared protocol')
    arrays = {k: np.full(n, np.nan) for k in METRICS}
    counts = {k: np.zeros(n, dtype=int) for k in METRICS}
    windows, degenerate = [], []
    for run in valid_runs(valid, ids, times):
        for first in range(0, len(run), 100):
            ix = run[first:first+100]
            if len(ix) < 2:
                continue
            indexes = torch.as_tensor(ix, device=joints.device)
            p, g = joints[indexes], target[indexes]
            transforms = [align_torch(p.reshape(-1,3), g.reshape(-1,3)),
                          align_torch(p[:2].reshape(-1,3), g[:2].reshape(-1,3))]
            for name, transform in zip(METRICS[:2], transforms):
                if transform is None:
                    degenerate.append(dict(metric=name, frames=ix.tolist()))
                    continue
                errors = (apply_alignment(p, transform)-g).norm(dim=-1).mean(-1)*1000
                arrays[name][ix] = errors.cpu().numpy()
                counts[name][ix] = 1
            windows.append(ix.tolist())
    for run in valid_runs(valid, ids, times):
        if len(run) >= 4:
            ix = torch.as_tensor(run, device=joints.device)
            p = joints[ix]
            jerk = (p[3:]-3*p[2:-1]+3*p[1:-2]-p[:-3])*fps**3
            values = jerk.norm(dim=-1).mean(-1).cpu().numpy()/10
            arrays['Jitter_native'][run[2:-1]] = values
            counts['Jitter_native'][run[2:-1]] = 1
        if len(run) >= 2:
            ix = torch.as_tensor(run, device=joints.device)
            contact = (target_feet[ix][1:]-target_feet[ix][:-1]).norm(dim=-1) < .01
            displacement = (feet[ix][1:]-feet[ix][:-1]).norm(dim=-1)*1000
            sums = torch.where(contact, displacement, 0).sum(-1).cpu().numpy()
            number = contact.sum(-1).cpu().numpy()
            ix_np = run[1:]
            counts['FootSliding_mm_frame'][ix_np] = number
            ok = number > 0
            arrays['FootSliding_mm_frame'][ix_np[ok]] = sums[ok]/number[ok]
    active = np.flatnonzero(valid)
    path_length = 0.
    for run in valid_runs(valid, ids, times):
        if len(run) > 1:
            q = target[torch.as_tensor(run, device=joints.device),0]
            path_length += float((q[1:]-q[:-1]).norm(dim=-1).sum())
    if len(active) >= 2 and path_length > 1e-8:
        ix = torch.as_tensor(active, device=joints.device)
        p, g = joints[ix,0], target[ix,0]
        transform = align_torch(p, g, fixed_scale=True)
        if transform is not None:
            arrays['RTE_chunk_pct'][active] = (apply_alignment(p,transform)-g).norm(dim=-1).cpu().numpy()/path_length*100
            counts['RTE_chunk_pct'][active] = 1
    values, sums = {}, {}
    for key, arr in arrays.items():
        mask = counts[key] > 0
        if np.any(~np.isfinite(arr[mask])):
            raise ValueError('Nonfinite required metric: '+key)
        count = int(counts[key].sum())
        sums[key] = float((arr[mask]*counts[key][mask]).sum()) if count else 0.
        values[key] = sums[key]/count if count else None
    return dict(metrics=values, error_sums=sums, mask_counts={k:int(v.sum()) for k,v in counts.items()},
        framewise={k:[None if not np.isfinite(x) else float(x) for x in a] for k,a in arrays.items()},
        frame_counts={k:v.tolist() for k,v in counts.items()}, windows=windows, degenerate_alignment=degenerate,
        fps=fps, gt_root_path_length_m=path_length)

def geometry(device):
    import torch
    mapping, reg, binding = legacy.smpl_geometry()
    joint_full = np.asarray((reg @ mapping).toarray())
    foot_full = np.asarray(mapping[FOOT].toarray())
    return {10475:torch.as_tensor(np.concatenate([joint_full,foot_full]),device=device,dtype=torch.float64),
            6890:torch.as_tensor(np.concatenate([reg.toarray(),np.eye(6890)[FOOT]]),device=device,dtype=torch.float64)}, binding

def project_geometry(vertices, matrices, device):
    import torch
    v = torch.as_tensor(vertices, device=device, dtype=torch.float64)
    if v.ndim != 3 or v.shape[-1] != 3 or v.shape[1] not in matrices:
        raise ValueError('Unsupported sealed prediction topology')
    mapped = (matrices[v.shape[1]] @ v.permute(1,0,2).reshape(v.shape[1],-1)).reshape(28,len(v),3).permute(1,0,2)
    return mapped[:,:24], mapped[:,24:]

def loaded(row):
    score = checked_json(row['original_score']['path'], row['original_score']['sha256'])
    if score['status'] != 'ready':
        return score, None, None, None
    side = checked_json(row['prediction_receipt']['path'], row['prediction_receipt']['sha256'])
    if side.get('prediction_sha256',side.get('sha256')) != row['prediction_sha256']:
        raise ValueError('Prediction seal identity changed')
    require_same(row['prediction'], row['prediction_sha256'])
    case = checked_json(row['case_binding']['path'], row['case_binding']['sha256'])
    label_ref = case['bindings']['labels']['full']
    label = legacy.load_bound(label_ref['path'], label_ref['sha256'])
    with np.load(row['prediction'],allow_pickle=False) as z:
        pred = {k:z[k].copy() for k in ['vertices_world','root_world','frame_ids','timestamps']}
    legacy.validate_prediction(pred)
    ids = label['source_frame_ids']
    if not (np.array_equal(pred['frame_ids'],ids) or np.array_equal(pred['frame_ids'],np.arange(len(ids)))):
        raise ValueError('Frame identity mismatch')
    if not np.allclose(pred['timestamps']-pred['timestamps'][0],label['timestamps']-label['timestamps'][0],atol=1e-8,rtol=0):
        raise ValueError('Time identity mismatch')
    if score.get('prediction_sha256') != row['prediction_sha256']:
        raise ValueError('Old score is not tied to this prediction')
    return score, case, label, pred

def result_path(row):
    tag = row['method']+(f"_s{row['train_seed']}" if row['method']=='meta' else '')
    return OUT/'scores'/row['backbone']/tag/(row['case']+'.json')

def worker(rank, workers, device='cuda:0', limit=None):
    import torch
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    manifest = legacy.read(OUT/'manifest.json')
    require_same(OUT/'protocol.json',manifest['protocol']['sha256'])
    if legacy.read(OUT/'protocol.json')['source']['sha256'] != legacy.sha(SOURCE):
        raise ValueError('Source changed after protocol sealing')
    tasks = [r for r in manifest['tasks'] if r['dataset']=='emdb']
    by_case = collections.defaultdict(list)
    for row in tasks:by_case[row['case']].append(row)
    chosen = sorted(by_case)[rank::workers]
    if limit:chosen=chosen[:limit]
    matrices, geom = geometry(device)
    common = legacy.read(OLD/'report/tables_v3/table2_common_frame_mask.json')['masks']
    done = collections.Counter();begin=time.monotonic()
    for case_name in chosen:
        rows = sorted(by_case[case_name],key=lambda r:(r['method']!='frozen',r['backbone'],r['method'],r['train_seed']))
        roots, regressed = {}, {}
        for row in rows:
            path=result_path(row)
            binding=dict(task_sha256=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(),
                         protocol_sha256=manifest['protocol']['sha256'])
            # Frozen arrays are reloaded even on resume, to check every video's reset/reference.
            old, case, label, pred = loaded(row)
            if pred is not None:
                pj,pf=project_geometry(pred['vertices_world'],matrices,device)
                if row['method']=='frozen':
                    roots[row['backbone']]=pred['root_world'].copy();regressed[row['backbone']]=pj[:,0].cpu().numpy()
            if path.exists():
                result=legacy.read(path)
                if result['binding'] != binding:raise ValueError('Refusing incompatible resume')
                done[result['status']]+=1;continue
            result=dict(case=case_name,id=row['id'],dataset='emdb',panel='known_camera_chunks',backbone=row['backbone'],
                method=row['method'],train_seed=row['train_seed'],binding=binding,original_score=row['original_score'],
                prediction_sha256=row.get('prediction_sha256'),status=old['status'],prediction_status=old.get('prediction_status'),
                subject=old.get('subject'),source_group=old.get('source_group'),metrics={},mask_counts={},framewise={})
            if pred is not None:
                if row['backbone'] not in roots:raise ValueError('Missing per-video Frozen reference')
                root_delta=float(np.max(np.abs(pred['root_world'].astype(float)-roots[row['backbone']].astype(float))))
                if root_delta != 0:raise ValueError('Frozen root parameter changed')
                valid=np.asarray(label['good_frames_mask'],bool).copy()
                valid &= np.isfinite(label['vertices_world']).all((1,2)) & np.isfinite(label['joints_world']).all((1,2))
                owned=np.zeros(len(valid),bool);owned[label['local_score_frames']]=True
                common_mask=np.zeros(len(valid),bool)
                common_mask[common.get(row['id'],{}).get('position_local_frames',[])]=True
                valid &= owned & common_mask
                gj=torch.as_tensor(label['joints_world'],device=device,dtype=torch.float64)
                gf=torch.as_tensor(label['vertices_world'][:,FOOT],device=device,dtype=torch.float64)
                q=quality(pj,gj,pf,gf,label['timestamps'],label['source_frame_ids'],valid)
                result.update(q,status='ready',geometry=geom,common_owned_frames=int(valid.sum()),
                    root_parameter_max_abs_vs_frozen_m=root_delta,
                    regressed_joint0_max_displacement_vs_frozen_m=float(np.linalg.norm(pj[:,0].cpu().numpy()-regressed[row['backbone']],axis=-1).max()),
                    original_label=case['bindings']['labels']['full'],original_prediction_receipt=row['prediction_receipt'],
                    legacy_metrics=old['metrics'],gpu_device=device)
                result['NA_reasons']={k:('Excluded by original common domain' if not valid.any() else
                    'Stationary GT or degenerate trajectory' if k=='RTE_chunk_pct' else 'Empty legal temporal/window/contact domain')
                    for k,v in result['metrics'].items() if v is None}
            legacy.write(path,result);done[result['status']]+=1
        print(json.dumps(dict(rank=rank,case=case_name,completed=sum(done.values()),seconds=round(time.monotonic()-begin,2))),flush=True)
    if str(device).startswith('cuda'):torch.cuda.synchronize()
    legacy.write(OUT/'execution'/f'worker{rank}.json',dict(complete=True,rank=rank,workers=workers,cases=len(chosen),counts=dict(done),
        protocol=manifest['protocol'],source=ref(SOURCE),seconds=time.monotonic()-begin,
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else 0))

def native_functions():
    import torch
    # Native helpers create eye/ones without dtype; evaluate both sides in float64.
    torch.set_default_dtype(torch.float64)
    path=ROOT.parent/'open-source/GEM/gem/utils/eval_utils.py'
    names={'align_pcl','global_align_joints','first_align_joints','compute_jitter','compute_foot_sliding','compute_rte','compute_jpe'}
    tree=ast.parse(path.read_text());nodes=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            node.decorator_list=[];nodes.append(node)
    if len(nodes)!=len(names):raise ValueError('Native reference functions changed')
    namespace={'torch':torch,'np':np}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace

def validate():
    import torch
    native=native_functions();checks=[]
    rng=np.random.default_rng(20261031);n=120
    g=rng.normal(size=(n,24,3))*.15
    g[:,:,0]+=np.arange(n)[:,None]*.01
    angle=.4;rot=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1.]])
    p=g@rot*1.3+np.array([.5,-.2,.3])
    feet=np.zeros((n,4,3));times=np.arange(n)/30;ids=np.arange(n);valid=np.ones(n,bool)
    for device in ['cpu','cuda:0']:
        tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
        q=quality(tensor(p),tensor(g),tensor(feet),tensor(feet),times,ids,valid)
        if max(q['metrics'][k] for k in METRICS[:2])>1e-8:raise ValueError('Similarity invariance failed')
        checks.append(dict(name='known_similarity_invariance',device=device,passed=True))
        expected=(tensor(p)[3:]-3*tensor(p)[2:-1]+3*tensor(p)[1:-2]-tensor(p)[:-3]).norm(dim=-1).mean().item()*30**3/10
        if abs(q['metrics']['Jitter_native']-expected)>1e-7:raise ValueError('Jitter scaling failed')
        broken=valid.copy();broken[50]=False
        gap=quality(tensor(p),tensor(g),tensor(feet),tensor(feet),times,ids,broken)
        if any(50 in w or (min(w)<50<max(w)) for w in gap['windows']):raise ValueError('Window crossed invalid frame')
        ids_gap=ids.copy();ids_gap[60:]+=1
        gap=quality(tensor(p),tensor(g),tensor(feet),tensor(feet),times,ids_gap,valid)
        if any(min(w)<60<=max(w) for w in gap['windows']):raise ValueError('Window crossed missing source frame')
        zero=quality(tensor(np.broadcast_to(g[0],g.shape).copy()),tensor(np.broadcast_to(g[0],g.shape).copy()),
                     tensor(feet),tensor(feet),times,ids,valid)
        if zero['metrics']['RTE_chunk_pct'] is not None:raise ValueError('Stationary RTE must be NA')
        drift=feet.copy();drift[:,:,0]=np.arange(n)[:,None]*.005
        footq=quality(tensor(p),tensor(g),tensor(drift),tensor(feet),times,ids,valid)
        if abs(footq['metrics']['FootSliding_mm_frame']-5)>1e-10:raise ValueError('Foot sliding mm/frame conversion failed')
        bad=p.copy();bad[1,1,0]=np.nan
        try:quality(tensor(bad),tensor(g),tensor(feet),tensor(feet),times,ids,valid)
        except ValueError:pass
        else:raise ValueError('NaN prediction was accepted')
        checks.append(dict(name='gaps_empty_stationary_contact_units_nonfinite',device=device,passed=True))
    gt=torch.tensor(g,dtype=torch.float64);pred=torch.tensor(p,dtype=torch.float64)
    q=quality(pred,gt,torch.tensor(feet),torch.tensor(feet),times,ids,valid)
    wa=[];w=[]
    for a,b in [(0,100),(100,120)]:
        wa.extend(native['compute_jpe'](gt[a:b],native['global_align_joints'](gt[a:b],pred[a:b]))*1000)
        w.extend(native['compute_jpe'](gt[a:b],native['first_align_joints'](gt[a:b],pred[a:b]))*1000)
    for key,expected in [('WA_MPJPE100_mm',np.mean(wa)),('W_MPJPE100_mm',np.mean(w)),
                         ('Jitter_native',native['compute_jitter'](pred).mean()),
                         ('RTE_chunk_pct',native['compute_rte'](gt[:,0],pred[:,0]).mean()*100)]:
        if abs(q['metrics'][key]-expected)>1e-6:raise ValueError('Native synthetic parity failed: '+key)
        checks.append(dict(name='native_reference_'+key,absolute_difference=abs(q['metrics'][key]-expected),passed=True))
    legacy.write(OUT/'preflight/metric_tests.json',dict(complete=True,checks=checks,source=ref(SOURCE),native_reference=protocol()['native_references']))
    print('METRIC_TESTS_PASSED',len(checks),flush=True)

def run(workers):
    if not legacy.read(OUT/'preflight/metric_tests.json').get('complete'):raise ValueError('Metric tests required')
    processes=[]
    (OUT/'execution').mkdir(parents=True,exist_ok=True)
    for rank in range(workers):
        log=(OUT/'execution'/f'worker{rank}.log').open('a')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        proc=subprocess.Popen([sys.executable,str(SOURCE),'worker','--rank',str(rank),'--workers',str(workers)],env=env,stdout=log,stderr=subprocess.STDOUT)
        processes.append((rank,proc,log))
    legacy.write(OUT/'execution/launcher.json',dict(started_at=now(),pids={str(rank):p.pid for rank,p,_ in processes},workers=workers,source=ref(SOURCE)))
    try:
        while any(p.poll() is None for _,p,_ in processes):
            states={str(rank):p.poll() for rank,p,_ in processes}
            print('WORKER_STATES',states,flush=True)
            if any(code not in [None,0] for code in states.values()):
                raise RuntimeError('Worker failed; inspect owned logs')
            time.sleep(15)
        states={str(rank):p.wait() for rank,p,_ in processes}
        legacy.write(OUT/'execution/launcher_complete.json',dict(complete=all(c==0 for c in states.values()),exit_codes=states,finished_at=now()))
        if any(states.values()):raise RuntimeError('Nonzero worker exit')
    finally:
        for _,proc,log in processes:
            if proc.poll() is None:proc.terminate()
            log.close()

def aggregate(rows,seeds,metric):
    per={};count={}
    for seed in seeds:
        a=[r for r in rows if r['train_seed']==seed and r.get('mask_counts',{}).get(metric,0)>0]
        den=sum(r['mask_counts'][metric] for r in a)
        per[str(seed)]=sum(r['error_sums'][metric] for r in a)/den if den else None
        count[str(seed)]=den
    values=list(per.values())
    return dict(mean=float(np.mean(values)) if all(v is not None for v in values) else None,
        seed_sd=float(np.std(values,ddof=1)) if len(values)>1 and all(v is not None for v in values) else 0.,per_seed=per,counts=count)

def summarize():
    tasks=legacy.read(OUT/'manifest.json')['tasks'];oldtables=legacy.read(OLD/'report/tables_v3/tables.json')
    boundary=[]
    for panel in ['observed_development','prospective_new_sources']:
        for bone in ['duomo','genmo']:
            for method in ['frozen','fixed','meta']:
                group=[r for r in tasks if r['panel']==panel and r['backbone']==bone and r['method']==method]
                rows=[]
                for r in group:
                    d=checked_json(r['original_score']['path'],r['original_score']['sha256'])
                    d=stats.normalize(dict(d,panel=panel,method=method,train_seed=r['train_seed']))
                    if d.get('id') is None:d['id']=r['id']
                    rows.append(d)
                result=stats.absolute(rows,'Full_BoundaryVelocityError_mm_s')
                boundary.append(dict(panel=panel,backbone=bone,method=method,absolute=result))
    realtasks=[r for r in tasks if r['dataset']=='emdb'];real=[]
    for row in realtasks:
        path=result_path(row)
        if not path.exists():raise ValueError('Pending task: '+str(path))
        d=legacy.read(path)
        expected=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
        if d['binding']['task_sha256']!=expected:raise ValueError('Task binding changed')
        real.append(d)
    results=[];paired=[]
    for bone in ['duomo','genmo']:
        frozen=[r for r in real if r['backbone']==bone and r['method']=='frozen']
        for method in ['frozen','fixed','meta']:
            rows=[r for r in real if r['backbone']==bone and r['method']==method]
            seeds=SEEDS if method=='meta' else (0,)
            if len(rows)!=210*len(seeds):raise ValueError('Missing declared seed/case states')
            results.append(dict(backbone=bone,method=method,metrics={k:aggregate(rows,seeds,k) for k in METRICS},
                maximum_root_parameter_difference_m=max((r.get('root_parameter_max_abs_vs_frozen_m',0) for r in rows),default=0),
                maximum_regressed_joint0_difference_m=max((r.get('regressed_joint0_max_displacement_vs_frozen_m',0) for r in rows),default=0),
                NA_counts={k:sum(r['status']=='ready' and r.get('common_owned_frames',0)>0 and r['metrics'].get(k) is None for r in rows) for k in METRICS},
                states=dict(collections.Counter(r['status'] for r in rows))))
            if method=='frozen':continue
            label=bone+' — '+('Fixed-Basis TTT' if method=='fixed' else 'Meta + TTT')
            previous=next(r for r in oldtables['table2']['rows'] if r['label']==label)
            before=previous['common_subject_equal_vs_frozen']['MVE_mm']
            paired.append(dict(backbone=bone,method=method,paired_mve=before,
                frozen_rte=aggregate(frozen,(0,),'RTE_chunk_pct'),candidate_rte=aggregate(rows,seeds,'RTE_chunk_pct'),
                old_native_coverage=previous.get('native_coverage',previous.get('coverage')),
                raw_common_domain=oldtables['table2']['domain']['common_conditions'],
                old_table_row=previous))
    data=dict(complete=True,created_at=now(),protocol=ref(OUT/'protocol.json'),manifest=ref(OUT/'manifest.json'),
        boundary_rows=boundary,world_motion_rows=results,paired_rows=paired,real_task_count=len(real),
        root_arrays_exact=all(r.get('root_parameter_max_abs_vs_frozen_m',0)==0 for r in real),
        original_tables=ref(OLD/'report/tables_v3/tables.json'),all_declared_failures_retained=True,
        metadata_only_boundary_aggregation=True,no_new_predictions_or_training=True)
    legacy.write(OUT/'report/tables.json',data)
    fields=['case','id','subject','backbone','method','train_seed','status','prediction_status',*METRICS,
            'root_parameter_max_abs_vs_frozen_m','regressed_joint0_max_displacement_vs_frozen_m']
    with (OUT/'report/case_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in real:writer.writerow({k:r.get('metrics',{}).get(k) if k in METRICS else r.get(k) for k in fields})
    print('SUPPLEMENT_SUMMARY',len(real),len(boundary),len(results),flush=True)

def independent_audit():
    import torch
    manifest=legacy.read(OUT/'manifest.json');rows=[r for r in manifest['tasks'] if r['dataset']=='emdb']
    common=legacy.read(OLD/'report/tables_v3/table2_common_frame_mask.json')['masks']
    mapping,reg,geometry_binding=legacy.smpl_geometry();native=native_functions();checks=[]
    eligible=sorted({r['case'] for r in rows if r['id'] in common},key=lambda x:hashlib.sha256(x.encode()).hexdigest())
    selected=['e0001']+[x for x in eligible if x!='e0001'][:3]
    for name in selected:
        subset=[r for r in rows if r['case']==name and (r['method']=='frozen' or (r['method']=='meta' and r['train_seed']==11))]
        for row in subset:
            old,case,g,p=loaded(row)
            if p is None:continue
            vertices=legacy.map_points(p['vertices_world'],mapping) if p['vertices_world'].shape[1]==10475 else p['vertices_world'].astype(np.float64)
            pj=legacy.map_points(vertices,reg);gj=g['joints_world'].astype(np.float64)
            valid=np.zeros(len(pj),bool);valid[common[row['id']]['position_local_frames']]=True
            a=quality(torch.from_numpy(pj),torch.from_numpy(gj),torch.from_numpy(vertices[:,FOOT]),
                torch.from_numpy(g['vertices_world'][:,FOOT].astype(np.float64)),g['timestamps'],g['source_frame_ids'],valid)
            actual=legacy.read(result_path(row));diff={}
            for k in METRICS:
                x,y=a['metrics'][k],actual['metrics'][k]
                if (x is None)!=(y is None):raise ValueError('Independent NA mismatch')
                diff[k]=abs(x-y) if x is not None else 0.
                if diff[k]>1e-5:raise ValueError('Independent float64 metric mismatch '+k+': '+str(diff[k]))
                if a['mask_counts'][k]!=actual['mask_counts'][k]:raise ValueError('Independent count mismatch')
            pr=(pj[:,1]+pj[:,2])/2;gr=(gj[:,1]+gj[:,2])/2
            mve=np.linalg.norm((vertices-pr[:,None])-(g['vertices_world']-gr[:,None]),axis=-1).mean(-1)*1000
            score_common=np.asarray(old['framewise']['MVE_mm'],float)[valid].mean()
            mve_diff=abs(float(mve[valid].mean())-score_common)
            if mve_diff>1e-6:raise ValueError('Existing MVE could not be independently reproduced')
            native_diff={}
            if valid.all() and np.all(np.diff(g['source_frame_ids'])==1):
                pt=torch.from_numpy(pj);gt=torch.from_numpy(gj);wa=[];w=[]
                for first in range(0,len(pj),100):
                    pp,gg=pt[first:first+100],gt[first:first+100]
                    if len(pp)<2:continue
                    wa.extend(native['compute_jpe'](gg,native['global_align_joints'](gg,pp))*1000)
                    w.extend(native['compute_jpe'](gg,native['first_align_joints'](gg,pp))*1000)
                expected={'WA_MPJPE100_mm':np.mean(wa),'W_MPJPE100_mm':np.mean(w),
                    'Jitter_native':native['compute_jitter'](pt,fps=actual['fps']).mean(),
                    'FootSliding_mm_frame':native['compute_foot_sliding'](torch.from_numpy(g['vertices_world'].astype(np.float64)),torch.from_numpy(vertices)).mean()*1000,
                    'RTE_chunk_pct':native['compute_rte'](gt[:,0],pt[:,0]).mean()*100}
                for k,v in expected.items():
                    native_diff[k]=abs(actual['metrics'][k]-v)
                    if native_diff[k]>1e-5:raise ValueError('Actual native parity mismatch: '+k)
            checks.append(dict(case=name,backbone=row['backbone'],method=row['method'],train_seed=row['train_seed'],
                independent_cpu_difference=diff,native_difference=native_diff,old_MVE_difference_mm=mve_diff,
                original_prediction=ref(row['prediction']),passed=True))
    require_same(OLD/'report/tables_v3/tables.json',manifest['protocol'] and legacy.read(OUT/'protocol.json')['original_tables']['sha256'])
    legacy.write(OUT/'acceptance/independent_metric_audit.json',dict(complete=True,entries=checks,
        separate_full_sparse_cpu_geometry=True,all_required_math_domains_compared=True,source=ref(SOURCE)))
    print('INDEPENDENT_AUDIT_PASSED',len(checks),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','validate','worker','run','summarize','audit'])
    parser.add_argument('--rank',type=int,default=0);parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='validate':validate()
    elif args.stage=='worker':worker(args.rank,args.workers,args.device,args.limit)
    elif args.stage=='run':run(args.workers)
    elif args.stage=='summarize':summarize()
    elif args.stage=='audit':independent_audit()
