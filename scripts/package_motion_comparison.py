"""Package completed RGB/white-mesh comparison renders; CPU FFmpeg only.

The plan declares cases[{backbone,case,output,spec,role}], delivery_root,
and version. Packaging never loads predictions, labels, or model weights.
"""
import argparse
from contextlib import ExitStack
import csv
import fcntl
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(text)
    temporary.replace(path)


def write(path, value):
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True,
                                 ensure_ascii=False, allow_nan=False) + '\n')


def safe_name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError('Unsafe or empty path component: ' + repr(value))
    if value in ('.', '..'):
        raise ValueError('Path traversal is forbidden')
    return value


def resolve(value, base=ROOT):
    p = Path(value)
    return (p if p.is_absolute() else base / p).resolve()


def contained(root, relative):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Manifest file must be relative: ' + str(relative))
    result = root / p
    result.resolve().relative_to(root.resolve())
    return result


def run(command, logfile):
    with Path(logfile).open('ab') as out:
        done = subprocess.run([str(x) for x in command], stdout=out,
                              stderr=subprocess.STDOUT, check=False)
    if done.returncode:
        tail = Path(logfile).read_bytes()[-5000:].decode(errors='replace')
        raise RuntimeError(f'Command failed ({done.returncode}); {logfile}\n{tail}')


def probe(path, ffprobe):
    command = [ffprobe, '-v', 'error', '-select_streams', 'v:0', '-count_frames',
               '-show_entries', 'stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames,duration',
               '-of', 'json', str(path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    streams = json.loads(result.stdout).get('streams', [])
    if len(streams) != 1:
        raise ValueError('No unambiguous video stream: ' + str(path))
    s = streams[0]
    fps = float(Fraction(s.get('avg_frame_rate') or s['r_frame_rate']))
    frames = int(s['nb_read_frames'])
    if fps <= 0 or frames <= 0:
        raise ValueError('Invalid video fps/frame count: ' + str(path))
    return dict(frames=frames, fps=fps, width=int(s['width']),
                height=int(s['height']), duration_seconds=frames / fps,
                actual_full_decode_count=True)


def copy_verified(source, destination, expected):
    if sha(source) != expected:
        raise ValueError('Source file changed: ' + str(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha(destination) != expected:
            raise ValueError('Refusing to overwrite conflicting delivery file: ' + str(destination))
        return
    temporary = destination.with_name(destination.name + '.partial')
    shutil.copyfile(source, temporary)
    if sha(temporary) != expected:
        raise ValueError('Copied file checksum mismatch: ' + str(source))
    temporary.replace(destination)


def scalar_metrics(entry):
    metrics = entry.get('metrics') or {}
    if not isinstance(metrics, dict):
        raise ValueError('Entry metrics must be a dictionary')
    # Nested/frame-wise structures remain in each original render manifest.
    return {str(k): v for k, v in metrics.items()
            if v is None or (isinstance(v, (float, int)) and not isinstance(v, bool))}


def number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def csv_text(records):
    metrics = sorted({k for row in records for k in row['metrics']})
    fixed = ['backbone', 'version', 'case', 'role', 'entry_id', 'label', 'N', 'K',
             'primary_metric', 'primary_value', 'gain_vs_frozen', 'frames', 'fps',
             'comparison_video', 'overlay_video', 'source_manifest_sha256']
    if any(row.get('detail_comparison_video') for row in records):
        fixed.append('detail_comparison_video')
    columns = fixed + metrics + ['Gain_' + key + '_vs_Frozen' for key in metrics]
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for row in records:
        output = {key: row.get(key, 'NA') for key in fixed}
        for key in metrics:
            value, baseline = row['metrics'].get(key), row['baseline_metrics'].get(key)
            output[key] = value if number(value) else 'NA'
            output['Gain_' + key + '_vs_Frozen'] = baseline - value if number(baseline) and number(value) else 'NA'
        writer.writerow({k: 'NA' if v is None else v for k, v in output.items()})
    return '\ufeff' + stream.getvalue()


def inspect_case(item, ffprobe):
    backbone, name = item['backbone'], safe_name(item['case'])
    if backbone not in ('duomo', 'genmo'):
        raise ValueError('Unknown backbone: ' + str(backbone))
    output = resolve(item['output'])
    manifest_path = output / 'comparison_manifest.json'
    manifest_sha = sha(manifest_path)
    manifest = read(manifest_path)
    if not manifest.get('complete'):
        raise ValueError('Render is incomplete: ' + str(manifest_path))
    for key in ('binding', 'files', 'videos', 'entries', 'frames', 'fps', 'width', 'height'):
        if key not in manifest:
            raise ValueError('Missing render manifest field: ' + key)
    for relative, expected in manifest['files'].items():
        if Path(relative).suffix.lower() == '.npz':
            continue
        source = contained(output, relative)
        if sha(source) != expected:
            raise ValueError('Declared render file checksum mismatch: ' + str(source))
    videos = dict(comparison=manifest['videos']['comparison'])
    if manifest['videos'].get('detail_comparison') is not None:
        if Path(manifest['videos']['detail_comparison']).suffix.lower() != '.mp4':
            raise ValueError('Detail comparison must be a relative MP4 path')
        videos['detail_comparison'] = manifest['videos']['detail_comparison']
    videos.update({'overlay:' + str(key): value
                   for key, value in manifest['videos']['overlays'].items()})
    checks = {}
    for key, relative in videos.items():
        source = contained(output, relative)
        if relative not in manifest['files']:
            raise ValueError('Video is not SHA-bound in render manifest: ' + str(relative))
        checks[key] = probe(source, ffprobe)
        if checks[key]['frames'] != int(manifest['frames']) or abs(checks[key]['fps'] - float(manifest['fps'])) > 1e-3:
            raise ValueError('Rendered video temporal metadata differs from manifest: ' + str(source))
    comparison = checks['comparison']
    if [comparison['width'], comparison['height']] != [int(manifest['width']), int(manifest['height'])]:
        raise ValueError('Comparison dimensions differ from manifest')
    if 'detail_comparison' in checks:
        detail = checks['detail_comparison']
        if [detail['width'], detail['height']] != [comparison['width'], comparison['height']]:
            raise ValueError('Detail comparison dimensions differ from main comparison')
    ids = [str(e['id']) for e in manifest['entries']]
    if len(ids) != len(set(ids)) or set(ids) != set(manifest['videos']['overlays']):
        raise ValueError('Entry IDs and overlay videos must correspond one-to-one')
    return dict(item=item, name=name, backbone=backbone, source=output,
                source_manifest=manifest_path, source_manifest_sha256=manifest_sha,
                manifest=manifest, video_checks=checks)


def package_backbone(plan_path, plan, cases, ffmpeg, ffprobe):
    backbone = cases[0]['backbone']
    version = safe_name(plan['version'])
    target = resolve(plan['delivery_root']) / backbone / version
    target.mkdir(parents=True, exist_ok=True)
    final = target / '00_delivery_manifest.json'
    plan_sha = sha(plan_path)
    if final.exists():
        old = read(final)
        expected_inputs = {c['name']: c['source_manifest_sha256'] for c in cases}
        actual_inputs = {c['case']: c['source_manifest_sha256'] for c in old.get('cases', [])}
        if not old.get('complete') or old.get('plan_sha256') != plan_sha or actual_inputs != expected_inputs:
            raise ValueError('Existing version has conflicting/incomplete binding; use an explicit new version: ' + str(target))
        for relative, expected in old['files'].items():
            if sha(contained(target, relative)) != expected:
                raise ValueError('Existing delivery file changed: ' + relative)
        print('VERIFIED_DELIVERY', backbone, target, sha(final), flush=True)
        return old
    entries, delivered, normalized, excluded = [], [], [], []
    detail_normalized = []
    detail_overview, detail_overview_probe = None, None
    with tempfile.TemporaryDirectory(prefix='.package_work_', dir=target) as temporary:
        work = Path(temporary)
        for index, case in enumerate(cases):
            manifest, source = case['manifest'], case['source']
            destination = target / case['name']
            if destination.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Source and delivery case directories must be disjoint')
            copied = {}
            for path in sorted(source.rglob('*')):
                if not path.is_file():
                    continue
                relative = path.relative_to(source)
                if path.suffix.lower() == '.npz' or path.name.endswith(('.partial', '.lock')) or path.name == 'lock':
                    excluded.append(str(Path(case['name']) / relative))
                    continue
                path.resolve().relative_to(source.resolve())
                digest = (case['source_manifest_sha256'] if relative == Path('comparison_manifest.json')
                          else manifest['files'].get(str(relative), sha(path)))
                copy_verified(path, destination / relative, digest)
                copied[str(relative)] = digest
            if sha(case['source_manifest']) != case['source_manifest_sha256']:
                raise ValueError('Render manifest changed during packaging')
            baseline = [e for e in manifest['entries'] if e.get('K') == 0]
            if len(baseline) != 1:
                raise ValueError('Exactly one Frozen K0 entry is required')
            baseline_metrics = scalar_metrics(baseline[0])
            comparison_rel = str(Path(case['name']) / manifest['videos']['comparison'])
            detail_rel = (str(Path(case['name']) / manifest['videos']['detail_comparison'])
                          if manifest['videos'].get('detail_comparison') is not None else None)
            for entry in manifest['entries']:
                values = scalar_metrics(entry)
                primary = 'PVE_H_Full_mm' if number(values.get('PVE_H_Full_mm')) else 'MVE_mm' if number(values.get('MVE_mm')) else None
                val = values.get(primary)
                base = baseline_metrics.get(primary)
                entries.append(dict(backbone=backbone, version=version, case=case['name'],
                    role=case['item'].get('role', 'unspecified'), entry_id=entry['id'],
                    label=entry['label'], N=entry.get('N'), K=entry.get('K'),
                    primary_metric=primary, primary_value=val,
                    gain_vs_frozen=base - val if number(base) and number(val) else None,
                    frames=manifest['frames'], fps=manifest['fps'], comparison_video=comparison_rel,
                    overlay_video=str(Path(case['name']) / manifest['videos']['overlays'][str(entry['id'])]),
                    source_manifest_sha256=case['source_manifest_sha256'], metrics=values,
                    baseline_metrics=baseline_metrics))
                if detail_rel is not None:
                    entries[-1]['detail_comparison_video'] = detail_rel
            segment = work / f'{index:03d}.mp4'
            log = target / f'00_concat_normalize_{index:03d}.log'
            run([ffmpeg, '-hide_banner', '-nostdin', '-y', '-hwaccel', 'none',
                 '-i', target / comparison_rel, '-an', '-vf',
                 'fps=30,scale=1920:1440:force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2,pad=1920:1440:(ow-iw)/2:(oh-ih)/2:color=white,setsar=1',
                 '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
                 '-threads', '4', '-filter_threads', '1', '-movflags', '+faststart', segment], log)
            checked = probe(segment, ffprobe)
            if [checked['width'], checked['height']] != [1920, 1440] or abs(checked['fps'] - 30) > 1e-6:
                raise ValueError('Failed video normalization')
            normalized.append((segment, checked))
            if detail_rel is not None:
                detail_segment = work / f'detail_{index:03d}.mp4'
                run([ffmpeg, '-hide_banner', '-nostdin', '-y', '-hwaccel', 'none',
                     '-i', target / detail_rel, '-an', '-vf',
                     'fps=30,scale=1920:1440:force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2,pad=1920:1440:(ow-iw)/2:(oh-ih)/2:color=white,setsar=1',
                     '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
                     '-threads', '4', '-filter_threads', '1', '-movflags', '+faststart', detail_segment],
                    target / f'00_concat_detail_normalize_{index:03d}.log')
                detail_checked = probe(detail_segment, ffprobe)
                if ([detail_checked['width'], detail_checked['height']] != [1920, 1440]
                        or abs(detail_checked['fps'] - 30) > 1e-6
                        or detail_checked['frames'] != checked['frames']):
                    raise ValueError('Failed detail video normalization')
                detail_normalized.append((detail_segment, detail_checked))
            delivered.append(dict(case=case['name'], role=case['item'].get('role', 'unspecified'),
                source_output=str(source), source_manifest_sha256=case['source_manifest_sha256'],
                original_binding=manifest['binding'], spec=case['item'].get('spec'),
                comparison=comparison_rel, overlays={str(k): str(Path(case['name']) / v)
                    for k, v in manifest['videos']['overlays'].items()},
                frames=manifest['frames'], fps=manifest['fps'], width=manifest['width'],
                height=manifest['height'], normalized=checked, video_checks=case['video_checks'],
                copied_files=copied))
            if detail_rel is not None:
                delivered[-1]['detail_comparison'] = detail_rel
                delivered[-1]['detail_normalized'] = detail_checked
        listing = work / 'concat.txt'
        listing.write_text(''.join("file '" + str(p).replace("'", "'\\''") + "'\n" for p, _ in normalized))
        overview = target / f'00_START_HERE_{backbone.upper()}_COMPARE_ALL.mp4'
        partial = overview.with_name(overview.stem + '.partial.mp4')
        run([ffmpeg, '-hide_banner', '-nostdin', '-y', '-f', 'concat', '-safe', '0',
             '-i', listing, '-an', '-c', 'copy', '-movflags', '+faststart', partial],
            target / '00_concat_join.log')
        overview_probe = probe(partial, ffprobe)
        if overview_probe['frames'] != sum(p['frames'] for _, p in normalized):
            raise ValueError('Overview frame count does not equal normalized cases')
        partial.replace(overview)
        if detail_normalized:
            detail_listing = work / 'concat_detail.txt'
            detail_listing.write_text(''.join(
                "file '" + str(p).replace("'", "'\\''") + "'\n" for p, _ in detail_normalized))
            detail_overview = target / f'00_START_HERE_{backbone.upper()}_DETAIL_ALL.mp4'
            detail_partial = detail_overview.with_name(detail_overview.stem + '.partial.mp4')
            run([ffmpeg, '-hide_banner', '-nostdin', '-y', '-f', 'concat', '-safe', '0',
                 '-i', detail_listing, '-an', '-c', 'copy', '-movflags', '+faststart', detail_partial],
                target / '00_concat_detail_join.log')
            detail_overview_probe = probe(detail_partial, ffprobe)
            if detail_overview_probe['frames'] != sum(p['frames'] for _, p in detail_normalized):
                raise ValueError('Detail overview frame count does not equal normalized cases')
            detail_partial.replace(detail_overview)
    atomic_text(target / '00_index.csv', csv_text(entries))
    reference_display = plan.get('display_mode') == 'unmasked_reference_dashed_D'
    title = ('MotionTTT 白膜叠无遮挡RGB参考对比 — ' if reference_display
             else 'MotionTTT 白膜叠原视频对比 — ')
    lines = [title + backbone.upper(),
             '版本：' + version, '',
             '1. 先打开 ' + overview.name + '，按预声明案例顺序连续浏览。',
             '   总览统一为1920×1440、30fps，按比例缩放并留白；单案例原始分辨率版本保留在子目录。',
             '2. 每个案例目录含对比视频、各配置单独叠加视频、预览图、日志和 comparison_manifest.json。',
             '   配置名称、支持数N、更新步数K、指标及原始渲染绑定见00_index.csv和各案例清单。',
             '3. CSV的Gain采用冻结基线误差减当前误差；正数表示该误差降低。缺标签或指标不可用时写NA。',
             '   指标是整段片段的统计值，不能当作当前显示帧的误差；外观发生变化也不等于精度改善。',
             '4. BEDLAM遮挡指标与EMDB全身指标分开理解。自然场景白膜可能采用X-ray叠加，',
             '   具体相机、深度遮挡、轨迹、选取策略和限制以源comparison_manifest.binding为准。',
             '5. 本包不复制NPZ预测或数据集。完整视频帧数、逐文件SHA和源清单绑定见00_delivery_manifest.json。',
             '']
    if detail_overview is not None:
        lines += ['局部对比入口：' + detail_overview.name,
                  '主总览用于查看整段动作和全身；DETAIL总览用于查看同帧遮挡区域的局部差异。',
                  '局部与主对比视频同帧数、同帧率；总览均统一为1920×1440、30fps。', '']
    if reference_display:
        lines += ['显示方式：Unmasked RGB reference — visualization only。',
                  '人工部署遮挡案例仅在可视化时使用遮挡前同帧RGB；黄色虚线是模型实际部署遮挡D的轮廓，',
                  '并非新增监督或模型可见输入。实际全黑遮挡输入保留在画面的小缩略图中。',
                  '预测、输入、相机与指标均沿用已封存运行；此处没有重新推理或修改预测。',
                  'EMDB实拍场景保留原始视频，不恢复自然遮挡后未知的像素。',
                  '未遮挡RGB仅是外观参考，不等同于三维GT；衣物轮廓差异不能直接解释为三维误差。', '']
    if plan.get('display_mode') in ('root_centered_gt_multiview', 'root_centered_gt_multiview_occlusion'):
        lines = ['MotionTTT 三维 GT/预测叠加 — ' + backbone.upper(), '版本：' + version, '',
            '先打开 ' + overview.name + '，或进入案例子目录查看原始高清对比视频。',
            '每列是一种配置；每行是固定参考视角0°、斜视45°、侧视90°。',
            '每一个视窗均同时叠加白色预测白膜与青色三维GT（透明表面、线框及轮廓）。',
            '青色GT采用X-ray叠加，在预测白膜后方也保留可见性；不是物理遮挡渲染。',
            '所有配置使用相同帧、同一比例和固定相机。只去除各自骨盆平移，不作旋转/尺度拟合。',
            'BEDLAM使用SMPL-X完整网格；EMDB先把预测映射到GT的SMPL拓扑，采用非PA MVE的骨盆对齐。',
            '未放大或变形预测误差；每个视角都保持真实米制比例。',
            'GT只由离线可视化程序读取，不参与在线TTT；没有重新推理、调参或挑选新权重。',
            '画面指标是片段均值（mm）；gain=冻结误差−当前误差，正值表示更准确。',
            '更换视角有助于观察深度差异，但毫米级收益未必肉眼明显；失败案例保留。',
            '完整媒体SHA、GT绑定、拓扑映射和指标重现误差见各comparison_manifest.json。', '']
    if plan.get('display_mode') == 'root_centered_gt_multiview_occlusion':
        lines += ['新增遮挡提示：顶部时间轴黄色区段为原始人工部署遮罩D生效的精确帧段，白线为当前帧。',
            'D ON时，各三维视角中的黄色虚线框标出受D擦除的GT人体表面投影范围，各方法共用同一个框。',
            'D OFF时不画虚线框；框不表示真实三维遮挡物，也不是新增图像遮罩。',
            'EMDB缺少逐帧自然遮挡区域/时刻标注，明确显示未标注，不虚构虚线框或遮挡时段。',
            '只添加显示标注，沿用既有GT/预测和指标；occlusion_annotations.json保存精确帧段、框坐标和来源SHA。', '']
    lines += ['案例顺序：']
    lines += [f'{i + 1:02d}. {c["case"]} | {c["role"]} | {c["frames"]}帧 @{float(c["fps"]):.6g}fps'
              for i, c in enumerate(delivered)]
    atomic_text(target / '00_查看说明.txt', '\n'.join(lines) + '\n')
    files = {str(p.relative_to(target)): sha(p) for p in sorted(target.rglob('*'))
             if p.is_file() and p != final and not p.name.endswith(('.partial', '.lock'))}
    result = dict(schema_version='motion_comparison_delivery_v1', complete=True,
        backbone=backbone, version=version, plan_path=str(plan_path), plan_sha256=plan_sha,
        packager_source_sha256=sha(__file__), delivery_root=str(target),
        cases=delivered, entries=entries, case_count=len(cases),
        overview=str(overview.relative_to(target)), overview_probe=overview_probe,
        total_case_frames=sum(int(c['frames']) for c in delivered),
        overview_normalization=dict(width=1920, height=1440, fps=30, aspect_preserved=True,
                                    white_padding=True, GPU_used=False),
        excluded_source_files=excluded, files=files, manifest_self_excluded_from_files=True,
        prediction_or_weight_ensemble=False, new_inference_run=False, labels_loaded=False,
        actual_image_inspection=False, visual_approval_automatic=False)
    if detail_overview is not None:
        result.update(detail_overview=str(detail_overview.relative_to(target)),
                      detail_overview_probe=detail_overview_probe,
                      detail_case_count=len(detail_normalized),
                      detail_total_case_frames=sum(int(c['frames']) for c in delivered
                                                   if c.get('detail_comparison')))
    if plan.get('display_mode'):
        result['display_mode'] = plan['display_mode']
    write(final, result)
    print('PACKAGED', backbone, target, 'cases', len(cases), 'frames',
          overview_probe['frames'], 'manifest_sha256', sha(final), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--ffprobe', default='ffprobe')
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    plan = read(plan_path)
    safe_name(plan['version'])
    if not plan.get('cases'):
        raise ValueError('Plan contains no cases')
    seen = set()
    cases = []
    for item in plan['cases']:
        key = (item['backbone'], item['case'])
        if key in seen:
            raise ValueError('Duplicate case in plan: ' + repr(key))
        seen.add(key)
        cases.append(inspect_case(item, args.ffprobe))
    with ExitStack() as stack:
        for backbone in sorted({c['backbone'] for c in cases}):
            folder = resolve(plan['delivery_root']) / backbone / plan['version']
            folder.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context((folder / '.package.lock').open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('Another package process holds this version: ' + str(folder)) from exc
        for backbone in sorted({c['backbone'] for c in cases}):
            package_backbone(plan_path, plan, [c for c in cases if c['backbone'] == backbone],
                             args.ffmpeg, args.ffprobe)


if __name__ == '__main__':
    main()
