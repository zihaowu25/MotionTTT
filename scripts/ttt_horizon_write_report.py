"""Write the single approved Chinese horizon report after all acceptance gates.

CPU-only.  Sealed sources and raw summary remain unchanged.  --schema-test
uses synthetic evidence in a temporary directory and never writes Markdown.
"""
import argparse
import copy
import csv
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from ttt_horizon_final_audit import read, write, sha, finite

REPORT = ROOT / 'skills/081_20261027_ttt_update_horizon_diagnosis.md'
DEFAULT_RUN = ROOT / 'assets/runs/ttt_horizon_v1'
MAIN = {'bedlam': 'PVE_H_Full_mm', 'emdb': 'MVE_mm'}
POSITION = {
    'bedlam': [('PVE_H_Full_mm', 'PVE-H (Full, mm) ↓'),
               ('PVE_Clear_Full_mm', 'PVE-Clear (Full, mm) ↓'),
               ('PVE_All_Full_mm', 'PVE-All (Full, mm) ↓'),
               ('PVE_H_595_mm', 'PVE-H (595, mm) ↓'),
               ('PVE_Clear_595_mm', 'PVE-Clear (595, mm) ↓'),
               ('PVE_All_595_mm', 'PVE-All (595, mm) ↓')],
    'emdb': [('MVE_mm', 'MVE (mm) ↓'), ('MPJPE_mm', 'MPJPE (mm) ↓'),
             ('PA_MVE_mm', 'PA-MVE (mm) ↓'), ('PA_MPJPE_mm', 'PA-MPJPE (mm) ↓')]}
TEMPORAL = [('VelocityError_mm_s', 'Velocity Error (mm/s) ↓'),
            ('AccelError_mm_s2', 'Acceleration Error (mm/s²) ↓'),
            ('Jerk_m_s3', 'Jerk (m/s³) ↓')]


def fmt(value, percentage=False):
    if not finite(value):
        return 'NA'
    return f'{value * 100:.1f}%' if percentage else f'{value:.3f}'


def text(value):
    if isinstance(value, (list, tuple)):
        return '; '.join(text(v) for v in value)
    if isinstance(value, dict):
        return '; '.join(f'{k}: {text(v)}' for k, v in value.items())
    return str(value).replace('|', '\\|').replace('\n', '<br>')


def locate(run, path):
    p = Path(path)
    if p.is_absolute():
        return p
    return run / p if (run / p).exists() else ROOT / p


def validate_evidence(run):
    run = Path(run).resolve()
    raw_path = run / 'summary.json'
    post_path = run / 'summary_postprocessed.json'
    audit_path = run / 'final_audit.json'
    review_path = run / 'visual_review_final.json'
    raw, post, audit, review = map(read, (raw_path, post_path, audit_path, review_path))
    assert raw.get('complete') is True and post.get('complete') is True, 'Summary is not complete'
    assert all(m.get('complete') for m in post['models'].values()), 'A backbone is incomplete'
    assert audit.get('complete') is True and audit.get('passed') is True, 'Final integrity audit has not passed'
    assert not audit.get('issues'), 'Integrity audit contains issues'
    assert all(review.get(k) is True for k in ['complete', 'approved', 'actual_image_inspection']), 'Final visual review is not approved/complete'
    raw_sha = sha(raw_path)
    assert audit['original_summary_sha256'] == raw_sha, 'Audit refers to an older summary'
    assert post['reporting_postprocess']['original_summary_sha256'] == raw_sha, 'Postprocessed summary binding differs'
    assert audit['protocol_sha256'] == sha(run / 'protocol.json'), 'Protocol changed after audit'
    assert audit['panel_sha256'] == sha(run / 'panel.json'), 'Panel changed after audit'
    for name, expected in audit.get('reporting_output_sha256', {}).items():
        assert sha(run / name) == expected, f'Audited reporting artifact changed: {name}'
    # Verify that only the declared reporting fields changed from raw results.
    normalized = copy.deepcopy(post)
    normalized.pop('reporting_postprocess')
    for backbone, model in normalized['models'].items():
        for dataset, domain in model['domains'].items():
            originals = {r['K']: r for r in raw['models'][backbone]['domains'][dataset]['rows']}
            for row in domain['rows']:
                row.pop('actual_update_counts', None)
                row.pop('support_loss_measurement', None)
                for key in ['mean_support_loss', 'generation_seconds_sum', 'mean_generation_seconds']:
                    row['trace'][key] = originals[row['K']]['trace'][key]
    assert normalized == raw, 'Postprocessing changed scores, intervals, denominators or stopping decisions'

    exports = review.get('exports')
    if exports is None:
        exports = [dict(path=review.get('export_path', str(run / 'visualization_final_v1/export.json')),
                        sha256=review['export_sha256'])]
    assert exports, 'No visual exports bound to review'
    reviewed = {}
    for sheet in review.get('sheets', []):
        p = locate(run, sheet['path'])
        assert sheet.get('actual_image_inspection') is True, f'Media was not actually inspected: {p}'
        assert p.exists() and sha(p) == sheet['sha256'], f'Reviewed media changed: {p}'
        reviewed[str(p.resolve())] = sheet
    expected_media, backbone_coverage = set(), set()
    for item in exports:
        path = locate(run, item['path'])
        assert path.exists() and sha(path) == item['sha256'], f'Visual export changed: {path}'
        export = read(path)
        assert export.get('render_complete') is True, 'Visual rendering is incomplete'
        assert export['binding']['panel_sha256'] == audit['panel_sha256'], 'Visual panel binding differs'
        if item.get('backbone') in ['duomo', 'genmo']:
            backbone_coverage.add(item['backbone'])
        backbone_coverage.update(export['binding'].get('backbones', []))
        for sheet in export['sheets']:
            p = locate(run, sheet['path'])
            key = str(p.resolve())
            assert key in reviewed and reviewed[key]['sha256'] == sheet['sha256'], f'Exported media is missing an actual review: {p}'
            expected_media.add(key)
    assert expected_media, 'No reviewed visual media'
    assert {'duomo', 'genmo'} <= backbone_coverage, 'Both backbones need actual visual review'
    panel, protocol = read(run / 'panel.json'), read(run / 'protocol.json')
    for name, expected in protocol['source_files'].items():
        assert sha(ROOT / name) == expected, f'Sealed source changed after audit: {name}'
    for record in protocol['formal_weights'].values():
        assert sha(record['path']) == record['sha256'], 'Formal basis changed after audit'
    for backbone, model in post['models'].items():
        assert model['last_common_k'] >= protocol['first_horizon'], f'{backbone} did not finish K0–100'
    return dict(run=run, raw=raw, summary=post, audit=audit, review=review,
                panel=panel, protocol=protocol, exports=exports,
                reviewed=reviewed, expected_media=expected_media)


def extrema(value, values, direction='min', percentage=False):
    s = fmt(value, percentage)
    numbers = [v for v in values if finite(v)]
    if finite(value) and numbers:
        candidates = [min(numbers), max(numbers)] if direction == 'both' else [min(numbers) if direction == 'min' else max(numbers)]
        if value in candidates:
            s = '**' + s + '**'
    return s


def numeric_table(rows, specs):
    """spec=(English header,getter,min/max/both,percentage); K is unmodified."""
    result = ['| K | ' + ' | '.join(s[0] for s in specs) + ' |',
              '|---:|' + '---:|' * len(specs)]
    columns = [[get(row) for row in rows] for _, get, _, _ in specs]
    for i, row in enumerate(rows):
        cells = [extrema(values[i], values, direction, percent)
                 for values, (_, _, direction, percent) in zip(columns, specs)]
        result.append('| ' + str(row['K']) + ' | ' + ' | '.join(cells) + ' |')
    return result


def count_rows(run):
    path = run / 'case_update_counts.csv'
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def paired_gain_plot(run, result):
    """Paired differences expose millimetre changes without baseline variance."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for bi, backbone in enumerate(['duomo', 'genmo']):
        for di, dataset in enumerate(['bedlam', 'emdb']):
            ax = axes[bi, di]
            domain = result['models'][backbone]['domains'].get(dataset, {})
            rows = domain.get('rows', [])
            curves = [(MAIN[dataset], 'Hidden PVE gain' if dataset == 'bedlam' else 'Whole-body MVE gain', '#2166ac')]
            if dataset == 'bedlam':
                curves.append(('PVE_Clear_Full_mm', 'Clear PVE gain', '#d95f02'))
            for key, label, color in curves:
                if not rows:
                    continue
                xs = np.asarray([r['K'] for r in rows], float)
                gains = np.asarray([r['gain_vs_k0'].get(key) if finite(r['gain_vs_k0'].get(key))
                                    else np.nan for r in rows], float)
                intervals = [r['gain_ci95'].get(key) for r in rows]
                lo = np.asarray([v[0] if v else np.nan for v in intervals], float)
                hi = np.asarray([v[1] if v else np.nan for v in intervals], float)
                ax.plot(xs, gains, marker='o', markersize=3, linewidth=1.5,
                        linestyle='-' if key == MAIN[dataset] else '--',
                        color=color, label=label)
                ax.fill_between(xs, lo, hi, color=color, alpha=.16,
                                label=label + ' paired 95% CI')
            ax.axhline(0., color='#555555', linestyle=':', linewidth=1.)
            ax.set(title=f'{backbone.upper()} / {dataset.upper()}',
                   xlabel='Online updates K', ylabel='Paired gain vs K0 (mm; higher is better)')
            ax.grid(alpha=.2)
            if rows:
                ax.legend(fontsize=7)
            else:
                ax.text(.5, .5, 'No paired rows', ha='center', va='center', transform=ax.transAxes)
    fig.suptitle('Source/subject weighted paired changes; pointwise bootstrap 95% CI', fontsize=11)
    folder = Path(run) / 'plots'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'horizon_paired_gain.png'
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def link(path):
    p = Path(path)
    return f'[{p.name}]({os.path.relpath(p, REPORT.parent)})'


def build_report(evidence, media, counts):
    run, result, protocol = evidence['run'], evidence['summary'], evidence['protocol']
    out = ['# TTT 测试时更新长度诊断', '',
        '## 1. 实验问题与验收状态', '',
        '本轮比较同一视频连续增加快权重更新次数后，支持任务拟合、三维姿态误差及退化尾部如何变化。'
        '训练、支持输入、学习率和扩散采样配置保持固定；本轮没有重新训练共享基底 A。', '',
        '**两种骨干的预定诊断执行、产物完整性检查及实际视觉验收均已完成。**'
        '“验收完成”表示执行和证据完整，不表示增加 K 必然有效。', '',
        '每个视频从 W₀=0 开始，连续更新并在 K=0、10、20……处保存预测。'
        'Meta 训练每个 episode 使用 **3 次内环更新**，每个种子完成 **1,024 次外环更新**；'
        '本轮仅使用正式 seed11 最终权重。K>3 属于训练内环跨度之外的推理行为。', '',
        '| Configuration | DuoMo + TTT | GENMO + TTT |',
        '|---|---|---|',
        '| Meta Seed / Outer Updates | 11 / 1,024 | 11 / 1,024 |',
        '| Training Inner Updates | 3 | 3 |',
        '| Meta Outer Objective | Hidden-region 595-point 3D error | 0.5 Hidden + 0.5 Clear 595-point 3D error |',
        '| Fast Weight Shape | 512 × 96 | 1,024 × 96 |',
        f'| Online SGD Learning Rate | {protocol["inner_lr"]["duomo"]} | {protocol["inner_lr"]["genmo"]} |',
        '| Support Views / Diffusion Steps | 2 / 50 | 2 / 50 |',
        '| Online Objective | Similarity 2D recovery | Similarity 2D recovery + visible constraint (λ=1) |',
        '| Precision | FP32, TF32 disabled | FP32, TF32 disabled |',
        '| Root Translation / Backbone | Frozen | Frozen |', '',
        '本次只使用 vt1 的物理 **GPU2–3**（H800）；GPU0–1保留，GPU4–7属于其他工作负载。'
        '两个任务独立运行，不汇总跨视频或跨骨干梯度；在线沿用原始SGD，不新增Cap或梯度裁剪。', '',
        '## 2. 固定面板、指标与停止规则', '',
        '固定面板包括 **16 条 BEDLAM 条件、15 个关联来源**（手臂/腿部各8条）及 '
        '**8 条 EMDB 120帧片段、8 位受试者**。BEDLAM先在来源内平均，再对来源等权；'
        'EMDB对受试者等权。固定分母不因失败、NA或退化而缩小。'
        '这些是已观察的机制诊断数据，不能写成全新来源或官方完整序列 benchmark。', '',
        'BEDLAM主指标为去根完整网格 **PVE-H (Full, mm)**，同时报告Clear/All及595点误差。'
        'EMDB主指标为全身 **MVE (mm)**，辅以MPJPE及PA对齐指标；自然遮挡没有独立的隐藏/可见区域GT，'
        '因此相应区域指标是NA。两骨干沿用原有区域与根读取定义，应比较各自的K曲线，不能据此直接作跨骨干排名。', '',
        'BEDLAM的Hidden/Clear指GT顶点投影落在既有人工部署遮罩内/外的集合；'
        'Clear不等同于经渲染器可见性判断的物理可见顶点，其中仍可能包含自遮挡或自然遮挡。'
        '在线Visible约束来自可靠二维观测，也不与三维Clear集合完全等同。'
        '两骨干历史深度阈值不同，沿用各自定义，不合并作跨骨干排名。', '',
        '所有位置误差越低越好。Velocity/Acceleration Error是与GT的时序差值；Jerk是预测运动本身的导数统计，'
        '不能单独当作感知质量证明。置信区间为10,000次来源/受试者bootstrap的逐点95%百分位区间；'
        'Gain采用同组配对差值，区间不是跨所有K的同时置信带。', '',
        'K=0–100的全部十步检查点必须完成。其后每次增加10步，直到同一域的同一规则在相邻两个检查点成立：', '',
        '- 主误差比此前最低值增加至少1 mm；',
        '- BEDLAM Clear PVE比K0增加至少1 mm；',
        '- 相对K0退化超过5 mm的案例比例，在来源/受试者等权后达到5%。', '',
        '数值/输入失败或固定面板主指标NA停止后续延长；最大检查范围为K=1,000。'
        '这些是预声明工程阈值，不是显著性标准。**GT只由独立评测进程和离线停止判断使用；'
        '最佳观察K和停止K均不能直接当作无标签部署超参数。**', '']

    for number, (backbone, model) in enumerate(result['models'].items(), 3):
        out += [f'## {number}. {backbone.upper()}：每10步结果', '',
            f'共同完成的最大K为 **{model["last_common_k"]}**；停止原因：`{model["termination_reason"]}`。', '']
        if model.get('triggers'):
            out += ['确认的退化规则：', '']
            for trigger in model['triggers']:
                out.append(f'- {trigger["domain"]} / `{trigger["rule"]}`：K{trigger["first_flag_k"]}首次触发，K{trigger["confirmed_k"]}相邻确认。')
            out.append('')
        else:
            out += ['未确认连续两点的退化规则；是否因失败、NA或到达K上限停止，以以上原因及失败清单为准。', '']
        for dataset, domain in model['domains'].items():
            rows = domain['rows']
            out += [f'### {dataset.upper()}：{domain["group_count"]}组 / {domain["case_count"]}条件', '']
            out += numeric_table(rows, [(label, lambda r, key=key: r['metrics'].get(key), 'min', False)
                                        for key, label in POSITION[dataset]]) + ['']
            out += numeric_table(rows, [(label, lambda r, key=key: r['metrics'].get(key), 'min', False)
                                        for key, label in TEMPORAL]) + ['']
            key = MAIN[dataset]
            out += numeric_table(rows, [
                ('Gain vs K0 (mm) ↑', lambda r: r['gain_vs_k0'].get(key), 'max', False),
                ('Δ vs Previous (mm) ↓', lambda r: r['delta_vs_previous'].get(key), 'min', False),
                ('Group Win Rate ↑', lambda r: r.get('win_rate'), 'max', True),
                ('Severe Degradation Rate ↓', lambda r: r.get('severe_degradation_rate'), 'min', True),
                ('P90 ΔError (mm) ↓', lambda r: r['degradation_tail'].get('p90_mm'), 'min', False),
                ('P95 ΔError (mm) ↓', lambda r: r['degradation_tail'].get('p95_mm'), 'min', False),
                ('Max ΔError (mm) ↓', lambda r: r['degradation_tail'].get('max_mm'), 'min', False)]) + ['']
            out += ['| K | Gain 95% CI (mm) | Fallback Cases | Actual Updates [min, max] | Reached K / Cases |',
                    '|---:|---|---:|---|---:|']
            for row in rows:
                ci = row['gain_ci95'].get(key)
                interval = '[' + ', '.join(fmt(v) for v in ci) + ']' if ci else 'NA'
                actual = row.get('actual_update_counts', {})
                lo, hi = actual.get('min_actual_updates'), actual.get('max_actual_updates')
                observed = f'[{lo}, {hi}]' if lo is not None and hi is not None else 'NA'
                reached = actual.get('reached_nominal_k_count')
                out.append(f'| {row["K"]} | {interval} | {row["fallback_count"]} | {observed} | {reached if reached is not None else "NA"} / {domain["case_count"]} |')
            out += ['', 'Gain=K0误差−当前误差；Δ=当前误差−前一检查点误差。'
                    'Group Win Rate衡量改善的来源/受试者占比；严重退化率与尾部分位数均保留固定来源权重。'
                    'Fallback保留冻结预测的误差，同时标记为失败；它不证明该K成功更新或稳定。', '']
            out += numeric_table(rows, [
                ('Support Loss (pre-update) ↓', lambda r: r['trace'].get('mean_support_loss'), 'min', False),
                ('Gradient Norm', lambda r: r['trace'].get('mean_gradient_norm'), 'both', False),
                ('Fast Weight Norm', lambda r: r['trace'].get('mean_weight_norm'), 'both', False),
                ('Adaptation Time (s/case)', lambda r: r['trace'].get('mean_adaptation_seconds'), 'both', False),
                ('Generation Time (s/case)', lambda r: r['trace'].get('mean_generation_seconds'), 'both', False)]) + ['']
            out += ['Support Loss取第K次尝试更新之前的Wₖ₋₁，未对Wₖ另行重算；K0没有更新trace，支持损失为**NA**。'
                    'K0的Gradient Norm=0是未执行更新的原始占位，不能解释为测得W₀梯度为零；Fast Weight Norm=0则由W₀=0定义。'
                    '失败后的最后trace也可能是失败记录，此时未测量的量保留NA。'
                    '梯度/权重范数的最小、最大值均加粗，只表示极值，不表示优劣。'
                    '耗时是案例均值：Adaptation累计支持计算时间，Generation是该检查点的一次生成/转换时间；'
                    '未包含排队、模型加载、存盘及独立评测，缺测保留NA，不能解释为实时性或成本优势。', '']
            first, last = rows[0], rows[-1]
            gain = last['gain_vs_k0'].get(key)
            wins = last.get('win_rate')
            ci = last['gain_ci95'].get(key)
            if finite(gain):
                action = '下降' if gain > 0 else '增加' if gain < 0 else '保持不变'
                out += [f'在该固定面板上，K{last["K"]}相对K0的组等权主误差{action} **{fmt(abs(gain))} mm**；'
                        f'改善组比例为 **{fmt(wins, True)}**。'
                        + ('本面板中超过一半的组改善。' if finite(wins) and wins > .5 else '没有建立“超过一半的组改善”的结果。'), '']
                if ci and ci[0] <= 0 <= ci[1]:
                    out += ['配对Gain区间跨越0，平均收益方向仍有不确定性。', '']
            else:
                out += ['该固定分母主指标包含NA，不能给出有效的整体平均改善结论。', '']
            valid_rows = [r for r in rows if finite(r['metrics'].get(key))]
            if valid_rows:
                best = min(valid_rows, key=lambda r: r['metrics'][key])
                out += [f'描述性最佳观察K为 **{best["K"]}**，主误差为{fmt(best["metrics"][key])} mm。'
                        '它使用本诊断面板的GT，不能被包装为独立测试上选择出的配置。', '']
            if dataset == 'bedlam':
                clear_delta = last['metrics'].get('PVE_Clear_Full_mm')
                clear0 = first['metrics'].get('PVE_Clear_Full_mm')
                if finite(clear_delta) and finite(clear0):
                    out += [f'Clear区域相对K0变化为 **{fmt(clear_delta-clear0)} mm**（正值为退化）。'
                            '隐藏部位改善与其他部位退化必须同时解释，不能只挑Hidden指标。', '']
            case_deltas = []
            for case in evidence['panel']['cases']:
                if case['dataset'] != dataset:
                    continue
                path = run / 'evaluation' / backbone / case['name']
                try:
                    e0 = read(path / 'k00.json')['metrics'].get(key)
                    ek = read(path / f'k{last["K"]:02d}.json')['metrics'].get(key)
                    case_deltas.append(e0-ek if finite(e0) and finite(ek) else None)
                except FileNotFoundError:
                    case_deltas.append(None)
            if all(finite(v) for v in case_deltas) and case_deltas:
                out += [f'按案例直接计数，末点有 **{sum(v > 0 for v in case_deltas)}/{len(case_deltas)}** 条改善、'
                        f'{sum(v < 0 for v in case_deltas)}条退化、{sum(v == 0 for v in case_deltas)}条持平。'
                        '案例计数与来源/受试者等权主结论分开报告，避免把少数案例表现当作总体证据。', '']

        failed = [r for r in counts if r['backbone'] == backbone and r.get('prediction_status') != 'ready']
        out += ['### 失败与实际更新次数', '']
        if not failed:
            out += ['产物计数表没有标记Fallback检查点；每条预测的实际更新数见验收CSV。', '']
        else:
            names = sorted({r['case'] for r in failed})
            out += ['| Case | First Failure Step | First Fallback K | Last Nominal K | Actual Updates | Reason |',
                    '|---|---:|---:|---:|---:|---|']
            for name in names:
                group = [r for r in failed if r['case'] == name]
                last = max(group, key=lambda r: int(r['K']))
                out.append('| ' + ' | '.join(text(last.get(k) or 'NA') for k in
                    ['case', 'first_failure_trace_step', 'first_fallback_checkpoint', 'K', 'actual_updates', 'failure']) + ' |')
            out += ['', 'First Failure Step仅引用真实失败trace；如果错误只在预测导出时记录，'
                    '该字段可以为NA，First Fallback K仍给出首次被封存的回退位置。', '']

    out += ['## 5. 耗时与显存的记录边界', '',
            '| Backbone | Last Invocation Time (s/case) | Peak Allocated GPU Memory (GiB) | Peak Records / Cases |',
            '|---|---:|---:|---:|']
    for backbone in ['duomo', 'genmo']:
        times, peaks = [], []
        for case in evidence['panel']['cases']:
            path = run / 'predictions' / backbone / case['name'] / 'online_receipt.json'
            receipt = read(path) if path.exists() else {}
            extra = receipt.get('extra') or {}
            times.append(extra.get('seconds'))
            peaks.append(extra.get('peak_gib'))
        mean_time = sum(times)/len(times) if times and all(finite(v) for v in times) else None
        peak = max(peaks) if peaks and all(finite(v) for v in peaks) else None
        out.append(f'| {backbone.upper()} | {fmt(mean_time)} | {fmt(peak)} | {sum(finite(v) for v in peaks)} / {len(peaks)} |')
    out += ['', '此表的时间/显存来自各案例最后一次worker调用；延长或断点恢复后，不代表整个K轨迹的累计wall time。'
            'GENMO若没有峰值显存记录则填NA，不用其他骨干或设备的数值代填。', '',
            '## 6. 实际视觉验收', '',
            '下列观察均引用已经绑定SHA、实际查看过的审核记录；本脚本不对未查看的媒体生成视觉结论。', '']
    for item in evidence['exports']:
        out += [f'- `{text(item.get("backbone", "combined"))}` 导出索引：{link(locate(run,item["path"]))}；SHA256=`{item["sha256"]}`。']
    out += ['', '| Backbone / Case | Inspected Media | Recorded Observation |', '|---|---|---|']
    for p in sorted(evidence['expected_media']):
        sheet = evidence['reviewed'][p]
        note = sheet.get('notes', sheet.get('observations', sheet.get('conclusion')))
        out.append('| ' + text(sheet.get('backbone', '') + ' / ' + sheet.get('case', '')) +
                   ' | ' + link(p) + ' | ' + text(note if note else '审核记录仅标记已查看，未提供额外定性描述。') + ' |')
    for key in ['selection_and_failure_notes', 'limitations', 'notes']:
        if evidence['review'].get(key):
            out += ['', f'审核补充（`{key}`）：{text(evidence["review"][key])}', '']
    out += ['', '网格叠加使用固定原相机/根轨迹，不重新拟合每个K的相机或位置。'
            '投影差异可能含baseline共同错误；X-ray式叠加没有场景深度遮挡，不能据此声称前后遮挡关系正确。', '',
            '## 7. 对方法设计的含义', '',
            '1. 主要判断依据是固定来源/受试者面板的配对三维结果、组胜率和退化尾部。'
            '个别案例随K改善不能自动推广到多数情况；平均收益也不能替代受影响组的覆盖率。',
            '2. 支持任务反复使用同两个视图。更长更新没有增加新的可见证据；'
            '支持loss下降与隐藏区域三维改善需要分开验证。',
            '3. Meta仅模拟K=3。若较大K退化，本轮不能单独区分训练跨度、步长累积及二维几何歧义；'
            '不据此宣称共享基底本身无效，也不预设继续增加容量或K能解决问题。',
            '4. 根轨迹冻结。本轮姿态误差变化不能写成轨迹、接触或世界模型能力提升；'
            '短片段结论不能直接扩展到完整长序列。',
            '5. 若测至K1,000仍未确认预声明退化，只能说明该有限范围和固定学习率下未触发规则，'
            '不能写成无限更新收敛。成本作为实际记录报告，不作为方法优势。', '',
            '6. DuoMo表面到SMPL-X转换器使用的模型文件字节与SHA已绑定，但其官方人体模型身份仍未核验'
            '（`official_body_identity_verified=false`）。冻结骨干的预训练数据与本诊断来源是否重叠，也未完成全面审计。'
            '这些边界进一步限制了独立泛化与benchmark结论，本轮定位保持为观察集上的机制诊断。', '',
            '## 8. 曲线与可核验来源', '']
    out += ['绝对误差图展示误差水平及其组间波动；配对Gain图单独展示相对K0的变化及同来源/受试者的配对区间，'
            '避免较大的绝对误差区间掩盖毫米级差值。Gain>0表示误差下降，零线表示没有变化；'
            'BEDLAM的Hidden与Clear使用同一毫米纵轴。区间跨零时不能仅凭曲线均值宣称稳定收益。', '']
    for p in media:
        out += [f'![{p.stem}]({os.path.relpath(p, REPORT.parent)})', '']
    out += ['| Artifact | SHA256 |', '|---|---|']
    for name in ['protocol.json', 'panel.json', 'summary.json', 'summary_postprocessed.json',
                 'final_audit.json', 'visual_review_final.json', 'case_update_counts.csv']:
        path = run / name
        out.append(f'| {link(path)} | `{sha(path)}` |')
    out += ['', f'执行源码提交：`{protocol["source_commit"]}`。', '',
            '| Sealed Source | SHA256 |', '|---|---|']
    out += [f'| `{name}` | `{value}` |' for name, value in protocol['source_files'].items()]
    out += ['', '| Formal Basis | SHA256 |', '|---|---|']
    out += [f'| {backbone.upper()}：{link(record["path"])} | `{record["sha256"]}` |'
            for backbone, record in protocol['formal_weights'].items()]
    out += ['', f'报告脚本SHA256：`{sha(__file__)}`。原始`summary.json`和7个封存执行文件未被本报告脚本改写。', '']
    return '\n'.join(out)


def schema_test(run):
    """Exercise acceptance gates using fake metadata, without writing a report."""
    with tempfile.TemporaryDirectory(prefix='ttt_horizon_report_schema_') as tmp:
        folder = Path(tmp)
        panel = dict(cases=[])
        protocol = dict(first_horizon=100, source_files={}, formal_weights={},
                        inner_lr={'duomo': .006968142606265848, 'genmo': .03}, source_commit='synthetic')
        write(folder / 'panel.json', panel)
        write(folder / 'protocol.json', protocol)
        metrics = {key: 1. for key, _ in POSITION['bedlam'] + TEMPORAL}
        rows = [dict(K=k, metrics=copy.deepcopy(metrics),
            gain_vs_k0={key: 0. for key in metrics},
            delta_vs_previous={key: None if k==0 else 0. for key in metrics},
            gain_ci95={key:[0.,0.] for key in metrics},
            win_rate=0.,severe_degradation_rate=0.,fallback_count=0,
            degradation_tail=dict(p90_mm=0.,p95_mm=0.,max_mm=0.),
            trace=dict(mean_support_loss=0. if k==0 else .1,
                mean_gradient_norm=0.,mean_weight_norm=0.,mean_adaptation_seconds=0.,
                generation_seconds_sum=0.,mean_generation_seconds=None)) for k in [0,100]]
        raw = dict(complete=True, models={b: dict(complete=True,last_common_k=100,
            termination_reason='synthetic',triggers=[],failure_cases=[],
            domains={'bedlam':dict(rows=copy.deepcopy(rows),group_count=0,case_count=0)})
            for b in ['duomo','genmo']})
        write(folder / 'summary.json', raw)
        post = copy.deepcopy(raw)
        for model in post['models'].values():
            row = model['domains']['bedlam']['rows'][0]
            row['trace'].update(mean_support_loss=None,generation_seconds_sum=None)
            row.update(actual_update_counts={},support_loss_measurement='synthetic')
        post['reporting_postprocess'] = dict(original_summary_sha256=sha(folder/'summary.json'))
        write(folder / 'summary_postprocessed.json', post)
        audit = dict(complete=True,passed=True,issues=[],original_summary_sha256=sha(folder/'summary.json'),
                     protocol_sha256=sha(folder/'protocol.json'),panel_sha256=sha(folder/'panel.json'))
        write(folder / 'final_audit.json', audit)
        sheets, exports = [], []
        for backbone in ['duomo','genmo']:
            image = folder / (backbone + '.jpg')
            image.write_bytes(b'SYNTHETIC FIXTURE, NOT A REAL VISUAL REVIEW')
            sheet = dict(backbone=backbone,path=str(image),sha256=sha(image),actual_image_inspection=True,notes='synthetic test')
            sheets.append(sheet)
            path = folder / (backbone + '_export.json')
            write(path,dict(render_complete=True,binding={'panel_sha256':audit['panel_sha256']},sheets=[sheet]))
            exports.append(dict(backbone=backbone,path=str(path),sha256=sha(path)))
        review = dict(complete=True,approved=True,actual_image_inspection=True,exports=exports,sheets=sheets)
        write(folder / 'visual_review_final.json',review)
        evidence = validate_evidence(folder)
        tests = ['two_backbone_exports_and_review_hashes_accepted']
        (folder/'case_update_counts.csv').write_text('backbone,case,K,actual_updates\n')
        rendered = build_report(evidence, [], [])
        assert 'PVE-H (Full, mm)' in rendered and '未对Wₖ另行重算' in rendered
        assert not list(folder.glob('*.md'))
        tests.append('full_chinese_report_rendered_in_memory_without_markdown_write')
        gain_plot = paired_gain_plot(folder, evidence['summary'])
        assert gain_plot.exists() and gain_plot.stat().st_size > 0
        tests.append('paired_gain_plot_rendered_from_synthetic_rows')
        review['approved'] = False
        write(folder/'visual_review_final.json',review)
        try:
            validate_evidence(folder)
        except AssertionError:
            tests.append('unapproved_review_rejected')
        else:
            raise AssertionError('Unapproved review was accepted')
        review['approved'] = True
        write(folder/'visual_review_final.json',review)
        (folder/'genmo.jpg').write_bytes(b'MODIFIED')
        try:
            validate_evidence(folder)
        except AssertionError:
            tests.append('modified_reviewed_media_rejected')
        else:
            raise AssertionError('Changed media was accepted')
        assert fmt(None) == 'NA'
        assert extrema(1.,[1.,2.]) == '**1.000**'
        tests.append('NA_and_extrema_formatting')
    receipt = dict(scope='Synthetic CPU schema tests only; no real experiment approval or Markdown generated',
                   passed=True,tests=tests,source_sha256=sha(__file__),gpu_used=False)
    write(Path(run)/'preflight/report_schema_tests.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--schema-test', action='store_true')
    args = parser.parse_args()
    if args.schema_test:
        print(schema_test(args.run))
        return
    evidence = validate_evidence(args.run)
    from ttt_horizon_summary import plots
    media = plots(evidence['run'], evidence['summary'])
    media.append(paired_gain_plot(evidence['run'], evidence['summary']))
    content = build_report(evidence, media, count_rows(evidence['run']))
    before = sha(evidence['run'] / 'summary.json')
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_name(REPORT.name + '.partial')
    temporary.write_text(content)
    temporary.replace(REPORT)
    assert sha(evidence['run'] / 'summary.json') == before
    print('REPORT', REPORT)


if __name__ == '__main__':
    main()
