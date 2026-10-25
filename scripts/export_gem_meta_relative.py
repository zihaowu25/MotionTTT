"""Update existing consolidated GENMO report and experiment tables after actual review."""
import sys,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_meta_relative as e
OUT=e.OUT;rt=e.rt

def ci(x):return f'{x["gain"]:.3f} [{x["ci95"][0]:.3f}, {x["ci95"][1]:.3f}]'
def main():
    p=e.bound();s=e.read(OUT/'summary.json');num=e.read(OUT/'numerical_postflight.json');d=e.read(OUT/'diagnostics/summary.json')
    review=e.read(OUT/'visual/review.json');assert review['approved'] and review['actual_image_inspection']
    assert review['selection_sha']==rt.sha(OUT/'visual/selection.json')
    for row in review['files']:assert rt.sha(row['path'])==row['sha256']
    findings=e.read(OUT/'conclusions.json')['paragraphs']
    lines=['## 28. GENMO Relative-Clear Meta: Matched Training and Gradient Diagnosis','',
      '更新：2026-10-25。与第27节采用相同已观察开发集及输入。四组均在H800从相同正交A0重新训练64次有效更新；每种子内保持同一64片段和顺序。seed11/29分别报告，不选最佳种子。','',
      '在线仍为Similarity Recovery + Raw Visible 2D、λ=1、K=3、LR0.03、rank96、完整50步FP32、每视频W清零、冻结骨干与根轨迹，无Cap。外环仅比较HV=0.5E_H+0.5E_Clear与Relative=0.5E_H+0.5max(E_Clear−FrozenE_Clear,0)。FrozenE_Clear仅在训练标签入口计算和缓存。','',
      '| Method | Seed | PVE-H (Full) ↓ | PVE-Clear (Full) ↓ | PVE-All (Full) ↓ | Boundary Vel. Err. ↓ | >5 mm H Deg. ↓ | Worst H Deg. ↓ |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    alias={'g0':'Frozen G0','fixed_visible':'Fixed + Visible'}
    for n in e.JOBS:alias[n]='Relative Meta' if e.JOBS[n]['mode']=='relative' else 'HV Meta'
    for n in e.METHODS:
        m=s['results'][n]['metrics'];seed='—' if n not in e.JOBS else str(e.JOBS[n]['seed'])
        cells=[]
        for key in ['pve_h_mm','pve_clear_mm','pve_all_mm','boundary_velocity_mm_s']:
            v=m[key]['mean'];text=f'{v:.3f}'
            best=min(s['results'][q]['metrics'][key]['mean'] for q in e.METHODS)
            if abs(v-best)<1e-9:text='**'+text+'**'
            cells.append(text)
        t=m['tail'];count=f'{t["over5_count"]}/{t["conditions"]}';worst=f'{t["worst"]:.3f}'
        if t['over5_count']==min(s['results'][q]['metrics']['tail']['over5_count'] for q in e.METHODS):count='**'+count+'**'
        if t['worst']==min(s['results'][q]['metrics']['tail']['worst'] for q in e.METHODS):worst='**'+worst+'**'
        lines.append('| '+' | '.join([alias[n],seed,*cells,count,worst])+' |')
    lines+=['','PVE及最差退化单位mm，边界速度单位mm/s；按来源等权。加粗标出各指标列的最小值。Clear不是自然可见性GT。','',
       '### 28.1 Majority and Paired Improvement','',
       '| Configuration | Reference | ΔPVE-H ↑ [95% CI] | H Source Wins ↑ | H Condition Wins ↑ | ≥0.1 mm Gains / Losses |',
       '|---|---|---:|---:|---:|---:|']
    for n in e.JOBS:
        for ref,key in [('Frozen','vs_g0'),('Fixed','vs_fixed')]:
            c=s['results'][n]['metrics']['pve_h_mm'][key]
            lines.append(f'| {n} | {ref} | {ci(c)} | {c["source_wins"]}/{c["sources"]} | {c["condition_wins"]}/{c["conditions"]} | {c["gains_over01"]}/{c["losses_over01"]} |')
    lines+=['','| Relative vs HV | ΔPVE-H ↑ [95% CI] | ΔPVE-Clear ↑ [95% CI] | ΔPVE-All ↑ [95% CI] | H Source Wins ↑ | H Condition Wins ↑ |',
       '|---|---:|---:|---:|---:|---:|']
    for pair,metrics in s['comparisons'].items():
        h=metrics['pve_h_mm'];lines.append('| '+pair+' | '+' | '.join(ci(metrics[k]) for k in ['pve_h_mm','pve_clear_mm','pve_all_mm'])+f' | {h["source_wins"]}/{h["sources"]} | {h["condition_wins"]}/{h["conditions"]} |')
    lines+=['','正差表示reference−candidate；胜率阈值为0.001 mm，另报告±0.1 mm分桶，不将微小正差等同可见改善。10,000次来源bootstrap为探索性区间；冻结回退和NA单独记账，不删失败。没有按GT选择checkpoint或步数。','',
       '### 28.2 Additional Temporal Metrics','',
       '| Configuration | Vel. Err. ↓ (mm/s) | Accel. Err. ↓ (mm/s²) | Boundary Accel. Err. ↓ (mm/s²) |',
       '|---|---:|---:|---:|']
    for n in e.METHODS:
        m=s['results'][n]['metrics'];lines.append('| '+n+' | '+' | '.join(f'{m[k]["mean"]:.3f}' for k in ['velocity_mm_s','acceleration_mm_s2','boundary_acceleration_mm_s2'])+' |')
    coverage=e.read(OUT/'coverage_audit.json')
    lines+=['',f'训练覆盖审计：可用{coverage["eligible_conditions"]}条条件、{coverage["eligible_source_groups"]}个来源组；本轮64片段覆盖{len(coverage["selected64_source_counts"])}组，历史128片段覆盖{len(coverage["prior128_source_counts"])}组。当前是匹配损失对照，不能将其称为充分训练或来源覆盖饱和。后续来源均衡采样应单独对照，不能与本轮损失效果混为一谈。']
    lines+=['','### 28.3 Offline Gradient Attribution','',
       '| Basis | Recover Grad. Norm | Visible Grad. Norm | cos(Recover, Hidden) | cos(Visible, Hidden) | cos(Combined, Hidden) | Negative Combined / N |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for n,x in d['gradient'].items():
        c=x['cosine_medians'];norm=x['norm_medians'];lines.append(f'| {n} | {norm["recover"]:.6f} | {norm["visible"]:.6f} | {c["recover_to_hidden"]:.4f} | {c["visible_to_hidden"]:.4f} | {c["combined_to_hidden"]:.4f} | {x["negative_counts"]["combined_to_hidden"]}/{x["conditions"]} |')
    lines+=['','均为W0处训练诊断条件的中位数和计数，不代表三步所有状态。3D梯度只作诊断，不用于部署更新；来源数和置信度详情见diagnostics/summary.json与逐条记录。','',
]
    align=e.read(OUT/'diagnostics/alignment_paths/summary.json')
    lines+=['','### 28.3.1 Alignment-Path Chain-Rule Attribution','',
       '| Basis | Alignment / Target Grad. Norm | cos(Target, Hidden) | cos(Alignment, Hidden) | Target–Alignment Cosine | Negative Target / N |',
       '|---|---:|---:|---:|---:|---:|']
    for n,x in align['medians'].items():
        lines.append(f'| {n} | {x["alignment_to_target_norm"]:.4f} | {x["cos_target_hidden"]:.4f} | {x["cos_alignment_hidden"]:.4f} | {x["cos_target_alignment"]:.4f} | {x["target_hidden_negative"]}/{align["conditions"]} |')
    lines+=['',f'事后机制审计，仅训练集W0处{align["conditions"]}条、{align["sources"]}来源。按二维输出上的链式梯度分为新增擦除目标与可见锚点对齐两条路径；二者之和与原恢复梯度的相对误差小于1e-4。对齐梯度较大不等同于有害捷径；该实验没有验证截断对齐梯度的部署收益。']
    lines+=['','### 28.4 Training-Calibrated Update Magnitude','',
       '| Basis | Calibrated LR | Verified Ratio of Median RMS to Fixed | 48-Panel ΔPVE-H vs Default ↑ [95% CI] | 48-Panel ΔPVE-H vs Fixed ↑ [95% CI] |',
       '|---|---:|---:|---:|---:|']
    for n,x in d['matched'].items():
        lines.append(f'| {n} | {d["calibration"]["rates"][n]:.6f} | {x["verified_ratio_of_medians"]:.4f} | {ci(x["metrics"]["pve_h_mm"]["vs_default"])} | {ci(x["metrics"]["pve_h_mm"]["vs_fixed"])} |')
    lines+=['','学习率仅由训练条件的一步支持UV变化RMS确定，并实际复核校准后中位RMS之比；这不保证每例或三步最终变化完全相同。48条件面板预先按SHA选定。该表是诊断，不与完整224条件主表混排，也不使用开发标签调学习率。','',
       '### 28.5 Interpretation and Actual Visual Review','']
    for paragraph in findings:lines += [paragraph,'']
    lines += [f'视觉检查范围：{review["scope"]}。完整解码与实际查看分开登记，不声称连续播放器观看。',
       '',f'运行：assets/runs/gem_meta_relative_v1；计划SHA：{rt.sha(OUT/"plan.json")}；数值和媒体回执、checkpoint及预测SHA均保留。',
       '','| Configuration | Effective Updates | Clear Worse than Frozen after Adaptation / Updates | Median Update (s) |',
       '|---|---:|---:|---:|']
    for n,x in num['training'].items():lines.append(f'| {n} | {x["updates"]} | {x["hinge_active"]}/{x["updates"]} | {x["median_seconds"]:.2f} |')
    section='\n'.join(lines)+'\n'
    files=[]
    for dest in [ROOT/'skills/experiment.md',ROOT/'skills/reference/experiment.md']:
        text=dest.read_text();marker='## 28. GENMO Relative-Clear Meta: Matched Training and Gradient Diagnosis'
        if marker in text:text=text[:text.index(marker)].rstrip()
        dest.write_text(text.rstrip()+'\n\n'+section);files.append(dest)
    report=ROOT/'skills/validation/080_20261025_gem_meta_outer_constraint_budget_results.md'
    text=report.read_text();marker='<a id="relative-meta-20261025"></a>'
    if marker in text:text=text[:text.index(marker)].rstrip()
    text=text.rstrip()+'\n\n---\n\n'+marker+'\n'+section
    pointer='- [2026-10-25追加：相对退化惩罚Meta与梯度/更新幅度诊断](#relative-meta-20261025)：四组匹配64步训练；主结果与多数条件收益判断见追加部分。\n'
    if pointer not in text:text=text.replace('## 阶段导航\n',pointer+'\n## 阶段导航\n',1)
    report.write_text(text);files.append(report)
    rt.write(OUT/'document_export.json',dict(files={str(q.relative_to(ROOT)):rt.sha(q) for q in files},source_sha=rt.sha(__file__)))
    print('Updated existing GENMO aggregate and experiment tables',flush=True)
if __name__=='__main__':main()

