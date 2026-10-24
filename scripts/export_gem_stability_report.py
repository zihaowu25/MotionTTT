"""Export bound confirmation tables after numerical and actual image review."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_stability_confirmation as exp

def table(headers,rows):
    import re
    rows=[[str(v) for v in r] for r in rows]
    for c,header in enumerate(headers[1:],1):
        if '↑' not in header and '↓' not in header:continue
        values=[]
        for row in rows:
            raw=row[c].replace('**','');m=re.match(r'^(-?\d+(?:\.\d+)?)(?:/(\d+))?',raw)
            values.append(None if m is None else float(m[1])/(float(m[2]) if m[2] else 1.))
        valid=[v for v in values if v is not None]
        if not valid:continue
        best=max(valid) if '↑' in header else min(valid)
        for row,value in zip(rows,values):
            if value is not None and abs(value-best)<1e-9:row[c]='**'+row[c].replace('**','')+'**'
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']+['---:']*(len(headers)-1))+'|',*['| '+' | '.join(row)+' |' for row in rows]])+'\n'

def numeric(headers,rows):
    minima=[min(round(float(r[c]),3) for r in rows) for c in range(1,len(headers))]
    return table(headers,[[r[0],*[('**'+f'{float(v):.3f}'+'**') if round(float(v),3)==minima[c] else f'{float(v):.3f}' for c,v in enumerate(r[1:])]] for r in rows])

def interval(gain,ci):return f'{gain:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]'

def main():
    exp.bound_plan();out=exp.OUT;ext=out/'external_emdb'
    for f in [out/'numerical_postflight.json',out/'visual/review.json',ext/'visual_acceptance/review.json']:
        assert exp.read(f)['complete'] is True,f
    s=exp.read(out/'summary.json');external=exp.read(ext/'summary.json');direct=exp.read(out/'analysis/direct2d_context.json')
    names=['G0','old_fixed',*exp.CONFIGS];labels={'G0':'Frozen G0','old_fixed':'Old Fixed-Basis TTT','fixed_visible':'Fixed + Visible','fixed_capw':'Fixed + Visible + Cap','meta_visible':'Meta B + Visible','meta_capw':'Meta B + Visible + Cap'}
    metrics=lambda n:s['results'][n]['metrics']
    parts=['## 26. GENMO full confirmation: visible observations and bounded TTT (2026-10-24)\n',
        '完整224个已观察BEDLAM development条件、31来源；223个共同有效条件，1个输入失败保留NA。四组各18个冻结回退计入全体结果。来源等权，PVE单位mm。粗体为单表列最小值；区间为来源bootstrap 10,000次，除另注外未做多重校正。Meta B仅为先前64步单种子最终检查点，本轮没有新增Meta训练。\n',
        '### 26.1 Root-centered full-mesh pose errors\n']
    pose=[[labels[n],*[metrics(n)[k]['mean'] for k in ['pve_h_mm','pve_clear_mm','pve_all_mm']]] for n in names]
    pose.insert(2,['Historical Direct 2D (LR=0.01)',*[direct['metrics'][k]['source_equal_mean'] for k in ['pve_h_mm','pve_clear_mm','pve_all_mm']]])
    parts+=[numeric(['Method','PVE-H (Full, mm) ↓','PVE-Clear (Full, mm) ↓','PVE-All (Full, mm) ↓'],pose),
        'H为人工部署遮罩与GT人体投影的交集；Clear为人工遮罩之外的人体表面，不能称为自然可见性GT。在线约束只使用可靠二维锚点，是Clear的子集。Historical Direct 2D具有独立训练校准的LR0.01，其他设置LR0.03；该行作历史同输入背景，不作对齐方式单因素证明。\n',
        '### 26.2 Paired gains, coverage, and remaining tails\n']
    rows=[]
    for n in exp.CONFIGS:
        m=metrics(n);h=m['pve_h_mm'];rows.append([labels[n],interval(h['G0_gain'],h['G0_ci95']),interval(m['pve_clear_mm']['G0_gain'],m['pve_clear_mm']['G0_ci95']),interval(m['pve_all_mm']['G0_gain'],m['pve_all_mm']['G0_ci95']),f"{h['G0_source_wins']}/31",f"{h['condition_wins']}/223",f"{h['degradation_gt5']}/223",f"{h['p95_degradation']:.3f}",f"{h['worst_degradation']:.3f}"])
    parts+=[table(['Method','ΔPVE-H vs G0 ↑ (95% CI)','ΔPVE-Clear vs G0 ↑ (95% CI)','ΔPVE-All vs G0 ↑ (95% CI)','Source Win Rate ↑','Condition Win Rate ↑','>5 mm H Degradation ↓','P95 H Degradation (mm) ↓','Worst H Degradation (mm) ↓'],rows),
        'Δ=reference−candidate，正值为改善；胜率阈值0.001 mm。退化尾部相对冻结G0，P95/最差为candidate−G0。Old Fixed的隐藏尾部38/223；历史Direct2D为19/223。原评测文件缺回退字段，Old Fixed回退应从预测receipt计为18而不是raw summary里的0；数值误差不受影响，见status_accounting.json。\n',
        '### 26.3 Independent components and primary comparisons\n']
    pairs=[('fixed_visible','old_fixed','Visible Loss vs Old Fixed'),('fixed_capw','fixed_visible','Cap vs Fixed + Visible'),('meta_visible','fixed_visible','Meta vs Fixed (Visible)'),('meta_capw','fixed_capw','Meta vs Fixed (Visible + Cap)')]
    parts.append(table(['Contrast','ΔPVE-H ↑ (95% CI)','ΔPVE-Clear ↑ (95% CI)','ΔPVE-All ↑ (95% CI)'],[[label,*[interval(metrics(n)[k][ref+'_gain'],metrics(n)[k][ref+'_ci95']) for k in ['pve_h_mm','pve_clear_mm','pve_all_mm']]] for n,ref,label in pairs]))
    tests=exp.read(out/'analysis/paired_tests.json')['primary_comparisons']
    parts.append(table(['Primary Comparison','Source-Equal ΔPVE-H (mm) ↑','Holm-Adjusted p ↓'],[[labels[r['candidate']]+' vs '+labels[r['reference']],f"{r['source_equal_hidden_gain_mm']:.3f}",f"{r['p_holm']:.5f}"] for r in tests]))
    ctx=direct['metrics']['pve_h_mm']['fixed_capw'];parts.append('Fixed + Visible + Cap相对Historical Direct2D的隐藏改善为'+interval(ctx['gain'],ctx['ci95'])+' mm，区间跨零，未证明优于这个更简单对照。主检验为预声明三组来源配对符号置换100,000次及Holm校正；其余比较是描述性/探索性。\n')
    parts.append('### 26.4 Temporal errors\n')
    temporal=['velocity_mm_s','boundary_velocity_mm_s','acceleration_mm_s2','boundary_acceleration_mm_s2']
    parts.append(numeric(['Method','Velocity Error (mm/s) ↓','Boundary Vel. Error (mm/s) ↓','Accel. Error (mm/s²) ↓','Boundary Accel. Error (mm/s²) ↓'],[[labels[n],*[metrics(n)[k]['mean'] for k in temporal]] for n in names]))
    parts.append('开发集速度/加速度均值有小幅降低，部分探索性来源区间不跨零；边界速度改善区间仍跨零。不据此宣称全面时序或接触质量改善。根轨迹逐元素保持冻结。\n')
    for number,track,title in [(5,'known_chunks','EMDB Known-Camera 120-Frame Chunks'),(6,'known_full','EMDB Known-Camera Whole-Sequence Generation')]:
        results=external['tracks'][track]['results'];r=results['G0'];keys=['MPJPE_mm','PA_MPJPE_mm','MVE_mm','PA_MVE_mm','AccelError_mm_s2','Jerk_m_s3']
        parts.append(f'### 26.{number} {title}\n')
        parts.append(numeric(['Method','MPJPE (mm) ↓','PA-MPJPE (mm) ↓','MVE (mm) ↓','PA-MVE (mm) ↓','Accel. Error (mm/s²) ↓','Jerk (m/s³) ↓'],[[labels[n],*[results[n]['metrics'][k]['frame_weighted_mean'] for k in keys]] for n in names]))
        parts.append(f"共同可评{r['valid_jobs']}/{r['total_jobs']}条，{r['subjects']}位受试者，{r['sequences']}段序列，{r['valid_frames']}帧；NA保留。上述误差按有效帧加权。完整序列只初始化一次W；短片段每120帧重置。时序仍在原标注连续窗口内计算。\n")
        parts.append(table(['Method','MVE Gain vs G0 (Subject-Equal, mm) ↑','Subject Bootstrap 95% CI','Subject Win Rate ↑','Condition Win Rate ↑','>5 mm MVE Degradation ↓','Worst MVE Degradation (mm) ↓','Fallbacks ↓'],[[labels[n],f"{results[n]['metrics']['MVE_mm']['G0_subject_equal_gain']:.3f}",f"[{results[n]['metrics']['MVE_mm']['G0_ci95'][0]:.3f}, {results[n]['metrics']['MVE_mm']['G0_ci95'][1]:.3f}]",f"{results[n]['metrics']['MVE_mm']['G0_subject_wins']}/{r['subjects']}",f"{results[n]['metrics']['MVE_mm']['condition_wins']}/{r['valid_jobs']}",results[n]['metrics']['MVE_mm']['degradation_gt5'],f"{results[n]['metrics']['MVE_mm']['worst_degradation']:.3f}",results[n]['fallback']] for n in exp.CONFIGS]))
        parts.append('受试者等权增益与前表按帧加权误差差值不是同一个统计量。区间为受试者bootstrap10,000次；样本量有限。这是已观察来源、已知相机、冻结根轨迹的自定义协议，非官方端到端benchmark；自然遮挡区域误差为NA，不能将全身指标称自然遮挡区域收益。\n')
    devview=exp.read(out/'visual/review.json');extview=exp.read(ext/'visual_acceptance/review.json')
    parts+=['### 26.7 Actual visual and numerical acceptance\n',
        f"开发集实际查看{len(devview['reviewed_files'])}张联系图；范围见visual/review.json，含两个新增最差案例的全部120帧与此前五个代表的首/中/末窗口。7段视频完整解码840帧。外部实际查看{len(extview['reviewed_files'])}张联系图，范围及逐例观察见external_emdb/visual_acceptance/review.json；完整长序列仅检查导出的首/中/末窗口，不声称查看每一帧原长视频。媒体SHA与解码分别核验；采用直接图像读取，未声称连续播放器观看。\n",
        '全部预测/评价退出码、输入/配置/权重/预测SHA、在线人体标签边界、有限数值、冻结根轨迹已独立核验。完成验收是指流程和证据完整，不等于普遍稳定、所有骨干或未见来源均受益。完整报告见[078确认报告](../validation/078_20261024_gem_stability_confirmation_results.md)。运行资产：assets/runs/gem_stability_confirmation_v2。\n']
    parts.append('### 26.8 Method decision and claim boundary\n\n当前证据支持GENMO上视频特定TTT的小幅三维位置修正，主要新增收益来自可靠可见观测约束。Fixed + Visible + Cap建议作为正式实验候选，Meta保留消融；当前Meta在外部平均值更弱。Cap减轻部分尾部，不保证所有条件无退化；未证明优于历史Direct2D，整段PA-MVE仍有退化。正式未见来源实验未在本轮启动。\n')
    text='\n'.join(parts);exp.rt.write(out/'analysis/paper_tables.json',dict(markdown=text,development_summary_sha=exp.rt.sha(out/'summary.json'),external_summary_sha=exp.rt.sha(ext/'summary.json')))
    f=ROOT/'skills/reference/experiment.md';old=f.read_text();marker='\n## 26. GENMO full confirmation:'
    if marker in old:old=old[:old.index(marker)]
    f.write_text(old.rstrip()+'\n\n'+text)
    print('Exported complete section26 and bound table payload',flush=True)
if __name__=='__main__':main()
