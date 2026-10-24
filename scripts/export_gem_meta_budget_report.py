"""Export reviewed paired tables without replacing historical experiment statements."""
import json,sys,datetime
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import gem_meta_budget as exp
rt=exp.rt;OUT=exp.OUT

def value(x):return f'{x:.3f}'
def interval(c):return f"{c['gain_mm']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]"
def main():
 p=exp.bound();s=exp.read(OUT/'summary.json');num=exp.read(OUT/'numerical_postflight.json')
 review=exp.read(OUT/'visual/review.json');assert review['actual_image_inspection'] and review['approved']
 assert review['selection_sha']==rt.sha(OUT/'visual/selection.json')
 for item in review['files']:assert rt.sha(item['path'])==item['sha256']
 findings=exp.read(OUT/'analysis/conclusions.json');cap=exp.read(OUT/'cap24/summary.json')
 date=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d')
 report=ROOT/'skills/validation'/f'080_{date}_gem_meta_outer_constraint_budget_results.md'
 aliases={'g0':'Frozen G0','fixed_visible':'Fixed + Visible','H_s11_n64':'Meta H','HV_s11_n64':'Meta HV',
  'H_s11_n128':'Meta H','HV_s11_n128':'Meta HV','H_s29_n64':'Meta H','HV_s29_n64':'Meta HV'}
 lines=['## 27. GENMO Meta Outer-Region Constraint and Training Budget',
  '',f'更新：{date[:4]}-{date[4:6]}-{date[6:]}。完整224条件、31来源development；共同有效{s["common_conditions"]}条件。已观察开发集，不是新测试集。',
  '', '全部在线均为二维恢复+λ=1剩余可靠可见锚点原始二维残差；K=3、LR0.03、rank96、50步FP32、W逐视频清零、根平移冻结。主表训练和推理均不加Cap。H外环为隐藏595点误差；HV为0.5 Hidden + 0.5 Clear。',
  '', '| Method | Seed | Meta Updates | PVE-H (Full) ↓ | PVE-Clear (Full) ↓ | PVE-All (Full) ↓ | Boundary Vel. Err. ↓ | >5 mm H Deg. ↓ |',
  '|---|---:|---:|---:|---:|---:|---:|---:|']
 groups=[['g0','fixed_visible'],['H_s11_n64','HV_s11_n64'],['H_s11_n128','HV_s11_n128'],['H_s29_n64','HV_s29_n64']]
 for n in exp.METHODS:
  r=s['results'][n];m=r['metrics'];seed='—' if n in ['g0','fixed_visible'] else ('29' if 's29' in n else '11');updates='—' if n in ['g0','fixed_visible'] else ('128' if 'n128' in n else '64')
  cells=[]
  for key in ['pve_h_mm','pve_clear_mm','pve_all_mm','boundary_velocity_mm_s']:
   x=m[key]['mean'];text=value(x)
   g=next((g for g in groups if n in g),None)
   if g and x< s['results'][next(k for k in g if k!=n)]['metrics'][key]['mean']:text='**'+text+'**'
   cells.append(text)
  tail=m['tail'];lines.append('| '+ ' | '.join([aliases[n],seed,updates,*cells,f'{tail["over5_count"]}/{tail["count"]}'])+' |')
 lines += ['', 'PVE单位mm，边界速度单位mm/s。各列仅在相同种子/预算的H/HV配对内加粗较低值；单种子不伪装为多种子均值。Clear是人工遮罩外有效表面，不是自然可见性GT。',
  '', '### 27.1 Paired Contrasts', '', '| Contrast (Candidate vs Reference) | ΔPVE-H ↑ [95% CI] | ΔPVE-Clear ↑ [95% CI] | ΔPVE-All ↑ [95% CI] | H Source Wins ↑ |',
  '|---|---:|---:|---:|---:|']
 for name,c in s['comparisons'].items():
  if name.endswith('_vs_fixed_visible'):
   candidate=name.removesuffix('_vs_fixed_visible');c={k:s['results'][candidate]['metrics'][k]['vs_fixed'] for k in ['pve_h_mm','pve_clear_mm','pve_all_mm']}
  h=c['pve_h_mm'];lines.append('| '+name.replace('_vs_',' vs ')+' | '+ ' | '.join(interval(c[k]) for k in ['pve_h_mm','pve_clear_mm','pve_all_mm'])+f' | {h["source_wins"]}/{h["sources"]} |')
 lines += ['', '正增益表示reference−candidate。10,000次来源bootstrap，探索性区间；未按开发GT选择checkpoint。128步种子11与64步种子29不合并。64→128同时增加训练覆盖和呈现次数，不能解释为纯更新步数效应。seed11前64含A800/H800迁移，当前新增均H800；跨种子不是纯顺序干预。',
  '', '### 27.2 Meta Increment over Fixed Basis', '', '| Configuration | ΔPVE-H vs Fixed ↑ [95% CI] | Source Wins ↑ | Condition Wins ↑ | Fallbacks |',
  '|---|---:|---:|---:|---:|']
 for n in exp.METHODS[2:]:
  r=s['results'][n];c=r['metrics']['pve_h_mm']['vs_fixed'];lines.append(f'| {n} | {interval(c)} | {c["source_wins"]}/{c["sources"]} | {c["condition_wins"]}/{c["conditions"]} | {r["fallback_count"]} |')
 lines += ['', '### 27.3 Inference-only Cap, Historical 24-Condition Panel', '', '| Configuration | PVE-H (Full) ↓ | ΔPVE-H vs Uncapped ↑ [95% CI] | PVE-Clear ↓ | >5 mm H Deg. ↓ | Worst H Deg. ↓ |',
  '|---|---:|---:|---:|---:|---:|']
 for n,r in cap['results'].items():
  h=r['metrics']['pve_h_mm'];ci=h['ci95'];lines.append(f'| {n} | {h["mean"]:.3f} | {h["gain_vs_uncapped"]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {r["metrics"]["pve_clear_mm"]["mean"]:.3f} | {r["over5_count"]}/{r["conditions"]} | {r["worst_degradation"]:.3f} |')
 lines += ['', 'Cap阈值沿用训练P75，不根据该面板调参；本表仅24条、11来源，不与全224主表横向混排。Cap未进入本轮Meta训练，不能称有界Meta已经训练。',
  '', '### 27.4 Findings and Actual Review', '']
 for paragraph in findings['paragraphs']:lines += [paragraph, '']
 lines += ['', f'实际图像检查：{review["scope"]}。完整视频解码与实际查看分开登记；不声称连续播放器观看或所有长序列泛化。',
  '', '训练、输入、配置、checkpoint与预测SHA、有限值、帧号及冻结根轨迹检查见运行回执。主运行assets/runs/gem_meta_budget_v1；主计划SHA '+rt.sha(OUT/'plan.json')+'。',
  '', f'详细报告：[080验收结果](validation/{report.name})。']
 lines += ['', '### 27.5 Additional Temporal and Matched Cap Tail Metrics', '', '| Configuration | Vel. Err. ↓ (mm/s) | Accel. Err. ↓ (mm/s²) | Boundary Accel. Err. ↓ (mm/s²) |', '|---|---:|---:|---:|']
 for n in exp.METHODS:
  m=s['results'][n]['metrics'];lines.append('| '+n+' | '+' | '.join(value(m[k]['mean']) for k in ['velocity_mm_s','acceleration_mm_s2','boundary_acceleration_mm_s2'])+' |')
 lines += ['', '| Configuration | Uncapped >5 mm Deg. | Capped >5 mm Deg. | Uncapped Worst Deg. (mm) | Capped Worst Deg. (mm) |', '|---|---:|---:|---:|---:|']
 for row in exp.read(OUT/'cap24/tail_comparison.json'):
  lines.append(f'| {row["name"]} | {row["uncapped_over5"]}/24 | {row["capped_over5"]}/24 | {row["uncapped_worst"]:.3f} | {row["capped_worst"]:.3f} |')
 section='\n'.join(lines)+'\n'
 report_text=f'# 080 · GENMO Meta外环可见约束与训练预算：验收结果\n\n'+section.replace(f'详细报告：[080验收结果](validation/{report.name})。','')
 report_text+='\n## 训练记录\n\n| Configuration | Effective Updates | New Updates | New Time (s) | Median Update (s) | Max Singular Value of A |\n|---|---:|---:|---:|---:|---:|\n'
 for n,r in num['training'].items():report_text+=f'| {n} | {r["updates"]} | {r["new_effective_updates"]} | {r["elapsed_seconds"]:.1f} | {r["median_update_seconds"]:.2f} | {r["singular_max"]:.4f} |\n'
 report_text+='\n训练事件不同，训练损失首末窗口不可当作固定样本收敛证据。W&B日志在各训练目录offline run中；在线连接超时，不把云同步计为已完成。\n'
 report.write_text(report_text)
 for target in [ROOT/'skills/experiment.md',ROOT/'skills/reference/experiment.md']:
  text=target.read_text();marker='## 27. GENMO Meta Outer-Region Constraint and Training Budget'
  if marker in text:text=text[:text.index(marker)].rstrip()
  pointer=f'> **{date[:4]}-{date[4:6]}-{date[6:]} 新增：**GENMO Meta外环约束与64→128预算测试已完成，见第27节；结果范围与实际视觉检查见080报告。\n\n'
  if pointer not in text:text=pointer+text
  local_section=section.replace('(validation/', '(../validation/') if target.parent.name=='reference' else section
  target.write_text(text.rstrip()+'\n\n'+local_section)
 index=ROOT/'skills/000_20261004_index.md';text=index.read_text();entry=f'\n- [080 GENMO Meta外环约束与预算验收](validation/{report.name})：完整开发集配对结果、Meta独立增量、24条件Cap敏感性和实际视觉检查。\n'
 if entry not in text:index.write_text(text+entry)
 rt.write(OUT/'document_export.json',dict(report=str(report),files={str(q.relative_to(ROOT)):rt.sha(q) for q in [report,ROOT/'skills/experiment.md',ROOT/'skills/reference/experiment.md',index]},source_sha=rt.sha(__file__)))
 print(str(report),flush=True)
if __name__=='__main__':main()
