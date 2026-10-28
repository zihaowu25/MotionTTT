"""Audit/plot the support-count diagnosis and append existing reports only."""
import argparse,json,math,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from ttt_horizon_common import read,write,sha
RUN=ROOT/'assets/runs/ttt_support_count_v1'
MAIN={'bedlam':'PVE_H_Full_mm','emdb':'MVE_mm'}
def milestones(n):return sorted({0,3,10,24//n})
def audit(run):
    from run_ttt_support_count import verify_protocol
    assert run==RUN;protocol=verify_protocol();summary=read(run/'summary.json');assert summary['complete'] and summary['artifact_count']==summary['expected_artifact_count']==720
    assert summary['prediction_files_rehashed'];panel=read(run/'panel.json');issues=[];records=[];baseline_comparisons=[]
    for b in ['duomo','genmo']:
        preflight=read(run/'preflight'/b/'verification.json');assert preflight['passed']
        for c in panel['cases']:
            prep=read(run/'prepared'/b/c['name']/'receipt.json');assert prep['complete'] and prep['original_first2_bitwise_verified'] and prep['final_input_bitwise_verified']
            for n in [1,2,4,8]:
                folder=run/'predictions'/b/c['name']/f'n{n:02d}';rec=read(folder/'online_receipt.json');assert rec['complete'] and not rec['labels_read_online']
                assert rec['target_k']==max(milestones(n));execution=read(folder/'execution.json');assert execution['complete'] and not execution.get('online_returncode',0)
                assert execution['physical_gpu'] in [2,3]
                for k in milestones(n):
                    p=folder/f'k{k:02d}.npz';r=read(p.with_suffix('.json'));m=read(run/'evaluation'/b/c['name']/f'n{n:02d}'/f'k{k:02d}.json')
                    assert r['complete'] and r['root_exact'] and not r['labels_read_online'] and sha(p)==r['prediction_sha256']==m['prediction_sha256']
                    assert m['labels_read_only_in_this_post_seal_process'] and not m['fast_weights_read']
                    records.append(dict(backbone=b,case=c['name'],N=n,K=k,status=r['status'],actual_updates=r['actual_updates'],prediction_sha256=r['prediction_sha256'],metric_sha256=sha(run/'evaluation'/b/c['name']/f'n{n:02d}'/f'k{k:02d}.json')))
            old=ROOT/'assets/runs/ttt_horizon_v1/predictions'/b/c['name']/'k10.npz';new=run/'predictions'/b/c['name']/'n02/k10.npz'
            same=sha(old)==sha(new);diff={}
            if not same:
                with np.load(old,allow_pickle=False) as a,np.load(new,allow_pickle=False) as z:
                    for field in ['vertices_world','root_world','frame_ids','timestamps']:diff[field]=float(np.max(np.abs(a[field]-z[field])))
                    if diff['vertices_world']>1e-5 or any(diff[f]!=0 for f in ['root_world','frame_ids','timestamps']):issues.append(dict(backbone=b,case=c['name'],N2_history_mismatch=diff))
            baseline_comparisons.append(dict(backbone=b,case=c['name'],N2_K10_NPZ_exact=same,differences=diff))
    result=dict(complete=True,passed=not issues,issues=issues,artifact_count=len(records),expected_artifacts=720,records=records,N2_historical_comparisons=baseline_comparisons,source_sha256=sha(__file__),protocol_sha256=sha(run/'protocol.json'),summary_sha256=sha(run/'summary.json'),online_arrays_labels_read=False,GT_used_only_postseal=True,allowed_physical_gpus=[2,3],updated=time.time())
    write(run/'final_numerical_audit.json',result);assert result['passed'];print('NUMERICAL_AUDIT_PASSED',len(records),flush=True);return result

def plots(run):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=read(run/'summary.json');assert s['complete'];out=run/'plots';out.mkdir(exist_ok=True);images=[]
    for kind in ['accuracy','tail','coverage']:
        fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
        for row,b in enumerate(['duomo','genmo']):
            for col,ds in enumerate(['bedlam','emdb']):
                ax=axes[row,col];d=s['models'][b]['domains'][ds];key=MAIN[ds]
                for mode,k,label,style in [('fixed_K',3,'K=3','o-'),('fixed_K',10,'K=10','s-'),('equal_support_calls_24',None,'24 support-equivalent views','^-')]:
                    rows=sorted([r for r in d['rows'] if r['mode']==mode and (k is None or r['K']==k)],key=lambda r:r['N'])
                    ys=[]
                    for r in rows:
                        if kind=='accuracy':y=r['metrics'].get(key)
                        elif kind=='tail':y=r['paired_vs_k0'][key]['severe_degradation_gt5mm_group_weighted']['rate'];y=100*y if y is not None else None
                        else:y=r['costs']['unique_target_count']['case_mean']
                        ys.append(np.nan if y is None else y)
                    ax.plot([r['N'] for r in rows],ys,style,label=label)
                ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8],[1,2,4,8]);ax.set_xlabel('Number of support views N');ax.grid(alpha=.2)
                ax.set_title(b.upper()+' / '+ds.upper());ax.set_ylabel((key+' (mm)') if kind=='accuracy' else ('Cases >5 mm worse than K0 (%)' if kind=='tail' else 'Unique reliable recovery targets / clip'))
                if row==0 and col==0:ax.legend(fontsize=9)
        path=out/('support_'+kind+'.png');fig.savefig(path,dpi=180);plt.close(fig);images.append(dict(path=str(path),sha256=sha(path),actual_image_inspection=False))
    write(run/'plots/export.json',dict(complete=True,actual_image_inspection=False,source_sha256=sha(__file__),summary_sha256=sha(run/'summary.json'),plots=images))

def fmt(v,digits=3):return 'NA' if v is None or not math.isfinite(v) else f'{v:.{digits}f}'
def pct(v):return 'NA' if v is None else f'{100*v:.1f}%'
def ci(v):return 'NA' if v is None else '['+fmt(v[0])+', '+fmt(v[1])+']'
def append_reports(run):
    summary=read(run/'summary.json');assert summary['complete'];audit=read(run/'final_numerical_audit.json');assert audit['passed'];lines=['## 10. 支持数量与等支持计算预算诊断（2026-10-28）','',
    '本节为后续独立运行 `assets/runs/ttt_support_count_v1`，不改写前面固定两支持的长程更新结果。复用同一24条已观察诊断面板与seed11 final1024，固定A和原骨干，不进行Meta重训。原支持0/1与部署输入张量保持不变；额外支持实际重遮RGB并重新提取条件，按嵌套前缀比较N=1/2/4/8。所有位置误差单位为mm，低者较好。',
    '', 'N×K=24匹配支持生成/反传的等价视图数量，不是相同端到端耗时或相同autograd调用数。块平均一次反传并在同一W上累积，全部N支持完成后只做一次SGD。新增支持准备、缓存加载、适应、最终生成和峰值显存另列。',
    '', '固定N2/K3训练得到的基底仅用于本轮推理筛选，N变化同时改变覆盖、支持相关性与梯度；不据此单独宣称解决二维深度歧义或长视频稳定性。N1固定取原support0，无效果筛选。']
    for b in ['duomo','genmo']:
        for ds in ['bedlam','emdb']:
            d=summary['models'][b]['domains'][ds];key=MAIN[ds];lines+=['',f'### 10.{1+2*["duomo","genmo"].index(b)+["bedlam","emdb"].index(ds)}. {b.upper()} / {ds.upper()}','',
            '| Setting | N | K | '+key+' ↓ | Gain vs. K0 ↑ | Gain vs. N2 ↑ [95% CI] | Group Win Rate vs. N2 ↑ | >5 mm Degradation vs. K0 ↓ | Available |',
            '|---|---:|---:|---:|---:|---|---:|---:|---|']
            for r in d['rows']:
                ref=r['paired_vs_n2'][key];zero=r['paired_vs_k0'][key];value=r['metrics'].get(key)
                comparable=[q['metrics'].get(key) for q in d['rows'] if q['mode']==r['mode'] and (r['mode']!='fixed_K' or q['K']==r['K'])];valid=[x for x in comparable if x is not None]
                cell=fmt(value);cell='**'+cell+'**' if value is not None and valid and value==min(valid) else cell
                availability=r['availability'];ready=availability['successful_cases']
                lines.append('| '+('Fixed K' if r['mode']=='fixed_K' else '24 views')+' | '+str(r['N'])+' | '+str(r['K'])+' | '+cell+' | '+fmt(zero['gain_mm'])+' | '+fmt(ref['gain_mm'])+' '+ci(ref['gain_ci95'])+' | '+pct(ref['group_win_rate'])+' | '+pct(zero['severe_degradation_gt5mm_group_weighted']['rate'])+' | '+str(ready)+'/'+str(r['case_count'])+' |')
            lines+=['', 'Gain为参照误差减去当前误差，正值表示改善；固定K的参照是N2同K，等预算参照是N2/K12。BEDLAM按15来源等权、EMDB按8受试者等权。95% CI为10,000次配对来源/受试者bootstrap的探索性区间；胜率以>0.001mm为改善，不能把多个探索比较当作独立确认性检验。粗体为同K或等预算组内最低误差。']
            if ds=='bedlam':
                lines+=['','| Setting | N | K | PVE-Clear (Full) ↓ | PVE-All (Full) ↓ | Velocity Error (mm/s) ↓ | Acceleration Error (mm/s²) ↓ | Jerk (m/s³) ↓ |','|---|---:|---:|---:|---:|---:|---:|---:|']
                for r in d['rows']:
                    m=r['metrics'];lines.append('| '+r['mode']+' | '+str(r['N'])+' | '+str(r['K'])+' | '+' | '.join(fmt(m.get(x)) for x in ['PVE_Clear_Full_mm','PVE_All_Full_mm','VelocityError_mm_s','AccelError_mm_s2','Jerk_m_s3'])+' |')
            else:
                lines+=['','| Setting | N | K | MPJPE ↓ | PA-MPJPE ↓ | PA-MVE ↓ | Velocity Error (mm/s) ↓ | Acceleration Error (mm/s²) ↓ | Jerk (m/s³) ↓ |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
                for r in d['rows']:
                    m=r['metrics'];lines.append('| '+r['mode']+' | '+str(r['N'])+' | '+str(r['K'])+' | '+' | '.join(fmt(m.get(x)) for x in ['MPJPE_mm','PA_MPJPE_mm','PA_MVE_mm','VelocityError_mm_s','AccelError_mm_s2','Jerk_m_s3'])+' |')
            lines+=['','| Setting | N | K | Adaptation (s) | Final Generation (s) | Peak VRAM (GiB) | Unique Targets | Final Support Loss | Gradient Norm | W Norm |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for r in d['rows']:
                c=r['costs'];lines.append('| '+r['mode']+' | '+str(r['N'])+' | '+str(r['K'])+' | '+' | '.join(fmt(c[x]['case_mean']) for x in ['prefix_adaptation_seconds','snapshot_generation_seconds','worker_peak_memory_gib','unique_target_count','final_support_loss','final_aggregate_gradient_norm','final_weight_norm'])+' |')
    lines+=['', '### 10.5 验收、索引与解释边界','',
    f'数值验收通过，封存预测与评测共{audit["artifact_count"]}份；根轨迹固定、在线二维更新与离线三维评分分进程。详情见[数值验收](../assets/runs/ttt_support_count_v1/final_numerical_audit.json)、[完整指标](../assets/runs/ttt_support_count_v1/summary.json)、[案例表](../assets/runs/ttt_support_count_v1/case_metrics.csv)、[覆盖统计](../assets/runs/ttt_support_count_v1/preparation_coverage.csv)。',
    '', '不可用支持的主指标为NA，完整共同来源敏感性与冻结回退策略在summary.json分列；复制冻结输出不能算成功的N支持适应。峰值显存是整条N轨迹的实测峰值，不是各K独立测量。末步支持loss在更新前W(K−1)处记录，不能误称另行测得L(WK)。',
    '', 'EMDB是已知相机120帧分块的全身评价，没有自然隐藏区域GT；BEDLAM是受控像素遮罩下的已观察开发条件。新增支持带来的数量、覆盖、梯度大小和方向变化需结合分析，不能仅凭支持loss下降判断三维修正。',
    '', '<!-- support-count-manual-conclusions -->','本轮数值与视觉综合解释由实际验收后补充。','<!-- /support-count-manual-conclusions -->','']
    path=ROOT/'skills/081_20261027_ttt_update_horizon_diagnosis.md';text=path.read_text();marker='\n## 10. 支持数量与等支持计算预算诊断（2026-10-28）'
    if marker in text:text=text[:text.index(marker)]
    path.write_text(text.rstrip()+'\n\n'+'\n'.join(lines))
    for filename in ['skills/validation/064_20261010_1024_training_closed_loop_results.md','skills/validation/080_20261025_gem_meta_outer_constraint_budget_results.md']:
        p=ROOT/filename;t=p.read_text();mark='\n### Support-count follow-up (2026-10-28)'
        if mark in t:t=t[:t.index(mark)]
        t+='\n\n### Support-count follow-up (2026-10-28)\n\n固定现有seed11/final1024，已完成N=1/2/4/8、K=3/10及N×K=24的两骨干配对诊断，未进行重训。完整表、覆盖/成本、失败与实际视觉审核统一补充在[081报告第10节](../081_20261027_ttt_update_horizon_diagnosis.md)，原正式训练及历史结果不变。具体收益按骨干与数据域分别解释，不以更多支持默认有益。\n'
        p.write_text(t)
    print('APPENDED_EXISTING_REPORTS',path,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=RUN);p.add_argument('--audit',action='store_true');p.add_argument('--plots',action='store_true');p.add_argument('--append-reports',action='store_true');a=p.parse_args()
    if a.audit:audit(a.run)
    if a.plots:plots(a.run)
    if a.append_reports:append_reports(a.run)
if __name__=='__main__':main()
