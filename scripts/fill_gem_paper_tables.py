"""Fill only the GEM section after numerical and actual visual acceptance."""
import json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from motionttt.experiments.gem.runtime import OUT,write,sha,verify_seal

START='<!-- GEM_TTT_V1_TABLES_START -->';END='<!-- GEM_TTT_V1_TABLES_END -->'


def table(headers,rows,directions=None):
    directions=directions or {}
    best={}
    for col,direction in directions.items():
        values=[r[col][0] if isinstance(r[col],tuple) else r[col] for r in rows]
        numbers=[float(v) for v in values if isinstance(v,(int,float))]
        if numbers:best[col]=(min if direction=='min' else max)(numbers)
    result=['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']
    for row in rows:
        cells=[]
        for col,value in enumerate(row):
            number=value[0] if isinstance(value,tuple) else value
            if isinstance(value,tuple):cell=f'{value[0]:.3f} ± {value[1]:.3f}'
            elif isinstance(value,float):cell=f'{value:.3f}'
            elif value is None:cell='NA'
            else:cell=str(value)
            if col in best and isinstance(number,(int,float)) and abs(number-best[col])<=1e-9:cell='**'+cell+'**'
            cells.append(cell)
        result.append('|'+'|'.join(cells)+'|')
    return '\n'.join(result)


def main():
    seal=verify_seal();state=json.loads((OUT/'execution_status.json').read_text())
    if state['stage']!='all_numerical_and_visual_complete':raise ValueError('Full numerical and actual visual reviews are still pending')
    summary=json.loads((OUT/'summary.json').read_text());methods=summary['methods']
    external=json.loads((OUT/'external_emdb/summary.json').read_text())
    expected=['g0','fixed_k1','fixed_k3','fixed_k5','direct_k3','q100','q200']
    expected += [f'{prefix}{seed}'+('_k3' if prefix=='meta' else '') for prefix in ['meta','zero'] for seed in [11,29,47]]
    expected += ['meta11_k1','meta11_k5','other_meta11_k3']
    expected += [name+'_pp' for name in ['g0','fixed_k3','q100','q200','meta11_k3','meta29_k3','meta47_k3']]
    if not all(name in methods for name in expected):raise ValueError('Expected GEM configurations are not all evaluated')
    calibration=json.loads((OUT/'calibration/summary.json').read_text())
    online=json.loads((OUT/'protocol/online.json').read_text())
    lines=[START,'## 22. GENMO / GEM-SMPL + TTT（2026-10-21 版本）','',
        '本节为新接入骨干的独立配对结果；保留前文历史 GEM 对照，不混用其前端、随机噪声或后处理数字。',
        'BEDLAM 为已观察 development（31来源、56视频、224条件），不称未见测试集。完整50步扩散；原骨干、原生骨盆平移冻结；每视频快权重清零。',
        f'两个支持、默认三步更新，rank96 / hidden1024（98,304在线参数）；内环学习率 {online["inner_lr"]:g}，直接二维对照学习率 {online["direct_inner_lr"]:g}。学习率仅使用训练来源校准（实际可用 {calibration["usable"]}/{calibration["total"]}）。',
        '三个 Meta 种子11/29/47均使用最终1024次有效更新权重；FP32、完整二阶梯度。Mean ± SD 为种子误差均值与样本标准差，不是预测集成或来源置信区间。','']
    def value(name,key,sd=False):
        v=methods[name]['metrics'].get(key)
        return (v,methods[name]['seed_sd'][key]) if sd and v is not None else v
    pose=['full_pve_h_mm','full_pve_clear_mm','full_pve_all_mm','surface_pve_h_mm','mpjpe_21_mm','obs_reprojection_px']
    for suffix,title in [('', '22.1 Raw Diffusion Readout'),('_pp','22.2 Paired Native-IK Readout')]:
        lines+=['### '+title,'']
        groups=[('G0','g0'),('Fixed-Basis TTT','fixed_k3'),('Meta + TTT (Mean ± SD)','meta_mean_k3'),('GQ100','q100'),('GQ200','q200')]
        rr=[[label]+[value(name+suffix,key,sd=name=='meta_mean_k3') for key in pose] for label,name in groups]
        lines += [table(['Method','PVE-H (Full, mm) ↓','PVE-Clear (Full, mm) ↓','PVE-All (Full, mm) ↓','PVE-H (595, mm) ↓','MPJPE (Aux-21, mm) ↓','Obs. Reproj. (px) ↓'],rr,{i:'min' for i in range(1,7)}),'',
            'H 由独立GT的投影与人工部署像素遮挡交集定义；Clear 表示人工遮罩以外区域，并非真实可见性GT。Aux-21 不是官方SMPL24关节评价。GQ100/200为额外DDIM步数对照，不等同于DuoMo的guidance或采样状态优化。','']
    lines+=['### 22.3 Meta Seeds and Zero-Step Identity','']
    rr=[]
    for seed in [11,29,47]:
        for prefix,steps,label in [('zero',0,'Meta Zero-Step'),('meta',3,'Meta + TTT')]:
            name=f'{prefix}{seed}'+('_k3' if steps else '')
            rr.append([label,seed,steps]+[value(name,key) for key in pose[:5]])
    lines += [table(['Configuration','Seed','Updates','PVE-H (Full, mm) ↓','PVE-Clear (Full, mm) ↓','PVE-All (Full, mm) ↓','PVE-H (595, mm) ↓','MPJPE (Aux-21, mm) ↓'],rr,{i:'min' for i in range(3,8)}),'',
        '零步保留学习到的A但W=0，用于检查原骨干行为是否保持。所有种子逐个列出，不选择最佳种子作为主成绩。','',
        '### 22.4 Recovery Objective, Support Source, and Update Steps','']
    controls=[('No Update','g0',0),('Aligned Recovery','fixed_k1',1),('Aligned Recovery','fixed_k3',3),('Aligned Recovery','fixed_k5',5),
              ('Direct 2D Recovery','direct_k3',3),('Meta / Same Video','meta11_k1',1),('Meta / Same Video','meta11_k3',3),
              ('Meta / Same Video','meta11_k5',5),('Meta / Other Video','other_meta11_k3',3)]
    rr=[[label,steps]+[value(name,key) for key in pose[:3]] for label,name,steps in controls]
    lines += [table(['Configuration','Updates','PVE-H (Full, mm) ↓','PVE-Clear (Full, mm) ↓','PVE-All (Full, mm) ↓'],rr,{i:'min' for i in range(2,5)}),'',
        'Meta步数和支持来源对照固定seed11（预声明，不按成绩选择）。其他视频支持按SHA和名义部位选择，目标数未完全配平；不独立证明部位匹配的因果作用。所有输出采用固定最后一步，不利用测试三维标签挑选。','',
        '### 22.5 Temporal Errors, Failure Rates, and Cached-Inference Costs','']
    rr=[]
    for name in ['g0','fixed_k3','direct_k3','q100','q200','meta11_k3','meta29_k3','meta47_k3']:
        m=methods[name]
        rr.append([name,value(name,'full_boundary_velocity_mm_s'),value(name,'full_acceleration_mm_s2'),value(name,'full_boundary_acceleration_mm_s2'),
            100*m['fallback']/m['total'],100*(m['input_failure']+m['numerical_failure'])/m['total'],m['usable'],m['cost_seconds_mean'],m['peak_gib']])
    lines += [table(['Configuration','Boundary Vel. Err. (mm/s) ↓','Accel. Err. (mm/s²) ↓','Boundary Accel. Err. (mm/s²) ↓','Fallback (%) ↓','Failure / NA (%) ↓','Evaluable Conditions','Runtime (s)','Peak VRAM (GiB)'],rr,{1:'min',2:'min',3:'min',4:'min',5:'min'}),'',
        '耗时为固定缓存条件下的在线更新与最终生成，不含重新提取RGB前端或每进程模型冷启动；完整输入准备耗时保存在逐输入回执。成本仅披露，不作为方法优势。根轨迹固定，Root Drift 是数值一致性检查而不是轨迹质量提升。','',
        '### 22.6 Paired Source-Level Evidence and Degradation Tails','']
    rr=[]
    for reference,model in [('g0','fixed_k3'),('g0','meta_mean_k3'),('fixed_k3','meta_mean_k3'),('q100','meta_mean_k3'),('q200','meta_mean_k3')]:
        p=summary['paired_vs_'+reference][model]['full_pve_h_mm'];ci=p['source_bootstrap95']
        rr.append([model+' vs '+reference,p['improvement_mean'],f'[{ci[0]:.3f}, {ci[1]:.3f}]',
            100*p['source_win_rate_above_0p001'],100*p['condition_win_rate_above_0p001'],p['condition_degradation_p95'],100*p['degradation_over5mm_rate'],p['sources'],p['conditions']])
    lines += [table(['Comparison','PVE-H Gain (mm) ↑','Source Bootstrap 95% CI','Source Win Rate (%) ↑','Condition Win Rate (%) ↑','P95 Degradation (mm) ↓','Degradation >5 mm (%) ↓','Sources','Conditions'],rr),
        '', '正Gain表示改善。来源等权，bootstrap 10,000次；胜率使用0.001 mm容差。主检验仅固定基底对G0、Meta平均对固定基底，Holm校正结果见绑定summary.json；其他比较为描述性。','']
    for track,title in [('known_chunks','22.7 EMDB1 Known-Camera Chunks'),('known_full','22.8 EMDB1 Known-Camera Whole-Sequence Generation')]:
        s=external[track];rr=[]
        if not all(name in s['methods'] for name in ['g0','fixed','meta11','meta29','meta47','meta_mean']):raise ValueError('External methods incomplete')
        for name in ['g0','fixed','meta11','meta29','meta47','meta_mean']:
            item=s['methods'][name];rr.append([name]+[(item['metrics'][key],item['seed_sd'][key]) if name=='meta_mean' and item['metrics'].get(key) is not None else item['metrics'].get(key)
                for key in ['MPJPE_mm','PA_MPJPE_mm','MVE_mm','PA_MVE_mm','AccelError_mm_s2','Jerk_m_s3']])
        lines += ['### '+title,'',table(['Method','MPJPE (mm) ↓','PA-MPJPE (mm) ↓','MVE (mm) ↓','PA-MVE (mm) ↓','Accel. Err. (mm/s²) ↓','Jerk (m/s³) ↓'],rr,{i:'min' for i in range(1,7)}),'',
            '输入为原始视频；无官方逐关节可见性标注，因此 MPJPE-Occ = NA。这里报告全身误差，不称自然遮挡区域改善。SMPL-X映射到6890顶点，公共中性关节回归器读出，官方GT原生关节；关节读出差异单独存档。',
            '这是已知相机、冻结根平移的自定义协议；非官方完整端到端GEM benchmark。完整序列一次生成并仅重置一次W，时序指标仍在原始连续120帧标注窗口内计算。以前已观察这些来源，预训练重叠及镜像身份尚未核验。','']
    lines += ['### 22.9 Actual Visual Acceptance and Reproducibility','',
        'BEDLAM：按来源SHA预选代表并加入raw/native-IK各自最大有符号退化；相机网格、身体前/侧视、边界帧、逐帧位移和所有导出窗口帧直接查看。',
        'EMDB：按来源选代表并加入全部Meta种子的最大完整序列退化；完整序列展示首/中/末窗口。实际图像检查、全媒体解码与连续播放器观看分别记录；不将窗口检查写成整段连续播放。',
        f'运行资产：`{OUT}`。源文件、原生权重、前端/人体资产、部署/支持输入、预测、标签与审核媒体均有SHA记录。',
        '结论必须同时参考隐藏域、Clear域、全部种子及长序列退化；流程完成不代表所有指标都有正收益。',END]
    content='\n'.join(lines)+'\n';target=ROOT/'skills/reference/experiment.md';old=target.read_text()
    if START in old:
        if END not in old:raise ValueError('Incomplete existing GEM table section')
        before,rest=old.split(START,1);_,after=rest.split(END,1);new=before+content+after.lstrip('\n')
    else:new=old.rstrip()+'\n\n'+content
    before_hash=sha(target);backup=OUT/'paper_table_previous.md'
    if not backup.exists():backup.write_text(old)
    target.write_text(new)
    write(OUT/'paper_table_receipt.json',dict(target=str(target),previous_sha256=before_hash,sha256=sha(target),
        summary_sha256=sha(OUT/'summary.json'),external_summary_sha256=sha(OUT/'external_emdb/summary.json'),
        input_review_sha256=sha(OUT/'input_audit/review.json'),output_review_sha256=sha(OUT/'visual_acceptance/review.json'),
        external_output_review_sha256=sha(OUT/'external_emdb/visual_acceptance/review.json'),source_sha256=sha(__file__)))
    print('Filled GEM paper tables',target)


if __name__=='__main__':main()
