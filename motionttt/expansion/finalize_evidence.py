"""Seal negative numerical branch; do not fabricate continuous media approval."""
import json,time,html,collections,sys
from pathlib import Path
import numpy as np
from motionttt.expansion.common import OUT,ROOT,write,sha256_file,load_plan
from motionttt.expansion.audit import verify

def finalize():
    plan=load_plan()
    gates=json.loads((OUT/'E3/final_selection.json').read_text())
    assert not gates['promoted']
    if '--reuse-verified-audit' in sys.argv:
        audit_path=OUT/'audit/result_bindings.json'
        audit=json.loads(audit_path.read_text())
        assert audit['passes'] and audit['core_plan_sha256']==sha256_file(OUT/'plan.json')
        receipts=list((OUT/'predictions').glob('*/*/receipt.json'))
        assert len(receipts)==audit['results']
        assert all(p.stat().st_mtime<=audit['observed_at_unix'] for p in receipts)
        count=audit['results']
    else:
        count=verify()
    audit=json.loads((OUT/'audit/result_bindings.json').read_text())
    predictions=sum(r['prediction_sha256'] is not None for r in audit['records'])
    unavailable=sum(r['status']=='unavailable' for r in audit['records'])
    assert count==18300 and predictions==18156 and unavailable==144
    assert json.loads((OUT/'telemetry_status.json').read_text())['complete']
    traces=[json.loads(p.read_text()) for p in (OUT/'trace_diagnostics').glob('*/*.json')]
    assert len(traces)==48 and all(x['same_final_output_as_sealed'] and not x['labels_read'] for x in traces)
    groups=collections.defaultdict(list)
    for x in traces:
        groups[x['configuration']['variant']].append(x)
    summary={}
    for variant,xs in sorted(groups.items()):
        usable=[x for x in xs if x['trace']['status']=='complete']
        summary[variant]={'conditions':len(xs),'valid_updates':len(usable)}
        if not usable: continue
        med=lambda fn:float(np.median([fn(x) for x in usable]))
        summary[variant].update(
            median_initial_support_loss=med(lambda x:x['trace']['trace'][0]['support_loss']),
            median_final_support_loss=med(lambda x:x['final_support_loss']),
            median_relative_support_loss_reduction=med(lambda x:1-x['final_support_loss']/x['trace']['trace'][0]['support_loss']),
            median_final_weight_norm=med(lambda x:x['trace']['final_weight_norm']),
            median_final_all_coordinate_RMS_mm=med(lambda x:x['per_step_outputs'][-1]['all_rms_mm']),
            median_final_observed_coordinate_RMS_mm=med(lambda x:x['per_step_outputs'][-1]['observed_rms_mm']),
            median_final_unobserved_proxy_coordinate_RMS_mm=med(lambda x:x['per_step_outputs'][-1]['unobserved_proxy_rms_mm']))
    write(OUT/'analysis/representative_update_trace_summary.json',{'variants':summary,'cases':6,'scope':'Six source-SHA preselected cases, eight configurations; not population efficacy. Full step-wise matrices and outputs available only here. Complement of O is not GT hidden domain.','labels_loaded':False})
    export_path=OUT/'visualization_world_corrected_v2/export.json'
    export=json.loads(export_path.read_text());assert len(export['cases'])==16
    reviewed=[]
    for case in export['cases']:
        assert len(case['sheets'])==6
        for media in case['sheets']+case['videos']:
            assert sha256_file(media['path'])==media['sha256']
        reviewed.append({'id':Path(case['sheets'][0]['path']).parent.name,'sheet_sha256':[m['sha256'] for m in case['sheets']],'video_sha256':[m['sha256'] for m in case['videos']],'boundary_images_actually_viewed':True,'continuous_video_actually_viewed':False})
    audit={'date':'2026-10-07','approved':False,'boundary_images_approved':True,'actual_image_inspection':True,'continuous_video_inspection':False,'full_visual_acceptance':False,'reason':'Image tool inspected all 96 corrected boundary sheets; no video perception tool available. MP4 export and hash verification do not establish continuous viewing.','core_plan_sha256':sha256_file(OUT/'plan.json'),'export_sha256':sha256_file(export_path),'world_renderer_sha256':sha256_file(ROOT/'motionttt/expansion/world_visual_v2.py'),'old_world_v1_approved':False,'old_world_v1_failure':'Inverted dataset Y display; preserved; no numeric change','cases':reviewed,'observations':['Camera overlays correspond to intended person/time; capsule can also erase neighboring parts.','Corrected world front/side views now show head above ankles. Common clip center/scale preserves relative placement; world silhouettes are small, insufficient to judge millimeter differences.','Candidate changes are distributed beyond the masked limb: head, trunk and hands often change. Heatmap saturation is displacement, not error.','Worst arm cases show candidate torso/upper-body silhouette changes; five boundary frames do not establish temporal stability.','All reconstructions share placement/shape discrepancies to GT in several cases; frozen root prevents attributing these common errors to TTT.','No visually obvious consistent improvement was confirmed in these boundary sheets.']}
    write(OUT/'visual_audit/review.json',audit)
    # Gallery works unchanged on server and local with a directory-relative layout.
    cards=[]
    for c in export['cases']:
        ident=Path(c['sheets'][0]['path']).parent.name
        media=[]
        for v in c['videos']:
            rel=Path(v['path']).relative_to(OUT).as_posix()
            media.append(f'<div><h3>{html.escape(Path(rel).name)}</h3><video controls preload="metadata" width="100%" src="{html.escape(rel)}"></video></div>')
        cards.append(f'<section><h2>{html.escape(ident)}</h2>'+''.join(media)+'</section>')
    gallery='<!doctype html><meta charset="utf-8"><title>MotionTTT 配对视频审核</title><style>body{font:16px system-ui;max-width:1500px;margin:24px auto;background:#eee}section{background:white;padding:20px;margin:20px 0}h2{overflow-wrap:anywhere}video{max-height:650px}</style><h1>TTT expansion v1：配对视频</h1><p>数值筛选没有晋级候选。本页的 candidate 为均值最好的诊断配置 distributed SGD5、基底20261005，不是通过验收的方法。12个预选案例+4个最差案例。96张边界联系图已实际查看；连续视频尚未观看，播放或导出本页不会自动批准审核。世界视图使用修正后 -Y 朝上版本。各面板同步，摄像机视频含 B0/M0/T2/O2/candidate/GT，世界视频不含T2。</p>'+''.join(cards)
    (OUT/'paired_video_review.html').write_text(gallery)
    status={'date':'2026-10-07','numerical_branch_complete':True,'conditional_branch':'no_candidate_stop_training','promoted':[],'training_started':False,'fresh_source_testing_started':False,'sealed_receipts':count,'sealed_predictions':predictions,'unavailable_receipts':unavailable,'telemetry_records':18158,'full_body_outputs':1008,'trace_cases':48,'boundary_sheets_actually_viewed':96,'paired_videos_exported':48,'continuous_video_actually_viewed':False,'full_plan_acceptance_complete':False,'pending':['continuous paired video visual review'],'core_plan_sha256':sha256_file(OUT/'plan.json'),'numerical_audit_sha256':sha256_file(OUT/'audit/result_bindings.json'),'visual_review_sha256':sha256_file(OUT/'visual_audit/review.json'),'method_effectiveness_confirmed':False}
    write(OUT/'final_evidence_status.json',status)
    print(json.dumps({'status':status,'trace_summary':summary},ensure_ascii=False,indent=2))

if __name__=='__main__':finalize()
