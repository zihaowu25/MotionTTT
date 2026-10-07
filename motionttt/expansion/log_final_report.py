"""Upload numeric negative-branch summaries; no model credentials or raw inputs."""
import json
import wandb
from motionttt.expansion.common import OUT,write,sha256_file

def main():
    status=json.loads((OUT/'final_evidence_status.json').read_text())
    run=wandb.init(project='MotionTTT',entity='zihao-wu',id='ttt-expansion-v1-negative-20261007',name='TTT expansion: no promoted candidate',mode='offline',dir=str(OUT),config={'core_plan_sha256':status['core_plan_sha256'],'full_sampling_steps':50,'frozen_replay_gradient_states':3,'development_conditions':112,'development_sources':31,'formal_new_source_evaluation':False})
    for key,value in status.items():
        if isinstance(value,(str,int,float,bool)):run.summary[key]=value
    paths=['E3/final_selection.json','strict_budget_diagnostics_v2/summary.json','evaluation/full_body_summary.json','analysis/full_body_paired_diagnostics.json','analysis/E1_factorial.json','analysis/E2_development_screening.json','analysis/E2_secondary_source_controls.json','analysis/E3_failure_tail_diagnostics.json','analysis/representative_update_trace_summary.json','visual_audit/review.json','final_evidence_status.json']
    table=wandb.Table(columns=['artifact','sha256','content'])
    for rel in paths:
        p=OUT/rel;table.add_data(rel,sha256_file(p),p.read_text())
    run.log({'evidence':table})
    for path in (OUT/'report/figures').glob('*.png'):
        run.log({'figures/'+path.stem:wandb.Image(str(path))})
    run_dir=str(run.dir);run.finish()
    write(OUT/'wandb_final_receipt.json',{'run_id':'ttt-expansion-v1-negative-20261007','offline_directory':str(__import__('pathlib').Path(run_dir).parent),'synced':False,'numerical_branch_complete':True,'continuous_video_review_complete':False})

if __name__=='__main__':main()
