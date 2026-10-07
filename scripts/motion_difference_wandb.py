"""Offline W&B report with full-chain evidence and explicit acceptance boundaries."""
import json
from pathlib import Path
import wandb
from motionttt.motion_evidence.runtime import OUT,plan
from motionttt.expansion.common import write,sha256_file

def log():
    p=plan();audit=json.loads((OUT/'integrity_review.json').read_text());run=wandb.init(project='MotionTTT',entity='zihao-wu',id='motion-difference-v1-20261007',name='Relative motion difference: mechanism validation',mode='offline',dir=str(OUT),config={'plan_sha256':sha256_file(OUT/'plan.json'),'full_support_gradient_steps':50,'final_sampling_steps':50,'lag_frames':5,'training_conditions':len(p['train_diagnostic']),'development_conditions':len(p['development']),'online_GT':False,'formal_unseen_test':False,'fast_weight_rank':96,'fixed_steps':3})
    methods=json.loads((OUT/'evaluation/development/summary.json').read_text())['methods'];table=wandb.Table(columns=['method','sources','hidden_pve_mm','visible_pve_mm','velocity_error_mm_s','boundary_velocity_error_mm_s','fallbacks'])
    for name,m in methods.items():
        if name.startswith('shuffle_delta'):continue
        s=m['source_equal'];table.add_data(name,m['sources'],s['hidden_pve_mm'],s['visible_pve_mm'],s['velocity_error_mm_s'],s['boundary_velocity_error_mm_s'],m['fallbacks'])
    run.log({'development_summary':table});run.summary['integrity_passed']=audit['passed'];run.summary['formal_unseen_test']=False;run.summary['continuous_video_review_complete']=False
    for f in (OUT/'figures').glob('*.png'):run.log({'figures/'+f.stem:wandb.Image(str(f))})
    run_dir=run.dir;run.finish();write(OUT/'wandb_receipt.json',{'id':'motion-difference-v1-20261007','offline_directory':str(Path(run_dir).parent),'synced':False,'source_sha256':sha256_file(Path(__file__))})
