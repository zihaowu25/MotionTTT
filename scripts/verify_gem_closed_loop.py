"""Independent artifact postflight; never approves a visual review."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.experiments.gem.runtime import OUT,write,sha,verify_seal,rows


def read(path):return json.loads(Path(path).read_text())


def check_review(folder,input_review=False):
    review=read(folder/'review.json')
    if not review['approved'] or not review.get('actual_image_inspection'):
        raise ValueError(f'Actual image inspection missing: {folder}')
    if input_review:
        manifest=read(folder/'manifest.json')
        if review['sheets']!=manifest['sheets']:raise ValueError('Not all input sheets are covered')
        if review['plan_sha256']!=manifest['plan_sha256']:raise ValueError('Reviewed input plan differs')
        media=manifest['sheets']
    else:
        media={}
        manifests=list(folder.glob('*/*/manifest.json')) or list(folder.glob('*/manifest.json'))
        if not manifests:raise ValueError('No exported output media manifests')
        for file in manifests:media.update(read(file)['media'])
        if review['media']!=media:raise ValueError('Not all exported media are covered by the review')
    for file,expected in media.items():
        if sha(file)!=expected:raise ValueError(f'Reviewed media changed: {file}')
    return dict(review_sha256=sha(folder/'review.json'),media=len(media),
        continuous_playback_observed=review.get('continuous_playback_observed',False))


def main():
    start=time.monotonic();seal=verify_seal()
    if read(OUT/'execution_status.json')['stage']!='all_numerical_and_visual_complete':raise ValueError('Finite run is not complete')
    for seed in [11,29,47]:
        folder=OUT/'training'/f'seed{seed}';receipt=read(folder/'final.complete.json');complete=read(folder/'complete.json')
        if not receipt['final'] or receipt['effective_updates']!=1024 or complete['effective_updates']!=1024:
            raise ValueError('Final 1024-update checkpoint missing')
        if receipt['binding']['support_world_size']!=2 or sha(folder/'final.pt')!=receipt['sha256'] or complete['final_sha256']!=receipt['sha256']:
            raise ValueError('Final checkpoint identity differs')
    processes=list((OUT/'processes').glob('*.json'))
    completed=[p for p in processes if not p.name.endswith('.launch.json')]
    failed=[str(p) for p in completed if read(p)['exit_code']!=0]
    if failed:raise ValueError(f'Failed finite stages remain: {failed}')
    expected={r['job']['id'] for r in rows()}
    if {p.parent.name for p in (OUT/'inputs').glob('*/receipt.json')}!=expected:raise ValueError('Input coverage differs')
    for path,value in read(OUT/'protocol/assets.json')['files'].items():
        if sha(path)!=value:raise ValueError('A frozen frontend/body asset changed during the run')
    cfg=read(ROOT/'configs/backbones/gem.json')
    if sha(cfg['checkpoint'])!=cfg['checkpoint_sha256']:raise ValueError('Frozen GEM checkpoint changed')
    prediction_count=0
    for parent in [OUT/'predictions',OUT/'external_emdb/predictions']:
        for receipt in parent.rglob('receipt.json'):
            r=read(receipt)
            if r['labels_read'] or not r['complete']:raise ValueError('Unsealed prediction')
            if r['status'] not in ['input_failure','numerical_failure']:
                if sha(receipt.parent/'body.npz')!=r['prediction_sha256']:raise ValueError('Prediction bytes changed')
            prediction_count+=1
    review={
        'bedlam_input':check_review(OUT/'input_audit',True),
        'bedlam_output':check_review(OUT/'visual_acceptance'),
        'emdb_input':check_review(OUT/'external_emdb/input_audit',True),
        'emdb_output':check_review(OUT/'external_emdb/visual_acceptance')}
    videos=[]
    for parent in [OUT/'visual_acceptance',OUT/'external_emdb/visual_acceptance']:
        for movie in parent.rglob('*.mp4'):
            process=subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
                '-show_entries','stream=width,height,nb_read_frames,r_frame_rate','-of','json',str(movie)],
                check=True,text=True,capture_output=True)
            if process.stderr.strip():raise ValueError('Video decoding emitted errors: '+process.stderr[:500])
            probe=json.loads(process.stdout)['streams'][0]
            manifest=read(movie.parent/'manifest.json')
            if int(probe['nb_read_frames'])!=manifest['frames']:raise ValueError('Rendered video frame count differs')
            videos.append(dict(path=str(movie),sha256=sha(movie),decoded_frames=int(probe['nb_read_frames'])))
    expected_ids={r['job']['id'] for r in rows('development')};summary=read(OUT/'summary.json')
    names={'g0','fixed_k1','fixed_k3','fixed_k5','direct_k3','q100','q200','meta11_k1','meta11_k5','other_meta11_k3'}
    names|={f'meta{s}_k3' for s in [11,29,47]}|{f'zero{s}' for s in [11,29,47]}
    names|={n+'_pp' for n in ['g0','fixed_k3','q100','q200','meta11_k3','meta29_k3','meta47_k3']}
    if not names.issubset(summary['complete_models']):raise ValueError('Required GEM configurations are incomplete')
    for name in summary['complete_models']:
        if name.startswith('meta_mean'):continue
        if {read(p)['id'] for p in (OUT/'evaluation'/name).glob('*.json')}!=expected_ids:raise ValueError('BEDLAM metric coverage differs')
    from motionttt.experiments.gem.external import jobs
    for track in ['known_chunks','known_full']:
        ids={r['id'] for r in jobs(track)}
        for name in ['g0','fixed','meta11','meta29','meta47']:
            if {read(p)['id'] for p in (OUT/'external_emdb/evaluation'/track/name).glob('*.json')}!=ids:
                raise ValueError('External metric coverage differs')
    g=['git','-c',f'safe.directory={ROOT}','-C',str(ROOT)]
    subprocess.run(g+['diff','--exit-code','HEAD','--'],check=True,stdout=subprocess.DEVNULL)
    write(OUT/'postflight_complete.json',dict(passed=True,seconds=time.monotonic()-start,
        source_commit=subprocess.check_output(g+['rev-parse','HEAD'],text=True).strip(),
        seal_sha256=sha(OUT/'protocol/seal.json'),checkpoints=3,updates_each=1024,
        input_conditions=len(expected),predictions=prediction_count,visual_reviews=review,videos=videos,
        summary_sha256=sha(OUT/'summary.json'),external_summary_sha256=sha(OUT/'external_emdb/summary.json'),
        complete_with_failures_retained=True,official_benchmark=False))
    print('Independent GEM postflight passed',prediction_count,'predictions',len(videos),'decoded videos')


if __name__=='__main__':main()
