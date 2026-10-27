"""Package exact-camera RGB overlay media without copying inference assets."""
import argparse,csv,json,shutil,subprocess,time
from pathlib import Path
from package_motion_demos import read,sha,write,metric

ROOT=Path(__file__).resolve().parents[1]
STEPS=[0,3,5,10,20]

def probe(path,frames):
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,codec_name,width,height,duration','-of','json',str(path)],text=True))['streams'][0]
    assert info['codec_name']=='h264' and int(info['nb_read_frames'])==frames
    subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(path),'-f','null','-'],stdout=subprocess.DEVNULL,check=True)
    return info

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['duomo','genmo'],required=True)
    ap.add_argument('--run',default='20261027_overlay_s11_k03_k05_k10_k20');a=ap.parse_args()
    base=ROOT.parent/'assets/test/motionTTT'/a.backbone;dest=base/a.run
    cases=sorted(p for p in dest.glob('0[1-5]_*') if p.is_dir());assert len(cases)==5
    files={};rows=[];checks={};comparisons=[];total_frames=0
    def include(p): files[str(p.relative_to(dest))]=sha(p)
    for case in cases:
        overlay=read(case/'overlay_manifest.json');assert overlay['complete'] and overlay['decoded_all_frames']
        for name,h in overlay['files'].items():
            p=case/name;assert sha(p)==h;include(p)
        include(case/'overlay_manifest.json')
        custom=case.name.startswith('05_')
        source=case/'stitched' if custom else base/'20261027_meta_s11_k03_k05_k10_k20'/case.name
        # Small source records remain inspectable; meshes and RGB caches stay on server.
        prov=case/'provenance';prov.mkdir(exist_ok=True)
        for name in ['receipt.json','metrics.json','case.json']:
            p=source/name
            if p.exists():shutil.copy2(p,prov/name);include(prov/name)
        m=read(source/'metrics.json');values=m.get('by_step',{})
        movies=[case/n for n in overlay['files'] if n.endswith('.mp4')];assert len(movies)==6
        comp=next(p for p in movies if '__COMPARE_' in p.name);comparisons.append(comp)
        n=overlay['binding']['frames'];total_frames+=n
        checks[case.name]=dict(frames=n,fps=overlay['binding']['fps'],video_count=6,overlay_manifest_sha256=sha(case/'overlay_manifest.json'),prediction_sha256=overlay['binding']['prediction_sha256'],no_3d_gt=custom)
        for k in STEPS:
            q=values.get(f'{k:02d}',{});b=values.get('00',{})
            key='PVE_H_Full_mm' if case.name.startswith(('01_','02_')) else 'MVE_mm'
            value=metric(q,key);initial=metric(b,key)
            movie=next(p for p in movies if ('__k00_BASELINE__' if k==0 else f'__k{k:02d}_TTT__') in p.name)
            rows.append(dict(Backbone=a.backbone,Case=case.name,Updates=k,Metric='NA' if custom else key,Value_mm='NA' if value is None else value,Gain_vs_Baseline_mm='NA' if value is None else initial-value,
                PVE_H_Full_mm=metric(q,'PVE_H_Full_mm') if not custom else 'NA',PVE_Clear_Full_mm=metric(q,'PVE_C_Full_mm') if not custom else 'NA',PVE_All_Full_mm=metric(q,'PVE_All_Full_mm') if not custom else 'NA',MVE_mm=q.get('MVE_mm','NA'),
                Video=str(movie.relative_to(dest)),Comparison=str(comp.relative_to(dest)),Protocol='User video; assumed camera; independent 120-frame contexts; no 3D GT' if custom else overlay['binding']['descriptor'].get('source','observed demonstration')))
    index=dest/'00_results_and_video_index.csv'
    with index.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    include(index)
    scratch=ROOT/'assets/runs/qualitative_overlay_v1'/f'package_{a.backbone}';scratch.mkdir(parents=True,exist_ok=True)
    normalized=[]
    for i,p in enumerate(comparisons):
        out=scratch/f'{i:02d}_1920x1280.mp4';normalized.append(out)
        subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-threads','2','-i',str(p),'-an','-vf','scale=1920:1280:force_original_aspect_ratio=decrease,pad=1920:1280:(ow-iw)/2:(oh-ih)/2:color=0x101824,setsar=1,fps=30','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
    concat=scratch/'concat.txt';concat.write_text(''.join("file '"+str(p)+"'\n" for p in normalized))
    overview=dest/f'00_{a.backbone.upper()}__ALL_5_SCENES__RGB_OVERLAY_COMPARE.mp4';temp=overview.with_suffix('.partial.mp4')
    subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-f','concat','-safe','0','-i',str(concat),'-c','copy','-movflags','+faststart',str(temp)],check=True)
    info=probe(temp,total_frames);temp.replace(overview);include(overview)
    notes=dest/'00_查看说明.txt'
    notes.write_text('新版：白膜直接叠加原始RGB。优先打开00总览或各案例含COMPARE的视频。\n六宫格：第一行=原视频、冻结baseline、K3；第二行=K5、K10、K20。另有五个单独叠加视频用于放大查看。\n01/02为BEDLAM人工RGB遮挡，03/04为EMDB自然场景；指标为片段平均值。Hidden PVE与自然视频全身MVE不可混称。Gain正值表示误差下降，负值表示退化。\n05_user_test为Downloads/test.mp4的全部650帧，包含多个前景人物切换和全黑尾帧。每120帧上下文独立清零W；最后上下文530:650，仅输出600:650，未重复帧；未平滑窗口接缝。\n用户视频无3D GT，准确度均为NA。相机未知，使用f=max(W,H)、图像中心主点及单位外参；不能据其叠加外观宣称三维精度提升，较大投影偏移需结合相机与冻结根定位解释。\n所有K使用相同冻结根轨迹和相机，不进行逐方法位置/尺度拟合。白膜为诊断性x-ray叠加，不使用场景深度遮挡，因此人体可能显示在真实物品前。\n本版本仅展示seed11；20步为更新预算扩展，步数增加不保证收益。原始预测、支持任务和完整运行记录保留在服务器，未复制数据集或骨干。\n',encoding='utf-8');include(notes)
    provenance=dest/'provenance';provenance.mkdir(exist_ok=True)
    audit_root=ROOT/'assets/runs/qualitative_overlay_v1'
    extra=[audit_root/'visual_review.json']
    if a.backbone=='duomo':
        prep=ROOT/'assets/preparation/user_video_20261027_test_duomo_support_v3'
        extra += [prep/'coordinate_audit.json',prep/'user_duomo_acceptance.json']
    for p in extra:
        if p.exists():
            out=provenance/p.name;shutil.copy2(p,out);include(out)
    srcs=[ROOT/'scripts/render_motion_overlay.py',ROOT/'scripts/motion_overlay_raster.cpp',ROOT/'scripts/stitch_user_motion.py',Path(__file__)]
    srcs+=list((ROOT/'assets/runs/qualitative_overlay_v1').glob('renderer_*.py'))
    for p in srcs:
        out=provenance/p.name;shutil.copy2(p,out);include(out)
    manifest=dict(complete=True,backbone=a.backbone,run=a.run,files=files,cases=checks,video_count=31,overview=overview.name,overview_probe=info,all_case_videos_fully_decoded=True,all_declared_steps_retained=True,source_video_not_used_as_3d_labels=True,pose_edits=False,per_method_camera_fitting=False,created=time.time())
    write(dest/'00_overlay_package_manifest.json',manifest)
    write(scratch/'acceptance.json',dict(complete=True,manifest_sha256=sha(dest/'00_overlay_package_manifest.json'),videos=31,total_bytes=sum((dest/p).stat().st_size for p in files),local_sync_complete=False))
    for p in normalized:p.unlink()
    print('OVERLAY_PACKAGE_READY',a.backbone,len(files),total_frames,flush=True)

if __name__=='__main__':main()
