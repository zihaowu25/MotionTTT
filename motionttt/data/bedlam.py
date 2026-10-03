"""BEDLAM RGB/camera preparation without inventing missing body-motion labels."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from motionttt.data.diagnostics import sha256_file

def comments(text):
    return dict(item.split("=",1) for item in text.split(";") if "=" in item)

def scene_groups(path):
    groups={};active=None
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["Type"]=="Group":
                meta=comments(row["Comment"])
                active={"group_metadata":row, "sequence":meta["sequence_name"],
                        "declared_frames":int(meta["frames"]), "bodies":[]}
                groups[active["sequence"]]=active
            elif row["Type"]=="Body" and active is not None:
                active["bodies"].append(row)
    return groups

def prepare_bedlam_videos(paths, length=120):
    dataset=paths.dataset("BEDLAM")
    raw=dataset/"raw"
    seq_tables=sorted((raw/"scene_metadata").rglob("be_seq.csv"))
    if len(seq_tables)!=1:raise ValueError("Expected one pilot rendering batch")
    groups=scene_groups(seq_tables[0])
    for relative in ["processed/camera","processed/scene","manifests"]:
        (dataset/relative).mkdir(parents=True,exist_ok=True)
    records=[];clips=[];thumbnails=[]
    for video in sorted((raw/"videos").rglob("*.mp4")):
        sequence=video.stem
        source=next((raw/"scene_metadata").rglob(sequence+"_camera.csv"))
        with source.open() as stream:camera_rows=list(csv.DictReader(stream))
        group=groups[sequence]
        cap=cv2.VideoCapture(str(video))
        fps=cap.get(cv2.CAP_PROP_FPS)
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count=0;pts=[];thumbnail=None
        while True:
            ok,frame=cap.read()
            if not ok:break
            pts.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
            if count==30:thumbnail=frame.copy()
            count+=1
        cap.release()
        frame_ids=np.array([int(row["name"].rsplit("_",1)[1].split(".")[0]) for row in camera_rows])
        assert count==len(camera_rows)==group["declared_frames"]
        assert np.array_equal(frame_ids,np.arange(count))
        assert np.all(np.diff(pts)>0) and abs(fps-30)<1e-6
        max_time_error=float(np.max(np.abs(np.asarray(pts)-frame_ids/fps)))
        assert max_time_error<1e-4
        lens=np.array([[float(row[x]) for x in ["focal_length","sensor_width","sensor_height","hfov"]] for row in camera_rows])
        K=np.zeros((count,3,3),dtype=np.float64)
        K[:,0,0]=lens[:,0]/lens[:,1]*width
        K[:,1,1]=lens[:,0]/lens[:,2]*height
        K[:,0,2]=width/2;K[:,1,2]=height/2;K[:,2,2]=1
        fov_fx=width/(2*np.tan(np.deg2rad(lens[:,3])/2))
        fov_relative_error=float(np.max(np.abs(K[:,0,0]-fov_fx)/fov_fx))
        assert fov_relative_error<1e-3
        raw_location=np.array([[float(row[k]) for k in ["x","y","z"]] for row in camera_rows])
        raw_rotation=np.array([[float(row[k]) for k in ["yaw","pitch","roll"]] for row in camera_rows])
        camera_path=dataset/"processed/camera"/(sequence+".npz")
        np.savez_compressed(camera_path,K=K,timestamps=np.asarray(pts),frame_ids=frame_ids,
                            image_size=np.tile([width,height],(count,1)),
                            camera_location_unreal_cm=raw_location,
                            camera_yaw_pitch_roll_deg=raw_rotation)
        scene_path=dataset/"processed/scene"/(sequence+".json")
        scene_path.write_text(json.dumps(group,indent=2))
        record={"sequence":sequence,"source_rendering_batch":seq_tables[0].parent.name,
                "video":str(video),"video_sha256":sha256_file(video),
                "camera":str(camera_path),"camera_sha256":sha256_file(camera_path),
                "scene":str(scene_path),"frames":count,"fps":fps,"image_size":[width,height],
                "body_instances":len(group["bodies"]),"max_pts_error_seconds":max_time_error,
                "intrinsic_fov_relative_error":fov_relative_error,
                "camera_convention":"Unreal raw cm/degrees; extrinsic conversion pending",
                "has_body_motion_parameters":False,"training_ready":False,"split":"diagnostic_only"}
        records.append(record)
        if count>=length:
            clips.append({**record,"clip_id":sequence+"-f000000","start_frame":0,"stop_frame":length,
                          "clip_length":length,"padding":False})
        if thumbnail is not None and len(thumbnails)<6:
            image=cv2.resize(thumbnail,(426,240))
            cv2.putText(image,sequence,(8,24),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1)
            thumbnails.append(image)
    if len(records)!=20:raise ValueError("Expected 20 extracted pilot videos")
    (dataset/"manifests/sequences.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    (dataset/"manifests/clips.jsonl").write_text("".join(json.dumps(r)+"\n" for r in clips))
    if len(thumbnails)==6:
        cv2.imwrite(str(paths.asset("previews/bedlam_pilot.png")),
                    np.concatenate([np.concatenate(thumbnails[:3],axis=1),np.concatenate(thumbnails[3:],axis=1)],axis=0))
    report={"videos_checked":len(records),"frames_decoded":sum(r["frames"] for r in records),
            "clips_120_frames":len(clips),"short_sequences_kept":sum(r["frames"]<length for r in records),
            "fps":30,"resolution":[1280,720],"camera_frame_alignment_passed":True,
            "max_pts_error_seconds":max(r["max_pts_error_seconds"] for r in records),
            "max_intrinsic_fov_relative_error":max(r["intrinsic_fov_relative_error"] for r in records),
            "body_instances":sum(r["body_instances"] for r in records),
            "camera_extrinsic_conversion_verified":False,"rgb_to_body_projection_verified":False,
            "body_motion_parameters_ready":False,"training_ready":False,
            "sequence_manifest":str(dataset/"manifests/sequences.jsonl"),
            "clip_manifest":str(dataset/"manifests/clips.jsonl")}
    paths.asset("diagnostics/bedlam_data_checks.json").write_text(json.dumps(report,indent=2))
    return report
