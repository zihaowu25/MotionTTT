"""Check real released records and video decoding; no motion quality claims."""
import argparse, json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from motionttt.paths import ProjectPaths
from motionttt.data.diagnostics import load_observations, sha256_file

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--paths");args=parser.parse_args()
    paths=ProjectPaths.load(args.paths)
    manifest=paths.dataset("MotionTTT-diagnostics/released_rich/manifests/clips.jsonl")
    rows=[json.loads(line) for line in manifest.read_text().splitlines()]
    checks=[]
    for row in rows:
        obs=load_observations(row)
        with np.load(row["labels"],allow_pickle=False) as arrays:
            frame_match=np.array_equal(obs["frame_ids"],arrays["frame_ids"])
            assert frame_match
        assert obs["lo6d_mesh2d"].shape==(120,595,3)
        assert obs["features"].shape[0]==120
        assert np.all(np.diff(obs["frame_ids"])==1)
        assert sha256_file(row["observations"])==row["observation_sha256"]
        checks.append({"clip_id":row["clip_id"],"frame_match":frame_match,
                       "score_valid_points":int((obs["lo6d_mesh2d"][...,-1]>10).sum())})
    raw=paths.dataset("MotionTTT-diagnostics/demo/raw")
    raw.mkdir(parents=True,exist_ok=True)
    video=raw/"dance.mp4";source=paths.external_backbone_root/"data/dance.mp4"
    if not video.exists():shutil.copy2(source,video)
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS)
    count=0;pts=[];preview=None
    while True:
        ok,frame=cap.read()
        if not ok:break
        if preview is None:preview=frame.copy()
        pts.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
        count+=1
    cap.release()
    assert count>120 and fps>0
    assert np.all(np.diff(pts)>0)
    preview_path=paths.asset("previews/demo_decode.png")
    cv2.imwrite(str(preview_path),preview)
    report={"released_clips_checked":len(checks),"source_groups":len({x["source_group"] for x in rows}),
            "checks":checks,"demo_video":{"path":str(video),"sha256":sha256_file(video),
             "frames_decoded":count,"fps_from_decoder":fps,"pts_strictly_increasing":True},
            "rgb_to_3d_alignment_checked":False,"training_ready":False}
    paths.asset("diagnostics/data_checks.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="checks"},indent=2))
if __name__=="__main__":main()
