"""Offline evaluation only; labels are loaded after reconstruction has finished."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from motionttt.paths import ProjectPaths
from motionttt.runtime import resolve_path
from motionttt.data.clip_dataset import ClipDataset
from motionttt.inference.output import load_prediction
from motionttt.evaluation.metrics import evaluate_prediction


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--paths");p.add_argument("--manifest",required=True)
    p.add_argument("--clip-id",required=True);p.add_argument("--prediction",required=True);p.add_argument("--output",required=True)
    p.add_argument("--debug",action="store_true");a=p.parse_args()
    paths=ProjectPaths.load(a.paths)
    dataset=ClipDataset(resolve_path(a.manifest,paths),load_labels=True,allow_diagnostic=a.debug)
    indices=[i for i,row in enumerate(dataset.rows) if row["clip_id"]==a.clip_id]
    if len(indices)!=1:raise ValueError("Clip identity must resolve uniquely")
    obs,labels,row=dataset[indices[0]]
    if labels is None:raise ValueError("Evaluation requires verified separate 3D labels")
    prediction_path=resolve_path(a.prediction,paths)
    import numpy as np,torch
    with np.load(prediction_path,allow_pickle=False) as data:
        if not np.array_equal(data["frame_ids"],obs.frame_ids.numpy()):raise ValueError("Prediction/label frame ids differ")
        if not np.allclose(data["timestamps"],obs.timestamps.numpy(),rtol=0,atol=1e-9,equal_nan=True):raise ValueError("Prediction/label times differ")
        visible=torch.from_numpy(data["observed_mask"].copy()).bool()
    pred=load_prediction(prediction_path)
    report=evaluate_prediction(pred,labels,obs,~visible & obs.frame_valid[:,None],visible)
    target=resolve_path(a.output,paths);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps({"clip_id":obs.clip_id,"diagnostic_only":row.get("diagnostic_only",False),"metrics":report},indent=2,allow_nan=False)+"\n")
    print(json.dumps(report))
if __name__=="__main__":main()
