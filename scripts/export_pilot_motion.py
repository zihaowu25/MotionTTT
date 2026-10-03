"""Export diagnostic mesh proposals and inspect their root integration."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from motionttt.paths import ProjectPaths
from motionttt.data.diagnostics import sha256_file,load_observations
from motionttt.data.proposals import MotionProposal

def main():
    paths=ProjectPaths.load()
    report=json.loads(paths.asset("diagnostics/gpu_smoke.json").read_text())
    rows=[json.loads(s) for s in paths.dataset("MotionTTT-diagnostics/released_rich/manifests/clips.jsonl").read_text().splitlines()]
    row=next(x for x in rows if x["clip_id"]==report["clip"])
    observations=load_observations(row)
    regressor_path=paths.external_backbone_root/"src/assets/lod6_to_joints.pt"
    regressor=torch.load(regressor_path,map_location="cpu",weights_only=True).to_dense().numpy()
    root_index=12
    out=paths.asset("runs/pilot_vt4_20261003/motion")
    out.mkdir(parents=True,exist_ok=True)
    exports=[];meshes=[]
    for run in report["runs"]:
        with np.load(run["proposal"],allow_pickle=False) as data:
            mesh=data["pred_lod6_world"].copy()
            visible_frame=data["valid_frame"].astype(bool)
        proposal=MotionProposal.from_world_mesh(mesh,regressor[root_index])
        error=float(np.max(np.abs(proposal.mesh_world()-mesh)))
        assert error<1e-5
        target=out/(run["condition"]+".npz")
        observed=observations["lo6d_mesh2d"][...,-1]>10
        if run["condition"]=="frame_dropout":observed[48:64]=False
        np.savez_compressed(target,mesh_world=mesh,centered_mesh=proposal.centered_mesh,
              root_step=proposal.root_step,root0=proposal.root0,root_world=proposal.root_world(),
              frame_ids=observations["frame_ids"],frame_valid=observations["frame_valid"],
              observed_mask=observed,upstream_visible_frame=visible_frame)
        meta={"clip_id":report["clip"],"condition":run["condition"],
              "coordinate_system":"first-camera-relative world","units":"meters",
              "root_joint_index":root_index,"root_regressor_sha256":sha256_file(regressor_path),
              "source_proposal":run["proposal"],"source_proposal_sha256":sha256_file(run["proposal"]),
              "motion_sha256":sha256_file(target),"timestamps_verified":False,
              "fps":None,"root_step_units":"meters per adjacent frame; do not multiply by dt",
              "integration_max_error_m":error,"input_protocol":report["protocol"]}
        target.with_suffix(".json").write_text(json.dumps(meta,indent=2))
        exports.append({"condition":run["condition"],"motion":str(target),
                        "integration_max_error_m":error})
        meshes.append(mesh)
    fig,axes=plt.subplots(2,3,figsize=(11,7),subplot_kw={"projection":"3d"})
    display_meshes=[m[..., [0,2,1]]*np.array([1,1,-1]) for m in meshes]
    all_mesh=np.concatenate(display_meshes);lower=all_mesh.min(axis=(0,1));upper=all_mesh.max(axis=(0,1))
    center=(lower+upper)/2;radius=float((upper-lower).max()/2)*1.1
    for r,mesh in enumerate(display_meshes):
        for c,index in enumerate([32,56,80]):
            ax=axes[r,c];points=mesh[index]
            ax.scatter(points[:,0],points[:,1],points[:,2],s=2)
            ax.set_xlim(center[0]-radius,center[0]+radius)
            ax.set_ylim(center[1]-radius,center[1]+radius)
            ax.set_zlim(center[2]-radius,center[2]+radius)
            ax.set_box_aspect((1,1,1));ax.view_init(15,-70)
            ax.set_title(report["runs"][r]["condition"]+f" / frame {index}")
            ax.set_xlabel("X_cam0 (m)");ax.set_ylabel("Z_cam0 (m)");ax.set_zlabel("-Y_cam0 (m)")
    fig.suptitle("Released-feature diagnostic / display (X, Z, -Y), not gravity alignment")
    fig.tight_layout()
    figure=paths.asset("previews/released_motion_check.png")
    fig.savefig(figure,dpi=150,bbox_inches="tight",pad_inches=0.2);plt.close(fig)
    result={"exports":exports,"preview":str(figure),
            "root_definition":"external lod6 joint regressor row 12",
            "mesh_to_motion_contract_passed":True}
    paths.asset("diagnostics/motion_export.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
