"""Nested support-count trajectories; the bound formal numerical core is unchanged."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import paper_eval_worker as base
from ttt_horizon_panel import read

def configs(case,stage="main"):
    assert case["dataset"]=="bedlam" and case["panel"]=="observed_development"
    result=[]
    for n,points in [(1,[0,3,12]),(4,[0,3])]:
        for seed in [None,11,29,47]:
            kind="fixed" if seed is None else "meta"
            tag="fixed" if seed is None else f"meta_s{seed}"
            row=dict(id=f"{tag}_n{n}_nested",method=kind,basis_type=kind,train_seed=seed,
                     N=n,milestones=points,loss_mode="similarity",variant="default",
                     reference_group="fixed_n2_default",reference_N=2,reference_K=3,
                     nested_support_order=True,support_evaluation_budget=12,
                     extension_sha256=base.io.sha(__file__))
            if n==4:
                prep=base.OUT/"data/supports/prepared"/case["backbone"]/case["name"]/"receipt.json"
                if prep.exists():
                    receipt=read(prep)
                    if receipt.get("original_first2_bitwise_verified") and receipt.get("final_input_bitwise_verified"):
                        row.update(prepared_receipt=str(prep),prepared_receipt_sha256=base.io.sha(prep))
                    else:row["preparation_status"]=receipt.get("status","unavailable")
                else:raise FileNotFoundError(f"Support preparation was not closed: {prep}")
            result.append(row)
    return result

if __name__=="__main__":
    base.configs=configs
    base.main()
