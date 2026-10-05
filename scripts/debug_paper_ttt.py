"""Bridge immutable reference inputs and verify batched full-sampler semantics."""
from pathlib import Path
import sys,json,time,traceback
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from motionttt.workflow import provider_from_config
from motionttt.paths import ProjectPaths
from motionttt.backbones.diffusion_adapter import DiffusionAdapter
from motionttt.backbones.differentiable_ddim import differentiable_sample
from motionttt.data.episode_bank import load_episode_bank
from motionttt.runtime import sha256_file
from motionttt.ttt.sampling import sample_support
from motionttt.ttt.geometry import recovery_loss
from motionttt.ttt.engine import adapt,final_training_prediction
from prepare_paper_ttt import OUT,write

def main():
 torch.set_num_threads(2);torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
 import validate_geometry_confirmation as old
 old.binding(True)
 row=old.rows()[0];ep=load_episode_bank(row['path'],'cuda')[0];cache=old.load_cache(row)
 cfg=json.loads((ROOT/'assets/runs/formal_recovery_v1/configs/meta.json').read_text());a=DiffusionAdapter(provider_from_config(cfg,ProjectPaths.load(),torch.device('cuda')))
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 result={'labels_read':False,'original_source_binding_passed':True,'condition_id':row['job']['id'],'fp32':True};W=a.initial_weight();start=time.time()
 from diagnose_observation_geometry import geometry_loss
 loss1=geometry_loss(a,cache,ep,W,'similarity');g1=torch.autograd.grad(loss1,W)[0];result['reference_loss']=float(loss1);del loss1
 loss2,diag=recovery_loss(a,cache,ep,W,'similarity',1);g2=torch.autograd.grad(loss2,W)[0];result['new_single_loss']=float(loss2);result['bridge_gradient_max_abs']=float((g1-g2).abs().max());assert torch.allclose(g1,g2,atol=1e-7,rtol=1e-4)
 del loss2,g1,g2
 loss3,_=recovery_loss(a,cache,ep,W,'similarity',2);g3=torch.autograd.grad(loss3,W)[0];loss4,_=recovery_loss(a,cache,ep,W,'similarity',1);g4=torch.autograd.grad(loss4,W)[0]
 result['chunk_loss_abs']=abs(float(loss3)-float(loss4));result['chunk_gradient_max_abs']=float((g3-g4).abs().max());result['chunk_gradient_relative']=float((g3-g4).norm()/g4.norm());assert result['chunk_loss_abs']<1e-5 and result['chunk_gradient_relative']<2e-3
 del loss3,loss4,g3,g4
 with torch.enable_grad():
  serial=differentiable_sample(a,cache['support_0'],W);parallel=sample_support(a,[cache['support_0'],cache['support_1']],W)[0];result['batched_sample_max_abs']=float((serial-parallel).abs().max());assert result['batched_sample_max_abs']<1e-4
 del serial,parallel
 # A genuine three-inner-step second-order backward, no body GT is required
 # to verify graph connectivity: outer diagnostic is generated-mesh energy.
 a.basis=torch.nn.Parameter(a.basis.clone());fast,trace=adapt(a,cache,ep,meta=True);pred=final_training_prediction(a,cache['final'],fast);outer=pred.centered_mesh.square().mean();outer.backward();assert a.basis.grad is not None and torch.isfinite(a.basis.grad).all() and a.basis.grad.norm()>0
 result.update(actual_three_step_second_order_backward=True,projection_gradient_norm=float(a.basis.grad.norm()),seconds=time.time()-start,peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30,trace=trace,status='passed');write(OUT/'debug/bridge.json',result);print(json.dumps(result,indent=2),flush=True);a.close()

if __name__=='__main__':
 try:main()
 except BaseException as exc:
  write(OUT/'debug/error.json',{'error':str(exc),'traceback':traceback.format_exc()});raise
