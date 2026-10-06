"""Engineering checks: isolation, actual second-order graph, converter and resume."""
from pathlib import Path
import sys,json,time,dataclasses
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
import motionttt.expansion.common as common
from motionttt.expansion.common import OUT,load_plan,adapter,original_inputs,write,sha256_file,digest
from motionttt.expansion.update import run
from motionttt.ttt.engine import final_training_prediction
from motionttt.backbones.body_export import BodyExporter
import motionttt.data.clip_dataset as labels

def forbidden(*args,**kwargs):raise AssertionError('Body label loader entered prediction')
labels.load_motion_labels=forbidden
p=load_plan();row=next(r for r in p['development'] if r['status']=='ready');ep,cache=original_inputs(row);a=adapter('ffn')
result={'condition':row['job']['id'],'labels_read':False,'label_loader_monkeypatched_to_fail':True,'complete':False}
frozen={k:v.detach().clone() for k,v in a.provider.model.ws_model.named_parameters()}
a.bases=[torch.nn.Parameter(b.clone()) for b in a.bases];a.basis=a.bases[0]
start=time.perf_counter();outs,weight,meta=run(a,cache,ep,steps=3,meta=True,save_steps=())
assert meta['status']=='complete';pred=final_training_prediction(a,cache['final'],weight);outer=pred.centered_mesh.square().mean();outer.backward()
assert all(b.grad is not None and torch.isfinite(b.grad).all() and b.grad.norm()>0 for b in a.bases)
result['full_three_step_second_order_backward']={'basis_gradient_norms':[float(b.grad.norm()) for b in a.bases],'seconds':time.perf_counter()-start}
assert all(torch.equal(v,frozen[k]) for k,v in a.provider.model.ws_model.named_parameters());result['frozen_backbone_unchanged']=True
assert torch.count_nonzero(a.initial_weight())==0;assert a.weight is None;result['per_video_reset']=True
assert torch.equal(outs[3].root_world,outs[0].root_world);result['root_exact']=True
exporter=BodyExporter(a.provider.upstream_root,ROOT/'assets');body=exporter.convert(outs[3].mesh_world.detach());assert body['vertices_world'].shape==(len(ep.targets.frame_ids),10475,3);assert all(torch.isfinite(v).all() for k,v in body.items() if torch.is_floating_point(v));result['full_body_conversion']={'vertices_shape':list(body['vertices_world'].shape),'provenance':exporter.provenance}
# Resume checks use a private debug fixture, not a fabricated experiment case.
fixture=OUT/'debug/resume_fixture';fixture.mkdir(parents=True,exist_ok=True);blob=fixture/'motion.npz';blob.write_bytes(b'engineering fixture, never evaluation')
config={'fixture':'original'};write(fixture/'receipt.json',{'complete':True,'configuration_sha256':digest(config),'plan_sha256':sha256_file(OUT/'plan.json'),'prediction_sha256':sha256_file(blob)})
original=common.result_path;common.result_path=lambda row,variant:fixture
try:
 assert common.completed(row,'fixture',config)
 try:common.completed(row,'fixture',{'fixture':'changed'})
 except AssertionError:result['changed_config_resume_rejected']=True
 else:raise AssertionError('Changed config incorrectly reused')
finally:common.result_path=original
result.update(complete=True,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,actual_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,actual_cudnn_tf32=torch.backends.cudnn.allow_tf32)
write(OUT/'debug/e0_lifecycle_meta_conversion.json',result);a.close();print(json.dumps(result,indent=2),flush=True)
