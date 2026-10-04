"""Integration properties of full meta gradients, reset, resume and export."""
import dataclasses,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from motionttt.contracts import *
from motionttt.models.motion_refiner import MotionRefiner,AdapterConfig
from motionttt.backbones.external_mesh_provider import SyntheticMathProvider
from motionttt.training.loops import warmup_objective,meta_objective,TrainingConfig
from motionttt.training.checkpoint import save_checkpoint,load_checkpoint
from motionttt.inference.adaptation import adapt_episode,AdaptationConfig,static_prediction
from motionttt.inference.reconstruction import fuse_window_residuals
from motionttt.inference.output import save_prediction


def fixture(t=24,n=12,device="cpu"):
    time=torch.arange(t,dtype=torch.float64,device=device)/30
    x=torch.linspace(-0.6,0.6,n,device=device)
    p=torch.stack((x,0.3*torch.sin(x*4),torch.zeros_like(x)),-1)
    root=torch.stack((0.1*torch.sin(time.float()*8),0.05*torch.cos(time.float()*5),
                      5+0.1*torch.sin(time.float()*3)),-1)
    mesh=p[None]+root[:,None]
    K=mesh.new_tensor([[300,0,320],[0,300,240],[0,0,1]]).expand(t,3,3).clone()
    camera=torch.eye(4,device=device).expand(t,4,4).clone()
    projected=mesh@K.transpose(-1,-2)
    uv=projected[...,:2]/projected[...,2:]
    weights=torch.ones(n,device=device)/n
    visible=torch.ones(t,n,dtype=torch.bool,device=device)
    valid=torch.ones(t,dtype=torch.bool,device=device)
    obs=ObservationBundle("fixture","person","fixture_recording",uv,mesh.new_ones(t,n),visible,K,camera,
             mesh.new_tensor([640,480]).expand(t,2).clone(),time,
             torch.arange(t,device=device),valid,weights,metadata={"protocol":"synthetic_math",
             "coordinate_system":"first_camera","timestamp_source":"synthetic_30fps"})
    gtroot=torch.einsum("n,tnc->tc",weights,mesh)
    labels=MotionLabels(mesh,visible.clone(),gtroot,valid.clone())
    H=torch.zeros_like(visible);H[8:10]=True
    O=visible&~H
    V=torch.zeros_like(visible);V[3:5,:max(1,n//3)]=True;V&=O
    M=torch.zeros_like(visible);M[15:17,n//3:2*n//3]=True;M&=(O&~V)
    provider=SyntheticMathProvider(depth=5.)
    def task(mask):
        context=PermittedContext(torch.where(mask[...,None],uv,torch.zeros_like(uv)),
          torch.where(mask,obs.confidence,torch.zeros_like(obs.confidence)),mask,K,camera,
          obs.image_size,time,obs.frame_ids,valid,weights)
        proposal=provider.reconstruct(context)
        return MaskedTask(proposal,context,"fixture-"+str(int(mask.sum())),"synthetic_math")
    ep=Episode([RecoveryTask(task(O&~V&~M),M)],task(O&~V),task(O),
                RecoveryTargets.from_observations(obs),H,O,V,labels).validate()
    return obs,ep


class IntegrationProperties(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(11)
        self.obs,self.ep=fixture()
        self.model=MotionRefiner(AdapterConfig(num_vertices=12,width=16,temporal_layers=1,output_gate_init=.05))

    def test_complete_three_step_meta_gradients(self):
        loss,stats=meta_objective(self.ep,self.model,TrainingConfig(inner_steps=3,inner_lr=.5))
        loss.backward()
        for name in ("gate","value","out"):
            grad=getattr(self.model.fast,name).grad
            self.assertIsNotNone(grad);self.assertTrue(torch.isfinite(grad).all());self.assertGreater(float(grad.abs().sum()),0)
        self.assertGreater(float(self.model.encoder.input_layer.weight.grad.abs().sum()),0)

    def test_invalid_support_projection_uses_static_outer_with_finite_gradients(self):
        support=self.ep.support[0]
        root0=support.task.proposal.root0.clone();root0[2]=-1e10
        proposal=dataclasses.replace(support.task.proposal,root0=root0)
        task=dataclasses.replace(support.task,proposal=proposal)
        episode=dataclasses.replace(self.ep,support=[dataclasses.replace(support,task=task)])
        loss,stats=meta_objective(episode,self.model,TrainingConfig(inner_steps=3))
        static,_=warmup_objective(episode,self.model)
        torch.testing.assert_close(loss,static,atol=0,rtol=0)
        self.assertEqual(stats['inner/fallback'],1)
        self.assertEqual(stats['inner/completed_steps'],0)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None))
        self.assertGreater(float(self.model.encoder.input_layer.weight.grad.abs().sum()),0)

    def test_unrelated_meta_errors_remain_fatal(self):
        from unittest.mock import patch
        with patch('motionttt.training.loops.self_supervised_loss',side_effect=ValueError('Wrong camera contract')):
            with self.assertRaisesRegex(ValueError,'Wrong camera contract'):
                meta_objective(self.ep,self.model)

    def test_fallback_reset_and_parameter_flags(self):
        before={n:p.detach().clone() for n,p in self.model.named_parameters()}
        base=static_prediction(self.model,self.ep.final_task)
        config=AdaptationConfig(test_steps=3,improvement_threshold=1e6)
        result=adapt_episode(self.ep,self.model,config)
        self.assertTrue(result.fallback);self.assertEqual(result.selected_step,0)
        torch.testing.assert_close(result.prediction.mesh_world,base.mesh_world,atol=0,rtol=0)
        self.assertTrue(self.model.training)
        for name,p in self.model.named_parameters():
            self.assertTrue(p.requires_grad);torch.testing.assert_close(p,before[name],atol=0,rtol=0)

    def test_inference_does_not_touch_labels(self):
        class Poison:
            def __getattribute__(self,name):raise AssertionError("Inference read offline labels")
        a=adapt_episode(dataclasses.replace(self.ep,labels=None),self.model)
        b=adapt_episode(dataclasses.replace(self.ep,labels=Poison()),self.model)
        torch.testing.assert_close(a.prediction.mesh_world,b.prediction.mesh_world,atol=0,rtol=0)
        self.assertEqual(a.selected_step,b.selected_step)

    def test_exact_optimizer_resume(self):
        optimizer=torch.optim.AdamW(self.model.parameters(),lr=1e-3)
        def update(model,opt):
            opt.zero_grad();loss,_=warmup_objective(self.ep,model);loss.backward();opt.step()
        update(self.model,optimizer)
        with tempfile.TemporaryDirectory() as folder:
            checkpoint=Path(folder)/"checkpoint.pt"
            binding={"fixture":"unit"};save_checkpoint(checkpoint,self.model,optimizer,1,{},binding)
            update(self.model,optimizer)
            continued={n:p.detach().clone() for n,p in self.model.named_parameters()}
            restored=MotionRefiner(self.model.config)
            opt=torch.optim.AdamW(restored.parameters(),lr=1e-3)
            state=load_checkpoint(checkpoint,restored,opt,binding,restore_random_state=True)
            self.assertEqual(state["step"],1)
            update(restored,opt)
            for name,p in restored.named_parameters():torch.testing.assert_close(p,continued[name],atol=0,rtol=0)

    def test_overlap_fusion_integrates_once(self):
        base=self.ep.final_task.proposal
        windows=[]
        for start,stop in ((0,15),(10,24)):
            step=base.root_step[start:stop].clone();step[0]=0;step[1:]+=0.01
            centered=base.centered_mesh[start:stop].clone()
            root=base.root_world()[start]+step.cumsum(0)
            windows.append((start,stop,MotionPrediction(centered,step,root,centered+root[:,None])))
        fused=fuse_window_residuals(base,windows,self.obs.root_weights)
        expected=base.root_step.clone();expected[1:]+=0.01
        torch.testing.assert_close(fused.root_step,expected,atol=1e-7,rtol=0)
        torch.testing.assert_close(fused.root_world,base.root0+expected.cumsum(0),atol=1e-7,rtol=0)

    def test_padding_time_export(self):
        times=self.obs.timestamps.clone();times[-1]=float("nan")
        valid=self.obs.frame_valid.clone();valid[-1]=False
        visible=self.obs.reliable_visible.clone();visible[-1]=False
        obs=dataclasses.replace(self.obs,timestamps=times,frame_valid=valid,reliable_visible=visible).validate()
        pred=self.model(self.ep.final_task)
        with tempfile.TemporaryDirectory() as folder:
            target=save_prediction(folder,pred,obs)
            with np.load(target,allow_pickle=False) as data:
                self.assertTrue(np.isnan(data["timestamps"][-1]));self.assertFalse(data["frame_valid"][-1])

    def test_zero_confidence_is_missing_evidence_not_zero_pixel_ray(self):
        task=self.ep.final_task
        confidence=task.context.confidence.clone();confidence[:,0]=0
        original=dataclasses.replace(task,context=dataclasses.replace(task.context,confidence=confidence))
        uv=task.context.uv.clone()
        mask=task.context.allowed[:,0]
        uv[mask,0]=10000
        changed=dataclasses.replace(task,context=dataclasses.replace(task.context,uv=uv,confidence=confidence))
        torch.testing.assert_close(self.model(original).mesh_world,self.model(changed).mesh_world,atol=0,rtol=0)

    def test_visible_rays_use_declared_world_rotation(self):
        task=self.ep.final_task
        camera=task.context.T_camera_from_world.clone()
        camera[:,:3,:3]=camera.new_tensor([[0,0,1],[0,1,0],[-1,0,0]])
        uv=task.context.uv.clone();uv[0,1]=uv.new_tensor([320,240])
        changed=dataclasses.replace(task,context=dataclasses.replace(task.context,uv=uv,T_camera_from_world=camera))
        captured=[]
        hook=self.model.encoder.input_layer.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
        try:self.model(changed)
        finally:hook.remove()
        torch.testing.assert_close(captured[0][0,1,6:9],camera.new_tensor([-1,0,0]),atol=1e-7,rtol=0)

    def test_invalid_budget_configuration(self):
        for cfg in (TrainingConfig(inner_lr=float("nan")),AdaptationConfig(test_lr=float("inf")),
                    AdaptationConfig(improvement_threshold=float("nan"))):
            with self.assertRaises(ValueError):cfg.validate()

if __name__=="__main__":unittest.main()
