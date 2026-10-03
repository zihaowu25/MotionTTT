"""Mathematical and gradient gates for motion refinement and fixed targets."""
from __future__ import annotations
import unittest
from dataclasses import replace
import torch
from motionttt.contracts import PermittedContext, MaskedTask, MotionProposal, MotionLabels, MotionPrediction, RecoveryTargets
from motionttt.models import AdapterConfig, MotionRefiner, FastWeightMLP, clone_fast_weights, functional_update, fast_forward
from motionttt.losses import InvalidRecoveryTask, RecoveryLossConfig, SupervisionConfig, self_supervised_loss, supervised_motion_loss, query_3d_loss
from motionttt.losses.observation_recovery import project_world


def fixture(t=6, n=6):
    dtype=torch.float64
    generator=torch.Generator().manual_seed(19)
    mesh=torch.randn(t,n,3,dtype=dtype,generator=generator)*0.07
    mesh[...,2]+=3.0
    mesh[:,:,0]+=torch.arange(t,dtype=dtype)[:,None]*0.01
    root_weights=torch.ones(n,dtype=dtype)/n
    proposal=MotionProposal.from_world_mesh(mesh,root_weights)
    k=torch.tensor([[800.,0,320],[0,800.,240],[0,0,1]],dtype=dtype).repeat(t,1,1)
    camera=torch.eye(4,dtype=dtype).repeat(t,1,1)
    uv=(mesh[...,:2]/mesh[...,2:])*800+torch.tensor([320.,240.],dtype=dtype)
    times=torch.arange(t,dtype=dtype)/30
    ids=torch.arange(t,dtype=torch.int64)
    valid=torch.ones(t,dtype=torch.bool)
    confidence=torch.ones(t,n,dtype=dtype)
    size=torch.tensor([640.,480.],dtype=dtype).repeat(t,1)
    targets=RecoveryTargets(uv,confidence,k,camera,size,times,ids,valid)
    A=torch.ones(t,n,dtype=torch.bool)
    M=torch.zeros_like(A);M[2:4,:2]=True
    allowed=A&~M
    context=PermittedContext(torch.where(allowed[...,None],uv,torch.zeros_like(uv)),
                             confidence*allowed,allowed,k,camera,size,times,ids,valid,root_weights)
    task=MaskedTask(proposal,context,"test-key","synthetic_diagnostic")
    roots=proposal.root_world()
    labels=MotionLabels(mesh,torch.ones_like(A),roots,valid)
    return task,targets,labels,A,M


class AdapterLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(1)

    def test_independent_fast_state_and_functional_update(self):
        mlp=FastWeightMLP(8).double()
        w0=mlp.initial_fast_weights();a=clone_fast_weights(w0);b=clone_fast_weights(w0)
        self.assertNotEqual(a["out"].data_ptr(),b["out"].data_ptr())
        original={k:v.detach().clone() for k,v in w0.items()}
        h=torch.randn(5,8,dtype=torch.float64)
        loss=mlp(h,a).square().mean()
        gradients=torch.autograd.grad(loss,tuple(a.values()),retain_graph=True)
        self.assertTrue(all(float(g.abs().sum())>0 for g in gradients))
        updated=functional_update(loss,a,.01)
        self.assertTrue(all(v.is_leaf and v.requires_grad for v in updated.values()))
        self.assertTrue(all(torch.equal(original[k],w0[k]) for k in w0))
        self.assertTrue(any(not torch.equal(updated[k],a[k]) for k in a))

    def test_refinement_root_bounds_and_integration(self):
        task,*_=fixture()
        model=MotionRefiner(AdapterConfig(num_vertices=6,width=12,temporal_layers=2)).double()
        pred=model(task)
        delta=pred.centered_mesh-task.proposal.centered_mesh
        centered=torch.einsum("n,tnc->tc",task.context.root_weights,delta)
        self.assertLess(float(centered.abs().max()),1e-12)
        self.assertLessEqual(float(delta.abs().max()),model.config.pose_bound+1e-12)
        self.assertLessEqual(float((pred.root_step-task.proposal.root_step).abs().max()),model.config.step_bound+1e-12)
        self.assertTrue(torch.equal(pred.root_step[0],torch.zeros(3,dtype=torch.float64)))
        self.assertTrue(torch.allclose(pred.root_world,task.proposal.root0+pred.root_step.cumsum(0)))
        self.assertTrue(torch.allclose(pred.mesh_world,pred.centered_mesh+pred.root_world[:,None,:]))
        self.assertTrue(torch.equal(pred.root_world[0],task.proposal.root0))

    def test_projection_direction_and_pixels(self):
        _,targets,labels,*_=fixture()
        uv,depth,valid=project_world(labels.mesh_world,targets)
        self.assertTrue(valid.all())
        self.assertTrue(torch.allclose(uv,targets.uv,atol=1e-10))
        shifted=targets.T_camera_from_world.clone();shifted[:,0,3]=0.2
        shifted_targets=replace(targets,T_camera_from_world=shifted)
        shifted_uv,_,_=project_world(labels.mesh_world,shifted_targets)
        expected=targets.uv[...,0]+800*0.2/depth
        self.assertTrue(torch.allclose(shifted_uv[...,0],expected,atol=1e-10))

    def test_mask_empty_and_bad_depth_rejected(self):
        task,targets,_,A,M=fixture()
        model=MotionRefiner(AdapterConfig(num_vertices=6,width=8,temporal_layers=1)).double()
        w=model.initial_fast_weights();pred=model(task,w)
        with self.assertRaises(InvalidRecoveryTask):
            self_supervised_loss(pred,targets,A,torch.zeros_like(M),w,w)
        broken=pred.mesh_world.clone();broken[2,0,2]=-1
        with self.assertRaises(InvalidRecoveryTask):
            self_supervised_loss(replace(pred,mesh_world=broken),targets,A,M,w,w)

    def test_nan_padding_is_safe_for_loss_and_gradient(self):
        task,targets,labels,A,M=fixture()
        world=labels.mesh_world.detach().clone();world[-1]=float("nan");world.requires_grad_(True)
        valid=targets.frame_valid.clone();valid[-1]=False
        uv=targets.uv.clone();uv[-1]=float("nan")
        timestamps=targets.timestamps.clone();timestamps[-1]=float("nan")
        targets=replace(targets,uv=uv,timestamps=timestamps,frame_valid=valid)
        A=A.clone();A[-1]=False
        p=MotionPrediction(task.proposal.centered_mesh,task.proposal.root_step,task.proposal.root_world(),world)
        w=FastWeightMLP(4).double().initial_fast_weights()
        loss=self_supervised_loss(p,targets,A,M,w,w)
        loss.total.backward()
        self.assertTrue(torch.isfinite(loss.total))
        self.assertTrue(torch.isfinite(world.grad).all())
        self.assertTrue(torch.equal(world.grad[-1],torch.zeros_like(world.grad[-1])))

    def test_actual_dt_and_gap_rules(self):
        task,targets,labels,A,M=fixture(t=3,n=1)
        # fixture's M becomes frame2 only; use the middle frame explicitly.
        M=torch.zeros_like(A);M[1]=True
        targets=replace(targets,timestamps=torch.tensor([0.,.1,.3],dtype=torch.float64))
        world=labels.mesh_world.clone()
        # Offset projection by normalized dx=0.01 at frame1 exactly.
        world[1,0,0]+=0.01*640*world[1,0,2]/800
        pred=MotionPrediction(task.proposal.centered_mesh,task.proposal.root_step,task.proposal.root_world(),world)
        w=FastWeightMLP(4).double().initial_fast_weights()
        config=RecoveryLossConfig(motion_weight=1,keep_weight=0,trust_weight=0,robust_epsilon=.001)
        loss=self_supervised_loss(pred,targets,A,M,w,w,config)
        expected=((torch.sqrt(torch.tensor(.1**2+.001**2))- .001)+(torch.sqrt(torch.tensor(.05**2+.001**2))- .001))/2
        self.assertAlmostEqual(float(loss.terms["motion"]),float(expected),places=7)
        gaps=replace(targets,frame_ids=torch.tensor([0,2,4]))
        gap_loss=self_supervised_loss(pred,gaps,A,M,w,w,config)
        self.assertEqual(gap_loss.counts["motion"],0)
        self.assertEqual(float(gap_loss.terms["motion"]),0.)

    def test_supervision_groups_are_independently_normalized(self):
        task,targets,labels,A,M=fixture()
        delta=torch.zeros_like(labels.mesh_world);delta[...,0]=.02
        pred=MotionPrediction(task.proposal.centered_mesh+delta,task.proposal.root_step,task.proposal.root_world(),labels.mesh_world+delta)
        hidden=torch.zeros_like(A);hidden[0,0]=True;visible=~hidden
        config=SupervisionConfig(centered_mesh_weight=0,world_mesh_weight=1,root_weight=0,step_weight=0)
        loss=supervised_motion_loss(pred,labels,hidden,visible,targets,config)
        expected=2*((.02**2+config.robust_epsilon**2)**.5-config.robust_epsilon)
        self.assertAlmostEqual(float(loss.total),expected,places=10)
        self.assertEqual(loss.counts["hidden_world_mesh"],1)
        query=query_3d_loss(pred,labels,hidden,config)
        self.assertAlmostEqual(float(query.total),expected/2,places=10)

    def test_full_second_order_meta_chain(self):
        task,targets,labels,A,M=fixture()
        model=MotionRefiner(AdapterConfig(num_vertices=6,width=8,temporal_layers=1)).double()
        w0=model.initial_fast_weights();w=clone_fast_weights(w0)
        for _ in range(3):
            inner=self_supervised_loss(model(task,w),targets,A,M,w,w0).total
            w=functional_update(inner,w,.03,create_graph=True)
        final=model(task,w)
        outer=supervised_motion_loss(final,labels,~A,A,targets).total
        outer.backward()
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
        self.assertTrue(all(float(getattr(model.fast,k).grad.abs().sum())>0 for k in ("gate","value","out")))
        self.assertTrue(any(float(p.grad.abs().sum())>0 for p in model.encoder.parameters()))

    def test_zero_inner_gradient_keeps_finite_second_order_update(self):
        mlp=FastWeightMLP(4).double()
        w=mlp.initial_fast_weights()
        h=torch.randn(3,4,dtype=torch.float64)
        inner=mlp(h,w).square().sum()*0
        updated=functional_update(inner,w,.01,create_graph=True,grad_clip=1.)
        outer=mlp(h,updated).square().mean()
        outer.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in mlp.parameters()))

    def test_disabled_image_features_do_not_enter_adapter(self):
        task,*_=fixture()
        model=MotionRefiner(AdapterConfig(num_vertices=6,width=8,feature_dim=0,temporal_layers=1)).double()
        supplied=replace(task,context=replace(task.context,features=torch.randn(6,7,dtype=torch.float64)))
        self.assertTrue(torch.equal(model(task).mesh_world,model(supplied).mesh_world))
        strict=MotionRefiner(AdapterConfig(num_vertices=6,width=8,feature_dim=8)).double()
        with self.assertRaises(ValueError):strict(supplied)

    def test_zero_supervision_weight_and_unweighted_valid_groups_rejected(self):
        with self.assertRaises(ValueError):
            SupervisionConfig(hidden_weight=0,visible_weight=0,root_weight=0,step_weight=0).validate()
        task,targets,labels,A,M=fixture()
        pred=MotionPrediction(task.proposal.centered_mesh,task.proposal.root_step,task.proposal.root_world(),labels.mesh_world)
        config=SupervisionConfig(hidden_weight=0,visible_weight=1,root_weight=0,step_weight=0)
        with self.assertRaises(ValueError):
            supervised_motion_loss(pred,labels,A,torch.zeros_like(A),targets,config)

    def test_fast_mlp_gradgradcheck(self):
        h=torch.randn(3,2,dtype=torch.float64,requires_grad=True)
        gate=torch.randn(2,2,dtype=torch.float64,requires_grad=True)
        value=torch.randn(2,2,dtype=torch.float64,requires_grad=True)
        out=torch.randn(2,2,dtype=torch.float64,requires_grad=True)
        fn=lambda a,b,c,d:fast_forward(a,{"gate":b,"value":c,"out":d}).square().mean()
        self.assertTrue(torch.autograd.gradgradcheck(fn,(h,gate,value,out),eps=1e-6,atol=1e-5,rtol=1e-3))


if __name__=="__main__":
    unittest.main(verbosity=2)
