"""Pixel erasure, fixed anchors and trajectory safety regression gates."""
import unittest, tempfile
from dataclasses import replace
from pathlib import Path
import cv2,numpy as np,torch
from test_adapter_losses import fixture
from motionttt.contracts import ObservationBundle, MotionPrediction
from motionttt.models.motion_refiner import MotionRefiner,AdapterConfig
from motionttt.losses.observation_recovery import self_supervised_loss,RecoveryLossConfig,InvalidRecoveryTask,observation_recovery_score
from motionttt.models.fast_weights import clone_fast_weights,functional_update
from motionttt.observations.extraction import MaskedRGBExtractor,ExtractedEvidence,FixedImageRectangle
from motionttt.observations.pixel_occlusion import extract_local,points_in_rectangles
from motionttt.observations.corruption import permitted_context,assert_feature_permission

class PixelPlugin:
    def __init__(self): self.inputs=[]
    def __call__(self,rgb,calibration):
        self.inputs.append(rgb.clone())
        t=len(rgb);uv=torch.tensor([[1.,1.],[6.,1.],[1.,6.],[6.,6.],[2.,2.],[7.,7.]]).repeat(t,1,1)
        return ExtractedEvidence(uv,torch.ones(t,6),rgb.float().mean((1,2)),torch.ones(t,6,dtype=torch.bool),'diagnostic_pixel_fixture')

class LocalRecoveryTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1);torch.manual_seed(9)
    def test_root_frozen_exact_and_accumulated_bound(self):
        task,*_=fixture(t=120)
        for policy in ('frozen','bounded'):
            model=MotionRefiner(AdapterConfig(num_vertices=6,width=8,root_policy=policy,root_delta_bound=.005)).double()
            with torch.no_grad(): model.step_head.bias.fill_(1000)
            pred=model(task)
            difference=pred.root_world-task.proposal.root_world()
            if policy=='frozen': self.assertTrue(torch.equal(pred.root_world,task.proposal.root_world()))
            else: self.assertLessEqual(float(difference.abs().max()),.005+1e-12)
    def test_relative_shape_ignores_common_projected_translation_and_has_meta_gradient(self):
        task,targets,labels,A,M=fixture()
        cfg=RecoveryLossConfig(projection_mode='relative')
        model=MotionRefiner(AdapterConfig(num_vertices=6,width=8,root_policy='frozen')).double()
        w0=model.initial_fast_weights();w=clone_fast_weights(w0)
        pred=model(task,w)
        base=self_supervised_loss(pred,targets,A,M,w,w0,cfg)
        world=pred.mesh_world.clone();world[...,0]+=17*world[...,2]/800
        moved=self_supervised_loss(replace(pred,mesh_world=world),targets,A,M,w,w0,cfg)
        torch.testing.assert_close(base.total,moved.total,atol=1e-12,rtol=1e-9)
        updated=functional_update(base.total,w,1.,create_graph=True)
        outer=model(task,updated).centered_mesh.square().mean();outer.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(float(model.fast.out.grad.abs().sum()),0.)
        with self.assertRaises(InvalidRecoveryTask):
            self_supervised_loss(pred,targets,A,A,w,w0,cfg)
        with self.assertRaises(ValueError):observation_recovery_score(pred,targets,M,cfg)
    def test_pixels_first_no_original_measurement_or_feature_leak(self):
        task,targets,*_=fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths=[]
            for i in range(6):
                path=Path(directory)/f'{i}.png';cv2.imwrite(str(path),np.full((8,8,3),100,np.uint8));paths.append(str(path))
            obs=ObservationBundle(clip_id="fixture",person_id="person",source_group="source",uv=targets.uv.float(),confidence=targets.confidence.float(),reliable_visible=torch.ones(6,6,dtype=torch.bool),K=targets.K.float(),T_camera_from_world=targets.T_camera_from_world.float(),image_size=torch.tensor([8,8]).repeat(6,1),timestamps=targets.timestamps,frame_ids=targets.frame_ids,frame_valid=targets.frame_valid,root_weights=task.context.root_weights.float(),features=torch.randn(6,3),rgb_paths=tuple(paths),metadata={'timestamps_verified':True})
            plugin=PixelPlugin();extractor=MaskedRGBExtractor(plugin,version='fixture',resources={},cache_root=Path(directory)/'cache')
            allowed=obs.reliable_visible.clone();allowed[2:4,:1]=False
            rect=FixedImageRectangle((0.,0.,.5,.5),2,4)
            first=extract_local(extractor,obs,allowed,[rect],seed=1,margin=0)
            self.assertTrue(torch.equal(plugin.inputs[0][2:4,:4,:4],torch.zeros(2,4,4,3,dtype=torch.uint8)))
            self.assertGreater(int(plugin.inputs[0][2:4,4:,4:].sum()),0)
            second=extract_local(extractor,replace(obs,uv=obs.uv+100,confidence=obs.confidence*.5,features=obs.features+1000,reliable_visible=torch.zeros_like(allowed)),allowed,[rect],seed=1,margin=0)
            for i in (2,3):
                image=cv2.imread(paths[i]);image[:4,:4]=231;cv2.imwrite(paths[i],image)
            third=extract_local(extractor,obs,allowed,[rect],seed=1,margin=0)
            self.assertTrue(torch.equal(first.features,third.features))
            self.assertEqual(len(plugin.inputs),1);self.assertEqual(extractor.cache_hits,2)
            self.assertTrue(torch.equal(first.uv,second.uv));self.assertTrue(torch.equal(first.features,second.features))
            blocked=points_in_rectangles(first.uv,obs.image_size,[rect])
            self.assertFalse(bool((first.reliable_visible&blocked).any()))
            context=permitted_context(replace(first,reliable_visible=allowed),allowed,'rgb_local_occlusion')
            assert_feature_permission(context,'rgb_local_occlusion')
            self.assertGreater(float(context.features[2:4].sum()),0)
            self.assertFalse(bool(context.uv[~allowed].any()))
            from motionttt.data.episodes import EpisodeConfig,make_final_task,build_episode,InsufficientObservations,TaskBuilder
            from motionttt.contracts import MotionProposal
            class MathFixtureProvider:
                def __init__(self):self.calls=0
                def fingerprint(self):return {'kind':'explicit_unit_fixture'}
                def reconstruct(self,context,seed=0):
                    self.calls+=1
                    return MotionProposal(task.proposal.centered_mesh.float(),task.proposal.root_step.float(),task.proposal.root0.float())
            provider=MathFixtureProvider()
            cfg=EpisodeConfig(protocol='rgb_local_occlusion',deployment_seconds=.066,
                check_seconds=100.,pixel_margin=0.,allow_diagnostic_visibility=True,min_confidence=0.)
            final,targets,H,O,V=make_final_task(obs,provider,cfg,extractor=extractor,seed=1)
            self.assertEqual(provider.calls,1)
            self.assertEqual(final.protocol,'rgb_local_occlusion')
            self.assertFalse(bool(V.any()))
            self.assertTrue(torch.equal(final.context.allowed,O))
            with self.assertRaises(InsufficientObservations):
                build_episode(obs,provider,cfg,extractor=extractor,seed=1)
            with self.assertRaises(ValueError):TaskBuilder(obs,provider,protocol='rgb_local_occlusion')

    def test_visible_and_root_guards_reject_query_only_improvement(self):
        from unittest.mock import patch
        from test_training_adaptation import fixture as episode_fixture
        from motionttt.inference.adaptation import adapt_episode,static_prediction,AdaptationConfig
        _,ep=episode_fixture();ep=replace(ep,labels=None)
        model=MotionRefiner(AdapterConfig(num_vertices=12,width=8,root_policy='frozen'))
        baseline=static_prediction(model,ep.final_task)
        # Query improves, restored real observations regress: reject deterministically.
        with patch('motionttt.inference.adaptation.score_check',side_effect=[1.,1.,0.,2.]):
            result=adapt_episode(ep,model,AdaptationConfig(test_steps=1,check_steps=(1,),max_visible_score_increase=0.,max_root_change_m=0.))
        self.assertTrue(result.fallback)
        self.assertEqual(result.trace[0]['rejection_reason'],'visible_regression')
        self.assertTrue(torch.equal(result.prediction.mesh_world,baseline.mesh_world))
        model=MotionRefiner(AdapterConfig(num_vertices=12,width=8,root_policy='legacy',output_gate_init=.5))
        with patch('motionttt.inference.adaptation.score_check',side_effect=[1.,1.,0.,0.]):
            result=adapt_episode(ep,model,AdaptationConfig(test_steps=1,test_lr=10.,check_steps=(1,),max_root_change_m=0.))
        self.assertTrue(result.fallback)
        self.assertEqual(result.trace[0]['rejection_reason'],'root_change')
    def test_closed_episode_metadata_roundtrip(self):
        import json
        from test_training_adaptation import fixture as episode_fixture
        from motionttt.data.episode_bank import save_episode_bank,load_episode_bank
        _,ep=episode_fixture();ep=replace(ep,labels=None)
        meta={'version':torch.__version__,'rectangles':[(.1,.2,.3,.4)]}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'episode.pt';save_episode_bank(path,ep,meta)
            restored,metadata=load_episode_bank(path,expected_metadata=json.loads(json.dumps(meta)))
            self.assertIs(type(metadata['version']),str)
            self.assertTrue(torch.equal(restored.O,ep.O))
if __name__=='__main__': unittest.main()
