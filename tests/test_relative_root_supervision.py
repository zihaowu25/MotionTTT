import unittest
import torch
from motionttt.contracts import MotionPrediction,MotionLabels,RecoveryTargets
from motionttt.losses.motion_supervision import SupervisionConfig,supervised_motion_loss
class RelativeRootSupervision(unittest.TestCase):
 def test_translation_invariance_and_nonzero_motion_gradient(self):
  gt=torch.tensor([[1.,2.,3.],[1.1,2.,3.],[1.2,2.1,3.]])
  root=(gt+torch.tensor([7.,8.,9.])).clone().requires_grad_();valid=torch.ones(3,dtype=torch.bool);mask=torch.ones(3,2,dtype=torch.bool)
  labels=MotionLabels(gt[:,None].expand(3,2,3),mask,gt,valid)
  target=RecoveryTargets(torch.zeros(3,2,2),torch.ones(3,2),torch.eye(3).repeat(3,1,1),torch.eye(4).repeat(3,1,1),torch.ones(3,2),torch.arange(3)/10,torch.arange(3),valid)
  cfg=SupervisionConfig(hidden_weight=0,visible_weight=0,centered_mesh_weight=0,root_weight=0,step_weight=0,relative_root_weight=1)
  def loss(r):
   p=MotionPrediction(torch.zeros(3,2,3),torch.cat((torch.zeros(1,3),r[1:]-r[:-1])),r,r[:,None].expand(3,2,3))
   return supervised_motion_loss(p,labels,mask,torch.zeros_like(mask),target,cfg)
  self.assertLess(float(loss(root).total),1e-6)
  changed=root.clone();changed[2,0]+=0.2;value=loss(changed);value.total.backward()
  self.assertTrue(torch.isfinite(root.grad).all());self.assertGreater(float(root.grad.abs().sum()),0)
  self.assertEqual(value.counts["relative_root"],3)
if __name__=='__main__':unittest.main()
