import unittest
import torch
from test_adapter_losses import fixture
from motionttt.models.motion_refiner import MotionRefiner,AdapterConfig
from motionttt.diagnostics.observation import state_prediction,budget_step,rms_change
class ObservationBudgetTests(unittest.TestCase):
 def test_root_center_bound_and_shared_output_budget(self):
  torch.set_num_threads(1);task,*_=fixture();model=MotionRefiner(AdapterConfig(num_vertices=6,width=8,root_policy='frozen')).double()
  with torch.no_grad():base=model(task).detached()
  def predict(w):return state_prediction(base,w['delta'],task,.05)
  W={'delta':torch.zeros_like(base.centered_mesh,requires_grad=True)};initial=predict(W)
  torch.testing.assert_close(initial.centered_mesh,base.centered_mesh,atol=1e-12,rtol=1e-9)
  for i in range(10):
   previous=predict(W).detached();g={'delta':torch.randn_like(W['delta'])};W,_=budget_step(W,g,predict,previous,initial,.005,10);pred=predict(W)
   self.assertLessEqual(float(rms_change(pred,initial)),.005*1.0011)
   self.assertLessEqual(float(rms_change(pred,previous)),.005/10*1.0201)
   torch.testing.assert_close(pred.root_world,base.root_world,atol=0,rtol=0)
   residual=pred.centered_mesh-task.proposal.centered_mesh
   torch.testing.assert_close(torch.einsum('n,tnc->tc',task.context.root_weights,residual),torch.zeros_like(pred.root_world),atol=1e-12,rtol=0)
   self.assertLessEqual(float(residual.abs().max()),.05+1e-12)
if __name__=='__main__':unittest.main()
