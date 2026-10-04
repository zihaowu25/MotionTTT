"""Leakage and exact raster-boundary checks for the new local RGB protocol."""
import unittest,tempfile
from dataclasses import replace
from pathlib import Path
import cv2,numpy as np,torch
from test_masked_evidence_cache import fixture,CountingRGBFixture
from motionttt.observations.extraction import MaskedRGBExtractor
from motionttt.observations.raster_occlusion import extract_raster,points_in_raster,save_mask,load_mask,mask_digest
class RasterTests(unittest.TestCase):
 def test_bounds_dilation_and_roundtrip(self):
  m=np.zeros((1,4,6),bool);m[0,1,2]=True
  uv=torch.tensor([[[2.8,1.2],[-.1,1.],[6.,1.],[1.,1.],[float('nan'),1.]]])
  self.assertEqual(points_in_raster(uv,m).tolist(),[[True,False,False,False,False]])
  self.assertEqual(points_in_raster(uv,m,2.).tolist(),[[True,False,False,True,False]])
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'m.npz';save_mask(p,m);self.assertTrue(np.array_equal(m,load_mask(p)))
   self.assertEqual(mask_digest(m),mask_digest(load_mask(p)))
 def test_hidden_pixels_and_original_fields_cannot_leak(self):
  torch.set_num_threads(1)
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);obs,allowed=fixture(root);m=np.zeros((4,12,16),bool);m[1,1:8,1:8]=True
   plugin=CountingRGBFixture();ext=MaskedRGBExtractor(plugin,version='raster_fixture',resources={},cache_root=root/'cache')
   first=extract_raster(ext,obs,allowed,m,seed=5,margin=0)
   for i in (1,):
    image=cv2.imread(obs.rgb_paths[i]);image[m[i]]=231;cv2.imwrite(obs.rgb_paths[i],image)
   changed=replace(obs,uv=obs.uv+999,confidence=obs.confidence*.5,features=obs.features+1000,reliable_visible=~obs.reliable_visible)
   second=extract_raster(ext,changed,allowed,m,seed=5,margin=0)
   self.assertEqual(plugin.calls,1)
   for field in ('uv','confidence','features','reliable_visible'):torch.testing.assert_close(getattr(first,field),getattr(second,field),atol=0,rtol=0)
   self.assertFalse(bool((first.reliable_visible&points_in_raster(first.uv,m)).any()))
if __name__=='__main__':unittest.main()
