"""Source isolation, immutable holdouts and archive budgeting regressions."""
import importlib.util,io,json,tempfile,unittest,zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from motionttt.data.motion_assets import member_index
from motionttt.data.manifests import verify_disjoint_sources
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('formal',ROOT/'scripts/prepare_formal_dataset.py');formal=importlib.util.module_from_spec(spec);spec.loader.exec_module(formal)
class FormalPreparationTests(unittest.TestCase):
 def test_archive_budget_and_duplicate_motion_rejection(self):
  with io.BytesIO() as buf:
   with zipfile.ZipFile(buf,'w') as z:z.writestr('gendered_ground_truth/p/m/motion_seq.npz',b'abc')
   buf.seek(0)
   with zipfile.ZipFile(buf) as z:
    self.assertEqual(len(member_index(z,{'p/m/motion_seq.npz':[]},max_selected_bytes=3)),1)
    with self.assertRaises(ValueError):member_index(z,{'p/m/motion_seq.npz':[]},max_selected_bytes=2)
 def test_split_is_source_disjoint_and_immutable(self):
  import hashlib
  buckets={'train':[],'validation':[],'test':[]}
  for i in range(100):
   p='person'+str(i);v=int(hashlib.sha256(('20261004/'+p).encode()).hexdigest()[:8],16)/2**32
   s='train' if v<.7 else 'validation' if v<.85 else 'test';buckets[s].append(p)
  rows=[]
  for split in buckets:
   for i,person in enumerate(buckets[split][:3]):
    ident=split+str(i);rows.append({'candidate_id':ident,'clip_id':ident,'sequence':'new_'+ident,'person_group_id':person,'person_id':person,'source_motion_id':ident,'recording_id':ident,'camera_group_id':ident})
  # A different training subject reuses a test mocap: it must be excluded.
  rows[0]['source_motion_id']='test0'
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);asset=root/'assets';asset.mkdir();old=root/'data/prepared/motionttt_training_pilot_v1/manifests/clips.jsonl';old.parent.mkdir(parents=True);old.write_text('')
   (asset/'matched_candidates_0.json').write_text(json.dumps(rows))
   with patch.object(formal,'DATA',root/'data'),patch.object(formal,'ASSET',asset):
    formal.select(SimpleNamespace());selected=json.loads((asset/'selection.json').read_text());verify_disjoint_sources(selected)
    self.assertNotIn('train0',{r['candidate_id'] for r in selected});formal.select(SimpleNamespace())
    rows.append({**rows[1],'candidate_id':'changed','clip_id':'changed','recording_id':'changed','camera_group_id':'changed'})
    (asset/'matched_candidates_0.json').write_text(json.dumps(rows))
    with self.assertRaisesRegex(ValueError,'frozen holdouts'):formal.select(SimpleNamespace())
 def test_portrait_mp4_intrinsics_and_roll_compensation(self):
  import csv,numpy as np
  spec=importlib.util.spec_from_file_location('formal_sources',ROOT/'scripts/prepare_formal_sources.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  class Capture:
   def __init__(self,path):self.index=0
   def get(self,k):return {module.cv2.CAP_PROP_FPS:30.,3:720,4:1280,module.cv2.CAP_PROP_POS_MSEC:(self.index-1)*1000/30}[k]
   def read(self):
    if self.index==2:return False,None
    self.index+=1;return True,None
   def release(self):pass
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);batch='example_closeup';raw=root/'raw/formal_v1';meta=raw/'scene_metadata'/batch;meta.mkdir(parents=True)
   fields=['Index','Type','Body','X','Y','Z','Yaw','Pitch','Roll','Comment']
   with (meta/'be_seq.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerow({'Type':'Group','Comment':'sequence_name=seq_000000;frames=2'})
   with (meta/'seq_000000_camera.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=['name','focal_length','sensor_width','sensor_height','hfov','x','y','z','yaw','pitch','roll']);w.writeheader()
    for i in range(2):w.writerow({'name':f'seq_000000_{i:06d}.png','focal_length':28,'sensor_width':36,'sensor_height':20.25,'hfov':65.470451,'x':0,'y':0,'z':0,'yaw':0,'pitch':0,'roll':90})
   video=raw/'videos'/batch/'seq_000000.mp4';video.parent.mkdir(parents=True);video.write_bytes(b'mocked-video')
   with patch.object(module,'DATA',root),patch.object(module,'OUT',root/'versions/formal'),patch.object(module.cv2,'VideoCapture',Capture):result=module.process(batch)
   self.assertEqual(result['failures'],[]);r=result['records'][0]
   self.assertEqual(r['sequence'],batch+'__seq_000000');self.assertTrue(r['upright_portrait_mp4'])
   with np.load(r['camera']) as z:
    self.assertAlmostEqual(float(z['K'][0,0,0]),28*720/20.25);self.assertAlmostEqual(float(z['K'][0,1,1]),28*1280/36);self.assertEqual(float(z['camera_yaw_pitch_roll_deg'][0,2]),0.)
if __name__=='__main__':unittest.main()
