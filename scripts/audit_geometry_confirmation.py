"""Independent saved-output integrity and float64 metric verification."""
from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import validate_geometry_confirmation as c
from motionttt.data.episode_bank import load_episode_bank
from motionttt.data.clip_dataset import load_motion_labels,load_observation_bundle
from motionttt.losses.observation_recovery import project_world
from motionttt.observations.raster_occlusion import load_mask,points_in_raster
from motionttt.runtime import sha256_file
def main():
 c.binding(True);assert json.loads((c.OUT/'evaluate_exit_codes.json').read_text())==[0]*8;hashes={};gaps=[];n=0
 for r in c.rows():
  folder=c.OUT/'evaluation'/r['job']['id'];rec=json.loads((folder/'results.json').read_text());assert rec['all_predictions_before_GT'] and rec['labels_used_for_updates'] is False;assert sha256_file(r['path'])==r['sha256'];ep,_=load_episode_bank(r['path'],expected_metadata=r['metadata']);assert ep.labels is None
  row=r['job']['row'];assert sha256_file(row['labels'])==row['labels_sha256'];obs=load_observation_bundle(row['observations']);lab=load_motion_labels(row['labels'],obs.frame_ids);gt=(lab.mesh_world-lab.root_world[:,None]).numpy().astype(np.float64);valid=(lab.label_valid&ep.targets.frame_valid[:,None]).numpy();uv,_,legal=project_world(lab.mesh_world,ep.targets);erased=(points_in_raster(uv,load_mask(r['metadata']['deployment_mask_path']))&legal&lab.label_valid&ep.targets.frame_valid[:,None]).numpy();visible=ep.O.numpy()&valid
  with np.load(folder/'reference.npz') as ref:
   root=ref['root_world'];assert np.array_equal(ref['gt_centered_mesh'],gt.astype(np.float32)) and np.array_equal(ref['valid_mask'],valid) and np.array_equal(ref['erased_mask'],erased) and np.array_equal(ref['visible_mask'],visible);base=ref['centered_mesh']
  for name,meta in [('reference',{'metrics':rec['baseline']})]+list(rec['variants'].items()):
   q=folder/(name+'.npz')
   with np.load(q) as z:
    mesh=z['centered_mesh'];assert mesh.shape==gt.shape and np.isfinite(mesh).all() and np.array_equal(z['root_world'],root)
   error=np.sqrt(((mesh.astype(np.float64)-gt)**2).sum(-1))*1000
   for key,mask in [('erased_pve_mm',erased),('visible_pve_mm',visible),('all_pve_mm',valid)]:
    gap=abs(float(error[mask].mean())-meta['metrics'][key]);assert gap<.001;(gaps.append(gap))
   if name!='reference':
    assert len(meta['trace'])==3 and all(np.isfinite(t['loss']) and np.isfinite(t['gradient_norm']) for t in meta['trace']);assert meta['basis_seed']==c.VARIANTS[name][0] and meta['lr']==c.VARIANTS[name][2];n+=1
   hashes[str(q.relative_to(ROOT))]=sha256_file(q)
  hashes[str((folder/'results.json').relative_to(ROOT))]=sha256_file(folder/'results.json')
 c.d.write(c.OUT/'completed_integrity_audit.json',{'passed':True,'predictions':n,'references':len(c.rows()),'finite':True,'root_bitwise_equal':True,'metrics_recomputed_float64':True,'max_metric_gap_mm':max(gaps),'files':hashes,'formal_test_accessed':False});print('audit passed',n,'max gap',max(gaps),flush=True)
if __name__=='__main__':main()
