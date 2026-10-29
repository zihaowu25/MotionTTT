"""Versioned strict-JSON bridge for the unchanged fresh-source GENMO builder.

Only the unavailable no-informative-track diagnostic distance may encode null.
All model inputs, association choices, scores and scientific tensors are identical
and the original builder's immutable outputs remain accepted without rewriting.
"""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import paper_eval_new_source_genmo as base
import paper_eval_gem_diagnostic_json as diagnostic
EXPECTED_BASE='1e8c24464ac909f1d39cb1454c05b82dfd58923f130c3176bc9881a2c743279b'
EXPECTED_HELPER='024e3bf1986c2ec781866043f044dcf01aa38084d565e6270c6724c163ec1e0a'
_INSTALLED=False

def install():
 global _INSTALLED
 if _INSTALLED:return
 if base.rt.sha(base.__file__)!=EXPECTED_BASE or base.rt.sha(diagnostic.__file__)!=EXPECTED_HELPER:
  raise ValueError('GENMO strict-JSON migration source changed')
 original=base.rt.write;folder=base.OUT/'genmo_serializer_v2';folder.mkdir(parents=True,exist_ok=True)
 record=dict(schema='paper_new_source_genmo_serializer_migration_v2',base_builder=base.ref(base.__file__),
  serializer=base.ref(diagnostic.__file__),entrypoint=base.ref(__file__),
  permitted_change='Only gem_rgb_tracked_target_v1 candidate distance=positiveinf with score0/matching_frames0 encodes null+explicit unavailable reason',
  scientific_values_changed=False,association_thresholds_or_ranking_changed=False,
  original_ready_inputs_reused_unchanged=True,GT_boundary_changed=False,model_or_sampling_changed=False)
 target=folder/'migration.json'
 if target.exists():
  if json.loads(target.read_text())!=record:raise ValueError('Existing strict-JSON migration differs')
 else:original(target,record)
 for file in [Path(base.__file__),Path(diagnostic.__file__),Path(__file__)]:
  dest=folder/(base.rt.sha(file)+'.py')
  if dest.exists():
   if dest.read_bytes()!=file.read_bytes():raise ValueError('Source snapshot collision')
  else:dest.write_bytes(file.read_bytes())
 base.rt.write=diagnostic.make_writer(original,__file__)
 _INSTALLED=True

if __name__=='__main__':
 install();base.main()
