from pathlib import Path
import sys,json,time
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from prepare_paper_ttt import OUT,write
from motionttt.workflow import provider_from_config
from motionttt.paths import ProjectPaths
from motionttt.backbones.body_export import BodyExporter
from motionttt.ttt.inputs import load_inputs
cfg=json.loads((OUT/'frontend_provider_config.json').read_text());provider=provider_from_config(cfg,ProjectPaths.load(),torch.device('cuda'));row=json.loads((OUT/'episode_index.json').read_text())[0];ep,cc=load_inputs(row);converter=BodyExporter(provider.upstream_root,ROOT/'assets');result=converter.convert(cc['final']['baseline_mesh']);assert result['vertices_world'].shape==(len(ep.targets.frame_ids),10475,3) and all(torch.isfinite(v).all() for v in result.values());write(OUT/'debug/body.json',{'passed':True,'shapes':{k:list(v.shape) for k,v in result.items()},'provenance':converter.provenance,'labels_read':False});print('full body passed',flush=True)
