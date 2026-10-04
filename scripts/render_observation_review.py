"""Correct camera-y-down display without changing the bound numerical runner."""
from pathlib import Path
import sys,json,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import visualize_observation_adaptation as visual
from motionttt.runtime import sha256_file
from prepare_observation_adaptation import OUT
original_panel=visual.panel

def camera_panel(mesh,gt,extent,title,subtitle,color):
 # Native OpenCV camera y points down; the reused world-up plot flips y.
 # Cancel that display-only flip before drawing. Numerical assets unchanged.
 sign=mesh.new_tensor([1.,-1.,1.]) if hasattr(mesh,'new_tensor') else [1.,-1.,1.]
 return original_panel(mesh*sign,gt*sign,extent,title,subtitle,color)
if __name__=='__main__':
 dest=OUT/'visual_review';archive=OUT/'visual_review_initial_y_inverted'
 if dest.exists() and not archive.exists():shutil.copytree(dest,archive)
 visual.panel=camera_panel;visual.main()
 p=dest/'export.json';r=json.loads(p.read_text());r['renderer']={'path':str(Path(__file__).resolve()),'sha256':sha256_file(Path(__file__)),'fix':'Native camera y-down; cancel inherited world-y flip. Geometry and metrics unchanged.','previous_export_sha256':sha256_file(archive/'export.json')};p.write_text(json.dumps(r,indent=2))
