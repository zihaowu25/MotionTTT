"""Prepare a small diagnostic subset without using test records for training."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motionttt.paths import ProjectPaths
from motionttt.data.diagnostics import prepare_released_clips

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--paths")
    parser.add_argument("--sources",type=int,default=3)
    parser.add_argument("--clips-per-source",type=int,default=4)
    args=parser.parse_args()
    paths=ProjectPaths.load(args.paths)
    report=prepare_released_clips(paths,args.sources,args.clips_per_source)
    paths.asset("diagnostics/released_data_preparation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
