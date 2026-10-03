"""Validate decoded BEDLAM RGB against official per-frame camera metadata."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from motionttt.paths import ProjectPaths
from motionttt.data.bedlam import prepare_bedlam_videos

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--paths");args=parser.parse_args()
    print(json.dumps(prepare_bedlam_videos(ProjectPaths.load(args.paths)),indent=2))
if __name__=="__main__":main()
