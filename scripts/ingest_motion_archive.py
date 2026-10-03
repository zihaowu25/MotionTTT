"""Validate and selectively materialize official BEDLAM motion NPZ files."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motionttt.paths import ProjectPaths
from motionttt.data.motion_assets import ingest_motion_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", help="Local machine path configuration JSON")
    parser.add_argument("--archive", required=True, type=Path,
                        help="Official ZIP under datasets/BEDLAM/raw/motions/")
    parser.add_argument("--scene-limit", type=int, choices=(1, 20),
                        help="Use first prepared scene or all twenty pilot scenes")
    parser.add_argument("--inspect-only", action="store_true",
                        help="Validate selected archive payloads without extracting motion files")
    args = parser.parse_args()
    paths = ProjectPaths.load(args.paths)
    try:
        report = ingest_motion_archive(paths, args.archive, args.scene_limit, args.inspect_only)
    except (ValueError, OSError) as error:
        print(json.dumps({"motion_assets_ready": False, "training_ready": False,
                          "failure": str(error)}, indent=2))
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report["motion_assets_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
