"""Prepare reviewed real clips or explicitly isolated mathematical debug clips."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motionttt.paths import ProjectPaths
from motionttt.data.preparation import prepare_bedlam, prepare_synthetic_debug, prepare_oracle_projection_diagnostic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/data/bedlam_pilot.json"))
    parser.add_argument("--paths")
    parser.add_argument("--mode", choices=["bedlam", "metadata_group_only", "synthetic_debug", "oracle_projection_diagnostic"])
    parser.add_argument("--output-dir")
    parser.add_argument("--clip-length", type=int)
    parser.add_argument("--num-points", type=int)
    parser.add_argument("--num-clips", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--metadata-group-only", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    paths = ProjectPaths.load(args.paths)
    config = json.loads(args.config.read_text())
    mode = args.mode or config.get("mode", "bedlam")
    if args.metadata_group_only:
        mode = "metadata_group_only"
    if mode == "synthetic_debug":
        config = dict(config.get("synthetic_debug", {}), mode=mode)
    for name in ("output_dir", "clip_length", "num_points", "num_clips", "seed"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    config["preflight_only"] = args.preflight
    if mode == "synthetic_debug":
        if args.preflight:
            raise ValueError("synthetic_debug has no licensed-resource preflight; generate or reuse its manifest")
        report = prepare_synthetic_debug(config, paths)
    elif mode == "oracle_projection_diagnostic":
        report = prepare_oracle_projection_diagnostic(config, paths)
    else:
        report = prepare_bedlam(config, paths, metadata_group_only=mode == "metadata_group_only")
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())
