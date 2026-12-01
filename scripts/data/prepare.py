"""Prepare one label-free deployment episode for a configured backbone."""

import argparse
import importlib
import json

from motionttt.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True, help="RGB and camera manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--supports", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = load_config(args.config)
    package = "motionttt.backbones." + config["backbone"] + ".prepare"
    prepare = importlib.import_module(package).prepare
    result = prepare(config, args.input, args.output, args.supports, args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
