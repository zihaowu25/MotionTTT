"""The training command alone accepts 3D supervision for basis learning."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(prog="motionttt")
    commands = parser.add_subparsers(dest="command", required=True)
    infer = commands.add_parser("infer", help="Reconstruct a prepared clip")
    train = commands.add_parser("train", help="Train the shared update basis")
    for command in (infer, train):
        command.add_argument("--config", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--supports", type=int, default=2)
        command.add_argument("--steps", type=int, default=3)
        command.add_argument("--device", default="cuda")
    infer.add_argument("--case", required=True)
    infer.add_argument("--mode", choices=("frozen", "fixed", "meta"), required=True)
    infer.add_argument("--basis", dest="checkpoint")
    train.add_argument("--manifest", required=True)
    train.add_argument("--updates", type=int, default=1024)
    train.add_argument("--seed", type=int, default=11)
    train.add_argument("--resume", action="store_true")
    evaluate = commands.add_parser(
        "evaluate", help="Compute controlled-occlusion full-mesh PVE"
    )
    evaluate.add_argument("--prediction", required=True)
    evaluate.add_argument("--labels", required=True)
    evaluate.add_argument("--output", required=True)
    export = commands.add_parser(
        "export-basis", help="Extract a basis from a verified research checkpoint"
    )
    export.add_argument("--backbone", choices=("duomo", "genmo"), required=True)
    export.add_argument("--source", required=True)
    export.add_argument("--receipt", required=True)
    export.add_argument("--output", required=True)
    args = vars(parser.parse_args())
    name = args.pop("command")
    if name in {"infer", "train"}:
        args["config_path"] = args.pop("config")
    if name == "infer":
        from .inference import reconstruct

        print(json.dumps(reconstruct(**args), indent=2, allow_nan=False))
    elif name == "train":
        from .training import train

        train(**args)
    elif name == "evaluate":
        from .metrics import evaluate

        print(
            json.dumps(
                evaluate(args["prediction"], args["labels"], args["output"]), indent=2
            )
        )
    else:
        from .basis import export_trained_basis

        export_trained_basis(
            args["source"], args["receipt"], args["output"], args["backbone"]
        )


if __name__ == "__main__":
    main()
