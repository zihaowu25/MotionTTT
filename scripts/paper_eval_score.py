"""CPU-only post-seal scoring for the versioned paper evaluation."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
from motionttt.evaluation.paper_protocol import PROTOCOL, read, write, score_file, failure_record, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-json", type=Path)
    p.add_argument("--prediction", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--step", type=int)
    p.add_argument("--backbone", choices=["duomo", "genmo", "wham", "gvhmr", "cycleadapt"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--config-id")
    p.add_argument("--output", type=Path)
    p.add_argument("--manifest", type=Path, help="JSON list or JSONL scoring tasks")
    p.add_argument("--continue-on-error", action="store_true")
    args = p.parse_args()
    if args.device != "cpu":
        p.error("The paper evaluator is deliberately CPU-only")
    if args.manifest:
        raw = args.manifest.read_text()
        rows = json.loads(raw) if raw.lstrip().startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
    else:
        if args.case_json is None or args.step is None or args.output is None or args.backbone is None:
            p.error("Single scoring requires --case-json --step --backbone --output")
        prediction = args.prediction or (args.folder/f"k{args.step:02d}.npz" if args.folder else None)
        if prediction is None:
            p.error("Supply --prediction or --folder")
        rows = [dict(case_json=str(args.case_json), prediction=str(prediction), step=args.step,
                     backbone=args.backbone, output=str(args.output), config_id=args.config_id)]
    completed, failures = 0, []
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass
    for row in rows:
        try:
            out = score_file(row["case_json"], row["prediction"], row["output"],
                             row["backbone"], row["step"], row.get("config_id"))
            completed += 1
            print(json.dumps(dict(output=row["output"], case=out["case"], configuration_id=out["configuration_id"],
                                  step=out["step"], status=out["status"], metrics=out["metrics"]), allow_nan=False), flush=True)
        except Exception as e:
            failures.append(dict(task=row, error_type=type(e).__name__, error=str(e)))
            if not args.continue_on_error:
                raise
            failure_record(row["case_json"], row["prediction"], row["output"], row["backbone"],
                           row["step"], e, row.get("config_id"))
    if args.manifest:
        write(args.manifest.with_suffix(".execution.json"),
              dict(complete=True, total=len(rows), completed=completed, failures=failures,
                   manifest_sha256=sha(args.manifest), evaluator_sha256=sha(Path(__file__))))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

