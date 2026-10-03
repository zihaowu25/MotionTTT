"""Locked, paired controls and source-group uncertainty summaries."""
from dataclasses import dataclass, asdict
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from motionttt.data.manifests import canonical_hash


@dataclass(frozen=True)
class EvaluationProtocol:
    name: str
    camera_protocol: str
    observation_protocol: str
    mask_source: str
    sampler_seed: int
    mask_seed: int
    backbone_provenance: dict
    diagnostic_only: bool = False

    def identity(self):
        if self.mask_source not in ("synthetic_structured", "independent_real_annotation", "synthetic_debug"):
            raise ValueError("Unknown occlusion ground-truth protocol")
        if not self.camera_protocol or not self.observation_protocol or not self.backbone_provenance:
            raise ValueError("Evaluation conditions and backbone provenance must be explicit")
        return canonical_hash(asdict(self))


def evaluation_case(obs, metrics, protocol, condition_hash, runtime_seconds=None):
    """Build a comparable record after reconstruction has finished.

    condition_hash must identify deployed observations, H, and frozen backbone
    conditions shared by static and adapted reconstruction.
    """
    if not condition_hash:
        raise ValueError("Paired cases need an explicit condition hash")
    metadata = obs.metadata or {}
    return {
        "case_id": obs.clip_id + ":" + protocol.name + ":" + condition_hash,
        "clip_id": obs.clip_id, "source_group": obs.source_group,
        "protocol": asdict(protocol), "protocol_hash": protocol.identity(),
        "condition_hash": condition_hash,
        "diagnostic_only": bool(metadata.get("diagnostic_only", False) or protocol.diagnostic_only),
        "metrics": metrics, "runtime_seconds": runtime_seconds,
    }


def paired_comparison(static_cases, adapted_cases, bootstrap_samples=1000, seed=0):
    """Compare identical cases, averaging by source group before uncertainty."""
    def indexed(cases):
        result = {}
        for row in cases:
            if row["case_id"] in result:
                raise ValueError("Duplicate paired case identity")
            for key in ("condition_hash", "protocol_hash", "source_group"):
                if not row.get(key):
                    raise ValueError("Incomplete paired provenance: " + key)
            result[row["case_id"]] = row
        return result
    static, adapted = indexed(static_cases), indexed(adapted_cases)
    if set(static) != set(adapted):
        raise ValueError("Static/adapted cases must match exactly; no silent dropping")
    per_protocol = defaultdict(list)
    paired_rows = []
    for identity in sorted(static):
        left, right = static[identity], adapted[identity]
        for key in ("condition_hash", "protocol_hash", "source_group", "protocol"):
            if left[key] != right[key]:
                raise ValueError("Static/adapted conditions differ: " + key)
        if set(left["metrics"]) != set(right["metrics"]):
            raise ValueError("Static/adapted metric key sets differ; no silent dropping")
        keys = sorted(left["metrics"])
        delta, metric_metadata = {}, {}
        for key in keys:
            a, b = left["metrics"][key], right["metrics"][key]
            count_field = key == "valid_frames" or key.endswith("_count") or key.endswith("_counts")
            numeric_a = isinstance(a, (int, float)) and not isinstance(a, bool)
            numeric_b = isinstance(b, (int, float)) and not isinstance(b, bool)
            if count_field or not numeric_a or not numeric_b:
                if a != b:
                    raise ValueError("Static/adapted metric metadata or valid sets differ: " + key)
                metric_metadata[key] = a
                continue
            if not np.isfinite(a) or not np.isfinite(b):
                raise ValueError("Nonfinite paired metrics")
            delta[key] = float(b - a)
        row = {"case_id": identity, "source_group": left["source_group"],
               "protocol_hash": left["protocol_hash"], "adapted_minus_static": delta,
               "metric_metadata": metric_metadata}
        paired_rows.append(row)
        per_protocol[left["protocol_hash"]].append((left, right, row))
    rng = np.random.default_rng(seed)
    summaries = {}
    for protocol_hash, rows in per_protocol.items():
        groups = defaultdict(list)
        for left, right, row in rows:
            groups[row["source_group"]].append((left, right, row))
        keys = sorted({key for _, _, row in rows for key in row["adapted_minus_static"]
                       if key not in ("valid_frames",)})
        metric_summary = {}
        for key in keys:
            group_means = []
            static_group = []
            adapted_group = []
            for cases in groups.values():
                usable = [(a, b, r) for a, b, r in cases if key in r["adapted_minus_static"]]
                if not usable:
                    continue
                group_means.append(np.mean([r["adapted_minus_static"][key] for a, b, r in usable]))
                static_group.append(np.mean([a["metrics"][key] for a, b, r in usable]))
                adapted_group.append(np.mean([b["metrics"][key] for a, b, r in usable]))
            if not group_means:
                continue
            group_means = np.asarray(group_means)
            interval = None
            if len(group_means) >= 2 and bootstrap_samples > 0:
                draws = rng.choice(group_means, size=(bootstrap_samples, len(group_means)), replace=True).mean(1)
                interval = np.quantile(draws, [.025, .975]).tolist()
            metric_summary[key] = {
                "static_mean": float(np.mean(static_group)),
                "adapted_mean": float(np.mean(adapted_group)),
                "adapted_minus_static_mean": float(group_means.mean()),
                "source_groups": len(group_means), "bootstrap_95_percent_interval": interval,
                "lower_is_better": True,
                "unit": rows[0][0]["metrics"].get("metric_units", {}).get(key),
            }
        runtimes = [(a["runtime_seconds"], b["runtime_seconds"])
                    for a, b, _ in rows if a.get("runtime_seconds") is not None
                    and b.get("runtime_seconds") is not None]
        summaries[protocol_hash] = {
            "protocol": rows[0][0]["protocol"],
            "case_count": len(rows), "source_group_count": len(groups),
            "metrics": metric_summary,
            "diagnostic_only": any(a.get("diagnostic_only") or b.get("diagnostic_only") for a, b, _ in rows),
            "runtime_seconds": None if not runtimes else {
                "static_mean": float(np.mean([x[0] for x in runtimes])),
                "adapted_mean": float(np.mean([x[1] for x in runtimes])),
            },
        }
    return {
        "pairing": "identical observations/masks/cameras/backbone/seed",
        "aggregation": "clip means inside source groups; equal weight per source group",
        "bootstrap_seed": seed, "bootstrap_samples": bootstrap_samples,
        "protocols": summaries, "cases": paired_rows,
    }


def save_evaluation_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path
