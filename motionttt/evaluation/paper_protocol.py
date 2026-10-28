"""Versioned post-seal paper metrics. No online adapters or fast weights are imported."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse as sp

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = {
    "schema": "motionttt_paper_metrics_v1",
    "full_vertices": 10475,
    "sparse_vertices": 595,
    "root": "Full->595->lod6_to_joints[12], separately for prediction and GT",
    "depth_min_m": 0.01,
    "image_domain": "0<=x<W and 0<=y<H",
    "raster_lookup": "floor",
    "raster_margin": 0,
    "hidden": "GT/full-label-valid & frame-valid & finite & legal-projection & D",
    "clear": "GT/full-label-valid & frame-valid & finite & legal-projection & ~D",
    "all": "GT/full-label-valid & frame-valid & finite, including out-of-image points",
    "boundary": "deployment raster active transitions, edge +/-1 frame, deduplicated",
    "units": {"position": "mm", "velocity": "mm/s", "acceleration": "m/s^2", "jerk": "m/s^3"},
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    from motionttt.paths import rebase_dataset_references
    return rebase_dataset_references(json.loads(Path(path).read_text()))


def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".partial")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(p)


@lru_cache(maxsize=12)
def load_bound(path, expected):
    if sha(path) != expected:
        raise ValueError("Bound file checksum mismatch: " + str(path))
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def bound(record):
    return load_bound(str(record["path"]), record["sha256"])


def _csr(value):
    if sp.issparse(value):
        return value.astype(np.float64).tocsr()
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if value.is_sparse:
            x = value.coalesce()
            return sp.coo_matrix((x.values().numpy().astype(np.float64), x.indices().numpy()),
                                 shape=tuple(x.shape)).tocsr()
        value = value.numpy()
    return sp.csr_matrix(np.asarray(value).squeeze(), dtype=np.float64)


@lru_cache(maxsize=1)
def body_geometry():
    import joblib
    import torch
    folder = ROOT / "assets/topology/external/reconstruction"
    mp = folder / "smplx_to_lod6.pkl"
    rp = folder / "lod6_to_joints.pt"
    mapping = _csr(joblib.load(mp))
    reg = _csr(torch.load(rp, map_location="cpu", weights_only=False))
    if mapping.shape != (595, 10475) or reg.shape != (21, 595):
        raise ValueError("Unexpected body mapping dimensions")
    rw = (reg[12] @ mapping).toarray().reshape(-1)
    if not np.isclose(rw.sum(), 1.0, atol=1e-6):
        raise ValueError("Pelvis regressor is not translation equivariant")
    return mapping, reg, rw, {"full_to_595_sha256": sha(mp), "root_regressor_sha256": sha(rp)}


def map_points(vertices, matrix):
    x = np.asarray(vertices, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 3 or x.shape[1] != matrix.shape[1]:
        raise ValueError("Point topology does not match mapping")
    return np.asarray(matrix @ x.transpose(1, 0, 2).reshape(x.shape[1], -1)).reshape(
        matrix.shape[0], len(x), 3).transpose(1, 0, 2)


def center_body(vertices):
    mapping, reg, rw, metadata = body_geometry()
    x = np.asarray(vertices, dtype=np.float64)
    if x.shape[1:] != (10475, 3):
        raise ValueError("Full metrics require actual SMPL-X10475 vertices")
    indices = np.flatnonzero(rw)
    root = np.einsum("v,tvc->tc", rw[indices], x[:, indices], optimize=True)
    return x-root[:, None], map_points(x, mapping)-root[:, None], root, metadata


def project_gt(vertices, K, camera, image_size, raster):
    x = np.asarray(vertices, dtype=np.float64)
    K, camera = np.asarray(K, np.float64), np.asarray(camera, np.float64)
    sizes = np.asarray(image_size, np.float64)
    if sizes.shape == (2,):
        sizes = np.broadcast_to(sizes, (len(x), 2))
    if raster.ndim != 3 or raster.shape[0] != len(x):
        raise ValueError("Deployment raster shape/time mismatch")
    if np.any(sizes[:, 0] != raster.shape[2]) or np.any(sizes[:, 1] != raster.shape[1]):
        raise ValueError("Raster and calibrated image dimensions differ")
    q = np.einsum("tij,tnj->tni", camera[:, :3, :3], x) + camera[:, None, :3, 3]
    homogeneous = np.einsum("tij,tnj->tni", K, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = homogeneous[..., :2]/homogeneous[..., 2:3]
    finite = np.isfinite(x).all(-1) & np.isfinite(q).all(-1) & np.isfinite(uv).all(-1)
    inside = ((uv[..., 0] >= 0) & (uv[..., 0] < sizes[:, None, 0]) &
              (uv[..., 1] >= 0) & (uv[..., 1] < sizes[:, None, 1]))
    legal = finite & (q[..., 2] > PROTOCOL["depth_min_m"]) & inside
    xy = np.floor(np.nan_to_num(uv, nan=-1, posinf=-1, neginf=-1)).astype(np.int64)
    hit = raster[np.arange(len(x))[:, None], np.clip(xy[..., 1], 0, raster.shape[1]-1),
                 np.clip(xy[..., 0], 0, raster.shape[2]-1)] & legal
    return uv, legal, hit


def full_label_validity(full, sparse, receipt, sparse_sha, observed_frame_valid):
    vertices = np.asarray(full["vertices_world"])
    t, n = vertices.shape[:2]
    mode = None
    if "label_valid" in full:
        valid = np.asarray(full["label_valid"], bool)
        if valid.shape == (t,):
            valid = np.broadcast_to(valid[:, None], (t, n)).copy()
        if valid.shape != (t, n):
            raise ValueError("Full label_valid has incompatible topology")
        mode = "explicit full-label validity"
    elif "frame_valid" in full:
        fv = np.asarray(full["frame_valid"], bool)
        if fv.shape != (t,):
            raise ValueError("Invalid full-label frame validity")
        valid = np.broadcast_to(fv[:, None], (t, n)).copy()
        mode = "explicit full-body frame validity"
    else:
        if not receipt or receipt.get("original_labels_sha256") != sparse_sha:
            raise ValueError("Full-body materialization lacks bound sparse source receipt")
        lv = np.asarray(sparse["label_valid"], bool)
        if lv.shape != (t, 595):
            raise ValueError("Sparse validity has unexpected shape")
        all_valid, none_valid = lv.all(1), ~lv.any(1)
        if np.any(~(all_valid | none_valid)):
            raise ValueError("Partial sparse validity cannot define full-vertex validity")
        fv = all_valid
        if "root_valid" in sparse:
            fv = fv & np.asarray(sparse["root_valid"], bool)
        valid = np.broadcast_to(fv[:, None], (t, n)).copy()
        mode = "verified complete-body materialization with uniform per-frame source validity"
    observed_frame_valid = np.asarray(observed_frame_valid, bool)
    if observed_frame_valid.shape != (t,):
        raise ValueError("Observation frame_valid length differs")
    valid &= observed_frame_valid[:, None]
    valid &= np.isfinite(vertices).all(-1)
    return valid, mode


def summarize(error, masks):
    values, framewise, counts, sums = {}, {}, {}, {}
    for key, mask in masks.items():
        mask = np.asarray(mask, bool)
        if mask.shape != error.shape:
            raise ValueError("Metric mask and error shapes differ")
        if np.any(~np.isfinite(error[mask])):
            raise ValueError("Nonfinite error in a required metric domain")
        values[key] = float(error[mask].mean()) if mask.any() else None
        counts[key] = int(mask.sum())
        sums[key] = float(error[mask].sum()) if mask.any() else 0.0
        framewise[key] = [float(e[m].mean()) if m.any() else None for e, m in zip(error, mask)]
    return values, framewise, counts, sums


def temporal_metrics(pred, gt, times, point_valid, frame_ids, owned=None, prefix="", boundary=None):
    """Differentiate before masking; reject edges over invalid or missing frames."""
    p, g = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    times = np.asarray(times, np.float64)
    ids = np.asarray(frame_ids)
    valid = np.asarray(point_valid, bool)
    if valid.ndim == 1:
        valid = np.broadcast_to(valid[:, None], p.shape[:2])
    if p.shape != g.shape or valid.shape != p.shape[:2] or len(times) != len(p):
        raise ValueError("Temporal input dimensions differ")
    dt = np.diff(times)
    if not np.isfinite(times).all() or np.any(dt <= 0):
        raise ValueError("Non-increasing evaluation timestamps")
    owned = np.ones(len(p), bool) if owned is None else np.asarray(owned, bool)
    consecutive = np.diff(ids) == 1
    masks = [valid]
    for width in [2, 3, 4]:
        n = len(p)-width+1
        mask = np.ones((max(0, n), p.shape[1]), bool)
        for off in range(width):
            mask &= valid[off:off+max(0, n)]
        for off in range(width-1):
            mask &= consecutive[off:off+max(0, n), None]
        anchor = 1 if width in [2, 3] else 2
        mask &= owned[anchor:anchor+max(0, n), None]
        masks.append(mask)
    delta = p-g
    with np.errstate(invalid="ignore", divide="ignore"):
        ve = np.diff(delta, axis=0)/dt[:, None, None]
        ae = np.diff(ve, axis=0)/((dt[1:]+dt[:-1])/2)[:, None, None]
        pv = np.diff(p, axis=0)/dt[:, None, None]
        pa = np.diff(pv, axis=0)/((dt[1:]+dt[:-1])/2)[:, None, None]
        je = np.diff(pa, axis=0)/((times[3:]-times[:-3])/3)[:, None, None]
    metrics, framewise, counts = {}, {}, {}
    terms = [("VelocityError_mm_s", ve, masks[1], 1, 1000),
             ("AccelerationError_m_s2", ae, masks[2], 1, 1),
             ("Jerk_m_s3", je, masks[3], 2, 1)]
    for key, raw, mask, offset, scale in terms:
        error = np.linalg.norm(raw, axis=-1)*scale
        if np.any(~np.isfinite(error[mask])):
            raise ValueError("Nonfinite temporal error in valid domain")
        metrics[prefix+key] = float(error[mask].mean()) if mask.any() else None
        counts[prefix+key] = int(mask.sum())
        fw = [None]*len(p)
        for j, (e, m) in enumerate(zip(error, mask)):
            if m.any():
                fw[j+offset] = float(e[m].mean())
        framewise[prefix+key] = fw
        if boundary is not None and key == "VelocityError_mm_s":
            bm = mask & np.asarray(boundary, bool)[offset:offset+len(mask), None]
            bk = prefix+"BoundaryVelocityError_mm_s"
            metrics[bk] = float(error[bm].mean()) if bm.any() else None
            counts[bk] = int(bm.sum())
    return metrics, framewise, counts


def boundary_frames(raster):
    active = np.asarray(raster, bool).reshape(len(raster), -1).any(1)
    result = np.zeros(len(active), bool)
    edges = np.flatnonzero(active[1:] != active[:-1])+1
    for edge in edges:
        result[max(0, edge-1):min(len(active), edge+2)] = True
    return result, edges.tolist()


def score_bedlam(case, pred):
    from motionttt.observations.raster_occlusion import load_mask
    labels = case["bindings"]["labels"]
    full, sparse = bound(labels["full"]), bound(labels["sparse"])
    observations = bound(case["bindings"]["observations"])
    for data in [full, sparse, observations]:
        if not np.array_equal(data["frame_ids"], pred["frame_ids"]):
            raise ValueError("BEDLAM prediction/GT/observation frame mismatch")
    if not np.allclose(np.asarray(pred["timestamps"])-pred["timestamps"][0],
                       observations["timestamps"]-observations["timestamps"][0], atol=1e-8, rtol=0):
        raise ValueError("BEDLAM prediction timestamp spacing differs")
    raster_record = case["bindings"]["deployment_mask"]
    if sha(raster_record["path"]) != raster_record["sha256"]:
        raise ValueError("Deployment raster checksum mismatch")
    raster = load_mask(raster_record["path"])
    rr = labels.get("full_receipt")
    receipt = read(rr["path"]) if rr else {}
    if rr and sha(rr["path"]) != rr["sha256"]:
        raise ValueError("Full-label receipt checksum mismatch")
    if receipt.get("sha256") not in [None, labels["full"]["sha256"]]:
        raise ValueError("Full-label materialization checksum differs")
    valid, validity_mode = full_label_validity(full, sparse, receipt, labels["sparse"]["sha256"],
                                             observations["frame_valid"])
    uv, legal, hit = project_gt(full["vertices_world"], observations["K"],
                               observations["T_camera_from_world"], observations["image_size"], raster)
    cp, ps, pr, geometry = center_body(pred["vertices_world"])
    cg, gs, gr, _ = center_body(full["vertices_world"])
    error = np.linalg.norm(cp-cg, axis=-1)*1000
    metrics, framewise, counts, sums = summarize(error, {
        "PVE_H_Full_mm": valid & hit, "PVE_Clear_Full_mm": valid & legal & ~hit,
        "PVE_All_Full_mm": valid})
    # All sparse bridge points are derived from the same full surfaces, not an alternate output.
    mapping, reg, rw, _ = body_geometry()
    sparse_valid = np.asarray(sparse["label_valid"], bool) & observations["frame_valid"][:, None]
    _, slegal, shit = project_gt(map_points(full["vertices_world"], mapping), observations["K"],
                                 observations["T_camera_from_world"], observations["image_size"], raster)
    se = np.linalg.norm(ps-gs, axis=-1)*1000
    sm, sf, sc, ss = summarize(se, {"PVE_H_595_mm": sparse_valid & shit,
                                   "PVE_Clear_595_mm": sparse_valid & slegal & ~shit,
                                   "PVE_All_595_mm": sparse_valid})
    metrics.update(sm); framewise.update(sf); counts.update(sc); sums.update(ss)
    pj, gj = map_points(ps, reg), map_points(gs, reg)
    joint_valid = np.asarray(sparse.get("joint_valid", np.ones(pj.shape[:2])), bool)
    joint_valid &= observations["frame_valid"][:, None]
    jm, jf, jc, js = summarize(np.linalg.norm(pj-gj, axis=-1)*1000, {"MPJPE_Aux21_mm": joint_valid})
    metrics.update(jm); framewise.update(jf); counts.update(jc); sums.update(js)
    boundary, edges = boundary_frames(raster)
    for prefix, p, g, v in [("Full_", cp, cg, valid), ("", ps, gs, sparse_valid)]:
        tm, tf, tc = temporal_metrics(p, g, pred["timestamps"], v, pred["frame_ids"],
                                      prefix=prefix, boundary=boundary)
        metrics.update(tm); framewise.update(tf); counts.update(tc)
        sums.update({k: tm[k]*tc[k] for k in tc if tm[k] is not None})
    if metrics.get("AccelerationError_m_s2") is not None:
        metrics["AccelError_mm_s2"] = metrics["AccelerationError_m_s2"]*1000
    return metrics, framewise, {
        "protocol": PROTOCOL, "metric_domain": "BEDLAM controlled full-mesh evaluation",
        "full_label_validity": validity_mode, "geometry": geometry,
        "mask_counts": counts, "error_sums": sums,
        "valid_frames": int(valid.any(1).sum()), "boundary_edges": edges,
        "label_sha256": {k: v["sha256"] for k, v in labels.items()},
        "NA_reasons": {k: "Empty valid evaluation domain" for k, v in metrics.items() if v is None}}


@lru_cache(maxsize=1)
def smpl_geometry():
    import joblib
    import torch
    mp = ROOT/"assets/body_models/conversion/smplx2smpl.pkl"
    rp = ROOT.parent/"open-source/GEM/gem/utils/body_model/smpl_neutral_J_regressor.pt"
    value = joblib.load(mp)
    mapping = _csr(value["matrix"] if isinstance(value, dict) else value)
    reg = _csr(torch.load(rp, map_location="cpu", weights_only=True))
    if mapping.shape != (6890, 10475) or reg.shape != (24, 6890):
        raise ValueError("Unexpected benchmark SMPL conversion geometry")
    return mapping, reg, {"smplx_to_smpl_sha256": sha(mp), "smpl_joint_regressor_sha256": sha(rp)}


def similarity_align(joints, target, vertices):
    """Joint-fitted proper similarity, also applied to vertices, in float64."""
    x, y = np.asarray(joints, np.float64), np.asarray(target, np.float64)
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x-mx, y-my
    variance = float(np.square(xc).sum())
    if variance <= np.finfo(np.float64).eps:
        return None, None
    covariance = xc.T @ yc
    u, singular, vh = np.linalg.svd(covariance)
    z = np.eye(3)
    z[-1, -1] = np.sign(np.linalg.det(u @ vh))
    rotation = vh.T @ z @ u.T
    scale = np.trace(rotation @ covariance)/variance
    shift = my-scale*(rotation @ mx)
    return scale*(rotation @ x.T).T+shift, scale*(rotation @ vertices.T).T+shift


def score_real(case, pred):
    labels_record = case["bindings"]["labels"]["full"]
    labels = bound(labels_record)
    expected = labels.get("source_frame_ids", labels.get("frame_ids"))
    if expected is None:
        raise ValueError("Benchmark labels lack frame identity")
    if not (np.array_equal(pred["frame_ids"], expected) or
            np.array_equal(pred["frame_ids"], np.arange(len(expected)))):
        raise ValueError("Real-video prediction frame identities differ")
    times = np.asarray(labels["timestamps"], np.float64)
    if not np.allclose(pred["timestamps"]-pred["timestamps"][0], times-times[0], atol=1e-8, rtol=0):
        raise ValueError("Real-video timestamp spacing differs")
    vertices = np.asarray(pred["vertices_world"])
    if vertices.shape[1] == 10475:
        mapping, reg, geometry = smpl_geometry()
        pv = map_points(vertices, mapping)
    elif vertices.shape[1] == 6890:
        _, reg, geometry = smpl_geometry()
        pv = vertices.astype(np.float64)
    else:
        raise ValueError("Unsupported real-video prediction topology")
    pj = map_points(pv, reg)
    gv, gj = np.asarray(labels["vertices_world"], np.float64), np.asarray(labels["joints_world"], np.float64)
    if gv.shape != pv.shape or gj.shape != pj.shape:
        raise ValueError("Benchmark GT topology differs from frozen protocol")
    good = np.asarray(labels.get("good_frames_mask", labels.get("frame_valid", np.ones(len(pv)))), bool)
    good &= np.isfinite(gv).all((1, 2)) & np.isfinite(gj).all((1, 2))
    owned = np.ones(len(good), bool)
    if "local_score_frames" in labels:
        owned[:] = False
        owned[np.asarray(labels["local_score_frames"], int)] = True
    valid = good & owned
    errors = {k: np.full(len(good), np.nan) for k in ["MPJPE_mm", "MVE_mm", "PA_MPJPE_mm", "PA_MVE_mm"]}
    pa_degenerate = []
    for t in np.flatnonzero(valid):
        pr, gr = (pj[t, 1]+pj[t, 2])/2, (gj[t, 1]+gj[t, 2])/2
        pcj, gcj, pcv, gcv = pj[t]-pr, gj[t]-gr, pv[t]-pr, gv[t]-gr
        errors["MPJPE_mm"][t] = np.linalg.norm(pcj-gcj, axis=-1).mean()*1000
        errors["MVE_mm"][t] = np.linalg.norm(pcv-gcv, axis=-1).mean()*1000
        aj, av = similarity_align(pcj, gcj, pcv)
        if aj is None:
            pa_degenerate.append(int(t))
        else:
            errors["PA_MPJPE_mm"][t] = np.linalg.norm(aj-gcj, axis=-1).mean()*1000
            errors["PA_MVE_mm"][t] = np.linalg.norm(av-gcv, axis=-1).mean()*1000
    metrics, frames, counts, sums = {}, {}, {}, {}
    for k, e in errors.items():
        domain = valid & np.isfinite(e)
        metrics[k] = float(e[domain].mean()) if domain.any() else None
        frames[k] = [float(v) if ok else None for v, ok in zip(e, domain)]
        counts[k] = int(domain.sum())
        sums[k] = float(e[domain].sum()) if domain.any() else 0.0
    # Non-PA world-space joint derivatives, with original timestamps and owned centers.
    tm, tf, tc = temporal_metrics(pj, gj, times, good, expected, owned)
    metrics.update(tm); frames.update(tf); counts.update(tc)
    sums.update({k: tm[k]*tc[k] for k in tc if tm[k] is not None})
    if metrics.get("AccelerationError_m_s2") is not None:
        metrics["AccelError_mm_s2"] = metrics["AccelerationError_m_s2"]*1000
    metrics.update(PVE_H_Full_mm=None, PVE_Clear_Full_mm=None)
    return metrics, frames, {
        "protocol": PROTOCOL, "metric_domain": case["dataset"]+" known-camera120-frame custom whole-body track",
        "geometry": geometry, "valid_frames": int(valid.sum()), "owned_frames": int(owned.sum()),
        "mask_counts": counts, "error_sums": sums, "pa_degenerate_frames": pa_degenerate,
        "label_sha256": labels_record["sha256"], "official_end_to_end_benchmark": False,
        "temporal_domain": "non-PA world-space SMPL24, true timestamps and consecutive source frames",
        "NA_reasons": {"PVE_H_Full_mm": "Natural occlusion-region GT unavailable",
                       "PVE_Clear_Full_mm": "Natural visibility-region GT unavailable"}}


def validate_prediction(pred):
    for k in ["vertices_world", "root_world", "frame_ids", "timestamps"]:
        if k not in pred:
            raise ValueError("Missing prediction field: "+k)
        if not np.isfinite(pred[k]).all():
            raise ValueError("Nonfinite prediction: "+k)
    if len({len(pred[k]) for k in ["vertices_world", "root_world", "frame_ids", "timestamps"]}) != 1:
        raise ValueError("Prediction time dimensions differ")


def score_prediction(case, pred):
    validate_prediction(pred)
    return score_bedlam(case, pred) if case["dataset"].lower() == "bedlam" else score_real(case, pred)


def score_file(case_path, prediction_path, output_path, backbone, step, config_id=None):
    case_path, prediction_path = Path(case_path), Path(prediction_path)
    case, receipt = read(case_path), read(prediction_path.with_suffix(".json"))
    expected = receipt.get("prediction_sha256", receipt.get("sha256"))
    if not expected or sha(prediction_path) != expected or receipt.get("complete") is not True:
        raise ValueError("Prediction lacks valid complete immutable seal")
    if receipt.get("labels_read_online", receipt.get("online_labels_read")) is not False:
        raise ValueError("Prediction receipt admits online label reads")
    with np.load(prediction_path, allow_pickle=False) as z:
        pred = {k: z[k].copy() for k in ["vertices_world", "root_world", "frame_ids", "timestamps"]}
    metrics, frames, metadata = score_prediction(case, pred)
    config = receipt.get("config", receipt.get("configuration", {}))
    fields = ["method", "basis_type", "train_seed", "N", "panel", "support_available",
              "actual_updates", "published_weight_state", "support_loss", "loss_state", "variant",
              "training_budget", "sampling_steps", "visible_weight", "reference_variant", "reference_K", "reference_N",
              "support_policy", "checkpoint_sha256", "input_sha256", "support_sha256",
              "seconds", "adaptation_seconds", "preparation_seconds", "generation_seconds", "peak_memory_GiB"]
    extra = {k: receipt.get(k, config.get(k)) for k in fields}
    if extra.get("panel") is None:
        extra["panel"] = case.get("panel")
    if extra["loss_state"] != extra["published_weight_state"]:
        extra["support_loss"] = None
    result = dict(schema_version=PROTOCOL["schema"], case=case.get("name", case["id"]), id=case["id"],
                  backbone=backbone, step=int(step), K=int(step),
                  configuration_id=config_id or receipt.get("configuration_id", receipt.get("config_id")),
                  dataset=case["dataset"], source_group=case.get("source_group"),
                  subject=case.get("subject"), part=case.get("part"), status="ready",
                  prediction_status=receipt.get("status", "ready"), fallback_reason=receipt.get("fallback_reason"),
                  metrics=metrics, framewise=frames, prediction_sha256=expected,
                  prediction_receipt_sha256=sha(prediction_path.with_suffix(".json")),
                  case_sha256=sha(case_path), evaluator_sha256=sha(__file__),
                  labels_read_only_in_this_post_seal_process=True, fast_weights_read=False, **extra, **metadata)
    write(output_path, result)
    return result



def failure_record(case_path, prediction_path, output_path, backbone, step, error, config_id=None):
    """Keep evaluation failures in an explicit expected-task denominator."""
    case = read(case_path) if Path(case_path).exists() else {}
    side = Path(prediction_path).with_suffix(".json")
    receipt = read(side) if side.exists() else {}
    fields = ["method", "basis_type", "train_seed", "N", "panel", "support_available",
              "actual_updates", "published_weight_state", "support_loss", "loss_state",
              "variant", "training_budget", "sampling_steps", "visible_weight", "reference_variant", "reference_K", "reference_N"]
    cfg = receipt.get("config", receipt.get("configuration", {}))
    extra = {k: receipt.get(k, cfg.get(k)) for k in fields}
    if extra.get("panel") is None:
        extra["panel"] = case.get("panel")
    result = dict(schema_version=PROTOCOL["schema"], status="evaluation_failure", metrics={}, framewise={},
                  error_type=type(error).__name__, error=str(error), case=case.get("name"),
                  id=case.get("id", str(case_path)), dataset=case.get("dataset"),
                  source_group=case.get("source_group"), subject=case.get("subject"), part=case.get("part"),
                  backbone=backbone, K=int(step), step=int(step),
                  configuration_id=config_id or receipt.get("configuration_id", receipt.get("config_id")),
                  prediction=str(prediction_path), evaluator_sha256=sha(__file__),
                  labels_read_only_in_this_post_seal_process=True, fast_weights_read=False, **extra)
    write(output_path, result)
    return result

