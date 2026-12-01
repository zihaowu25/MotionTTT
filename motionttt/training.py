"""Learn the shared basis using an explicitly ordered list of training episodes."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .basis import check_basis, save_basis
from .config import backend_for, file_digest, load_config, resolve_path
from .storage import atomic_output
from .ttt.episodic import AdaptationFailure


def read_schedule(manifest):
    manifest = Path(manifest).resolve()
    records = json.loads(manifest.read_text())
    if not isinstance(records, list) or not records:
        raise ValueError("Supply an ordered JSON array of training examples")
    episodes = []
    for record in records:
        if record.get("split") != "train":
            raise ValueError("Only train-split episodes are permitted")
        case = resolve_path(record["case"], manifest.parent)
        label = resolve_path(record["labels"], manifest.parent)
        episodes.append((case, label))
    return episodes


def training_binding(config, manifest, schedule, settings):
    # Detect changes to the online episode, native cache, or training labels on restart.
    paths = {Path(path) for path in config["paths"].values() if Path(path).is_file()}
    if config["backbone"] == "duomo" and "upstream_root" in config["paths"]:
        checkpoints = Path(
            config["paths"].get(
                "checkpoint_root",
                Path(config["paths"]["upstream_root"]) / "data/checkpoints",
            )
        )
        for stage in ("duomo_cam", "duomo_world"):
            paths.update(
                checkpoints / stage / name for name in ("config.yaml", "checkpoint.pt")
            )
    for case, label in schedule:
        paths.add(label)
        if case.is_file():
            paths.add(case)
            if config["backbone"] == "duomo" and case.name == "episode.pt":
                paths.add(case.with_name("cache.pt"))
        elif config["backbone"] == "duomo" and (case / "case.pt").is_file():
            paths.add(case / "case.pt")
        else:
            paths.add(case / "episode.pt")
            if config["backbone"] == "duomo":
                paths.add(case / "cache.pt")
        if config["backbone"] == "genmo" and label.suffix == ".json":
            contents = json.loads(label.read_text())
            for key in ("labels", "deployment_mask"):
                paths.add(label.parent / contents[key])
    data = sorted((str(path), file_digest(path)) for path in paths)
    payload = json.dumps(
        [config, file_digest(manifest), data, settings], sort_keys=True
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def rng_state(device):
    state = dict(python=random.getstate(), torch=torch.get_rng_state())
    alg, values, pos, has_gauss, cached = np.random.get_state()
    state["numpy"] = (alg, values.tolist(), pos, has_gauss, cached)
    if torch.device(device).type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state, device):
    random.setstate(state["python"])
    alg, values, pos, has_gauss, cached = state["numpy"]
    np.random.set_state(
        (alg, np.array(values, dtype=np.uint32), pos, has_gauss, cached)
    )
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def train(
    config_path,
    manifest,
    output,
    updates=1024,
    seed=11,
    supports=2,
    steps=3,
    device="cuda",
    resume=False,
):
    config = load_config(config_path)
    schedule = read_schedule(manifest)
    if min(updates, supports, steps) < 1 or len(schedule) < updates:
        raise ValueError(
            "Training requires positive counts and enough ordered episodes"
        )
    settings = dict(
        updates=updates,
        seed=seed,
        supports=supports,
        steps=steps,
        outer_lr=3e-4,
        outer_clip=1.0,
    )
    binding = training_binding(config, manifest, schedule, settings)
    directory = Path(output)
    state_path = directory / "training.pt"
    with run_lock(directory):
        if state_path.exists() != resume:
            raise ValueError(
                "Use --resume for an existing training state or choose a new output directory"
            )
        if not resume and (directory / "basis.npz").exists():
            raise FileExistsError(directory / "basis.npz")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = backend_for(config, device)
        try:
            basis = check_basis(model.initial_basis(), config["backbone"])
            basis = torch.nn.Parameter(basis.detach().clone().to(device))
            optimizer = torch.optim.Adam([basis], lr=settings["outer_lr"])
            count, cursor = 0, 0
            if resume:
                saved = torch.load(state_path, map_location="cpu", weights_only=True)
                if saved["binding"] != binding:
                    raise ValueError(
                        "Cannot resume: training inputs or settings changed"
                    )
                with torch.no_grad():
                    basis.copy_(check_basis(saved["basis"], config["backbone"]))
                optimizer.load_state_dict(saved["optimizer"])
                count, cursor = saved["updates"], saved["cursor"]
                restore_rng(saved["rng"], device)
            while count < updates and cursor < len(schedule):
                case, labels = schedule[cursor]
                try:
                    loss, grad = model.train_step(case, labels, basis, supports, steps)
                    if (
                        grad.shape != basis.shape
                        or not torch.isfinite(grad).all()
                        or not torch.isfinite(torch.as_tensor(loss)).all()
                    ):
                        raise FloatingPointError(
                            "Nonfinite outer loss or invalid gradient"
                        )
                    optimizer.zero_grad(set_to_none=True)
                    basis.grad = grad.detach().to(basis)
                    norm = torch.nn.utils.clip_grad_norm_(
                        [basis], 1.0, error_if_nonfinite=True
                    )
                    optimizer.step()
                    count += 1
                    event = dict(loss_m=float(loss), gradient_norm=float(norm))
                except AdaptationFailure as exc:
                    event = dict(skipped=str(exc))
                cursor += 1
                saved = dict(
                    binding=binding,
                    updates=count,
                    cursor=cursor,
                    rng=rng_state(device),
                    basis=basis.detach().cpu(),
                    optimizer=optimizer.state_dict(),
                )
                with atomic_output(state_path, overwrite=True) as f:
                    torch.save(saved, f)
                print(
                    json.dumps(dict(cursor=cursor, updates=count, **event)), flush=True
                )
            if count != updates:
                raise RuntimeError(
                    f"Schedule exhausted after {count} of {updates} effective updates"
                )
            save_basis(
                directory / "basis.npz",
                basis,
                config["backbone"],
                dict(training_seed=seed, updates=count),
                overwrite=resume,
            )
        finally:
            model.close()
