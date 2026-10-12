"""Centralized server paths; machine settings remain outside version control."""
from dataclasses import dataclass
from pathlib import Path
import json

@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path
    dataset_root: Path
    assets_root: Path
    external_backbone_root: Path

    @classmethod
    def load(cls, config=None):
        config = Path(config) if config else Path(__file__).resolve().parents[1] / "configs/paths.local.json"
        values = json.loads(config.read_text())
        paths = cls(**{name: Path(values[name]).resolve() for name in cls.__dataclass_fields__})
        if paths.assets_root.parent != paths.project_root:
            raise ValueError("assets_root must belong to the project")
        return paths

    @staticmethod
    def _child(root, relative):
        target = root / relative
        # Lexical containment permits documented links to reused external assets.
        if ".." in Path(relative).parts or Path(relative).is_absolute():
            raise ValueError("Expected a relative path without parent traversal")
        return target

    def asset(self, relative):
        return self._child(self.assets_root, relative)

    def dataset(self, relative):
        return self._child(self.dataset_root, relative)


def rebase_dataset_references(value, dataset_root=None):
    """Read archived metadata using the relocated root, without rewriting tensors."""
    import re
    config = Path(__file__).resolve().parents[1] / "configs/paths.local.json"
    root = str(dataset_root or (ProjectPaths.load().dataset_root if config.is_file() else "/kling_test/gen4/wuzihao08/datasets/MotionTTT"))
    legacy = "/kling_test/gen4/wuzihao08/" + "datasets/"
    pattern = re.compile(re.escape(legacy) + r"(BEDLAM|EMDB|MotionTTT-debug|MotionTTT-diagnostics|MotionTTT-baseline|external_benchmarks)(?=/|$|\s|" + re.escape(chr(34)) + "|" + re.escape(chr(39)) + ")")
    registry = Path(__file__).resolve().parents[1] / "assets/manifests/dataset_path_relocation.json"
    digests = _relocation_digests(str(registry), registry.stat().st_mtime_ns) if registry.is_file() else {}
    def walk(item):
        if isinstance(item, str):
            return digests.get(item, pattern.sub(lambda match: root + "/" + match.group(1), item))
        if isinstance(item, Path):
            return Path(walk(str(item)))
        if isinstance(item, dict):
            return {walk(k): walk(v) for k, v in item.items()}
        if isinstance(item, list):
            return [walk(x) for x in item]
        if isinstance(item, tuple):
            return tuple(walk(x) for x in item)
        return item
    return walk(value)


from functools import lru_cache


@lru_cache(maxsize=4)
def _relocation_digests(registry, modified_ns):
    record = json.loads(Path(registry).read_text())
    if record.get("path_only") is not True or record.get("numeric_artifacts_modified") is not False:
        raise ValueError("Unapproved dataset relocation ledger")
    return record["old_to_new_sha256"]
