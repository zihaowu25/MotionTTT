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
