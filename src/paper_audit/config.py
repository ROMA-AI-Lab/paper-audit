from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

USER_CONFIG_PATH = Path.home() / ".config" / "paper-audit" / "config.yaml"


@dataclass
class ProjectConfig:
    schematic_files: list[str] = field(default_factory=list)
    ignore_paths: list[str] = field(default_factory=list)
    dataset_sample_sizes: dict[str, int] = field(default_factory=dict)

    def is_schematic(self, rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/").lstrip("./")
        for pat in self.schematic_files:
            p = pat.replace("\\", "/").lstrip("./")
            if p.endswith("/") and norm.startswith(p):
                return True
            if norm == p or norm.endswith("/" + p):
                return True
        return False

    def is_ignored(self, rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/").lstrip("./")
        for pat in self.ignore_paths:
            p = pat.replace("\\", "/").lstrip("./")
            if norm.startswith(p):
                return True
        return False


def load_user_config() -> dict[str, Any]:
    if USER_CONFIG_PATH.exists():
        return yaml.safe_load(USER_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    return {}


def save_user_config(cfg: dict[str, Any]) -> None:
    USER_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    USER_CONFIG_PATH.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")


def load_project_config(search_dirs: list[Path], explicit_file: Path | None = None) -> ProjectConfig:
    candidates: list[Path] = []
    if explicit_file:
        candidates.append(explicit_file)
    for d in search_dirs:
        candidates.append(d / ".paperaudit.yml")
        candidates.append(d / ".paperaudit.yaml")

    merged = ProjectConfig()
    for path in candidates:
        if not path.exists():
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        merged.schematic_files.extend(data.get("schematic_files") or [])
        merged.ignore_paths.extend(data.get("ignore_paths") or [])
        for k, v in (data.get("dataset_sample_sizes") or {}).items():
            try:
                merged.dataset_sample_sizes[str(k).lower().strip()] = int(v)
            except (TypeError, ValueError):
                continue
    return merged
