from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

USER_CONFIG_PATH = Path.home() / ".config" / "paper-audit" / "config.yaml"

# 可调阈值默认值（集中在 .paperaudit.yml 的 thresholds 段覆盖）
DEFAULT_THRESHOLDS: dict[str, float] = {
    "bib_title_similarity": 0.86,      # 引文标题相似度下限
    "bitmap_dhash_hamming": 2.0,       # 篇内位图重复 dHash 汉明距离上限
    "bitmap_corpus_hamming": 8.0,      # 跨论文位图重复 dHash(16) 汉明距离上限
    "bitmap_hf_ratio": 0.03,           # 位图高频能量占比下限（越低越平滑）
    "bitmap_interior_identical": 0.01, # 内部差异占比：低于此值判真重复
    "bitmap_local_diff_low": 0.08,     # 整图差异占比：低于此判同组子图/局部差异（降级 LOW）
    "benford_chi2": 15.5,              # Benford 卡方阈值 (df=8, p<0.05)
    "last_digit_bias": 0.25,           # 末位数字集中度阈值
    # 复现对表（--raw-data）：归一化空间逐点比对阈值
    "repro_rmse_match": 0.03,          # RMSE 低于此 + r 高于 repro_r_match → 判「吻合」
    "repro_r_match": 0.99,             # Pearson r 高于此 + RMSE 低于 repro_rmse_match → 吻合
    "repro_rmse_mismatch": 0.12,       # RMSE 高于此 或 r 低于 repro_r_mismatch → 判「不符」
    "repro_r_mismatch": 0.90,          # Pearson r 低于此 或 RMSE 高于 repro_rmse_mismatch → 不符
    # 跨论文洗稿检测（corpus-level plagiarism / sibling submissions）
    "corpus_table_shared_rows": 3.0,   # 两篇论文共享「行标签+数值逐字相同」的结果表行数下限
    "corpus_text_min_ratio": 0.03,     # 两篇论文共享「罕见正文 n-gram」占较短论文正文的比例下限（对齐 ETH 22%/29% 口径）
    "corpus_text_max_df": 4.0,         # 逐字片段保留的文档频率上限（高于此视为公共模板，降噪）
    "corpus_table_value_overlap": 5.0, # 两篇论文共享「带标准差实验数值」的下限（数值复用洗稿粗筛信号）
}


@dataclass
class ProjectConfig:
    schematic_files: list[str] = field(default_factory=list)
    ignore_paths: list[str] = field(default_factory=list)
    dataset_sample_sizes: dict[str, int] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)

    def threshold(self, key: str) -> float:
        return float(self.thresholds.get(key, DEFAULT_THRESHOLDS.get(key, 0.0)))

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
        for k, v in (data.get("thresholds") or {}).items():
            try:
                merged.thresholds[str(k).strip()] = float(v)
            except (TypeError, ValueError):
                continue
    return merged
