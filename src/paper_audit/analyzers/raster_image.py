from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import openpyxl
from PIL import ExifTags, Image

from ..config import ProjectConfig
from ..models import Finding, Severity

SUSPICIOUS_EDITORS = ("photoshop", "gimp", "illustrator", "affinity", "pixelmator", "meitu")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _dhash(img: Image.Image, hash_size: int = 8) -> np.ndarray:
    """计算 64-bit 差分感知哈希。"""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).flatten()


def _extract_software_tag(img: Image.Image) -> str:
    tags: list[str] = []
    for k, v in (img.info or {}).items():
        if isinstance(v, (str, bytes)) and k.lower() in {
            "software", "creator", "comment", "description", "author", "source"
        }:
            val = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v
            tags.append(f"{k}={val[:80]}")
    try:
        exif = img.getexif()
        for tag_id, val in exif.items():
            name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if name in {"Software", "ProcessingSoftware", "Make", "Model"}:
                tags.append(f"{name}={str(val)[:80]}")
    except Exception:
        pass
    return "; ".join(tags)


def analyze_raster_images(
    workspace: Path, cfg: ProjectConfig | None = None
) -> tuple[list[Finding], list[str]]:
    """
    检测 PNG/JPG/WebP 图片的：
    1. 后期修图软件元数据（如 Photoshop / GIMP）
    2. 跨图重复、水平/垂直翻转、180度旋转复用
    """
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    image_paths = sorted(
        p for p in workspace.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    rel_images: list[str] = []
    hashes: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for img_path in image_paths:
        rel = str(img_path.relative_to(workspace))
        if cfg.is_ignored(rel):
            continue
        rel_images.append(rel)
        try:
            with Image.open(img_path) as img:
                sw = _extract_software_tag(img)
                if (
                    sw
                    and not cfg.is_schematic(rel)
                    and any(ed in sw.lower() for ed in SUSPICIOUS_EDITORS)
                ):
                    findings.append(
                        Finding(
                            category="raster_image",
                            severity=Severity.MEDIUM,
                            title="图片元数据检测到后期修图软件痕迹",
                            location=rel,
                            evidence=f"图片元数据包含: {sw}",
                            suggestion="若是架构/概念示意图可加入 .paperaudit.yml 白名单；若是实验结果图请核实是否手动修改过内容。",
                        )
                    )

                if img.width >= 120 and img.height >= 120:
                    h_orig = _dhash(img)
                    h_fliph = _dhash(img.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
                    h_flipv = _dhash(img.transpose(Image.Transpose.FLIP_TOP_BOTTOM))
                    h_rot180 = _dhash(img.transpose(Image.Transpose.ROTATE_180))
                    hashes.append((rel, h_orig, h_fliph, h_flipv, h_rot180))
        except Exception:
            continue

    for i in range(len(hashes)):
        rel_a, ha, _, _, _ = hashes[i]
        for j in range(i + 1, len(hashes)):
            rel_b, hb, hb_fh, hb_fv, hb_r180 = hashes[j]
            checks = [
                ("高度相似/重复", int(np.sum(ha != hb))),
                ("水平镜像翻转复用", int(np.sum(ha != hb_fh))),
                ("垂直镜像翻转复用", int(np.sum(ha != hb_fv))),
                ("180度旋转复用", int(np.sum(ha != hb_r180))),
            ]
            label, dist = min(checks, key=lambda x: x[1])
            if dist <= 5:
                findings.append(
                    Finding(
                        category="raster_image",
                        severity=Severity.HIGH if dist <= 2 else Severity.MEDIUM,
                        title=f"不同图片文件间检测到视觉{label}",
                        location=f"{rel_a} <-> {rel_b}",
                        evidence=f"64-bit 感知哈希汉明距离仅为 {dist}（阈值 <= 5）。",
                        suggestion="对比两张图片，确认是否存在不同实验组误放同一张图或翻转复用的情况。",
                    )
                )

    return findings, rel_images


def analyze_excel_files(
    workspace: Path, cfg: ProjectConfig | None = None
) -> tuple[list[Finding], int]:
    """
    扫描工作区与仓库中所有 .xlsx 文件：
    1. 拦截 =RAND() / =RANDBETWEEN() / =RANDARRAY() 等随机造假公式
    2. 拦截非聚合型的硬编码加减乘除推演公式（如 =B2+0.3, =C3*1.05）
    """
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    xlsx_files = [
        p for p in workspace.rglob("*.xlsx") if not cfg.is_ignored(str(p.relative_to(workspace)))
    ]
    rng_pat = re.compile(r"\b(RAND|RANDBETWEEN|RANDARRAY)\s*\(", re.IGNORECASE)
    arith_tweak_pat = re.compile(
        r"^=\s*[A-Z]{1,3}\d+\s*[\+\-\*/]\s*\d+(\.\d+)?\s*$", re.IGNORECASE
    )

    for x_path in xlsx_files:
        rel = str(x_path.relative_to(workspace))
        try:
            wb = openpyxl.load_workbook(x_path, data_only=False)
        except Exception:
            continue

        rng_hits: list[str] = []
        tweak_hits: list[str] = []

        for sheet in wb.worksheets:
            for row in sheet.iter_rows():
                for cell in row:
                    val = cell.value
                    if not isinstance(val, str) or not val.startswith("="):
                        continue
                    loc = f"{sheet.title}!{cell.coordinate}"
                    if rng_pat.search(val):
                        rng_hits.append(f"{loc}: `{val}`")
                    elif arith_tweak_pat.match(val.strip()):
                        tweak_hits.append(f"{loc}: `{val}`")

        if rng_hits:
            findings.append(
                Finding(
                    category="excel_formula",
                    severity=Severity.HIGH,
                    title="Excel 源文件包含随机数生成公式",
                    location=rel,
                    evidence="命中单元格示例: " + ", ".join(rng_hits[:6]),
                    suggestion="核查对应图表或表格数据是否直接来源于 Excel 随机函数。",
                )
            )
        if tweak_hits:
            findings.append(
                Finding(
                    category="excel_formula",
                    severity=Severity.HIGH,
                    title="Excel 源文件包含对其他单元格硬编码加减乘除的推演公式",
                    location=rel,
                    evidence=f"共发现 {len(tweak_hits)} 处，示例: " + ", ".join(tweak_hits[:6]),
                    suggestion="人工核验这些单元格是正常的单位换算，还是在基准数据上强行平移/缩放的造假公式。",
                )
            )
        wb.close()

    return findings, len(xlsx_files)
