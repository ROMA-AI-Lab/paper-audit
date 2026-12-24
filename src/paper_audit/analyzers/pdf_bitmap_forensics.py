from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import ProjectConfig
from ..models import Finding, Severity


def _dhash_from_array(gray: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """对灰度数组做 8x8 感知哈希（dHash）。"""
    from PIL import Image

    img = Image.fromarray(gray.astype(np.uint8))
    return _dhash(img, hash_size)


def _dhash(img, hash_size: int = 8) -> np.ndarray:
    from PIL import Image

    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).flatten()


def _hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(a != b))


def _pair_diff_profile(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """逐像素差分画像：区分「整图复制」与「同组子图共享坐标轴/刻度差异」。

    共享坐标轴的同组子图，差异集中在四周 12% 边缘带（坐标轴刻度、图例、子图标题），
    而绘图区内部几乎一致；真复制则是整图（含内部）一致。
    """
    if a.shape != b.shape:
        return {"pct_diff": 1.0, "interior_diff": 1.0, "edge_diff": 1.0}
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    changed = diff > 15
    h, w = changed.shape
    my, mx = max(1, int(h * 0.12)), max(1, int(w * 0.12))
    if h <= 2 * my or w <= 2 * mx:
        return {"pct_diff": float(np.mean(changed)), "interior_diff": float(np.mean(changed)), "edge_diff": 0.0}
    interior = changed[my : h - my, mx : w - mx]
    edge_mask = np.zeros_like(changed)
    edge_mask[:my, :] = True
    edge_mask[h - my :, :] = True
    edge_mask[:, :mx] = True
    edge_mask[:, w - mx :] = True
    return {
        "pct_diff": round(float(np.mean(changed)), 5),
        "interior_diff": round(float(np.mean(interior)), 5),
        "edge_diff": round(float(np.mean(changed[edge_mask])), 5),
    }


def _classify_pair(profile: dict[str, float], cfg: ProjectConfig, corpus: bool = False) -> tuple[Severity, str, str]:
    """基于逐像素差分把近重复位图分成真复制 / 局部差异子图 / 待视觉核对。

    实测教训（2026-12-24 I2LDL）：同组 CD 临界差图共用坐标轴，dHash 距离 <=2，
    但整图差异 1.6%–5.7%、差异集中在绘图区曲线本身，边缘刻度反而一致。
    因此「真复制」必须看整图/内部差异接近 0，而不是看边缘差异占比。
    """
    ident = cfg.threshold("bitmap_interior_identical")
    low_thresh = cfg.threshold("bitmap_local_diff_low")
    interior = profile["interior_diff"]
    edge = profile["edge_diff"]
    pct = profile["pct_diff"]
    ev = (
        f"逐像素差分：整图差异 {pct:.2%}、绘图区内部差异 {interior:.2%}、"
        f"四周边缘带差异 {edge:.2%}。"
    )
    if interior <= ident and pct <= ident * 2:
        return (
            Severity.HIGH,
            "论文内存在完全相同/近乎相同的实验位图（疑似复制粘贴复用）"
            if not corpus
            else "不同论文间存在近乎相同的实验位图（疑似跨论文复制/抄袭图）",
            ev + " 绘图区内部几乎完全一致，符合整图复用特征。",
        )
    if pct <= low_thresh:
        return (
            Severity.LOW,
            "位图近重复但存在局部像素差异（疑似同组子图共享坐标轴/曲线微调）",
            ev + " 差异仅占整图很小比例，符合共享坐标轴同组子图特征；已自动降级为低风险并留痕，仍建议视觉确认。",
        )
    return (
        Severity.MEDIUM,
        "位图近重复但存在明显局部差异（需视觉核对）",
        ev + " 感知哈希接近但像素有实质差异，需人工确认是否为不同实验结果。",
    )


def _embedded_bitmaps(pdf_path: Path) -> list[tuple[int, int, np.ndarray]]:
    """提取 PDF 内嵌位图，返回 (xref, page_index, 灰度数组)。"""
    import pymupdf

    out: list[tuple[int, int, np.ndarray]] = []
    doc = pymupdf.open(pdf_path)
    for pno in range(len(doc)):
        page = doc[pno]
        seen: set[int] = set()
        for im in page.get_images(full=True):
            xref = im[0]
            if xref in seen:
                continue
            seen.add(xref)
            try:
                info = doc.extract_image(xref)
            except Exception:
                continue
            pix = info.get("image")
            if pix is None:
                continue
            try:
                from PIL import Image

                im = Image.open(__import__("io").BytesIO(pix)).convert("L")
                if im.width < 64 or im.height < 64:
                    continue
                arr = np.asarray(im, dtype=np.uint8)
                out.append((xref, pno, arr))
            except Exception:
                continue
    doc.close()
    return out


def _is_plot_like(gray: np.ndarray) -> bool:
    """粗略判断位图是否像「曲线图/折线图」：含明显的非文字细线结构。"""
    from scipy.ndimage import sobel

    gx = sobel(gray.astype(np.float64), axis=1)
    gy = sobel(gray.astype(np.float64), axis=0)
    mag = np.hypot(gx, gy)
    edge_ratio = float(np.mean(mag > 60))
    return 0.01 <= edge_ratio <= 0.20


def _curve_smoothness_signal(gray: np.ndarray) -> dict:
    """位图曲线「异常平滑」指纹（高频能量占比越低 = 越可疑）。"""
    from scipy.ndimage import gaussian_filter

    g = gray.astype(np.float64)
    smooth = gaussian_filter(g, sigma=1.5)
    high_freq = np.abs(g - smooth)
    total_energy = float(np.sum(np.abs(g - g.mean())))
    high_energy = float(np.sum(high_freq))
    hf_ratio = high_energy / total_energy if total_energy > 1e-6 else 0.0
    return {"high_freq_energy_ratio": round(hf_ratio, 4)}


def analyze_pdf_bitmaps(
    pdf_path: Path, cfg: ProjectConfig | None = None
) -> list[Finding]:
    """PDF 内嵌位图取证：位图重复复用（含逐像素差分分级）+ 位图曲线异常平滑。"""
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    rel = pdf_path.name

    bitmaps = _embedded_bitmaps(pdf_path)
    if not bitmaps:
        return findings

    arr_by_xref = {x: arr for x, _, arr in bitmaps}
    hashes: list[tuple[int, np.ndarray, tuple[int, int], bool]] = []
    for xref, pno, arr in bitmaps:
        from PIL import Image

        im = Image.fromarray(arr)
        h = _dhash(im)
        is_plot = _is_plot_like(arr)
        large = arr.shape[0] >= 300 and arr.shape[1] >= 300
        hashes.append((xref, h, arr.shape[:2], is_plot and large))

    flagged_pairs: set[tuple[int, int]] = set()
    h_thresh = cfg.threshold("bitmap_dhash_hamming")
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            xa, ha, sha, pa = hashes[i]
            xb, hb, shb, pb = hashes[j]
            if (xa, xb) in flagged_pairs or (xb, xa) in flagged_pairs:
                continue
            if not (pa and pb) or sha != shb:
                continue
            dist = _hamming(ha, hb)
            if dist <= h_thresh:
                profile = _pair_diff_profile(arr_by_xref[xa], arr_by_xref[xb])
                severity, title, ev = _classify_pair(profile, cfg, corpus=False)
                findings.append(
                    Finding(
                        category="pdf_bitmap",
                        severity=severity,
                        title=title,
                        location=rel,
                        evidence=(
                            f"内嵌位图 xref={xa} 与 xref={xb} 尺寸相同({sha[1]}x{sha[0]})，"
                            f"感知哈希汉明距离 {dist}（阈值<={h_thresh}）。{ev}"
                        ),
                        suggestion="对比两张位图，确认是否为不同实验组误放同一张图或共享坐标轴的同组子图。",
                        extra={"xref_a": xa, "xref_b": xb, "dhash_hamming": dist, "diff_profile": profile},
                    )
                )
                flagged_pairs.add((xa, xb))

    smooth_flagged = 0
    hf_thresh = cfg.threshold("bitmap_hf_ratio")
    for xref, pno, arr in bitmaps:
        if arr.shape[0] < 300 or arr.shape[1] < 300:
            continue
        if not _is_plot_like(arr):
            continue
        sig = _curve_smoothness_signal(arr)
        if sig["high_freq_energy_ratio"] < hf_thresh:
            smooth_flagged += 1
    if smooth_flagged >= 3:
        findings.append(
            Finding(
                category="pdf_bitmap",
                severity=Severity.MEDIUM,
                title="多张位图曲线高频噪声能量异常偏低（疑似理想函数/占位曲线光栅化）",
                location=rel,
                evidence=(
                    f"共 {smooth_flagged} 张位图的曲线高频噪声能量占比低于 {hf_thresh:.2f}，"
                    f"曲线缺乏真实实验应有的像素级抖动，疑似由解析函数或 AI 占位图光栅化生成。"
                ),
                suggestion="向作者索要该图的原始实验数据文件与绘图脚本，确认是否为误留的占位图。",
            )
        )

    return findings


def analyze_corpus_bitmaps(
    pdf_dir: Path, cfg: ProjectConfig | None = None, hash_size: int = 16
) -> list[Finding]:
    """跨论文位图比对（含逐像素差分分级）。"""
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []

    pdfs = sorted(
        p for p in pdf_dir.rglob("*.pdf")
        if not cfg.is_ignored(str(p.relative_to(pdf_dir)))
    )

    corpus: list[tuple[str, int, np.ndarray, np.ndarray, tuple[int, int]]] = []
    for pdf in pdfs:
        try:
            bitmaps = _embedded_bitmaps(pdf)
        except Exception:
            continue
        for xref, pno, arr in bitmaps:
            if arr.shape[0] < 300 or arr.shape[1] < 300:
                continue
            if not _is_plot_like(arr):
                continue
            from PIL import Image

            h = _dhash(Image.fromarray(arr), hash_size=hash_size)
            corpus.append((pdf.name, pno, h, arr, arr.shape[:2]))

    if len(corpus) < 2:
        return findings

    flagged: set[tuple[str, str]] = set()
    h_thresh = cfg.threshold("bitmap_corpus_hamming")
    for i in range(len(corpus)):
        na, pno_a, ha, aa, sha = corpus[i]
        for j in range(i + 1, len(corpus)):
            nb, pno_b, hb, ab, shb = corpus[j]
            if na == nb:
                continue
            key = tuple(sorted((na, nb)))
            if key in flagged or sha != shb:
                continue
            dist = _hamming(ha, hb)
            if dist <= h_thresh:
                profile = _pair_diff_profile(aa, ab)
                severity, title, ev = _classify_pair(profile, cfg, corpus=True)
                findings.append(
                    Finding(
                        category="pdf_bitmap",
                        severity=severity,
                        title=title,
                        location=f"{na} <-> {nb}",
                        evidence=(
                            f"{na} 第 {pno_a} 页 与 {nb} 第 {pno_b} 页 的内嵌位图"
                            f"尺寸相同({sha[1]}x{sha[0]})，感知哈希汉明距离 {dist}"
                            f"（hash_size={hash_size}，阈值<={h_thresh}）。{ev}"
                        ),
                        suggestion="人工核对两张图是否同一实验数据/图，判断是否存在跨论文抄袭。",
                        extra={"diff_profile": profile, "dhash_hamming": dist},
                    )
                )
                flagged.add(key)

    return findings
