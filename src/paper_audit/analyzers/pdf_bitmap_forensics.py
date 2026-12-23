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
    """粗略判断位图是否像「曲线图/折线图」：含明显的非文字细线结构。

    用 Sobel 梯度边缘占比 + 横向长直线检测近似。这里用简化判据：
    边缘像素占比落在折线图典型区间，且不像是照片（照片边缘密集且随机）。
    """
    from scipy.ndimage import sobel

    gx = sobel(gray.astype(np.float64), axis=1)
    gy = sobel(gray.astype(np.float64), axis=0)
    mag = np.hypot(gx, gy)
    edge_ratio = float(np.mean(mag > 60))
    # 折线图边缘占比通常 2%~15%；照片往往 >20% 或 <1%
    return 0.01 <= edge_ratio <= 0.20


def _curve_smoothness_signal(gray: np.ndarray) -> dict:
    """位图曲线「异常平滑」指纹。

    真实实验曲线（如 loss、reward）在像素级通常带有轻微抖动/噪声，
    而 AI 占位曲线常是理想解析函数（饱和指数、光滑多项式）光栅化，
    表现为：沿曲线切向的局部直线度极高、缺乏高频抖动。

    这里用「连通细线的局部曲率抖动」的近似：对整图做高频能量占比分析，
    返回高频能量占比（越低 = 越平滑 = 越可疑）。
    """
    from scipy.ndimage import gaussian_filter

    g = gray.astype(np.float64)
    # 高频分量 = 原图 - 高斯平滑
    smooth = gaussian_filter(g, sigma=1.5)
    high_freq = np.abs(g - smooth)
    total_energy = float(np.sum(np.abs(g - g.mean())))
    high_energy = float(np.sum(high_freq))
    hf_ratio = high_energy / total_energy if total_energy > 1e-6 else 0.0
    return {"high_freq_energy_ratio": round(hf_ratio, 4)}


def analyze_pdf_bitmaps(
    pdf_path: Path, cfg: ProjectConfig | None = None
) -> list[Finding]:
    """PDF 内嵌位图取证：位图重复复用 + 位图曲线异常平滑。

    覆盖「矢量取证无效」的纯位图论文（如 ETH 实锤中 17 篇无矢量曲线的论文）。
    """
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    rel = pdf_path.name

    bitmaps = _embedded_bitmaps(pdf_path)
    if not bitmaps:
        return findings

    # 1. 篇内位图重复/翻转复用（仅报「大尺寸 + 像曲线图 + 哈希近乎一致」的强重复，
    #    排除论文里大量重复出现的小 icon/logo/头像等正常元素）
    hashes: list[tuple[int, np.ndarray, tuple[int, int], bool]] = []
    for xref, pno, arr in bitmaps:
        from PIL import Image

        im = Image.fromarray(arr)
        h = _dhash(im)
        # 只保留「大尺寸（宽高均>=300px）且像曲线图」的位图参与重复比对
        is_plot = _is_plot_like(arr)
        large = arr.shape[0] >= 300 and arr.shape[1] >= 300
        hashes.append((xref, h, arr.shape[:2], is_plot and large))

    flagged_pairs: set[tuple[int, int]] = set()
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            xa, ha, sha, pa = hashes[i]
            xb, hb, shb, pb = hashes[j]
            if (xa, xb) in flagged_pairs or (xb, xa) in flagged_pairs:
                continue
            # 仅当两张都是「大尺寸 + 像曲线图」且尺寸完全一致才判重复
            if not (pa and pb) or sha != shb:
                continue
            dist = _hamming(ha, hb)
            if dist <= 2:
                findings.append(
                    Finding(
                        category="pdf_bitmap",
                        severity=Severity.HIGH,
                        title="论文内存在完全相同/近乎相同的实验位图（疑似复制粘贴复用）",
                        location=rel,
                        evidence=f"内嵌位图 xref={xa} 与 xref={xb} 尺寸相同({sha[1]}x{sha[0]})，感知哈希汉明距离 {dist}（阈值<=2）。",
                        suggestion="对比两张位图，确认是否为不同实验组误放同一张图或翻转复用。",
                    )
                )
                flagged_pairs.add((xa, xb))

    # 2. 位图曲线异常平滑（AI 占位曲线指纹）
    smooth_flagged = 0
    for xref, pno, arr in bitmaps:
        # 只分析大尺寸 + 像曲线图的位图，排除小 icon
        if arr.shape[0] < 300 or arr.shape[1] < 300:
            continue
        if not _is_plot_like(arr):
            continue
        sig = _curve_smoothness_signal(arr)
        hf = sig["high_freq_energy_ratio"]
        # 高频能量占比过低 → 曲线缺乏真实实验噪声，疑似理想函数光栅化
        if hf < 0.03:
            smooth_flagged += 1
    # 要求至少 3 张位图同时异常平滑才报（单张误报率太高）
    if smooth_flagged >= 3:
        findings.append(
            Finding(
                category="pdf_bitmap",
                severity=Severity.MEDIUM,
                title="多张位图曲线高频噪声能量异常偏低（疑似理想函数/占位曲线光栅化）",
                location=rel,
                evidence=(
                    f"共 {smooth_flagged} 张位图的曲线高频噪声能量占比低于 3%，"
                    f"曲线缺乏真实实验应有的像素级抖动，疑似由解析函数或 AI 占位图光栅化生成。"
                ),
                suggestion="向作者索要该图的原始实验数据文件与绘图脚本，确认是否为误留的占位图。",
            )
        )

    return findings


def analyze_corpus_bitmaps(
    pdf_dir: Path, cfg: ProjectConfig | None = None, hash_size: int = 16
) -> list[Finding]:
    """跨论文位图比对（补 Copied Curves 的第二缺口）。

    现有跨论文比对（analyze_corpus_pdfs）只查矢量曲线；纯位图论文之间复制同一张图
    查不到。这里对语料库内所有 PDF 的内嵌位图做跨论文 dHash 比对，找出「同一张
    实验图出现在不同论文」的重复（ETH 的 Copied Curves / Duplicated 类造假）。

    注意：仅对「大尺寸 + 像曲线图」的位图参与比对，避免论文里大量正常的小 icon/
    logo 造成误报；跨论文时用更细的 hash_size=16 提高区分度，避免不同论文的正常
    相似图（如标准 benchmark 示意图）误撞。
    """
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []

    pdfs = sorted(
        p for p in pdf_dir.rglob("*.pdf")
        if not cfg.is_ignored(str(p.relative_to(pdf_dir)))
    )

    # 收集所有「大尺寸 + 像曲线图」位图的 hash
    corpus: list[tuple[str, int, np.ndarray, tuple[int, int]]] = []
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
            corpus.append((pdf.name, pno, h, arr.shape[:2]))

    if len(corpus) < 2:
        return findings

    # 跨论文两两比对（只报不同论文之间的重复）
    flagged: set[tuple[str, str]] = set()
    for i in range(len(corpus)):
        for j in range(i + 1, len(corpus)):
            na, pno_a, ha, sha = corpus[i]
            nb, pno_b, hb, shb = corpus[j]
            if na == nb:
                continue  # 同论文内的重复由 analyze_pdf_bitmaps 负责
            key = tuple(sorted((na, nb)))
            if key in flagged:
                continue
            if sha != shb:
                continue
            dist = _hamming(ha, hb)
            # hash_size=16 时，总位数 256；跨论文重复用更严阈值 dist<=8
            if dist <= 8:
                findings.append(
                    Finding(
                        category="pdf_bitmap",
                        severity=Severity.HIGH,
                        title="不同论文间存在近乎相同的实验位图（疑似跨论文复制/抄袭图）",
                        location=f"{na} <-> {nb}",
                        evidence=(
                            f"{na} 第 {pno_a} 页 与 {nb} 第 {pno_b} 页 的内嵌位图"
                            f"尺寸相同({sha[1]}x{sha[0]})，感知哈希汉明距离 {dist}"
                            f"（hash_size={hash_size}，阈值<=8）。"
                        ),
                        suggestion="人工核对两张图是否同一实验数据/图，判断是否存在跨论文抄袭。",
                    )
                )
                flagged.add(key)

    return findings
