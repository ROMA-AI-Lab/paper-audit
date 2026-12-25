"""原始数据 + 绘图脚本的复现对表（最后一层取证）。

把「疑似占位曲线」升级成「重跑复现、逐点比对」的实锤：

1. **复现侧**（`load_repro_curves`）：加载用户提供的原始数据文件
   （`.npy` / `.npz` / `.csv` / `.json`），或按 `--dump` 协议重跑 `.py` 绘图脚本，
   得到「真实应有的曲线」点序列。
2. **论文侧**（`collect_paper_curves`）：从论文 PDF 提取「实际呈现的曲线」点序列
   ——优先矢量基元（`VectorCurve`），纯位图论文则用位图曲线重建桥。
3. **比对**（`compare_curves`）：双方在归一化空间做插值对齐，算 RMSE / 最大偏差 /
   Pearson 相关系数，贪心配对。偏离超阈值 → HIGH「重跑曲线与论文曲线不符」；
   存疑 → MEDIUM；吻合 → 记入「复现通过」证据（可为疑似占位曲线降级背书）。

设计边界（诚实声明）：
- 比对基于**归一化形状**，坐标刻度/量纲/对数轴的差异无法自动消除，配对与结论
  均须人工最终确认；本模块只产出「可复现的逐点指标」，不替代判断。
- 脚本 `--dump` 协议要求脚本本身配合输出点序列；无法改造的脚本只能靠数据文件
  直接加载兜底，黑盒重跑（matplotlib 渲染提取）不在本模块实现，避免新依赖。

零新依赖：仅用 numpy + 标准库 subprocess/json/csv。
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import ProjectConfig
from ..models import Finding, Severity

# 脚本 dump 协议：script.py --dump <out.json> 输出曲线点序列 JSON
DUMP_FLAG = "--dump"
_SCRIPT_TIMEOUT = 180  # 秒
_MIN_POINTS = 4        # 少于该点数不参与比对
_MAX_REPRO_CURVES = 200  # 复现侧曲线数上限，防爆炸


@dataclass
class ReproducedCurve:
    """一条待比对的曲线（复现侧或论文侧通用）。"""

    name: str
    source: str
    xs: np.ndarray
    ys: np.ndarray


# ───────────────────────── 数据文件加载 ─────────────────────────


def _array_to_curves(arr: np.ndarray, base_name: str) -> list[ReproducedCurve]:
    """把 numpy 数组按约定展开为曲线列表。

    约定（写进文档）：
    - 1D → 单曲线，x = 索引；
    - 2D (N, 2) → 单曲线，第 0 列 x、第 1 列 y；
    - 2D (N, K) K>2 → K 条曲线，每列一条，x = 索引。
    """
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 0 or arr.size < _MIN_POINTS:
        return []
    if arr.ndim == 1:
        x = np.arange(arr.size, dtype=float)
        return [ReproducedCurve(base_name, base_name, x, arr)]
    if arr.ndim != 2:
        return []
    n, k = arr.shape
    if n < _MIN_POINTS:
        return []
    if k == 1:
        x = np.arange(n, dtype=float)
        return [ReproducedCurve(base_name, base_name, x, arr[:, 0])]
    if k == 2:
        return [ReproducedCurve(base_name, base_name, arr[:, 0], arr[:, 1])]
    # k > 2：每列一条曲线
    x = np.arange(n, dtype=float)
    out: list[ReproducedCurve] = []
    for ci in range(k):
        out.append(ReproducedCurve(f"{base_name}:col{ci}", base_name, x, arr[:, ci]))
    return out


def _json_to_curves(data, base_name: str) -> list[ReproducedCurve]:
    """把 JSON 结构按宽容约定展开为曲线列表。"""
    out: list[ReproducedCurve] = []

    def add(name: str, xs, ys):
        xs = np.asarray(xs, dtype=float).ravel()
        ys = np.asarray(ys, dtype=float).ravel()
        if xs.size >= _MIN_POINTS and xs.size == ys.size:
            out.append(ReproducedCurve(name, base_name, xs, ys))

    if isinstance(data, list):
        for i, item in enumerate(data):
            if isinstance(item, dict) and "x" in item and "y" in item:
                nm = item.get("name") or f"{base_name}#{i}"
                add(str(nm), item["x"], item["y"])
    elif isinstance(data, dict):
        # 单曲线 {x:[...], y:[...]}
        if "x" in data and "y" in data:
            add(base_name, data["x"], data["y"])
        elif "points" in data:
            pts = np.asarray(data["points"], dtype=float)
            if pts.ndim == 2 and pts.shape[1] >= 2:
                add(base_name, pts[:, 0], pts[:, 1])
        else:
            # {name: {x,y}} 或 {name: [[x,y],...]}
            for k, v in data.items():
                if isinstance(v, dict) and "x" in v and "y" in v:
                    add(str(k), v["x"], v["y"])
                elif isinstance(v, list):
                    arr = np.asarray(v, dtype=float)
                    if arr.ndim == 2 and arr.shape[1] >= 2:
                        add(str(k), arr[:, 0], arr[:, 1])
    return out


def _load_data_file(path: Path) -> list[ReproducedCurve]:
    """按扩展名加载单个数据文件。"""
    suffix = path.suffix.lower()
    base = path.name
    try:
        if suffix in (".npy", ".npz"):
            if suffix == ".npy":
                return _array_to_curves(np.load(path), base)
            with np.load(path) as npz:
                curves: list[ReproducedCurve] = []
                for k in npz.files:
                    curves.extend(_array_to_curves(npz[k], f"{base}:{k}"))
                return curves
        if suffix == ".json":
            return _json_to_curves(json.loads(path.read_text(encoding="utf-8")), base)
        if suffix in (".csv", ".tsv", ".txt"):
            delim = "\t" if suffix == ".tsv" else ","
            rows = []
            with path.open(newline="", encoding="utf-8", errors="ignore") as f:
                for row in csv.reader(f, delimiter=delim):
                    vals = []
                    for cell in row:
                        cell = cell.strip()
                        try:
                            vals.append(float(cell))
                        except ValueError:
                            vals.append(np.nan)
                    if vals:
                        rows.append(vals)
            if not rows:
                return []
            arr = np.asarray(rows, dtype=float)
            return _array_to_curves(arr, base)
    except Exception:
        return []
    return []


# ───────────────────────── 脚本 dump 协议 ─────────────────────────


def _run_dump_script(script: Path, out_json: Path, raw_dir: Path) -> tuple[bool, str]:
    """用当前解释器按 --dump 协议重跑脚本，返回 (成功, 错误说明)。"""
    try:
        proc = subprocess.run(
            [sys.executable, str(script), DUMP_FLAG, str(out_json)],
            cwd=str(raw_dir),
            capture_output=True,
            text=True,
            timeout=_SCRIPT_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return False, f"超时（>{_SCRIPT_TIMEOUT}s）"
    except Exception as e:  # noqa: BLE001
        return False, f"执行异常：{e}"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        reason = tail[-1][:200] if tail else f"退出码 {proc.returncode}"
        return False, f"退出码 {proc.returncode}：{reason}"
    return True, ""


# ───────────────────────── 复现侧入口 ─────────────────────────


def load_repro_curves(
    raw_dir: Path, workdir: Path, cfg: ProjectConfig | None = None
) -> tuple[list[ReproducedCurve], list[Finding], dict]:
    """加载/重跑复现侧曲线。

    返回 (curves, findings, stats)：
    - curves：可参与比对的复现曲线；
    - findings：环境/缺失类 INFO 告警（不涉及数据真伪本身）；
    - stats：{data_files, scripts_ok, scripts_skipped} 统计。
    """
    cfg = cfg or ProjectConfig()
    raw_dir = Path(raw_dir)
    curves: list[ReproducedCurve] = []
    findings: list[Finding] = []
    stats = {"data_files": 0, "scripts_ok": 0, "scripts_skipped": 0}
    dump_dir = workdir / "repro_dumps"
    dump_dir.mkdir(parents=True, exist_ok=True)

    if not raw_dir.exists() or not raw_dir.is_dir():
        findings.append(
            Finding(
                category="raw_data_reproduce",
                severity=Severity.INFO,
                title="--raw-data 目录不存在",
                location=str(raw_dir),
                evidence="提供的原始数据目录无法访问。",
                suggestion="确认 --raw-data 路径正确，目录内含 .npy/.npz/.csv/.json 数据文件或 .py 绘图脚本。",
            )
        )
        return curves, findings, stats

    data_files = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".npy", ".npz", ".csv", ".tsv", ".json")
    )
    scripts = sorted(p for p in raw_dir.rglob("*.py") if p.is_file())

    for df in data_files:
        loaded = _load_data_file(df)
        curves.extend(loaded)
        if loaded:
            stats["data_files"] += 1

    for s in scripts:
        out_json = dump_dir / f"{s.stem}_{abs(hash(str(s))) % 10**8}.json"
        ok, err = _run_dump_script(s, out_json, raw_dir)
        if ok and out_json.exists():
            loaded = _json_to_curves(json.loads(out_json.read_text(encoding="utf-8")), s.stem)
            if loaded:
                curves.extend(loaded)
                stats["scripts_ok"] += 1
            else:
                stats["scripts_skipped"] += 1
                findings.append(
                    Finding(
                        category="raw_data_reproduce",
                        severity=Severity.INFO,
                        title=f"绘图脚本 {s.name} 的 --dump 输出无法解析",
                        location=str(s.relative_to(raw_dir)) if raw_dir in s.parents else str(s),
                        evidence="脚本已按 --dump 协议运行成功，但输出 JSON 不含可解析的 {x, y} 点序列。",
                        suggestion="参考 examples/reproduce_example.py 的 --dump 输出格式（list of {name,x,y} 或 {x,y}）。",
                    )
                )
        else:
            stats["scripts_skipped"] += 1
            findings.append(
                Finding(
                    category="raw_data_reproduce",
                    severity=Severity.INFO,
                    title=f"绘图脚本 {s.name} 未成功复现",
                    location=str(s.relative_to(raw_dir)) if raw_dir in s.parents else str(s),
                    evidence=f"按 --dump 协议重跑失败：{err}。",
                    suggestion=(
                        "若脚本未实现 --dump 参数，请按 examples/reproduce_example.py 改造；"
                        "或直接把脚本输出的数据保存为 .npy/.csv/.json 放入该目录。"
                    ),
                )
            )

    if not curves:
        findings.append(
            Finding(
                category="raw_data_reproduce",
                severity=Severity.INFO,
                title="--raw-data 目录未提取到任何可复现曲线",
                location=str(raw_dir),
                evidence="目录内未找到可解析的数据文件（.npy/.npz/.csv/.json）或成功 dump 的绘图脚本。",
                suggestion="参考 ADVANCED.md「原始数据 + 绘图脚本」一节的目录约定与 --dump 协议。",
            )
        )

    return curves[: _MAX_REPRO_CURVES], findings, stats


# ───────────────────────── 论文侧曲线收集 ─────────────────────────


def collect_paper_curves(
    pdf_dirs: list[Path | None], cfg: ProjectConfig | None = None, max_curves: int = 60
) -> list[ReproducedCurve]:
    """从论文 PDF 收集实际呈现的曲线点序列（矢量优先，位图重建兜底）。"""
    from .bitmap_plot_reconstruction import reconstruct_bitmap_curves
    from .vector_prng import _extract_pdf_vectors

    cfg = cfg or ProjectConfig()
    paper: list[ReproducedCurve] = []
    for d in pdf_dirs:
        if not d:
            continue
        for pdf in sorted(d.rglob("*.pdf")):
            rel = str(pdf.relative_to(d)) if d in pdf.parents else pdf.name
            if cfg.is_ignored(rel):
                continue
            try:
                curves, _, _, has_fitz = _extract_pdf_vectors(pdf)
            except Exception:
                curves, has_fitz = [], False
            if has_fitz:
                for ci, c in enumerate(curves):
                    xs = np.asarray(c.xs, dtype=float).ravel()
                    ys = np.asarray(c.ys, dtype=float).ravel()
                    if xs.size < _MIN_POINTS:
                        continue
                    paper.append(
                        ReproducedCurve(
                            name=f"{pdf.stem}:p{c.page_idx + 1}:vec{ci}",
                            source=f"矢量基元 {pdf.name}",
                            xs=xs,
                            ys=ys,
                        )
                    )
            # 位图重建兜底（纯位图论文无矢量基元）
            try:
                _, bcurves, _ = reconstruct_bitmap_curves(pdf, cfg=cfg, max_curves=max_curves)
            except Exception:
                bcurves = []
            for bi, bc in enumerate(bcurves):
                pts = bc.get("points_normalized") or []
                if len(pts) < _MIN_POINTS:
                    continue
                arr = np.asarray(pts, dtype=float)
                paper.append(
                    ReproducedCurve(
                        name=f"{pdf.stem}:p{bc.get('page', '?')}:bmp{bi}",
                        source=f"位图重建 {pdf.name}",
                        xs=arr[:, 0],
                        ys=arr[:, 1],
                    )
                )
    return paper


# ───────────────────────── 归一化 + 比对 ─────────────────────────


def _normalize(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eps = 1e-9
    x = (xs - xs.min()) / (xs.max() - xs.min() + eps)
    y = (ys - ys.min()) / (ys.max() - ys.min() + eps)
    return x, y


def _compare_pair(px: np.ndarray, py: np.ndarray, rx: np.ndarray, ry: np.ndarray) -> dict | None:
    """归一化 + 插值对齐，返回 {rmse, max_dev, pearson_r, n_pts}。"""
    px, py = _normalize(px, py)
    rx, ry = _normalize(rx, ry)

    # 按 x 排序（np.interp 要求 x 单调递增）
    po = np.argsort(px)
    px, py = px[po], py[po]
    ro = np.argsort(rx)
    rx, ry = rx[ro], ry[ro]

    xmin = max(float(px[0]), float(rx[0]))
    xmax = min(float(px[-1]), float(rx[-1]))
    if xmax - xmin <= 1e-9:
        return None
    mask = (px >= xmin) & (px <= xmax)
    if int(mask.sum()) < _MIN_POINTS:
        return None

    r_interp = np.interp(px[mask], rx, ry)
    yp = py[mask]
    diff = yp - r_interp
    rmse = float(np.sqrt(np.mean(diff**2)))
    max_dev = float(np.max(np.abs(diff)))
    # 皮尔逊相关系数（保护零方差）
    if np.std(yp) < 1e-9 or np.std(r_interp) < 1e-9:
        pearson_r = 1.0 if rmse < 1e-6 else 0.0
    else:
        pearson_r = float(np.corrcoef(yp, r_interp)[0, 1])
    return {"rmse": rmse, "max_dev": max_dev, "pearson_r": pearson_r, "n_pts": int(mask.sum())}


def _judge(metrics: dict, cfg: ProjectConfig) -> tuple[str, Severity]:
    """按阈值判定 (标签, 严重度)。"""
    rmse = metrics["rmse"]
    r = metrics["pearson_r"]
    if rmse <= cfg.threshold("repro_rmse_match") and r >= cfg.threshold("repro_r_match"):
        return "match", Severity.INFO
    if rmse >= cfg.threshold("repro_rmse_mismatch") or r <= cfg.threshold("repro_r_mismatch"):
        return "mismatch", Severity.HIGH
    return "partial", Severity.MEDIUM


def compare_curves(
    paper_curves: list[ReproducedCurve],
    repro_curves: list[ReproducedCurve],
    cfg: ProjectConfig | None = None,
) -> tuple[list[Finding], list[dict]]:
    """逐对归一化比对，贪心配对。

    返回 (findings, comparisons)：
    - findings：mismatch → HIGH、partial → MEDIUM、未配对 repro → INFO；
    - comparisons：全部配对记录（含 match，作为「复现通过」证据落盘）。
    """
    cfg = cfg or ProjectConfig()
    findings: list[Finding] = []
    comparisons: list[dict] = []

    if not paper_curves:
        findings.append(
            Finding(
                category="raw_data_reproduce",
                severity=Severity.INFO,
                title="论文侧未提取到任何可比对曲线",
                location="raw_data_reproduce",
                evidence="论文 PDF 中矢量基元与位图重建曲线均为 0，无法与 --raw-data 复现曲线对表。",
                suggestion="确认论文提供了折线图（矢量或清晰位图）；纯文字/表格论文无曲线可比对，属正常。",
            )
        )
        return findings, comparisons
    if not repro_curves:
        return findings, comparisons

    # 全量两两比对
    pairs: list[tuple[float, int, int, dict]] = []
    for i, p in enumerate(paper_curves):
        for j, r in enumerate(repro_curves):
            m = _compare_pair(p.xs, p.ys, r.xs, r.ys)
            if m is not None:
                pairs.append((m["rmse"], i, j, m))
    if not pairs:
        findings.append(
            Finding(
                category="raw_data_reproduce",
                severity=Severity.INFO,
                title="论文曲线与复现曲线 x 范围无重叠，无法比对",
                location="raw_data_reproduce",
                evidence="归一化后所有曲线对的共同 x 范围过小，比对被跳过。",
                suggestion="确认 --raw-data 数据与论文图对应同一横轴量纲（如均为 epoch/step 序号）。",
            )
        )
        return findings, comparisons

    # 贪心配对：按 RMSE 升序，每条曲线只配一次
    pairs.sort(key=lambda t: t[0])
    used_paper: set[int] = set()
    used_repro: set[int] = set()
    for rmse, i, j, m in pairs:
        if i in used_paper or j in used_repro:
            continue
        used_paper.add(i)
        used_repro.add(j)
        label, sev = _judge(m, cfg)
        rec = {
            "paper_curve": paper_curves[i].name,
            "paper_source": paper_curves[i].source,
            "repro_curve": repro_curves[j].name,
            "repro_source": repro_curves[j].source,
            "label": label,
            **{k: round(v, 6) for k, v in m.items()},
        }
        comparisons.append(rec)

        if label == "mismatch":
            findings.append(
                Finding(
                    category="raw_data_reproduce",
                    severity=sev,
                    title="复现曲线与论文曲线显著不符（疑似图与数据不一致）",
                    location=f"{paper_curves[i].name} ↔ {repro_curves[j].name}",
                    evidence=(
                        f"归一化逐点比对：RMSE={m['rmse']:.4f}（阈值≥{cfg.threshold('repro_rmse_mismatch')}），"
                        f"Pearson r={m['pearson_r']:.4f}（阈值≤{cfg.threshold('repro_r_mismatch')}），"
                        f"最大偏差={m['max_dev']:.4f}，比对点数 {m['n_pts']}。"
                        f"论文呈现的曲线与原始数据/脚本重跑所得曲线形状明显偏离。"
                    ),
                    suggestion="人工核对曲线配对与坐标刻度后，向作者索要绘图脚本与随机种子做最终复现；若确认不符，属高危数据问题。",
                    extra={"comparison": rec},
                )
            )
        elif label == "partial":
            findings.append(
                Finding(
                    category="raw_data_reproduce",
                    severity=sev,
                    title="复现曲线与论文曲线部分偏离（存疑，需人工确认配对）",
                    location=f"{paper_curves[i].name} ↔ {repro_curves[j].name}",
                    evidence=(
                        f"归一化逐点比对：RMSE={m['rmse']:.4f}，Pearson r={m['pearson_r']:.4f}，"
                        f"最大偏差={m['max_dev']:.4f}。落在「吻合/不符」阈值之间。"
                    ),
                    suggestion="确认曲线配对、坐标轴刻度与数据子集是否一致后再下结论。",
                    extra={"comparison": rec},
                )
            )

    # 未配对的复现曲线：论文里找不到对应图
    unmatched = [repro_curves[j].name for j in range(len(repro_curves)) if j not in used_repro]
    if unmatched:
        findings.append(
            Finding(
                category="raw_data_reproduce",
                severity=Severity.INFO,
                title=f"{len(unmatched)} 条复现曲线未在论文中匹配到对应图",
                location="raw_data_reproduce",
                evidence="这些复现曲线在论文曲线中找不到形状相近的配对：" + ", ".join(unmatched[:20])
                + ("…" if len(unmatched) > 20 else ""),
                suggestion="确认这些数据是否对应论文中未提供或未提取到的图。",
                extra={"unmatched": unmatched},
            )
        )

    return findings, comparisons
