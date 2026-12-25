from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


class ReviewStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    DOWNGRADED = "downgraded"


@dataclass
class Finding:
    category: str
    severity: Severity
    title: str
    location: str
    evidence: str
    suggestion: str
    extra: dict[str, Any] = field(default_factory=dict)
    review_status: str = "pending"
    review_evidence: str = ""
    uid: str = ""  # 全局稳定编号（如 "#7"），报告与 review 共用，避免分组重排后错位

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


@dataclass
class CoverageEntry:
    status: str = "skipped"  # ran | skipped | unavailable
    reason: str = ""
    count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuditSummary:
    pdf_source: str | None = None
    overleaf_source: str | None = None
    github_source: str | None = None
    pdf_files: int = 0
    vector_curves_extracted: int = 0
    scatter_groups_extracted: int = 0
    error_bands_extracted: int = 0
    bitmap_curves_reconstructed: int = 0
    tex_files: int = 0
    image_files: list[str] = field(default_factory=list)
    visual_forensics: list[str] = field(default_factory=list)
    vlm_reviews: list[dict[str, Any]] = field(default_factory=list)
    repro_comparisons: list[dict[str, Any]] = field(default_factory=list)
    excel_files: int = 0
    tables_checked: int = 0
    pdf_tables_checked: int = 0
    bib_entries_checked: int = 0
    py_files_checked: int = 0
    ipynb_digests: list[dict[str, Any]] = field(default_factory=list)
    repo_key_files: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    coverage: dict[str, CoverageEntry] = field(default_factory=dict)
    fingerprint: dict[str, Any] = field(default_factory=dict)
    evidence_dir: str | None = None

    def mark(self, module: str, status: str, reason: str = "", count: int = 0) -> None:
        self.coverage[module] = CoverageEntry(status=status, reason=reason, count=count)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pdf_source": self.pdf_source,
            "overleaf_source": self.overleaf_source,
            "github_source": self.github_source,
            "stats": {
                "pdf_files": self.pdf_files,
                "vector_curves_extracted": self.vector_curves_extracted,
                "scatter_groups_extracted": self.scatter_groups_extracted,
                "error_bands_extracted": self.error_bands_extracted,
                "bitmap_curves_reconstructed": self.bitmap_curves_reconstructed,
                "tex_files": self.tex_files,
                "image_files_count": len(self.image_files),
                "excel_files": self.excel_files,
                "tables_checked": self.tables_checked,
                "pdf_tables_checked": self.pdf_tables_checked,
                "bib_entries_checked": self.bib_entries_checked,
                "py_files_checked": self.py_files_checked,
            },
            "fingerprint": self.fingerprint,
            "coverage": {k: v.to_dict() for k, v in self.coverage.items()},
            "evidence_dir": self.evidence_dir,
            "image_files": self.image_files,
            "visual_forensics": self.visual_forensics,
            "vlm_reviews": self.vlm_reviews,
            "repro_comparisons": self.repro_comparisons,
            "ipynb_digests": self.ipynb_digests,
            "repo_key_files": self.repo_key_files,
            "findings": [f.to_dict() for f in self.findings],
        }
