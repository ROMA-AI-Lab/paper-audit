from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    HIGH = "HIGH"        # 高危强证据 / 明确算术或公式错误
    MEDIUM = "MEDIUM"    # 疑似异常，需当面核实或由 Agent VLM/代码复核
    LOW = "LOW"          # 轻微规范问题或统计提示
    INFO = "INFO"        # 辅助摘要信息


@dataclass
class Finding:
    category: str
    severity: Severity
    title: str
    location: str
    evidence: str
    suggestion: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


@dataclass
class AuditSummary:
    overleaf_source: str | None = None
    github_source: str | None = None
    pdf_files: int = 0
    tex_files: int = 0
    image_files: list[str] = field(default_factory=list)
    excel_files: int = 0
    tables_checked: int = 0
    bib_entries_checked: int = 0
    py_files_checked: int = 0
    ipynb_digests: list[dict[str, Any]] = field(default_factory=list)
    repo_key_files: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overleaf_source": self.overleaf_source,
            "github_source": self.github_source,
            "stats": {
                "pdf_files": self.pdf_files,
                "tex_files": self.tex_files,
                "image_files_count": len(self.image_files),
                "excel_files": self.excel_files,
                "tables_checked": self.tables_checked,
                "bib_entries_checked": self.bib_entries_checked,
                "py_files_checked": self.py_files_checked,
            },
            "image_files": self.image_files,
            "ipynb_digests": self.ipynb_digests,
            "repo_key_files": self.repo_key_files,
            "findings": [f.to_dict() for f in self.findings],
        }
