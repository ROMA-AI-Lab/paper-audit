from .bib_verifier import analyze_bib_files, analyze_pdf_references
from .pdf_bitmap_forensics import analyze_corpus_bitmaps
from .pdf_table_forensics import analyze_pdf_tables
from .raster_image import analyze_excel_files, analyze_raster_images
from .repo_ast import analyze_repo
from .statistical_feasibility import analyze_statistical_feasibility
from .table_forensics import analyze_latex_tables
from .text_figure_consistency import (
    analyze_text_figure_consistency,
    build_llm_caller,
)
from .truth_fetcher import (
    compare_baseline_against_truth,
    detect_truth_discrepancy,
    extract_baselines_from_tex,
    fetch_truth_for_baseline,
    load_index,
    locate_source,
    lookup_local,
)
from .vector_prng import analyze_corpus_pdfs, analyze_vector_pdfs_and_tikz

__all__ = [
    "analyze_bib_files",
    "analyze_corpus_bitmaps",
    "analyze_corpus_pdfs",
    "analyze_excel_files",
    "analyze_latex_tables",
    "analyze_pdf_references",
    "analyze_pdf_tables",
    "analyze_raster_images",
    "analyze_repo",
    "analyze_statistical_feasibility",
    "analyze_text_figure_consistency",
    "analyze_vector_pdfs_and_tikz",
    "build_llm_caller",
    "compare_baseline_against_truth",
    "detect_truth_discrepancy",
    "extract_baselines_from_tex",
    "fetch_truth_for_baseline",
    "load_index",
    "locate_source",
    "lookup_local",
]
