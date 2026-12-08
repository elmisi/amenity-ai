from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Optional, Tuple, TYPE_CHECKING

from .ocr import read_page

if TYPE_CHECKING:
    from PIL.Image import Image
    from pymupdf import Page


@dataclass(frozen=True)
class PdfExtractMeta:
    method: str
    extract_time_s: float
    ocr_time_s: Optional[float] = None
    ocr_mode: Optional[str] = None
    pages: Optional[int] = None
    dpi: Optional[int] = None


def extract_pdf_text(path: Path, *, max_chars: int = 15000) -> Optional[str]:
    text, _reason = extract_pdf_text_with_reason(path, max_chars=max_chars)
    return text


def extract_pdf_text_with_reason(path: Path, *, max_chars: int = 15000) -> Tuple[Optional[str], Optional[str]]:
    text, reason, _meta = extract_pdf_text_with_meta(path, max_chars=max_chars, ocr_mode="balanced")
    return text, reason


def extract_pdf_text_with_meta(
    path: Path,
    *,
    max_chars: int = 15000,
    ocr_mode: str = "balanced",
) -> Tuple[Optional[str], Optional[str], Optional[PdfExtractMeta]]:
    t0 = time.perf_counter()
    adaptive_result = _extract_adaptive_pdf(path, max_chars=max_chars) if ocr_mode == "adaptive" else None
    if adaptive_result is not None:
        text, meta = adaptive_result
        if text:
            return text, meta.method, meta

    joined = ""
    try:
        from pypdf import PdfReader

        try:
            reader = PdfReader(str(path))
            parts: list[str] = []
            for page in reader.pages[:50]:
                try:
                    text = page.extract_text() or ""
                except Exception:
                    text = ""
                if text.strip():
                    parts.append(text.strip())
                if sum(len(p) for p in parts) >= max_chars:
                    break
            joined = "\n\n".join(parts).strip()
        except Exception:
            joined = ""
    except Exception:
        joined = ""

    if joined:
        elapsed = time.perf_counter() - t0
        return joined[:max_chars], "text", PdfExtractMeta(method="text", extract_time_s=elapsed)

    poppler_text = _extract_pdf_text_pdftotext(path, max_chars=max_chars)
    if poppler_text:
        elapsed = time.perf_counter() - t0
        return poppler_text, "pdftotext", PdfExtractMeta(method="pdftotext", extract_time_s=elapsed)

    if adaptive_result is not None and adaptive_result[1].pages:
        return None, "No extractable text after OCR", None
    ocr_text, ocr_meta = _extract_pdf_text_ocr(path, max_chars=max_chars, ocr_mode=ocr_mode)
    if not ocr_text:
        return None, "No extractable text (enable OCR with system tesseract)", None
    elapsed = time.perf_counter() - t0
    meta = PdfExtractMeta(
        method="ocr",
        extract_time_s=elapsed,
        ocr_time_s=ocr_meta.ocr_time_s if ocr_meta else elapsed,
        ocr_mode=ocr_mode,
        pages=ocr_meta.pages if ocr_meta else None,
        dpi=ocr_meta.dpi if ocr_meta else None,
    )
    return ocr_text, "ocr", meta


def _raster_covers_page(page: Page) -> bool:
    from pymupdf import Rect

    # Image bboxes use unrotated page coordinates.
    bounds = page.rect * page.derotation_matrix
    covered = sum((Rect(item["bbox"]) & bounds).get_area() for item in page.get_image_info())
    return bounds.get_area() > 0 and covered >= 0.4 * bounds.get_area()


def _page_image(page: Page, dpi: int) -> Image:
    from PIL import Image

    pixmap = page.get_pixmap(dpi=dpi)
    mode = "RGB" if not pixmap.alpha else "RGBA"
    return Image.frombytes(mode, (pixmap.width, pixmap.height), pixmap.samples)


def _join_pages(parts: list[tuple[str, bool]], max_chars: int) -> str:
    ocr_chars = sum(len(text) + 2 for text, from_ocr in parts if from_ocr)
    if not ocr_chars or all(from_ocr for _, from_ocr in parts):
        return "\n\n".join(text for text, _ in parts)[:max_chars].rstrip()
    # Leave room for recovered text even if earlier native pages fill the excerpt.
    ocr_budget = min(ocr_chars, max_chars // 2)
    remaining = {True: ocr_budget, False: max_chars - ocr_budget}
    out = []
    for text, from_ocr in parts:
        available = remaining[from_ocr]
        if available > 0:
            chunk = text[:available].rstrip()
            out.append(chunk)
            remaining[from_ocr] -= len(chunk) + 2
    return "\n\n".join(out)[:max_chars].rstrip()


def _extract_adaptive_pdf(path: Path, *, max_chars: int) -> Optional[tuple[str, PdfExtractMeta]]:
    try:
        import pymupdf

        doc = pymupdf.open(str(path))
    except Exception:
        return None

    dpi, max_ocr_pages, psms, langs, heavy_preprocess = _ocr_profile("adaptive")
    started = time.perf_counter()
    ocr_available = bool(shutil.which("tesseract"))
    ocr_pages = 0
    native_chars = 0
    parts: dict[int, tuple[str, bool]] = {}
    raster_pages: list[int] = []

    with doc:
        for index in range(min(len(doc), 50)):
            try:
                page = doc.load_page(index)
                text = page.get_text().strip()
            except Exception:
                continue
            if text and native_chars < max_chars:
                parts[index] = (text[:max_chars], False)
                native_chars += len(text) + 2
            can_scan = ocr_available and len(raster_pages) < max_ocr_pages
            if can_scan and len(text.split()) < 15:
                try:
                    if _raster_covers_page(page):
                        raster_pages.append(index)
                except (RuntimeError, ValueError):
                    pass
            if native_chars >= max_chars and not can_scan:
                break

        ocr_started = time.perf_counter()
        deadline = ocr_started + _ocr_budget_s("adaptive")
        for offset, index in enumerate(raster_pages):
            now = time.perf_counter()
            if now >= deadline:
                break
            # Share the remaining time so one difficult page cannot starve the rest.
            page_deadline = now + (deadline - now) / (len(raster_pages) - offset)
            ocr_pages += 1
            try:
                with _page_image(doc.load_page(index), dpi) as image:
                    text, _ = read_page(
                        image, psms=psms, languages=langs, heavy_preprocess=heavy_preprocess,
                        deadline=page_deadline, adaptive=True,
                    )
            except (ImportError, OSError, RuntimeError, ValueError):
                continue
            if text:
                parts[index] = (text[:max_chars], True)
        ocr_elapsed = time.perf_counter() - ocr_started

    ordered = [parts[index] for index in sorted(parts)]
    method = "text"
    if any(from_ocr for _, from_ocr in ordered):
        method = "text+ocr" if any(not from_ocr for _, from_ocr in ordered) else "ocr"
    meta = PdfExtractMeta(
        method=method, extract_time_s=time.perf_counter() - started,
        ocr_time_s=ocr_elapsed if ocr_pages else None, ocr_mode="adaptive",
        pages=ocr_pages, dpi=dpi if ocr_pages else None,
    )
    return _join_pages(ordered, max_chars), meta


def _extract_pdf_text_pdftotext(path: Path, *, max_chars: int) -> Optional[str]:
    if not shutil.which("pdftotext"):
        return None
    try:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(
                ["pdftotext", str(path), str(tmp_path)],
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
            if proc.returncode != 0:
                return None
            text = tmp_path.read_text(encoding="utf-8", errors="ignore")
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
    except Exception:
        return None
    text = text.strip()
    if not text:
        return None
    return text[:max_chars]


@dataclass(frozen=True)
class OcrMeta:
    ocr_time_s: float
    pages: int
    dpi: int


def _ocr_profile(mode: str) -> tuple[int, int, list[str], tuple[str, ...], bool]:
    """Return (dpi, max_pages, psms, langs, heavy_preprocess)."""
    m = (mode or "").lower()
    if m in {"fast", "adaptive"}:
        return 220, 3 if m == "adaptive" else 2, ["6"], ("ita+eng", "eng"), False
    if m == "high":
        return 300, 4, ["3", "4", "6", "11"], ("ita+eng", "eng+ita", "eng"), True
    return 260, 3, ["6", "3"], ("ita+eng", "eng"), True


def _ocr_budget_s(mode: str) -> float:
    m = (mode or "").lower()
    if m in {"fast", "adaptive"}:
        return 20.0
    if m == "high":
        return 120.0
    return 45.0


def _extract_pdf_text_ocr(path: Path, *, max_chars: int, ocr_mode: str) -> tuple[Optional[str], Optional[OcrMeta]]:
    if not shutil.which("tesseract"):
        return None, None
    try:
        import pymupdf

        doc = pymupdf.open(str(path))
    except Exception:
        return None, None

    dpi, max_pages, alt_psm, langs, heavy_preprocess = _ocr_profile(ocr_mode)
    t0 = time.perf_counter()
    deadline = t0 + _ocr_budget_s(ocr_mode)
    ocr_parts: list[str] = []
    pages = 0
    with doc:
        for page_index in range(min(len(doc), max_pages)):
            if time.perf_counter() >= deadline:
                break
            try:
                with _page_image(doc.load_page(page_index), dpi) as image:
                    text, _ = read_page(
                        image, psms=alt_psm, languages=langs, heavy_preprocess=heavy_preprocess,
                        deadline=deadline, adaptive=ocr_mode == "adaptive",
                    )
            except Exception:
                continue
            pages += 1
            if text:
                ocr_parts.append(text)
            if sum(len(part) for part in ocr_parts) >= max_chars:
                break

    joined = "\n\n".join(ocr_parts).strip()
    ocr_elapsed = time.perf_counter() - t0
    meta = OcrMeta(ocr_time_s=ocr_elapsed, pages=pages, dpi=dpi)
    return (joined[:max_chars] if joined else None), meta

