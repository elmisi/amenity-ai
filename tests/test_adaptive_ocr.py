from __future__ import annotations

import io
import time

from PIL import Image
import pymupdf
import pytesseract

from archiver import analyzer
from archiver.analyzer import AnalysisConfig
from archiver.config import AppConfig, load_config, save_config
from archiver.extractors import pdf
from archiver.extractors.image import extract_image_text_ocr
from archiver.ollama_client import OllamaGenerateResult
from archiver.scanner import ScanItem


_RECEIPT = "Fattura Colibri Forniture ufficio carta stampante ordine pagato 125,50"


def _tsv(text: str, amount_confidence: int) -> str:
    return "conf\ttext\n" + "\n".join(
        f"{amount_confidence if word == '125,50' else 95}\t{word}" for word in text.split()
    )


def test_adaptive_image_stops_after_a_confident_pass(tmp_path, monkeypatch):
    image_path = tmp_path / "receipt.png"
    Image.new("RGB", (40, 40), "white").save(image_path)
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/tesseract")
    monkeypatch.setattr(
        pytesseract, "run_and_get_multiple_output",
        lambda *args, **kwargs: (_RECEIPT, _tsv(_RECEIPT, 96)), raising=False,
    )

    def unexpected_fallback(*args, **kwargs):
        raise AssertionError("A confident first pass should be enough")

    monkeypatch.setattr(pytesseract, "image_to_string", unexpected_fallback)
    text, meta = extract_image_text_ocr(image_path, max_chars=500, ocr_mode="adaptive")

    assert text == _RECEIPT
    assert meta is not None and meta.variants == 1


def test_uncertain_numeric_text_triggers_fallback(monkeypatch):
    from archiver.extractors.ocr import read_page

    image = Image.new("RGB", (40, 40), "white")
    calls = []

    def fallback(variant, *, lang, config, timeout):
        calls.append((lang, timeout))
        return _RECEIPT + " euro"

    monkeypatch.setattr(
        pytesseract, "run_and_get_multiple_output",
        lambda *args, **kwargs: (_RECEIPT, _tsv(_RECEIPT, 45)), raising=False,
    )
    monkeypatch.setattr(pytesseract, "image_to_string", fallback)
    text, _ = read_page(
        image, psms=["6"], languages=("ita+eng",), heavy_preprocess=False,
        deadline=time.perf_counter() + 5.0, adaptive=True,
    )

    assert text.endswith("euro")
    assert calls and all(0 < timeout <= 5.0 for _, timeout in calls)


def test_adaptive_pdf_keeps_later_raster_text_with_a_full_native_excerpt(tmp_path, monkeypatch):
    path = tmp_path / "mixed.pdf"
    pixels = io.BytesIO()
    Image.new("RGB", (80, 60), "white").save(pixels, format="PNG")

    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=300)
        page.insert_text((20, 40), "Electronic cover page with identifying information")
        for line in range(5):
            page.insert_text((20, 60 + line * 15), "Several lines of embedded administrative text")
        scan = doc.new_page(width=400, height=300)
        scan.insert_image(scan.rect, stream=pixels.getvalue())
        scan.set_rotation(90)
        doc.save(path)

    calls = []

    def fake_ocr(image, *, psms, languages, heavy_preprocess, deadline, adaptive):
        calls.append(adaptive)
        return "Invoice reference AZX-482", 1

    monkeypatch.setattr(pdf.shutil, "which", lambda _: "/usr/bin/tesseract")
    monkeypatch.setattr(pdf, "read_page", fake_ocr)
    text, method, meta = pdf.extract_pdf_text_with_meta(path, max_chars=110, ocr_mode="adaptive")

    assert calls == [True]
    assert text.startswith("Electronic cover page")
    assert "AZX-482" in text
    assert len(text) <= 110
    assert method == "text+ocr"
    assert meta is not None and meta.pages == 1


def test_adaptive_mode_round_trips_in_config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    save_config(AppConfig(ocr_mode="adaptive"))
    assert load_config().ocr_mode == "adaptive"


def test_facts_prompt_includes_raster_text_between_long_native_pages(tmp_path, monkeypatch):
    path = tmp_path / "long-mixed.pdf"
    pixels = io.BytesIO()
    Image.new("RGB", (80, 60), "white").save(pixels, format="PNG")

    with pymupdf.open() as doc:
        for index in range(3):
            page = doc.new_page(width=700, height=1000)
            if index == 1:
                page.insert_image(page.rect, stream=pixels.getvalue())
            else:
                for row in range(76):
                    page.insert_text(
                        (20, 35 + row * 11), "Archive reference native text " * 4, fontsize=8,
                    )
        doc.save(path)

    monkeypatch.setattr(pdf.shutil, "which", lambda _: "/usr/bin/tesseract")
    monkeypatch.setattr(pdf, "read_page", lambda *args, **kwargs: ("Invoice reference AZX-482", 1))

    def generate(**kwargs):
        assert "AZX-482" in kwargs["prompt"]
        return OllamaGenerateResult(response='{"summary_long":"Test invoice"}', done=True)

    monkeypatch.setattr(analyzer, "generate", generate)
    item = ScanItem(path=path, kind="pdf", size_bytes=path.stat().st_size,
                    mtime_iso="2026-01-01T00:00:00", status="pending")
    result = analyzer.extract_facts_item(item, config=AnalysisConfig(ocr_mode="adaptive"))
    assert result.status == "scanned"
    assert result.extract_method == "text+ocr"
