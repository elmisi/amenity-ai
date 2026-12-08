from __future__ import annotations

import csv
import re
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL.Image import Image


_IN_WORD_UNDERSCORE = re.compile(r"(?<=[A-Za-zÀ-ÖØ-öø-ÿ])_(?=[A-Za-zÀ-ÖØ-öø-ÿ])")


def _clean(text: str) -> str:
    return _IN_WORD_UNDERSCORE.sub("", text).strip()


def _score(text: str) -> float:
    sample = text[:2000]
    alnum = sum(ch.isalnum() for ch in sample)
    letters = sum(ch.isalpha() for ch in sample)
    spaces = sum(ch.isspace() for ch in sample)
    weird = sum(ord(ch) < 9 or ord(ch) == 127 for ch in sample)
    return alnum + letters * 0.5 + spaces * 0.1 - weird * 5.0


def _well_read(text: str, tsv: str) -> bool:
    words = []
    try:
        for row in csv.DictReader(tsv.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
            word = row["text"] or ""
            if not any(ch.isalnum() for ch in word):
                continue
            confidence = float(row["conf"])
            if not 0 <= confidence <= 100:
                return False
            # A code, date or amount with low confidence warrants another pass.
            if confidence < 80 and any(ch.isdigit() for ch in word):
                return False
            words.append(confidence)
    except (KeyError, TypeError, ValueError):
        return False
    return (
        len(words) >= 8
        and sum(ch.isalnum() for ch in text) >= 40
        and sum(confidence >= 80 for confidence in words) >= 0.85 * len(words)
    )


def read_page(
    image: Image,
    *,
    psms: list[str],
    languages: tuple[str, ...],
    heavy_preprocess: bool,
    deadline: float,
    adaptive: bool = False,
) -> tuple[str, int]:
    """Run OCR within the time budget and return the text and variants tried."""
    import pytesseract

    best_text = ""
    variants_tried = 0
    remaining = deadline - time.perf_counter()
    probe = getattr(pytesseract, "run_and_get_multiple_output", None)
    if adaptive and probe is not None and remaining > 0:
        variants_tried += 1
        try:
            text, tsv = probe(
                image, extensions=["txt", "tsv"], lang=languages[0],
                timeout=min(remaining, 4.0),
            )
        except (OSError, RuntimeError, ValueError):
            pass
        else:
            best_text = _clean(text)
            if _well_read(best_text, tsv):
                return best_text, variants_tried

    variants = [image]
    try:
        gray = image.convert("L")
        variants.append(gray)
        if heavy_preprocess:
            from PIL import ImageOps

            contrast = ImageOps.autocontrast(gray)
            variants.extend((contrast, contrast.point(lambda pixel: 255 if pixel > 180 else 0, mode="1")))
    except (OSError, ValueError):
        pass

    best_score = _score(best_text)
    for variant in variants:
        if time.perf_counter() >= deadline:
            break
        variants_tried += 1
        for psm in psms:
            config = f"--oem 1 --psm {psm} -c preserve_interword_spaces=1"
            for language in languages:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return best_text, variants_tried
                try:
                    text = pytesseract.image_to_string(
                        variant, lang=language, config=config,
                        timeout=min(remaining, 30.0) if adaptive else 30.0,
                    )
                except (OSError, RuntimeError):
                    continue
                text = _clean(text)
                score = _score(text)
                if score > best_score:
                    best_text, best_score = text, score
    return best_text, variants_tried


def useful_image_text(text: str) -> bool:
    """Keep the existing low-signal filter for image OCR."""
    return len(text) >= 120 or _score(text) >= 40.0
