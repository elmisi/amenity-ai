from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .concurrency import clamp_limit
from .providers import default_provider_concurrency, default_provider_urls

OCR_MODES = ("fast", "balanced", "high", "adaptive")


@dataclass(frozen=True)
class Settings:
    source_root: Path
    archive_root: Path
    recursive: bool = True
    include_extensions: tuple[str, ...] = (
        "pdf",
        "jpg",
        "jpeg",
        "png",
        "webp",
        "doc",
        "docx",
        "odt",
        "ods",
        "xls",
        "xlsx",
        "pptx",
        "eml",
        "ics",
        "json",
        "md",
        "txt",
        "rtf",
        "svg",
        "kmz",
        "gpx",
        "html",
        "htm",
        "csv",
        "yaml",
        "yml",
    )
    exclude_dirnames: tuple[str, ...] = (".git", ".venv", ".amenity-stuff", "ARCHIVE")
    output_language: str = "auto"  # auto | it | en
    taxonomies: dict[str, tuple[str, ...]] = None  # type: ignore[assignment]  # {lang: lines}
    facts_model: str = "auto"
    classify_model: str = "auto"
    vision_model: str = "auto"
    filename_separator: str = "space"  # space | underscore | dash
    ocr_mode: str = "balanced"
    undated_folder_name: str = "undated"
    providers: dict[str, str] = None  # type: ignore[assignment]
    provider_concurrency: dict[str, int] = None  # type: ignore[assignment]
    skip_initial_setup: bool = False

    def __post_init__(self) -> None:
        # Ensure taxonomies is always a dict
        if self.taxonomies is None:
            object.__setattr__(self, "taxonomies", {})
        merged = default_provider_urls(self.providers or {})
        if self.providers:
            for name, url in self.providers.items():
                if name in merged and isinstance(url, str):
                    merged[name] = url.strip()
        object.__setattr__(self, "providers", merged)
        limits = default_provider_concurrency(merged)
        if self.provider_concurrency:
            for name, value in self.provider_concurrency.items():
                if name in limits:
                    limits[name] = clamp_limit(value, default=limits[name])
        object.__setattr__(self, "provider_concurrency", limits)

    def disabled_providers(self) -> frozenset[str]:
        """Providers switched off with parallel: 0. Their URL stays stored."""
        return frozenset(
            name for name, limit in self.provider_concurrency.items() if limit == 0
        )

    def enabled_provider_urls(self) -> dict[str, str]:
        """The providers mapping with disabled ones masked to empty.

        This is what discovery, analysis and classification consume: an empty
        URL already means "do not call" everywhere downstream, so masking here
        disables the provider without touching the stored configuration.
        """
        off = self.disabled_providers()
        return {name: ("" if name in off else url) for name, url in self.providers.items()}

    def get_taxonomy_lines(self) -> tuple[str, ...]:
        """Get the taxonomy lines for the effective language."""
        from .taxonomy import get_default_taxonomy_for_language, get_effective_language
        effective_lang = get_effective_language(self.output_language)
        if effective_lang in self.taxonomies and self.taxonomies[effective_lang]:
            return self.taxonomies[effective_lang]
        return get_default_taxonomy_for_language(effective_lang)
