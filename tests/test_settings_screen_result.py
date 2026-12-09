from __future__ import annotations

from dataclasses import fields
from pathlib import Path

from archiver.capabilities import CAP_COMPLETION, CAP_VISION
from archiver.discovery import ModelInfo
from archiver.settings_screen import SettingsResult, SettingsScreen


def test_result_carries_a_providers_mapping():
    names = {f.name for f in fields(SettingsResult)}
    assert "providers" in names
    assert "ds4_base_url" not in names
    assert "ollama_base_url" not in names
    assert "vision_model_fallback" not in names


def test_result_is_constructible_with_three_providers():
    result = SettingsResult(
        output_language="it",
        taxonomies={},
        facts_model="auto",
        classify_model="auto",
        vision_model="auto",
        filename_separator="space",
        ocr_mode="balanced",
        undated_folder_name="undated",
        archive_root=Path("/tmp/archive"),
        providers={"ollama": "http://a.invalid", "vllm": "", "ds4": ""},
        provider_concurrency={"ollama": 1, "vllm": 4, "ds4": 1},
    )
    assert set(result.providers) == {"ollama", "vllm", "ds4"}
    assert set(result.provider_concurrency) == {"ollama", "vllm", "ds4"}


def test_model_options_show_the_server_even_when_bare_model_ids_match():
    capabilities = frozenset({CAP_COMPLETION, CAP_VISION})
    screen = SettingsScreen(
        output_language="it",
        taxonomies={},
        facts_model="vllm:shared-model",
        classify_model="vllm-second:shared-model",
        vision_model="auto",
        filename_separator="space",
        ocr_mode="balanced",
        undated_folder_name="undated",
        archive_root=Path("/tmp/archive"),
        providers={
            "vllm": "http://first.invalid:8000",
            "vllm-second": "http://user:password@[::1]:8001/vllm",
        },
        provider_concurrency={},
        available_models=(
            ModelInfo("vllm:shared-model", "vllm", capabilities),
            ModelInfo("vllm-second:shared-model", "vllm-second", capabilities),
        ),
        provider_info="",
    )

    facts, classify, vision = screen._render_options()[:3]
    assert str(facts) == "Facts model: first.invalid:8000 · vllm:shared-model"
    assert str(classify) == "Classify model: [::1]:8001 · vllm-second:shared-model"
    assert str(vision) == "Vision model: auto → [::1]:8001 · vllm-second:shared-model"
