"""Registry of the LLM providers.

The single source of truth for names, prefixes, priority and the ways
providers differ. The declaration order of PROVIDERS IS the priority the
ranking uses: vllm holds up under contention and is the one that scales when
scanning runs in parallel; ollama is always there; ds4 serves one request at a
time, so a long scan would monopolise it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Optional

KIND_OLLAMA = "ollama"
KIND_OPENAI_COMPAT = "openai_compat"


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    kind: str
    prefix: str
    default_url: str = ""
    # Fields to add to the payload to switch reasoning off. Every server has
    # its own lever and silently ignores the others', so a single boolean is
    # not enough: what matters is WHICH key to send.
    thinking_off: Mapping[str, Any] = field(default_factory=dict)
    supports_install: bool = False
    # How many requests this provider answers usefully at once. vLLM batches
    # them; ds4 serves one caller at a time; for Ollama we cannot see
    # OLLAMA_NUM_PARALLEL, and asking for more than it grants only queues
    # server-side while the UI claims work that is not happening.
    max_concurrency: int = 1


PROVIDERS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        "vllm",
        KIND_OPENAI_COMPAT,
        "vllm:",
        thinking_off={"chat_template_kwargs": {"enable_thinking": False}},
        max_concurrency=4,
    ),
    ProviderSpec(
        "ollama",
        KIND_OLLAMA,
        "ollama:",
        default_url="http://localhost:11434",
        supports_install=True,
    ),
    ProviderSpec(
        "ds4",
        KIND_OPENAI_COMPAT,
        "ds4:",
        thinking_off={"reasoning_effort": "low"},
    ),
)

PROVIDER_NAMES: tuple[str, ...] = tuple(p.name for p in PROVIDERS)

# Ids with no known prefix come from configs or caches written before
# 0.12.0, when a bare id meant Ollama.
_LEGACY_SPEC = next(p for p in PROVIDERS if p.name == "ollama")
_VLLM_SPEC = next(p for p in PROVIDERS if p.name == "vllm")
_NAMED_PROVIDER = re.compile(r"(vllm|openai)-[a-z0-9]+(?:-[a-z0-9]+)*")


def provider_by_name(name: str) -> Optional[ProviderSpec]:
    for spec in PROVIDERS:
        if spec.name == name:
            return spec
    named = _NAMED_PROVIDER.fullmatch(name)
    if named is None:
        return None
    if named.group(1) == "vllm":
        return replace(_VLLM_SPEC, name=name, prefix=f"{name}:")
    return ProviderSpec(name, KIND_OPENAI_COMPAT, f"{name}:")


def configured_provider_specs(names: Iterable[str] = ()) -> tuple[ProviderSpec, ...]:
    extra = (
        provider_by_name(name)
        for name in sorted(set(names).difference(PROVIDER_NAMES))
    )
    return PROVIDERS + tuple(spec for spec in extra if spec is not None)


def provider_priority(name: str) -> int:
    for index, spec in enumerate(PROVIDERS):
        if spec.name == name or (spec.name == "vllm" and name.startswith("vllm-")):
            return index
    return len(PROVIDERS)


def split_model_id(model_id: str) -> tuple[ProviderSpec, str]:
    """Split a recognised provider prefix from the model id.

    It does not split on the first ':' it meets: "ollama:qwen3:8b" must give
    ("ollama", "qwen3:8b"), and "qwen3:8b" must not invent a "qwen3" provider.
    """
    name, separator, bare = model_id.partition(":")
    spec = provider_by_name(name) if separator else None
    if spec is not None:
        return spec, bare
    return _LEGACY_SPEC, model_id


def join_model_id(provider_name: str, bare_id: str) -> str:
    spec = provider_by_name(provider_name)
    if spec is None:
        raise KeyError(f"unknown provider: {provider_name}")
    return spec.prefix + bare_id


def default_provider_urls(names: Iterable[str] = ()) -> dict[str, str]:
    return {spec.name: spec.default_url for spec in configured_provider_specs(names)}


def default_provider_concurrency(names: Iterable[str] = ()) -> dict[str, int]:
    return {spec.name: spec.max_concurrency for spec in configured_provider_specs(names)}
