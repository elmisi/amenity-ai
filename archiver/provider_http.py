"""Attach file-backed authentication to a configured OpenAI-compatible URL."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional
from urllib.request import Request

from .config import _config_path


def provider_request(
    url: str,
    *,
    data: Optional[bytes] = None,
    headers: Optional[Mapping[str, str]] = None,
    method: Optional[str] = None,
) -> Request:
    request = Request(url, data=data, headers=dict(headers or {}), method=method)
    base_url, separator, operation = url.rpartition("/v1/")
    if not separator or operation not in {"models", "chat/completions"}:
        return request
    credentials_path = _config_path().with_name("provider_credentials.json")
    try:
        config = json.loads(credentials_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return request
    if not isinstance(config, dict):
        raise ValueError("provider_credentials.json must map endpoint URLs to key files")
    key_path = config.get(base_url)
    if key_path is None:
        return request
    if not isinstance(key_path, str) or not key_path.strip():
        raise ValueError("invalid API key file for the configured provider")
    try:
        key = Path(key_path).expanduser().read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        raise ValueError("could not read the API key file for the configured provider") from None
    if not key or not all(33 <= ord(char) <= 126 for char in key):
        raise ValueError("invalid API key for the configured provider")
    # urllib drops unredirected headers when following a redirect.
    request.add_unredirected_header("Authorization", f"Bearer {key}")
    return request
