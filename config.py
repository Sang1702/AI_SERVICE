from __future__ import annotations

import os


def get_required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def get_optional_env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value if value else default
