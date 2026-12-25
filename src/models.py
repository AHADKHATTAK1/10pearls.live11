"""Model metadata and promoted artifact loading."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from .config import MODELS_DIR


def load_best() -> tuple[dict[str, Any] | None, dict[str, Any]]:
    metadata_path = MODELS_DIR / "model_metadata.json"
    if not metadata_path.exists():
        return None, {}
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, {}

    reference = metadata.get("artifact_path")
    if not reference:
        return None, metadata
    artifact_path = Path(reference)
    if not artifact_path.is_absolute():
        artifact_path = MODELS_DIR / artifact_path.name
    if not artifact_path.is_file():
        return None, metadata
    try:
        artifact = joblib.load(artifact_path)
    except Exception:
        return None, metadata
    return (artifact if isinstance(artifact, dict) else None), metadata
