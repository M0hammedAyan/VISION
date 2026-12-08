"""Load the VISION agent persona from its UTF-8 configuration file."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PERSONA_PATH = PROJECT_ROOT / "config" / "personas" / "vision.md"


def load_vision_persona(path: Path | str = PERSONA_PATH) -> str:
    """Return the non-empty VISION persona, failing explicitly if unavailable."""
    persona_path = Path(path)
    try:
        persona = persona_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"VISION persona file not found: {persona_path}"
        ) from exc
    if not persona:
        raise ValueError(f"VISION persona file is empty: {persona_path}")
    return persona
