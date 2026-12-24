"""Load versioned prompt files from `prompts/<version>/`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from copilot.config import Settings


@lru_cache(maxsize=64)
def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def load_prompt(settings: Settings, name: str) -> str:
    """Return a prompt, with the shared rules added after it."""
    folder = settings.prompts_dir / settings.prompt_version
    return f"{_read(folder / f'{name}.md')}\n\n{_read(folder / '_shared.md')}"


def load_answer_format(settings: Settings) -> str:
    """Return the text that tells open models how to answer. Claude does not need it."""
    return _read(settings.prompts_dir / settings.prompt_version / "_answer_format.md")
