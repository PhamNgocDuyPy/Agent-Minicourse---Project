"""Central configuration and path constants for KeyCraft Helpdesk Agent."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
SKILLS_DIR = ROOT_DIR / "skills"
RUNS_DIR = ROOT_DIR / "runs"

load_dotenv(ROOT_DIR / ".env")

DEFAULT_MODEL = "Qwen-27B"
DEFAULT_FITAI_BASE_URL = "https://api-fit.hcmus.edu.vn/v1"


def get_llm_settings() -> dict[str, str | None]:
    """Resolve model name, API key, and base URL from environment variables."""
    model = (
        os.environ.get("KEYCRAFT_MODEL")
        or os.environ.get("FITAI_MODEL")
        or os.environ.get("DEMO_MODEL")
        or DEFAULT_MODEL
    )
    fitai_key = os.environ.get("FITAI_API_KEY") or os.environ.get("FIT_API_KEY")
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    if fitai_key:
        base_url = (
            os.environ.get("FITAI_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_FITAI_BASE_URL
        )
        return {
            "provider": "fitai",
            "model": model,
            "api_key": fitai_key,
            "base_url": base_url,
        }

    if openrouter_key:
        base_url = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
        return {
            "provider": "openrouter",
            "model": model,
            "api_key": openrouter_key,
            "base_url": base_url,
        }

    if openai_key:
        base_url = os.environ.get("OPENAI_BASE_URL")
        return {
            "provider": "openai",
            "model": model,
            "api_key": openai_key,
            "base_url": base_url,
        }

    return {"provider": None, "model": model, "api_key": None, "base_url": None}
