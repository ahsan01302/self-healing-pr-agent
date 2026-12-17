"""Runtime settings: model tiering, token caps, loop bounds and sandbox limits."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All tunables, overridable via `SHPA_*` environment variables or a `.env` file."""

    model_config = SettingsConfigDict(env_prefix="SHPA_", env_file=".env", extra="ignore")

    # Model tiering
    fast_model: str = "claude-haiku-5-5"
    strong_model: str = "claude-opus-5-5"
    temperature_fast: float = Field(default=0.0, ge=0.0, le=1.0)
    temperature_strong: float = Field(default=0.0, ge=0.0, le=1.0)
    temperature_prose: float = Field(default=0.2, ge=0.0, le=1.0)

    # Loop bounds
    max_attempts: int = Field(default=3, ge=1)
    max_query_rewrites: int = Field(default=2, ge=0)

    # Context & log caps
    context_token_budget: int = Field(default=8000, gt=0)
    test_output_tail_chars: int = Field(default=2500, gt=0)

    # Diff caps
    max_diff_lines: int = Field(default=400, gt=0)
    max_diff_files: int = Field(default=10, gt=0)

    # Sandbox
    sandbox_timeout_s: int = Field(default=60, gt=0)
    sandbox_mem_limit: str = "512m"
    sandbox_pids_limit: int = Field(default=256, gt=0)
    # Images must already contain the test toolchain: the container has no network.
    sandbox_images: dict[str, str] = {
        "python": "shpa-python:3.12",  # python:3.12-slim + pytest; see README
        "node": "node:22-slim",
        "go": "golang:1.23",
    }

    # RAG
    rag_index_dir: str = "~/.self_heal/index"
    rag_top_k: int = Field(default=8, gt=0)
    rag_backend: Literal["sqlite", "qdrant"] = "sqlite"
    qdrant_url: str = "http://localhost:6333"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached process-wide settings instance."""
    return Settings()
