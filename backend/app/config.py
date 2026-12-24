"""Application settings loaded from environment variables or `.env`."""

from __future__ import annotations

import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def is_serverless_env() -> bool:
    """Detect read-only serverless runtimes such as Vercel or AWS Lambda."""
    return bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))


def _default_storage_dir() -> Path:
    if is_serverless_env():
        return Path("/tmp/kano-storage")
    return PROJECT_ROOT / "storage"


class Settings(BaseSettings):
    """Typed runtime configuration with safe defaults for local development."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Kano Global Modelling — Model • Innovate • Transform"
    app_env: Literal["development", "staging", "production"] = "development"
    # Ephemeral key for local dev; ALWAYS set APP_SECRET_KEY in production.
    app_secret_key: str = Field(default_factory=lambda: secrets.token_urlsafe(32))

    # Security & Privacy
    enforce_https: bool = False
    allowed_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:8000,http://127.0.0.1:8000"
    )
    max_upload_mb: int = 12
    signed_url_ttl_seconds: int = 3600
    retention_hours: int = 24
    # Explicitly advertised and forwarded to downstream AI providers so seller
    # garment imagery is never opted into model training datasets.
    no_training_opt_out: bool = True

    # Storage
    storage_backend: Literal["local", "s3", "gcs"] = "local"
    storage_dir: Path = Field(default_factory=_default_storage_dir)
    s3_bucket: str | None = None
    s3_region: str = "us-east-1"
    s3_kms_key_id: str | None = None
    gcs_bucket: str | None = None

    # AI Provider
    ai_provider: Literal["local_studio", "gemini", "replicate_controlnet", "replicate_vton"] = "local_studio"
    gemini_api_key: str | None = None
    gemini_image_model: str = "gemini-2.5-flash-image"
    gemini_chat_model: str = "gemini-3.8-flash"
    chat_max_message_chars: int = 1000
    replicate_api_token: str | None = None
    replicate_controlnet_version: str | None = None
    # Dedicated Virtual Try-On (e.g. IDM-VTON / CatVTON on Replicate)
    replicate_vton_version: str | None = None
    replicate_vton_category: Literal["auto", "upper_body", "lower_body", "dresses"] = "auto"
    vton_male_model_url: str | None = None
    vton_female_model_url: str | None = None

    # Fidelity Validation Thresholds
    ssim_high_threshold: float = 0.85
    ssim_review_threshold: float = 0.70
    overall_high_threshold: float = 85.0
    overall_review_threshold: float = 70.0

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def resolved_storage_dir(self) -> Path:
        p = self.storage_dir
        if not p.is_absolute():
            p = (PROJECT_ROOT / p).resolve()
        return p


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
