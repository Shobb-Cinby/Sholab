"""Application settings loaded via pydantic-settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for Colab Model Studio."""

    model_config = SettingsConfigDict(
        env_prefix="COLAB_STUDIO_", env_file=".env", env_file_encoding="utf-8", extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = Field(default=39180, ge=1024, le=65535)
    tunnel_port_start: int = Field(default=39200, ge=1024, le=65535)
    tunnel_port_end: int = Field(default=39249, ge=1024, le=65535)

    driver_mode: Literal["mock", "real"] = "mock"
    data_dir: Path = Path("./data")

    admin_username: str = "admin"
    admin_password_hash: str = ""
    session_secret: str = ""
    cookie_secure: bool = False
    cookie_name: str = "cms_session"
    session_ttl_sec: int = Field(default=86400, ge=300, le=2592000)
    trust_cloudflare_headers: bool = False
    allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:39180", "http://localhost:39180",
            "http://127.0.0.1:5173", "http://localhost:5173",
        ]
    )

    max_concurrent_gpus: int = Field(default=5, ge=1, le=10)
    default_idle_timeout_sec: int = Field(default=1800, ge=60, le=14400)
    hard_session_ceiling_sec: int = Field(default=14400, ge=300, le=43200)
    default_provision_retry_mode: Literal["fixed_count", "until_success"] = "fixed_count"
    default_provision_max_retries: int = Field(default=10, ge=0, le=500)
    default_provision_retry_interval_sec: int = Field(default=15, ge=5, le=120)

    artifact_ttl_sec: int = Field(default=86400, ge=60)
    artifact_max_bytes: int = Field(default=2 * 1024**3, ge=1024 * 1024)
    max_upload_bytes: int = Field(default=90 * 1024**2, ge=1024)
    studio_assets_max_bytes: int = Field(default=20 * 1024**3, ge=1024)
    studio_assets_user_quota_bytes: int = Field(default=5 * 1024**3, ge=1024)
    voice_adapter_max_bytes: int = Field(default=512 * 1024**2, ge=1024 * 1024)

    ffmpeg_bin: str = "ffmpeg"
    ffmpeg_max_concurrency: int = Field(default=1, ge=1, le=4)
    ffmpeg_timeout_sec: float = Field(default=120.0, ge=1.0, le=600.0)
    workflow_heartbeat_sec: float = Field(default=60.0, ge=0.05, le=300.0)
    max_concurrent_workflow_runs: int = Field(default=5, ge=1, le=20)

    colab_cli_bin: str = "colab"
    colab_config_path: Path = Field(default_factory=lambda: Path.home() / ".config" / "colab")

    default_key_rpm: int = Field(default=60, ge=1, le=6000)
    event_ring_size: int = Field(default=1000, ge=100, le=10000)
    public_base_url: str = "http://127.0.0.1:39180"

    @model_validator(mode="after")
    def _validate_port_range(self) -> Settings:
        if self.tunnel_port_end < self.tunnel_port_start:
            raise ValueError("tunnel_port_end must be >= tunnel_port_start")
        parsed = urlparse(self.public_base_url.strip())
        if parsed.scheme in ("http", "https") and parsed.netloc:
            pub_origin = f"{parsed.scheme}://{parsed.netloc}"
            existing = {o.strip().rstrip("/") for o in self.allowed_origins}
            if pub_origin not in existing:
                self.allowed_origins.append(pub_origin)
        return self

    @property
    def db_path(self) -> Path:
        return self.data_dir / "studio.db"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def studio_assets_dir(self) -> Path:
        return self.data_dir / "studio_assets"

    @property
    def voice_adapters_dir(self) -> Path:
        return self.data_dir / "voice_adapters"

    @property
    def voice_extracts_dir(self) -> Path:
        return self.data_dir / "voice_extracts"
