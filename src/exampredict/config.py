"""Central configuration. Values come from environment variables / .env (never hard-coded secrets)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"

load_dotenv(PROJECT_ROOT / ".env", override=False)


def _resolve(value: str | None, default: Path) -> Path:
    if not value:
        return default
    p = Path(value)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


@dataclass(frozen=True)
class Settings:
    source_dir: Path
    data_dir: Path
    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str | None

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def annotations_dir(self) -> Path:
        return self.data_dir / "annotations"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.json"

    def database_url(self) -> str:
        if not self.db_password:
            raise RuntimeError("POSTGRES_PASSWORD is not set (create .env from .env.example).")
        from sqlalchemy.engine import URL

        return URL.create(
            "postgresql+psycopg",
            username=self.db_user,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        ).render_as_string(hide_password=False)


def get_settings() -> Settings:
    return Settings(
        source_dir=_resolve(os.getenv("EXAMPREDICT_SOURCE_DIR"), PROJECT_ROOT),
        data_dir=_resolve(os.getenv("EXAMPREDICT_DATA_DIR"), PROJECT_ROOT / "data"),
        db_host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        db_port=int(os.getenv("POSTGRES_PORT", "55432")),
        db_name=os.getenv("POSTGRES_DB", "exampredict"),
        db_user=os.getenv("POSTGRES_USER", "exampredict"),
        db_password=os.getenv("POSTGRES_PASSWORD"),
    )
